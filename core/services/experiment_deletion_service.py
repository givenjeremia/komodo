import logging

from django.db import transaction
from django.db.models import Exists, OuterRef
from django.utils import timezone

from core.models import (
    ExperimentDeletionBatch,
    MLExperiment,
    ModelVersion,
    PredictionRun,
    TrainingJob,
)


logger = logging.getLogger(__name__)


def process_next_experiment_deletion_chunk(batch_size=100):
    """Delete one chunk of experiments, waiting for active training to finish."""
    batch_id = None
    try:
        with transaction.atomic():
            batch = (
                ExperimentDeletionBatch.objects.select_for_update(skip_locked=True)
                .filter(status__in=["pending", "running"])
                .order_by("created_at")
                .first()
            )
            if batch is None:
                return False

            batch_id = batch.pk
            if batch.status == "pending":
                batch.status = "running"
                batch.started_at = timezone.now()

            running_job = TrainingJob.objects.filter(
                experiment_id=OuterRef("pk"), status="running"
            )
            eligible = (
                MLExperiment.objects.annotate(has_running_job=Exists(running_job))
                .filter(has_running_job=False)
                .order_by("pk")
            )
            experiments = list(eligible.select_for_update(skip_locked=True)[:batch_size])

            if not experiments:
                if not MLExperiment.objects.exists():
                    batch.status = "completed"
                    batch.finished_at = timezone.now()
                batch.save(update_fields=["status", "started_at", "finished_at"])
                return False

            experiment_ids = [experiment.pk for experiment in experiments]
            artifact_names = list(
                ModelVersion.objects.filter(experiment_id__in=experiment_ids)
                .exclude(artifact="")
                .values_list("artifact", flat=True)
            )
            PredictionRun.objects.filter(model_version__experiment_id__in=experiment_ids).delete()
            MLExperiment.objects.filter(pk__in=experiment_ids).delete()

            batch.deleted_count += len(experiment_ids)
            if not MLExperiment.objects.exists():
                batch.status = "completed"
                batch.finished_at = timezone.now()
            batch.save(update_fields=["deleted_count", "status", "started_at", "finished_at"])

            artifact_storage = ModelVersion._meta.get_field("artifact").storage

            def remove_artifacts():
                for name in artifact_names:
                    try:
                        artifact_storage.delete(name)
                    except Exception:
                        logger.exception("Could not remove model artifact %s", name)

            transaction.on_commit(remove_artifacts)
        return True
    except Exception as exc:
        if batch_id is not None:
            ExperimentDeletionBatch.objects.filter(pk=batch_id).update(
                status="failed",
                error=str(exc),
                finished_at=timezone.now(),
            )
        logger.exception("Experiment deletion batch failed")
        raise
