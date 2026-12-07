import logging
from itertools import islice, product

from django.db import transaction
from django.utils import timezone

from core.models import BulkExperimentBatch, MLExperiment, TrainingJob


logger = logging.getLogger(__name__)


def process_next_bulk_experiment_chunk(batch_size=500):
    """Create one resumable chunk of the oldest pending bulk experiment batch."""
    batch_id = None
    try:
        with transaction.atomic():
            batch = (
                BulkExperimentBatch.objects.select_for_update(skip_locked=True)
                .filter(status__in=["pending", "running"])
                .order_by("created_at")
                .first()
            )
            if batch is None:
                return False

            batch_id = batch.pk
            config = batch.config
            if batch.status == "pending":
                batch.status = "running"
                batch.started_at = timezone.now()

            combinations = product(
                config["models"],
                range(5, int(config["max_population"]) + 1),
                range(1, int(config["max_iterations"]) + 1),
            )
            stop = min(batch.created_count + batch_size, batch.total_combinations)
            rows = list(islice(combinations, batch.created_count, stop))
            if not rows:
                batch.status = "completed"
                batch.finished_at = timezone.now()
                batch.save(update_fields=["status", "started_at", "finished_at"])
                return True

            model_labels = dict(MLExperiment.MODEL_CHOICES)
            experiments = [
                MLExperiment(
                    name=f"Bulk {batch.dataset.name[:70]} | {model_labels[model_type][:45]} | Pop {population} | Iter {iterations}",
                    dataset=batch.dataset,
                    model_type=model_type,
                    target_column=config["target"],
                    feature_columns=config["features"],
                    population_size=population,
                    iterations=iterations,
                    test_size=config["test_size"],
                    cv_folds=config["cv_folds"],
                    random_state=config["random_state"],
                    created_by=batch.created_by,
                    status="queued",
                )
                for model_type, population, iterations in rows
            ]
            MLExperiment.objects.bulk_create(experiments, batch_size=batch_size)
            TrainingJob.objects.bulk_create([
                TrainingJob(
                    experiment=experiment,
                    bulk_batch=batch,
                    status="pending",
                    message=f"Menunggu worker training (bulk batch #{batch.pk})",
                )
                for experiment in experiments
            ], batch_size=batch_size)

            batch.created_count += len(experiments)
            if batch.created_count >= batch.total_combinations:
                batch.created_count = batch.total_combinations
                batch.status = "completed"
                batch.finished_at = timezone.now()
            batch.save(update_fields=["created_count", "status", "started_at", "finished_at"])
        return True
    except Exception as exc:
        if batch_id is not None:
            BulkExperimentBatch.objects.filter(pk=batch_id).update(
                status="failed",
                error=str(exc),
                finished_at=timezone.now(),
            )
        logger.exception("Bulk experiment batch processing failed")
        raise
