import os, time, signal
from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone
from core.models import MLExperiment, TrainingJob
from core.services.training_service import train_experiment
from core.services.bulk_experiment_service import process_next_bulk_experiment_chunk
from core.services.experiment_deletion_service import process_next_experiment_deletion_chunk

class Command(BaseCommand):
    help = "Menjalankan worker training berbasis antrean PostgreSQL (tanpa Celery/Redis)."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true", help="Proses satu job lalu keluar.")
        parser.add_argument("--poll", type=float, default=float(os.getenv("KMA_WORKER_POLL_SECONDS", "3")))

    def handle(self, *args, **opts):
        self.stdout.write(self.style.SUCCESS("KMA training worker aktif"))
        while True:
            try:
                bulk_worked = process_next_bulk_experiment_chunk()
            except Exception as exc:
                self.stderr.write(self.style.ERROR(f"Bulk experiment batch gagal: {exc}"))
                bulk_worked = True
            if bulk_worked:
                if opts["once"]:
                    self.stdout.write("Satu batch bulk diproses.")
                    return
                continue

            try:
                deletion_worked = process_next_experiment_deletion_chunk()
            except Exception as exc:
                self.stderr.write(self.style.ERROR(f"Experiment deletion batch gagal: {exc}"))
                deletion_worked = True
            if deletion_worked:
                if opts["once"]:
                    self.stdout.write("Satu batch penghapusan eksperimen diproses.")
                    return
                continue

            job_id = None
            with transaction.atomic():
                job = (TrainingJob.objects.select_for_update(skip_locked=True)
                       .filter(status="pending").order_by("created_at").first())
                if job:
                    experiment_lock = MLExperiment.objects.select_for_update(skip_locked=True).filter(pk=job.experiment_id).first()
                    if experiment_lock:
                        job.status = "running"
                        job.started_at = timezone.now()
                        job.locked_at = timezone.now()
                        job.message = "Job diambil worker"
                        job.save(update_fields=["status", "started_at", "locked_at", "message"])
                        job_id = job.pk
            if job_id:
                try:
                    train_experiment(job_id)
                    self.stdout.write(self.style.SUCCESS(f"Job {job_id} selesai"))
                except Exception as exc:
                    self.stderr.write(self.style.ERROR(f"Job {job_id} gagal: {exc}"))
                if opts["once"]:
                    return
                continue
            elif opts["once"]:
                self.stdout.write("Tidak ada job pending.")
                return
            time.sleep(max(0.5, opts["poll"]))
