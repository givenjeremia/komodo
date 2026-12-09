# import os, time, signal
# from django.core.management.base import BaseCommand
# from django.db import transaction
# from django.utils import timezone
# from core.models import MLExperiment, TrainingJob
# from core.services.training_service import train_experiment
# from core.services.bulk_experiment_service import process_next_bulk_experiment_chunk
# from core.services.experiment_deletion_service import process_next_experiment_deletion_chunk

# class Command(BaseCommand):
#     help = "Menjalankan worker training berbasis antrean PostgreSQL (tanpa Celery/Redis)."

#     def add_arguments(self, parser):
#         parser.add_argument("--once", action="store_true", help="Proses satu job lalu keluar.")
#         parser.add_argument("--poll", type=float, default=float(os.getenv("KMA_WORKER_POLL_SECONDS", "3")))

#     def handle(self, *args, **opts):
#         self.stdout.write(self.style.SUCCESS("KMA training worker aktif"))
#         while True:
#             try:
#                 bulk_worked = process_next_bulk_experiment_chunk()
#             except Exception as exc:
#                 self.stderr.write(self.style.ERROR(f"Bulk experiment batch gagal: {exc}"))
#                 bulk_worked = True
#             if bulk_worked:
#                 if opts["once"]:
#                     self.stdout.write("Satu batch bulk diproses.")
#                     return
#                 continue

#             try:
#                 deletion_worked = process_next_experiment_deletion_chunk()
#             except Exception as exc:
#                 self.stderr.write(self.style.ERROR(f"Experiment deletion batch gagal: {exc}"))
#                 deletion_worked = True
#             if deletion_worked:
#                 if opts["once"]:
#                     self.stdout.write("Satu batch penghapusan eksperimen diproses.")
#                     return
#                 continue

#             job_id = None
#             with transaction.atomic():
#                 job = (TrainingJob.objects.select_for_update(skip_locked=True)
#                        .filter(status="pending").order_by("created_at").first())
#                 if job:
#                     experiment_lock = MLExperiment.objects.select_for_update(skip_locked=True).filter(pk=job.experiment_id).first()
#                     if experiment_lock:
#                         job.status = "running"
#                         job.started_at = timezone.now()
#                         job.locked_at = timezone.now()
#                         job.message = "Job diambil worker"
#                         job.save(update_fields=["status", "started_at", "locked_at", "message"])
#                         job_id = job.pk
#             if job_id:
#                 try:
#                     train_experiment(job_id)
#                     self.stdout.write(self.style.SUCCESS(f"Job {job_id} selesai"))
#                 except Exception as exc:
#                     self.stderr.write(self.style.ERROR(f"Job {job_id} gagal: {exc}"))
#                 if opts["once"]:
#                     return
#                 continue
#             elif opts["once"]:
#                 self.stdout.write("Tidak ada job pending.")
#                 return
#             time.sleep(max(0.5, opts["poll"]))


import os
import signal
import time

from concurrent.futures import (
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED,
)
from threading import Event

from django.core.management.base import BaseCommand
from django.db import transaction, close_old_connections, connections
from django.utils import timezone

from core.models import MLExperiment, TrainingJob
from core.services.training_service import train_experiment
from core.services.bulk_experiment_service import (
    process_next_bulk_experiment_chunk,
)
from core.services.experiment_deletion_service import (
    process_next_experiment_deletion_chunk,
)


class Command(BaseCommand):
    help = "PostgreSQL training worker with concurrent execution."

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Proses satu batch atau satu training lalu keluar.",
        )

        parser.add_argument(
            "--poll",
            type=float,
            default=float(os.getenv("KMA_WORKER_POLL_SECONDS", "3")),
        )

        parser.add_argument(
            "--max-concurrent",
            type=int,
            default=int(os.getenv("KMA_WORKER_MAX_CONCURRENT", "2")),
            help="Maksimal training yang berjalan bersamaan.",
        )

    def handle(self, *args, **opts):
        max_concurrent = max(1, opts["max_concurrent"])
        poll = max(0.5, opts["poll"])
        once = opts["once"]

        stop_event = Event()

        self.stdout.write(
            self.style.SUCCESS(
                f"KMA worker aktif | Max concurrent: {max_concurrent}"
            )
        )

        # -----------------------------------------
        # GRACEFUL SHUTDOWN
        # -----------------------------------------
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        previous_sigint = signal.getsignal(signal.SIGINT)

        def request_shutdown(signum, frame):
            self.stdout.write(
                self.style.WARNING(
                    "Shutdown diterima. Tidak mengambil job baru."
                )
            )
            stop_event.set()

        signal.signal(signal.SIGTERM, request_shutdown)
        signal.signal(signal.SIGINT, request_shutdown)

        executor = ThreadPoolExecutor(
            max_workers=max_concurrent,
            thread_name_prefix="kma-training",
        )

        futures = {}

        try:
            while True:

                # ---------------------------------
                # COLLECT COMPLETED TRAINING
                # ---------------------------------
                for future, job_id in list(futures.items()):
                    if not future.done():
                        continue

                    del futures[future]

                    try:
                        future.result()
                        self.stdout.write(
                            self.style.SUCCESS(
                                f"Job {job_id} selesai."
                            )
                        )
                    except Exception as exc:
                        self.stderr.write(
                            self.style.ERROR(
                                f"Job {job_id} gagal: {exc}"
                            )
                        )

                # ---------------------------------
                # SHUTDOWN: WAIT ACTIVE TRAININGS
                # ---------------------------------
                if stop_event.is_set():
                    if futures:
                        wait(
                            list(futures.keys()),
                            timeout=poll,
                            return_when=FIRST_COMPLETED,
                        )
                        continue

                    break

                # ---------------------------------
                # BULK EXPERIMENT
                # ---------------------------------
                try:
                    bulk_worked = (
                        process_next_bulk_experiment_chunk()
                    )
                except Exception as exc:
                    self.stderr.write(
                        self.style.ERROR(
                            f"Bulk experiment gagal: {exc}"
                        )
                    )
                    stop_event.wait(poll)
                    continue

                if bulk_worked:
                    if once:
                        self.stdout.write(
                            "Satu batch bulk diproses."
                        )
                        return
                    continue

                # ---------------------------------
                # EXPERIMENT DELETION
                # Hanya ketika tidak ada training aktif.
                # ---------------------------------
                if not futures:
                    try:
                        deletion_worked = (
                            process_next_experiment_deletion_chunk()
                        )
                    except Exception as exc:
                        self.stderr.write(
                            self.style.ERROR(
                                f"Deletion batch gagal: {exc}"
                            )
                        )
                        stop_event.wait(poll)
                        continue

                    if deletion_worked:
                        if once:
                            self.stdout.write(
                                "Satu batch penghapusan diproses."
                            )
                            return
                        continue

                # ---------------------------------
                # TRAINING CAPACITY
                # ---------------------------------
                available_slots = max_concurrent - len(futures)

                if available_slots > 0:
                    job_id = self.claim_next_job()

                    if job_id:
                        future = executor.submit(
                            self.execute_training,
                            job_id,
                        )

                        futures[future] = job_id

                        self.stdout.write(
                            self.style.SUCCESS(
                                f"Job {job_id} dimulai. "
                                f"Active: {len(futures)}/{max_concurrent}"
                            )
                        )

                        if once:
                            try:
                                future.result()
                            except Exception as exc:
                                self.stderr.write(
                                    self.style.ERROR(
                                        f"Job {job_id} gagal: {exc}"
                                    )
                                )
                            return

                        continue

                # ---------------------------------
                # ONCE MODE
                # ---------------------------------
                if once:
                    self.stdout.write(
                        "Tidak ada job pending."
                    )
                    return

                # ---------------------------------
                # POLLING
                # ---------------------------------
                if futures:
                    wait(
                        list(futures.keys()),
                        timeout=poll,
                        return_when=FIRST_COMPLETED,
                    )
                else:
                    stop_event.wait(poll)

        finally:
            # Tunggu training aktif selesai.
            executor.shutdown(
                wait=True,
                cancel_futures=False,
            )

            signal.signal(signal.SIGTERM, previous_sigterm)
            signal.signal(signal.SIGINT, previous_sigint)

            self.stdout.write(
                self.style.SUCCESS("KMA worker berhenti.")
            )

    # =============================================
    # CLAIM NEXT JOB
    # =============================================
    def claim_next_job(self):
        with transaction.atomic():

            candidates = (
                TrainingJob.objects
                .select_for_update(skip_locked=True)
                .filter(status="pending")
                .order_by("created_at")[:50]
            )

            for job in candidates:

                # Lock experiment agar proses claim
                # untuk experiment yang sama terserialisasi.
                experiment = (
                    MLExperiment.objects
                    .select_for_update(skip_locked=True)
                    .filter(pk=job.experiment_id)
                    .first()
                )

                if not experiment:
                    continue

                # Jangan jalankan dua job untuk experiment sama.
                already_running = TrainingJob.objects.filter(
                    experiment_id=job.experiment_id,
                    status="running",
                ).exists()

                if already_running:
                    continue

                job.status = "running"
                job.started_at = timezone.now()
                job.locked_at = timezone.now()
                job.message = "Job diambil worker"
                job.save(
                    update_fields=[
                        "status",
                        "started_at",
                        "locked_at",
                        "message",
                    ]
                )

                return job.pk

        return None

    # =============================================
    # EXECUTE TRAINING IN THREAD
    # =============================================
    @staticmethod
    def execute_training(job_id):
        # Setiap thread menggunakan koneksi database sendiri.
        close_old_connections()

        try:
            return train_experiment(job_id)

        finally:
            connections.close_all()
