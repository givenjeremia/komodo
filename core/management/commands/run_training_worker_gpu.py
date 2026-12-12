"""Training queue worker that auto-detects CUDA or Apple MPS."""

import os

from django.core.management.base import CommandError

from core.services.device_backend import worker_device, torch_device
from core.services.cuml_backend import available as cuml_available
from .run_training_worker import Command as TrainingWorkerCommand


class Command(TrainingWorkerCommand):
    help = "Training worker dengan deteksi otomatis GPU NVIDIA CUDA atau Apple MPS."

    def add_arguments(self, parser):
        super().add_arguments(parser)
        parser.set_defaults(max_concurrent=2)
        parser.add_argument(
            "--require-gpu",
            action="store_true",
            help="Gagal mulai jika tidak ada CUDA/MPS yang tersedia.",
        )

    def handle(self, *args, **opts):
        os.environ["KMA_USE_GPU"] = "1"
        # Let PyTorch route any other unsupported MPS operators to CPU.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        device = worker_device()
        print(device)
        if device is None:
            self.stderr.write(self.style.WARNING(
                "PyTorch belum terpasang; training akan memakai scikit-learn di CPU. Pasang dependensi dengan: pip install -r requirements-gpu.txt"
            ))
            device = "cpu"
        if device == "cpu" and opts["require_gpu"]:
            raise CommandError("Tidak menemukan PyTorch dengan dukungan CUDA atau Apple MPS.")

        if device == "cuda":
            import torch
            label = torch.cuda.get_device_name(0)
        elif device == "mps":
            label = "Apple Metal (MPS)"
        else:
            label = "CPU"

        self.stdout.write(self.style.SUCCESS(f"Perangkat training terdeteksi: {label} [{device}]"))
        if device == "cuda" and cuml_available():
            self.stdout.write("Semua model memakai cuML CUDA atau PyTorch GPU.")
        elif device in ("cuda", "mps") and torch_device() == device:
            self.stdout.write("Linear, Polynomial, dan Ridge memakai PyTorch GPU; SVR dan Random Forest fallback ke CPU karena cuML tidak tersedia.")
        elif device == "cuda":
            self.stdout.write("cuML dan PyTorch CUDA tidak tersedia; semua model fallback ke CPU.")
        else:
            self.stdout.write("Semua model memakai CPU.")
        return super().handle(*args, **opts)
