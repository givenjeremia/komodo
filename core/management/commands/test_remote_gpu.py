
import torch
import time

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Test remote GPU menggunakan Chidori"

    def handle(self, *args, **options):
        self.stdout.write("=" * 50)
        self.stdout.write("REMOTE GPU TEST")
        self.stdout.write("=" * 50)

        self.stdout.write(f"Torch: {torch.__version__}")
        self.stdout.write(f"CUDA: {torch.version.cuda}")

        self.stdout.write("\nMengecek CUDA...")

        available = torch.cuda.is_available()
        self.stdout.write(f"CUDA available: {available}")

        if not available:
            self.stdout.write(
                self.style.ERROR("CUDA tidak tersedia.")
            )
            return

        self.stdout.write("\nMengambil informasi GPU...")

        self.stdout.write(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        self.stdout.write("\nMenguji matrix multiplication...")

        try:
            x = torch.randn(4096, 4096, device="cuda")
            y = torch.randn(4096, 4096, device="cuda")

            start = time.time()

            for i in range(5):
                z = torch.matmul(x, y)
                torch.cuda.synchronize()

                self.stdout.write(
                    f"Iterasi {i + 1}: {z.mean().item():.6f}"
                )

            elapsed = time.time() - start

            self.stdout.write(
                f"\nWaktu: {elapsed:.3f} detik"
            )

            self.stdout.write(
                self.style.SUCCESS(
                    "REMOTE GPU TEST BERHASIL"
                )
            )

        except Exception as exc:
            self.stdout.write(
                self.style.ERROR(f"GPU TEST ERROR: {exc}")
            )
            raise
