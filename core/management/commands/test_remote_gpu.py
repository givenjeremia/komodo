
import torch
import time

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Diagnostik CUDA dan cuBLAS melalui Chidori"

    def handle(self, *args, **options):
        self.stdout.write(f"Torch: {torch.__version__}")
        self.stdout.write(f"CUDA: {torch.version.cuda}")
        self.stdout.write(
            f"CUDA available: {torch.cuda.is_available()}"
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA tidak tersedia")

        self.stdout.write(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        # TEST 1: Alokasi tensor
        self.stdout.write("\n[TEST 1] Tensor allocation")

        x = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()

        self.stdout.write(self.style.SUCCESS("PASS"))

        # TEST 2: Operasi elementwise
        self.stdout.write("\n[TEST 2] Elementwise operation")

        y = x + 10
        torch.cuda.synchronize()

        self.stdout.write(
            self.style.SUCCESS(f"PASS: {y.mean().item()}")
        )

        # TEST 3: Reduction
        self.stdout.write("\n[TEST 3] Reduction")

        result = torch.sum(y)
        torch.cuda.synchronize()

        self.stdout.write(
            self.style.SUCCESS(f"PASS: {result.item()}")
        )

        # TEST 4: cuBLAS matrix multiplication
        self.stdout.write("\n[TEST 4] cuBLAS matrix multiplication")

        try:
            a = torch.randn(256, 256, device="cuda")
            b = torch.randn(256, 256, device="cuda")

            start = time.time()
            c = torch.matmul(a, b)
            torch.cuda.synchronize()

            self.stdout.write(
                self.style.SUCCESS(
                    f"PASS: {c.mean().item():.6f}"
                )
            )
            self.stdout.write(
                f"Time: {time.time() - start:.3f} seconds"
            )

        except Exception as exc:
            self.stdout.write(
                self.style.ERROR(f"FAILED: {exc}")
            )
            raise

        self.stdout.write(
            self.style.SUCCESS("\nALL GPU TESTS PASSED")
        )
