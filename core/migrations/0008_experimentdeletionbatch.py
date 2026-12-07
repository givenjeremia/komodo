from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0007_trainingjob_bulk_batch"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.AlterField(
            model_name="bulkexperimentbatch",
            name="status",
            field=models.CharField(choices=[("pending", "Menunggu worker"), ("running", "Sedang membuat eksperimen"), ("completed", "Selesai"), ("failed", "Gagal"), ("cancelled", "Dibatalkan")], default="pending", max_length=20),
        ),
        migrations.CreateModel(
            name="ExperimentDeletionBatch",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("total_experiments", models.PositiveIntegerField(default=0)),
                ("deleted_count", models.PositiveIntegerField(default=0)),
                ("status", models.CharField(choices=[("pending", "Menunggu worker"), ("running", "Sedang menghapus"), ("completed", "Selesai"), ("failed", "Gagal")], default="pending", max_length=20)),
                ("error", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("finished_at", models.DateTimeField(blank=True, null=True)),
                ("created_by", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, to=settings.AUTH_USER_MODEL)),
            ],
            options={"ordering": ["-created_at"]},
        ),
    ]
