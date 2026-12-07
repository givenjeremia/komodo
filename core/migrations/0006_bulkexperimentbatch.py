from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0005_optimizationcandidate_cv_scores"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name="BulkExperimentBatch",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("config", models.JSONField(default=dict)),
                ("total_combinations", models.PositiveIntegerField()),
                ("created_count", models.PositiveIntegerField(default=0)),
                ("status", models.CharField(choices=[("pending", "Menunggu worker"), ("running", "Sedang membuat eksperimen"), ("completed", "Selesai"), ("failed", "Gagal")], default="pending", max_length=20)),
                ("error", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("finished_at", models.DateTimeField(blank=True, null=True)),
                ("created_by", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, to=settings.AUTH_USER_MODEL)),
                ("dataset", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, related_name="bulk_batches", to="core.dataset")),
            ],
            options={"ordering": ["-created_at"]},
        ),
    ]
