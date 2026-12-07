from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0006_bulkexperimentbatch"),
    ]

    operations = [
        migrations.AddField(
            model_name="trainingjob",
            name="bulk_batch",
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="training_jobs", to="core.bulkexperimentbatch"),
        ),
    ]
