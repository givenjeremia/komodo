from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("core", "0008_experimentdeletionbatch"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="mlexperiment",
            name="test_size",
        ),
    ]
