from django.contrib import admin
from .models import Dataset, DatasetTag, MLExperiment, TrainingJob, ModelVersion, PredictionRun, ModelAPIToken

@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ("name", "file_format", "rows", "columns", "created_at")
    search_fields = ("name", "original_filename")
    filter_horizontal = ("tags",)

@admin.register(DatasetTag)
class DatasetTagAdmin(admin.ModelAdmin):
    prepopulated_fields = {"slug": ("name",)}

@admin.register(MLExperiment)
class MLExperimentAdmin(admin.ModelAdmin):
    list_display = ("name", "model_type", "status", "created_at")
    list_filter = ("model_type", "status")

admin.site.register([TrainingJob, ModelVersion, PredictionRun, ModelAPIToken])
