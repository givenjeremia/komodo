from rest_framework import serializers
from .models import Dataset, DatasetTag, MLExperiment

class DatasetTagSerializer(serializers.ModelSerializer):
    class Meta:
        model = DatasetTag
        fields = ["id", "name", "slug"]

class DatasetSerializer(serializers.ModelSerializer):
    tags = DatasetTagSerializer(many=True, read_only=True)
    class Meta:
        model = Dataset
        fields = ["id", "name", "description", "file", "rows", "columns", "column_names", "tags", "created_at"]

class ExperimentSerializer(serializers.ModelSerializer):
    class Meta:
        model = MLExperiment
        fields = "__all__"
        read_only_fields = ["status", "created_by", "created_at", "updated_at"]
