import json
from rest_framework import generics
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from .authentication import ModelAPITokenAuthentication
from .models import Dataset, MLExperiment, TrainingJob, ModelVersion, PredictionRun
from .serializers import DatasetSerializer, ExperimentSerializer
from .services.prediction_service import predict

class DatasetListAPI(generics.ListAPIView):
    queryset = Dataset.objects.prefetch_related("tags").all()
    serializer_class = DatasetSerializer

class DatasetColumnsAPI(APIView):
    def get(self, request, pk):
        dataset = Dataset.objects.get(pk=pk)
        return Response({"id": dataset.pk, "columns": dataset.column_names})

class ExperimentListAPI(generics.ListCreateAPIView):
    queryset = MLExperiment.objects.select_related("dataset").all()
    serializer_class = ExperimentSerializer

class JobStatusAPI(APIView):
    def get(self, request, pk):
        job = TrainingJob.objects.get(pk=pk)
        return Response({
            "id": job.pk, "status": job.status, "progress": job.progress,
            "message": job.message, "error": job.error,
        })

class PredictAPI(APIView):
    authentication_classes = [ModelAPITokenAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, pk):
        version = ModelVersion.objects.filter(pk=pk, status="ready").first()
        if version is None:
            return Response({"error": "Model version tidak ditemukan atau belum siap."}, status=status.HTTP_404_NOT_FOUND)
        token = request.auth
        if token is None or token.model_version_id != version.pk:
            return Response({"error": "API token tidak memiliki akses ke model version ini."}, status=status.HTTP_403_FORBIDDEN)
        try:
            predictions = predict(version, request.data)
            PredictionRun.objects.create(
                model_version=version, input_data=request.data, predictions=predictions,
                created_by=request.user if request.user.is_authenticated else None
            )
            return Response({"model_version": pk, "predictions": predictions})
        except Exception as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
