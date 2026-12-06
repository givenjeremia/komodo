from django.urls import path
from . import api_views

urlpatterns = [
    path("datasets/", api_views.DatasetListAPI.as_view(), name="api_datasets"),
    path("datasets/<int:pk>/columns/", api_views.DatasetColumnsAPI.as_view(), name="api_dataset_columns"),
    path("experiments/", api_views.ExperimentListAPI.as_view(), name="api_experiments"),
    path("jobs/<int:pk>/", api_views.JobStatusAPI.as_view(), name="api_job_status"),
    path("models/<int:pk>/predict/", api_views.PredictAPI.as_view(), name="api_predict"),
]
