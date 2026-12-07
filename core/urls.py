from django.urls import path
from . import views

urlpatterns = [
    path("", views.dataset_list, name="dataset_list"),
    path("create/", views.dataset_create, name="dataset_create"),
    path("<int:pk>/", views.dataset_detail, name="dataset_detail"),
    path("experiments/", views.experiment_list, name="experiment_list"),
    path("experiments/bulk/", views.experiment_bulk, name="experiment_bulk"),
    path("experiments/bulk/<int:batch_id>/", views.experiment_bulk_status, name="experiment_bulk_status"),
    path("experiments/delete/all/", views.experiment_delete_all, name="experiment_delete_all"),
    path("experiments/delete/batch/<int:batch_id>/", views.experiment_delete_status, name="experiment_delete_status"),
    path("experiments/<int:pk>/delete/", views.experiment_delete, name="experiment_delete"),
    path("experiments/comparison/", views.experiment_comparison, name="experiment_comparison"),
    path("experiments/evaluation/", views.experiment_evaluation, name="experiment_evaluation"),
    path("experiments/create/", views.experiment_create, name="experiment_create"),
    path("experiments/<int:pk>/", views.experiment_detail, name="experiment_detail"),
    path("experiments/<int:pk>/queue/", views.experiment_queue, name="experiment_queue"),
    path("jobs/<int:pk>/", views.job_detail, name="job_detail"),
    path("models/", views.model_list, name="model_list"),
    path("models/<int:pk>/test/", views.model_test, name="model_test"),
    path("models/<int:pk>/download/", views.model_download, name="model_download"),
    path("models/<int:pk>/api/", views.model_api_management, name="model_api_management"),
]
