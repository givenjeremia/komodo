"""Menyediakan satu model terbaik terbaru untuk setiap metode regresi.

Perbandingan mengambil eksperimen berstatus completed yang memiliki setidaknya
satu ModelVersion ready. Riwayat eksperimen dan versi lama tetap disimpan.
"""
from django.db.models import Prefetch

from ..models import MLExperiment, ModelVersion


def get_latest_completed_comparison():
    results = []
    for model_type, label in MLExperiment.MODEL_CHOICES:
        experiment = (
            MLExperiment.objects
            .filter(
                model_type=model_type,
                status="completed",
                versions__status="ready",
            )
            .order_by("-updated_at", "-created_at", "-pk")
            .distinct()
            .first()
        )
        if experiment is None:
            continue

        version = (
            experiment.versions
            .filter(status="ready")
            .order_by("-version", "-created_at")
            .first()
        )
        if version is None:
            continue

        results.append({
            "model_type": model_type,
            "model_label": label,
            "experiment": experiment,
            "version": version,
            "metrics": version.metrics or {},
            "parameters": version.best_parameters or {},
        })

    # RMSE ascending: lower is better. Missing metrics remain at the end.
    results.sort(key=lambda item: (
        item["metrics"].get("rmse") is None,
        item["metrics"].get("rmse", float("inf")),
    ))
    return results
