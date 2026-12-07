import json
import hashlib
import secrets
import pandas as pd
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.files.base import ContentFile
from django.db import transaction
from django.db.models import Count, Q
from django.http import JsonResponse, FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.text import slugify
from django.utils import timezone
from django.views.decorators.http import require_POST
from itertools import islice, product
import logging
from .forms import DatasetForm, ExperimentForm
from .models import BulkExperimentBatch, Dataset, DatasetTag, ExperimentDeletionBatch, MLExperiment, TrainingJob, ModelVersion, PredictionRun, ModelAPIToken, PredictionResult
from .services.dataset_service import read_dataset

logger = logging.getLogger(__name__)

@login_required
def dashboard(request):
    # Dashboard utama menggabungkan ringkasan platform dan evaluasi eksperimen.
    return experiment_evaluation(request, dashboard_mode=True)

@login_required
def dataset_list(request):
    return render(request, "core/dataset_list.html", {"datasets": Dataset.objects.prefetch_related("tags")})

@login_required
def dataset_create(request):
    if request.method == "POST":
        form = DatasetForm(request.POST, request.FILES)
        if form.is_valid():
            ds = form.save(commit=False)
            ds.uploaded_by = request.user
            ds.original_filename = ds.file.name
            ds.file_format = ds.file.name.rsplit(".", 1)[-1].lower()
            ds.save()
            try:
                df = read_dataset(ds.file.path)
                ds.rows, ds.columns = df.shape
                ds.column_names = [str(c) for c in df.columns]
                ds.save(update_fields=["rows", "columns", "column_names"])
            except Exception as exc:
                ds.delete()
                form.add_error("file", f"Gagal membaca dataset: {exc}")
            else:
                for tag_name in form.cleaned_data["tags_text"].split(","):
                    tag_name = tag_name.strip()
                    if tag_name:
                        tag, _ = DatasetTag.objects.get_or_create(
                            slug=slugify(tag_name)[:90], defaults={"name": tag_name[:80]}
                        )
                        ds.tags.add(tag)
                messages.success(request, "Dataset berhasil diunggah.")
                return redirect("dataset_detail", pk=ds.pk)
    else:
        form = DatasetForm()
    return render(request, "core/dataset_form.html", {"form": form})

@login_required
def dataset_detail(request, pk):
    ds = get_object_or_404(Dataset.objects.prefetch_related("tags"), pk=pk)
    df = read_dataset(ds.file.path)
    preview = df.head(10).fillna("").to_dict(orient="records")
    return render(request, "core/dataset_detail.html", {"dataset": ds, "preview": preview, "preview_columns": list(df.columns)})

@login_required
def experiment_list(request):
    if "draw" in request.GET:
        return _experiment_list_datatable_response(request)

    selected_model = request.GET.get("model", "")
    selected_status = request.GET.get("status", "")
    valid_models = {value for value, _label in MLExperiment.MODEL_CHOICES}
    valid_statuses = {value for value, _label in MLExperiment.STATUS_CHOICES}

    experiment_query = (
        MLExperiment.objects.select_related("dataset")
        .prefetch_related("jobs", "versions")
        .order_by("-created_at")
    )
    if selected_model not in valid_models:
        selected_model = ""
    if selected_status not in valid_statuses:
        selected_status = ""
    if selected_model:
        experiment_query = experiment_query.filter(model_type=selected_model)
    if selected_status:
        experiment_query = experiment_query.filter(status=selected_status)
    experiments = experiment_query
    counts = MLExperiment.objects.aggregate(
        total=Count("pk"),
        draft=Count("pk", filter=Q(status="draft")),
        queued=Count("pk", filter=Q(status="queued")),
        running=Count("pk", filter=Q(status="running")),
        completed=Count("pk", filter=Q(status="completed")),
        failed=Count("pk", filter=Q(status="failed")),
    )
    status_stats = [
        {"label": "Total Eksperimen", "value": counts["total"], "color": "primary"},
        {"label": "Draft", "value": counts["draft"], "color": "secondary"},
        {"label": "Dalam Antrean", "value": counts["queued"], "color": "warning"},
        {"label": "Berjalan", "value": counts["running"], "color": "info"},
        {"label": "Selesai", "value": counts["completed"], "color": "success"},
        {"label": "Gagal", "value": counts["failed"], "color": "danger"},
        {"label": "Model Terlatih", "value": ModelVersion.objects.count(), "color": "primary"},
    ]
    return render(request, "core/experiment_list.html", {
        "experiments": experiments,
        "status_stats": status_stats,
        "model_choices": MLExperiment.MODEL_CHOICES,
        "status_choices": MLExperiment.STATUS_CHOICES,
        "selected_model": selected_model,
        "selected_status": selected_status,
    })


def _experiment_list_datatable_response(request):
    try:
        draw = max(0, int(request.GET.get("draw", 0)))
        start = max(0, int(request.GET.get("start", 0)))
        length = int(request.GET.get("length", 10))
    except (TypeError, ValueError):
        draw, start, length = 0, 0, 10
    length = 10 if length < 1 else min(length, 100)

    queryset = MLExperiment.objects.select_related("dataset").annotate(
        job_count=Count("jobs", distinct=True),
        version_count=Count("versions", distinct=True),
    )
    total_count = MLExperiment.objects.count()

    model = request.GET.get("model", "")
    status = request.GET.get("status", "")
    valid_models = {value for value, _label in MLExperiment.MODEL_CHOICES}
    valid_statuses = {value for value, _label in MLExperiment.STATUS_CHOICES}
    if model in valid_models:
        queryset = queryset.filter(model_type=model)
    if status in valid_statuses:
        queryset = queryset.filter(status=status)

    search = request.GET.get("search[value]", "").strip()
    if search:
        search_filter = Q(name__icontains=search) | Q(dataset__name__icontains=search) | Q(status__icontains=search)
        model_matches = [key for key, label in MLExperiment.MODEL_CHOICES if search.lower() in label.lower()]
        status_matches = [key for key, label in MLExperiment.STATUS_CHOICES if search.lower() in label.lower()]
        if model_matches:
            search_filter |= Q(model_type__in=model_matches)
        if status_matches:
            search_filter |= Q(status__in=status_matches)
        if search.isdigit():
            search_filter |= Q(pk=int(search))
        queryset = queryset.filter(search_filter)

    filtered_count = queryset.count()
    order_columns = {
        "0": "name",
        "1": "dataset__name",
        "2": "model_type",
        "3": "status",
        "4": "job_count",
        "5": "version_count",
        "6": "created_at",
    }
    order_index = request.GET.get("order[0][column]", "6")
    order_field = order_columns.get(order_index, "created_at")
    if request.GET.get("order[0][dir]") == "desc":
        order_field = f"-{order_field}"
    queryset = queryset.order_by(order_field, "-pk")

    rows = []
    for experiment in queryset[start:start + length]:
        rows.append({
            "id": experiment.pk,
            "name": experiment.name,
            "dataset": experiment.dataset.name,
            "model": experiment.get_model_type_display(),
            "status": experiment.status,
            "status_label": experiment.get_status_display(),
            "jobs": experiment.job_count,
            "versions": experiment.version_count,
            "created_at": experiment.created_at.isoformat(),
            "detail_url": reverse("experiment_detail", args=[experiment.pk]),
            "delete_url": reverse("experiment_delete", args=[experiment.pk]),
        })

    return JsonResponse({
        "draw": draw,
        "recordsTotal": total_count,
        "recordsFiltered": filtered_count,
        "data": rows,
    })


@login_required
@require_POST
def experiment_delete(request, pk):
    experiment = get_object_or_404(MLExperiment, pk=pk)
    name = experiment.name
    _delete_experiment_queryset(MLExperiment.objects.filter(pk=pk))
    messages.success(request, f"Eksperimen ‘{name}’ beserta job dan hasil terkait berhasil dihapus.")
    return redirect("experiment_list")


def _delete_experiment_queryset(queryset):
    artifact_storage = ModelVersion._meta.get_field("artifact").storage
    with transaction.atomic():
        artifact_names = list(
            ModelVersion.objects.filter(experiment__in=queryset)
            .exclude(artifact="")
            .values_list("artifact", flat=True)
        )
        PredictionRun.objects.filter(model_version__experiment__in=queryset).delete()
        queryset.delete()

        def remove_artifacts():
            for name in artifact_names:
                try:
                    artifact_storage.delete(name)
                except Exception:
                    logger.exception("Could not remove model artifact %s", name)

        transaction.on_commit(remove_artifacts)

@login_required
def experiment_create(request):
    if request.method == "POST":
        if ExperimentDeletionBatch.objects.filter(status__in=["pending", "running"]).exists():
            messages.warning(request, "Pembuatan eksperimen sementara ditutup karena penghapusan semua eksperimen sedang berjalan.")
            return redirect("experiment_list")
        form = ExperimentForm(request.POST)
        if form.is_valid():
            exp = form.save(commit=False)
            exp.created_by = request.user
            exp.feature_columns = form.cleaned_data["feature_columns"]
            exp.save()
            messages.success(request, "Eksperimen dibuat. Periksa konfigurasi sebelum memasukkan antrean.")
            return redirect("experiment_detail", pk=exp.pk)
    else:
        form = ExperimentForm()
    return render(request, "core/experiment_form.html", {"form": form, "datasets": Dataset.objects.all()})


@login_required
def experiment_bulk(request):
    """Preview and enqueue a cartesian set of method/KMA configurations."""
    import json

    model_choices = MLExperiment.MODEL_CHOICES
    model_labels = dict(model_choices)
    datasets = list(Dataset.objects.all())
    dataset_columns = {str(dataset.pk): dataset.column_names for dataset in datasets}
    errors = []
    preview = []
    combination_count = 0
    selected_dataset = request.POST.get("dataset", "") if request.method == "POST" else ""
    selected_models = request.POST.getlist("model_types") if request.method == "POST" else []
    selected_target = request.POST.get("target_column", "") if request.method == "POST" else ""
    selected_features = request.POST.getlist("feature_columns") if request.method == "POST" else []
    max_population = request.POST.get("max_population", "10") if request.method == "POST" else "10"
    max_iterations = request.POST.get("max_iterations", "5") if request.method == "POST" else "5"
    test_size = request.POST.get("test_size", "0.2") if request.method == "POST" else "0.2"
    cv_folds = request.POST.get("cv_folds", "3") if request.method == "POST" else "3"
    random_state = request.POST.get("random_state", "42") if request.method == "POST" else "42"
    selected_dataset_obj = None
    deletion_active = ExperimentDeletionBatch.objects.filter(status__in=["pending", "running"]).exists()
    if selected_dataset:
        try:
            selected_dataset_obj = Dataset.objects.filter(pk=int(selected_dataset)).first()
        except (TypeError, ValueError):
            pass

    if request.method == "POST":
        if deletion_active and request.POST.get("action") == "create":
            errors.append("Bulk eksperimen tidak dapat dimulai saat penghapusan semua eksperimen sedang berjalan.")
        dataset = selected_dataset_obj
        if not dataset:
            errors.append("Pilih dataset yang valid.")

        valid_model_types = {value for value, _label in model_choices}
        selected_models = list(dict.fromkeys(value for value in selected_models if value in valid_model_types))
        if not selected_models:
            errors.append("Pilih minimal satu metode regresi.")

        if dataset:
            columns = set(dataset.column_names)
            if selected_target not in columns:
                errors.append("Pilih kolom target dari dataset.")
            selected_features = list(dict.fromkeys(value for value in selected_features if value in columns and value != selected_target))
            if not selected_features:
                errors.append("Pilih minimal satu fitur yang berbeda dari kolom target.")

        try:
            max_population_value = int(max_population)
            if not 5 <= max_population_value <= 100:
                raise ValueError
        except (TypeError, ValueError):
            max_population_value = None
            errors.append("Maksimum populasi harus antara 5 dan 100. KMA saat ini membutuhkan populasi minimal 5.")

        try:
            max_iterations_value = int(max_iterations)
            if not 1 <= max_iterations_value <= 100:
                raise ValueError
        except (TypeError, ValueError):
            max_iterations_value = None
            errors.append("Maksimum iterasi harus antara 1 dan 100.")

        try:
            test_size_value = float(test_size)
            if not 0.1 <= test_size_value <= 0.5:
                raise ValueError
        except (TypeError, ValueError):
            test_size_value = None
            errors.append("Test size harus antara 0,1 dan 0,5.")

        try:
            cv_folds_value = int(cv_folds)
            if not 2 <= cv_folds_value <= 20:
                raise ValueError
        except (TypeError, ValueError):
            cv_folds_value = None
            errors.append("Jumlah fold cross-validation harus antara 2 dan 20.")

        try:
            random_state_value = int(random_state)
            if not 0 <= random_state_value <= 2147483647:
                raise ValueError
        except (TypeError, ValueError):
            random_state_value = None
            errors.append("Random state harus berupa bilangan bulat dari 0 sampai 2147483647.")

        criteria = {
            "dataset": str(selected_dataset),
            "models": selected_models,
            "target": selected_target,
            "features": selected_features,
            "max_population": max_population_value,
            "max_iterations": max_iterations_value,
            "test_size": test_size_value,
            "cv_folds": cv_folds_value,
            "random_state": random_state_value,
        }
        if selected_models and max_population_value and max_iterations_value:
            population_values = range(5, max_population_value + 1)
            iteration_values = range(1, max_iterations_value + 1)
            combination_count = len(selected_models) * len(population_values) * len(iteration_values)
            if dataset and not errors:
                preview = [
                    {
                        "model_type": model_type,
                        "model_label": model_labels[model_type],
                        "population": population,
                        "iterations": iterations,
                        "estimated_cv_fits": population * (iterations + 1) * cv_folds_value,
                    }
                    for model_type, population, iterations in islice(
                        product(selected_models, population_values, iteration_values), 100
                    )
                ]

        if request.POST.get("action") == "preview" and preview and not errors:
            request.session["bulk_experiment_preview"] = criteria

        preview_confirmed = request.session.get("bulk_experiment_preview") == criteria
        if request.POST.get("action") == "create" and not preview_confirmed:
            errors.append("Konfigurasi berubah atau belum dipratinjau. Tinjau ulang kombinasi sebelum memulai training.")

        if request.POST.get("action") == "create" and preview and not errors:
            with transaction.atomic():
                if ExperimentDeletionBatch.objects.select_for_update().filter(status__in=["pending", "running"]).exists():
                    errors.append("Penghapusan semua eksperimen baru saja dimulai. Coba lagi setelah selesai.")
                else:
                    batch = BulkExperimentBatch.objects.create(
                        dataset=dataset,
                        config=criteria,
                        total_combinations=combination_count,
                        created_by=request.user,
                    )
            if not errors:
                request.session.pop("bulk_experiment_preview", None)
                messages.info(request, f"Bulk batch #{batch.pk} masuk antrean pembuatan {combination_count} eksperimen.")
                return redirect("experiment_bulk_status", batch_id=batch.pk)

        if request.POST.get("action") == "create" and not errors:
            errors.append("Buat pratinjau kombinasi terlebih dahulu sebelum memulai training.")

    return render(request, "core/experiment_bulk.html", {
        "datasets": datasets,
        "dataset_columns_json": dataset_columns,
        "model_choices": model_choices,
        "errors": errors,
        "preview": preview,
        "combination_count": combination_count,
        "preview_truncated": combination_count > len(preview),
        "selected_dataset": selected_dataset,
        "selected_dataset_obj": selected_dataset_obj,
        "selected_models": selected_models,
        "selected_target": selected_target,
        "selected_features": selected_features,
        "max_population": max_population,
        "max_iterations": max_iterations,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "can_create": bool(preview) and not errors and not deletion_active,
    })


@login_required
def experiment_bulk_status(request, batch_id):
    batch = get_object_or_404(BulkExperimentBatch, pk=batch_id, created_by=request.user)
    progress_percent = int(batch.created_count * 100 / batch.total_combinations) if batch.total_combinations else 100
    training_counts = batch.training_jobs.aggregate(
        total=Count("pk"),
        pending=Count("pk", filter=Q(status="pending")),
        running=Count("pk", filter=Q(status="running")),
        completed=Count("pk", filter=Q(status="completed")),
        failed=Count("pk", filter=Q(status="failed")),
    )
    training_finished = training_counts["completed"] + training_counts["failed"]
    training_progress = int(training_finished * 100 / training_counts["total"]) if training_counts["total"] else 0
    return render(request, "core/experiment_bulk_status.html", {
        "batch": batch,
        "progress_percent": progress_percent,
        "training_counts": training_counts,
        "training_progress": training_progress,
    })


@login_required
@require_POST
def experiment_delete_all(request):
    active_batch = ExperimentDeletionBatch.objects.filter(
        status__in=["pending", "running"], created_by=request.user
    ).first()
    if active_batch:
        return redirect("experiment_delete_status", batch_id=active_batch.pk)

    with transaction.atomic():
        now = timezone.now()
        BulkExperimentBatch.objects.filter(status__in=["pending", "running"]).update(
            status="cancelled",
            error="Dibatalkan karena penghapusan semua eksperimen.",
            finished_at=now,
        )
        TrainingJob.objects.filter(status="pending").update(
            status="failed",
            message="Dibatalkan karena penghapusan semua eksperimen.",
            error="Job dibatalkan sebelum training dimulai.",
            finished_at=now,
        )
        total = MLExperiment.objects.count()
        if total:
            batch = ExperimentDeletionBatch.objects.create(
                total_experiments=total,
                created_by=request.user,
            )

    if not total:
        messages.info(request, "Tidak ada eksperimen untuk dihapus.")
        return redirect("experiment_list")
    return redirect("experiment_delete_status", batch_id=batch.pk)


@login_required
def experiment_delete_status(request, batch_id):
    batch = get_object_or_404(ExperimentDeletionBatch, pk=batch_id, created_by=request.user)
    progress_percent = int(batch.deleted_count * 100 / batch.total_experiments) if batch.total_experiments else 100
    running_jobs = TrainingJob.objects.filter(status="running").count()
    return render(request, "core/experiment_delete_status.html", {
        "batch": batch,
        "progress_percent": min(progress_percent, 100),
        "running_jobs": running_jobs,
    })

@login_required
def experiment_detail(request, pk):
    exp = get_object_or_404(MLExperiment.objects.select_related("dataset"), pk=pk)
    versions = exp.versions.all()
    latest_version = versions.filter(status="ready").first()
    convergence_history = []
    if latest_version:
        convergence_history = latest_version.metadata.get("history", [])
    runs = exp.runs.prefetch_related("iterations").all()
    run_details = []
    for run in runs:
        run_details.append({
            "run": run,
            "candidate_count": run.candidates.count(),
            "best_candidates": run.candidates.order_by("fitness")[:20],
            "prediction_count": run.prediction_results.count(),
            "iteration_rows": list(run.iterations.all()),
            "best_cv_candidate": run.candidates.order_by("fitness").first(),
        })
    return render(request, "core/experiment_detail.html", {
        "experiment": exp,
        "jobs": exp.jobs.all(),
        "versions": versions,
        "latest_version": latest_version,
        "convergence_history": convergence_history,
        "runs": runs,
        "run_details": run_details,
    })

@login_required
def experiment_queue(request, pk):
    exp = get_object_or_404(MLExperiment, pk=pk)
    if request.method == "POST":
        if ExperimentDeletionBatch.objects.filter(status__in=["pending", "running"]).exists():
            messages.warning(request, "Training baru tidak dapat dimulai saat penghapusan semua eksperimen sedang berjalan.")
            return redirect("experiment_detail", pk=pk)
        with transaction.atomic():
            locked_exp = MLExperiment.objects.select_for_update().get(pk=exp.pk)
            active_job = locked_exp.jobs.filter(status__in=["pending", "running"]).first()
            if active_job:
                messages.warning(request, f"Eksperimen sudah memiliki job aktif #{active_job.pk}.")
            else:
                job = TrainingJob.objects.create(
                    experiment=locked_exp,
                    status="pending",
                    message="Menunggu worker training",
                )
                locked_exp.status = "queued"
                locked_exp.save(update_fields=["status", "updated_at"])
                messages.success(request, f"Training masuk antrean. Job #{job.pk}.")
    return redirect("experiment_detail", pk=pk)

@login_required
def job_detail(request, pk):
    job = get_object_or_404(TrainingJob.objects.select_related("experiment"), pk=pk)
    return render(request, "core/job_detail.html", {"job": job})

@login_required
def experiment_comparison(request):
    from .services.comparison_service import get_latest_completed_comparison
    comparison = get_latest_completed_comparison()
    chart_data = {
        "labels": [item["model_label"] for item in comparison],
        "rmse": [item["metrics"].get("rmse") for item in comparison],
        "mae": [item["metrics"].get("mae") for item in comparison],
        "r2": [item["metrics"].get("r2") for item in comparison],
    }
    return render(request, "core/comparison.html", {
        "comparison": comparison,
        "has_comparison": bool(comparison),
        "chart_data": chart_data,
    })


@login_required
def model_list(request):
    return render(request, "core/model_list.html", {"versions": ModelVersion.objects.select_related("experiment", "experiment__dataset")})

@login_required
def model_test(request, pk):
    version = get_object_or_404(ModelVersion, pk=pk, status="ready")
    result = None
    error = None
    if request.method == "POST":
        try:
            payload = json.loads(request.POST.get("input_json", "{}"))
            from .services.prediction_service import predict
            predictions = predict(version, payload)
            PredictionRun.objects.create(
                model_version=version, input_data=payload, predictions=predictions,
                created_by=request.user
            )
            result = predictions
        except Exception as exc:
            error = str(exc)
    return render(request, "core/model_test.html", {"version": version, "result": result, "error": error})


@login_required
def model_download(request, pk):
    version = get_object_or_404(ModelVersion, pk=pk, status="ready")
    if not version.artifact or not version.artifact.storage.exists(version.artifact.name):
        raise Http404("File model tidak ditemukan.")
    filename = f"{version.experiment.model_type}_v{version.version}.joblib"
    return FileResponse(version.artifact.open("rb"), as_attachment=True, filename=filename)


@login_required
def model_api_management(request, pk):
    version = get_object_or_404(
        ModelVersion.objects.select_related("experiment"), pk=pk, status="ready"
    )
    new_token = None
    if request.method == "POST":
        action = request.POST.get("action")
        if action == "create":
            name = (request.POST.get("name") or "Integration").strip()[:100] or "Integration"
            raw_token = "kml_" + secrets.token_urlsafe(36)
            prefix = raw_token[:16]
            ModelAPIToken.objects.create(
                model_version=version, name=name, token_prefix=prefix,
                token_hash=hashlib.sha256(raw_token.encode("utf-8")).hexdigest(),
                created_by=request.user,
            )
            new_token = raw_token
            messages.success(request, "API token berhasil dibuat. Salin token sekarang; token tidak akan ditampilkan kembali.")
        elif action == "revoke":
            token = get_object_or_404(ModelAPIToken, pk=request.POST.get("token_id"), model_version=version)
            if token.revoked_at is None:
                token.revoked_at = timezone.now()
                token.save(update_fields=["revoked_at"])
                messages.success(request, "API token berhasil dicabut.")
            return redirect("model_api_management", pk=version.pk)
    tokens = version.api_tokens.select_related("created_by").all()
    return render(request, "core/model_api_management.html", {
        "version": version, "tokens": tokens, "new_token": new_token,
        "api_endpoint": request.build_absolute_uri(f"/api/models/{version.pk}/predict/"),
        "now": timezone.now(),
    })


import json
from collections import defaultdict
from datetime import timedelta

from django.contrib.auth.decorators import login_required
from django.db.models import Count
from django.shortcuts import render
from django.utils import timezone

from .models import Dataset, ExperimentRun, MLExperiment


def _number(value, digits=4):
    try:
        if value is None:
            return None
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


@login_required
def experiment_evaluation(request, dashboard_mode=False):
    """Agregasi evaluasi; dapat ditampilkan sebagai halaman evaluasi atau dashboard utama."""
    dataset_id = request.GET.get("dataset", "all")
    model_type = request.GET.get("model", "all")
    status = request.GET.get("status", "all")
    period = request.GET.get("period", "all")

    runs = ExperimentRun.objects.select_related(
        "experiment", "experiment__dataset", "job"
    ).order_by("-started_at")

    if dataset_id != "all":
        runs = runs.filter(experiment__dataset_id=dataset_id)
    if model_type != "all":
        runs = runs.filter(experiment__model_type=model_type)
    if status != "all":
        runs = runs.filter(status=status)
    if period in {"7", "30", "90", "365"}:
        runs = runs.filter(started_at__gte=timezone.now() - timedelta(days=int(period)))

    run_rows = list(runs)
    completed = [r for r in run_rows if r.status == "completed"]
    datasets = Dataset.objects.order_by("name")
    model_choices = MLExperiment.MODEL_CHOICES

    # Hanya metrik test set hasil model optimized yang digunakan untuk ranking.
    model_buckets = defaultdict(lambda: {"label": "", "r2": [], "rmse": [], "mae": [], "count": 0})
    dataset_buckets = defaultdict(lambda: {"label": "", "models": defaultdict(list), "count": 0})
    model_dataset = defaultdict(dict)
    experiment_distribution = defaultdict(int)
    best_model = None

    for run in completed:
        exp = run.experiment
        metrics = run.optimized_metrics or {}
        label = exp.get_model_type_display()
        bucket = model_buckets[exp.model_type]
        bucket["label"] = label
        bucket["count"] += 1
        for metric in ("r2", "rmse", "mae"):
            value = _number(metrics.get(metric))
            if value is not None:
                bucket[metric].append(value)
        ds_bucket = dataset_buckets[exp.dataset_id]
        ds_bucket["label"] = exp.dataset.name
        ds_bucket["count"] += 1
        r2 = _number(metrics.get("r2"))
        if r2 is not None:
            ds_bucket["models"][exp.model_type].append(r2)
            model_dataset[exp.model_type][exp.dataset_id] = r2
        experiment_distribution[exp.model_type] += 1
        if r2 is not None and (best_model is None or r2 > best_model["value"]):
            best_model = {"label": label, "value": r2, "dataset": exp.dataset.name, "experiment": exp}

    model_summary = []
    for key, bucket in model_buckets.items():
        model_summary.append({
            "key": key, "label": bucket["label"], "count": bucket["count"],
            "r2": _number(sum(bucket["r2"]) / len(bucket["r2"])) if bucket["r2"] else None,
            "rmse": _number(sum(bucket["rmse"]) / len(bucket["rmse"])) if bucket["rmse"] else None,
            "mae": _number(sum(bucket["mae"]) / len(bucket["mae"])) if bucket["mae"] else None,
        })
    model_summary.sort(key=lambda x: (x["r2"] is None, -(x["r2"] or 0)))

    dataset_summary = []
    for dataset_pk, bucket in dataset_buckets.items():
        dataset_summary.append({
            "id": dataset_pk, "label": bucket["label"], "count": bucket["count"],
            "r2": _number(sum(v for values in bucket["models"].values() for v in values) /
                          sum(len(values) for values in bucket["models"].values()))
                  if any(bucket["models"].values()) else None,
        })

    matrix = []
    matrix_datasets = list(datasets.filter(pk=dataset_id)) if dataset_id != "all" else list(datasets)
    matrix_models = [(key, label) for key, label in model_choices if model_type == "all" or key == model_type]
    for key, label in matrix_models:
        values = []
        for ds in matrix_datasets:
            values.append({"dataset": ds.name, "value": model_dataset.get(key, {}).get(ds.pk)})
        if any(cell["value"] is not None for cell in values):
            matrix.append({"model": label, "values": values})

    # Konvergensi KMA: rata-rata best_fitness per iterasi dari run yang terpilih.
    iteration_values = defaultdict(list)
    for run in completed:
        for point in run.iterations.all():
            val = _number(point.best_fitness)
            if val is not None:
                iteration_values[point.iteration].append(val)
    convergence = [{"iteration": i, "fitness": _number(sum(vals) / len(vals))}
                   for i, vals in sorted(iteration_values.items())]

    baseline_vs_optimized = {"baseline": {"rmse": [], "mae": [], "r2": []},
                             "optimized": {"rmse": [], "mae": [], "r2": []}}
    for run in completed:
        for metric in ("rmse", "mae", "r2"):
            b = _number((run.baseline_metrics or {}).get(metric))
            o = _number((run.optimized_metrics or {}).get(metric))
            if b is not None and o is not None:
                baseline_vs_optimized["baseline"][metric].append(b)
                baseline_vs_optimized["optimized"][metric].append(o)
    # Perbandingan baseline vs optimized per model (hanya run completed
    # yang memiliki kedua nilai metrik, sehingga pasangan yang dibandingkan setara).
    per_model_comparison = []
    model_pair_buckets = {
        key: {
            "label": label, "count": 0, "runs": [], "best_run": None,
            "baseline": {"rmse": [], "mae": [], "r2": []},
            "optimized": {"rmse": [], "mae": [], "r2": []},
        }
        for key, label in model_choices
    }
    for run in completed:
        key = run.experiment.model_type
        if key not in model_pair_buckets:
            model_pair_buckets[key] = {
                "label": run.experiment.get_model_type_display(), "count": 0, "runs": [], "best_run": None,
                "baseline": {"rmse": [], "mae": [], "r2": []},
                "optimized": {"rmse": [], "mae": [], "r2": []},
            }
        bucket = model_pair_buckets[key]
        # Best run per model: R² optimized tertinggi; jika R² tidak tersedia,
        # gunakan RMSE optimized terendah. Tie-breaker memakai RMSE terendah.
        current_best = bucket["best_run"]
        candidate_r2 = _number((run.optimized_metrics or {}).get("r2"))
        candidate_rmse = _number((run.optimized_metrics or {}).get("rmse"))
        current_r2 = _number((current_best.optimized_metrics or {}).get("r2")) if current_best else None
        current_rmse = _number((current_best.optimized_metrics or {}).get("rmse")) if current_best else None
        is_better = current_best is None
        if current_best is not None:
            if candidate_r2 is not None and current_r2 is not None:
                is_better = candidate_r2 > current_r2 or (candidate_r2 == current_r2 and candidate_rmse is not None and (current_rmse is None or candidate_rmse < current_rmse))
            elif candidate_r2 is not None and current_r2 is None:
                is_better = True
            elif candidate_r2 is None and current_r2 is None and candidate_rmse is not None:
                is_better = current_rmse is None or candidate_rmse < current_rmse
        if is_better:
            bucket["best_run"] = run
        paired_any = False
        for metric in ("rmse", "mae", "r2"):
            baseline_value = _number((run.baseline_metrics or {}).get(metric))
            optimized_value = _number((run.optimized_metrics or {}).get(metric))
            if baseline_value is not None and optimized_value is not None:
                bucket["baseline"][metric].append(baseline_value)
                bucket["optimized"][metric].append(optimized_value)
                paired_any = True
        if paired_any:
            bucket["count"] += 1
            bucket["runs"].append(run)

    for key, bucket in model_pair_buckets.items():
        row = {"key": key, "label": bucket["label"], "count": bucket["count"],
               "runs": bucket["runs"][:10], "best_run": bucket["best_run"], "metrics": {}}
        for metric in ("rmse", "mae", "r2"):
            baseline_values = bucket["baseline"][metric]
            optimized_values = bucket["optimized"][metric]
            baseline_avg = _number(sum(baseline_values) / len(baseline_values)) if baseline_values else None
            optimized_avg = _number(sum(optimized_values) / len(optimized_values)) if optimized_values else None
            improvement = None
            if baseline_avg is not None and optimized_avg is not None:
                if metric in ("rmse", "mae") and baseline_avg != 0:
                    improvement = _number((baseline_avg - optimized_avg) / abs(baseline_avg) * 100, 2)
                elif metric == "r2":
                    improvement = _number(optimized_avg - baseline_avg, 6)
            row["metrics"][metric] = {
                "baseline": baseline_avg, "optimized": optimized_avg,
                "improvement": improvement,
            }
        per_model_comparison.append(row)

    # Ikuti urutan model pada pilihan model di aplikasi agar mudah dibaca.
    model_order = {key: index for index, (key, _label) in enumerate(model_choices)}
    per_model_comparison.sort(key=lambda item: model_order.get(item["key"], 999))

    # Data aktual vs prediksi diambil dari baris test set pada best run setiap model.
    # Batasi titik yang dikirim ke browser agar halaman tetap ringan.
    prediction_series = []
    residual_values = []
    for item in per_model_comparison:
        best_run = item["best_run"]
        if not best_run:
            continue
        prediction_rows = list(
            PredictionResult.objects.filter(run=best_run, stage="optimized")
            .order_by("row_number").values("actual_value", "predicted_value", "absolute_error")[:300]
        )
        if not prediction_rows:
            continue
        prediction_series.append({
            "label": item["label"],
            "run": best_run.run_number,
            "experiment": best_run.experiment.name,
            "points": [
                {"x": _number(row["actual_value"]), "y": _number(row["predicted_value"])}
                for row in prediction_rows
            ],
        })
        residual_values.extend(_number(row["predicted_value"] - row["actual_value"])
                               for row in prediction_rows)

    residual_histogram = {"labels": [], "values": []}
    if residual_values:
        low, high = min(residual_values), max(residual_values)
        if low == high:
            residual_histogram = {"labels": [f"{low:.3g}"], "values": [len(residual_values)]}
        else:
            bin_count = min(12, max(5, int(len(residual_values) ** 0.5)))
            width = (high - low) / bin_count
            counts = [0] * bin_count
            for value in residual_values:
                index = min(bin_count - 1, int((value - low) / width))
                counts[index] += 1
            residual_histogram = {
                "labels": [f"{low + i * width:.3g} – {low + (i + 1) * width:.3g}" for i in range(bin_count)],
                "values": counts,
            }

    comparison_metrics = {}
    for metric in ("rmse", "mae", "r2"):
        left = baseline_vs_optimized["baseline"][metric]
        right = baseline_vs_optimized["optimized"][metric]
        comparison_metrics[metric] = {
            "baseline": _number(sum(left) / len(left)) if left else None,
            "optimized": _number(sum(right) / len(right)) if right else None,
        }

    chart_data = {
        "model_labels": [x["label"] for x in model_summary],
        "model_r2": [x["r2"] for x in model_summary],
        "model_rmse": [x["rmse"] for x in model_summary],
        "model_mae": [x["mae"] for x in model_summary],
        "distribution_labels": [x["label"] for x in model_summary],
        "distribution_values": [x["count"] for x in model_summary],
        "convergence_labels": [x["iteration"] for x in convergence],
        "convergence_values": [x["fitness"] for x in convergence],
        "comparison_labels": ["RMSE", "MAE", "R²"],
        "baseline_values": [comparison_metrics[m]["baseline"] for m in ("rmse", "mae", "r2")],
        "optimized_values": [comparison_metrics[m]["optimized"] for m in ("rmse", "mae", "r2")],
        "paired_model_labels": [item["label"] for item in per_model_comparison],
        "baseline_rmse_by_model": [item["metrics"]["rmse"]["baseline"] for item in per_model_comparison],
        "optimized_rmse_by_model": [item["metrics"]["rmse"]["optimized"] for item in per_model_comparison],
        "baseline_mae_by_model": [item["metrics"]["mae"]["baseline"] for item in per_model_comparison],
        "optimized_mae_by_model": [item["metrics"]["mae"]["optimized"] for item in per_model_comparison],
        "baseline_r2_by_model": [item["metrics"]["r2"]["baseline"] for item in per_model_comparison],
        "optimized_r2_by_model": [item["metrics"]["r2"]["optimized"] for item in per_model_comparison],
        "prediction_series": prediction_series,
        "residual_labels": residual_histogram["labels"],
        "residual_values": residual_histogram["values"],
    }

    context = {
        "datasets_filter": datasets,
        "model_choices": model_choices,
        "selected_dataset": dataset_id,
        "selected_model": model_type,
        "selected_status": status,
        "selected_period": period,
        "total_runs": len(run_rows),
        "completed_count": len(completed),
        "failed_count": sum(r.status == "failed" for r in run_rows),
        "running_count": sum(r.status == "running" for r in run_rows),
        "dataset_count": len({r.experiment.dataset_id for r in run_rows}),
        "model_count": len({r.experiment.model_type for r in run_rows}),
        "best_model": best_model,
        "model_summary": model_summary,
        "dataset_summary": dataset_summary,
        "matrix": matrix,
        "matrix_datasets": matrix_datasets,
        "convergence": convergence,
        "comparison_metrics": comparison_metrics,
        "per_model_comparison": per_model_comparison,
        "chart_data": chart_data,
        "recent_runs": run_rows[:30],
        "dashboard_mode": dashboard_mode,
        "platform_datasets": Dataset.objects.count(),
        "platform_experiments": MLExperiment.objects.count(),
        "platform_jobs": TrainingJob.objects.count(),
        "platform_models": ModelVersion.objects.filter(status="ready").count(),
        "recent_jobs": TrainingJob.objects.select_related("experiment")[:8],
    }
    return render(request, "core/experiment_evaluation.html", context)
