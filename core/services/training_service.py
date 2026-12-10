import json, time, os
import numpy as np
import pandas as pd
import joblib
from django.conf import settings
from django.core.files import File
from django.db import transaction
from django.utils import timezone
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .dataset_service import read_dataset
from .model_registry import MODEL_REGISTRY, bounds_for_space, decode_parameters
from .kma import KomodoMlipir
from .device_backend import worker_device, torch_device
from .gpu_estimators import TorchLinearRegressor
from .cuml_backend import available as cuml_available, make_estimator as make_cuml_estimator
from ..models import  MLExperiment, ModelVersion, TrainingJob, ExperimentRun,OptimizationIteration, OptimizationCandidate, PredictionResult
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, PolynomialFeatures

def build_pipeline(model_type, params, X):

    spec = MODEL_REGISTRY[model_type]
    model_class = spec["class"]
    device = worker_device()
    use_cuml = device == "cuda" and cuml_available()
    gpu_supported = (
        device in ("cuda", "mps") and torch_device() == device
        and model_type in ("linear", "polynomial", "ridge")
    )
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    # Dataset diasumsikan berisi fitur numerik saja.
    transformers = []
    if numeric:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        numeric_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric))
    # Jika nanti ada fitur non-numerik, aktifkan kembali blok ini:
    # categorical = [c for c in X.columns if c not in numeric]
    # if categorical:
    #     categorical_steps = [
    #         ("imputer", SimpleImputer(strategy="most_frequent")),
    #         ("onehot", OneHotEncoder(handle_unknown="ignore")),
    #     ]
    #     transformers.append(("cat", Pipeline(categorical_steps), categorical))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    estimator_params = dict(params)
    steps = [("preprocessor", preprocessor)]
    if spec.get("polynomial"):
        degree = estimator_params.pop("degree")
        estimator = (
            make_cuml_estimator("linear", {"fit_intercept": True})
            if use_cuml else TorchLinearRegressor(device="auto") if gpu_supported else model_class()
        )
        steps += [
            ("polynomial", PolynomialFeatures(degree=degree, include_bias=False)),
            ("model", estimator),
        ]
    else:
        if model_type == "random_forest" and not use_cuml:
            estimator_params["random_state"] = 42
            estimator_params["n_jobs"] = -1
        if use_cuml:
            estimator_params.setdefault("random_state", 42)
            estimator = make_cuml_estimator(model_type, estimator_params)
        elif gpu_supported and model_type == "ridge":
            estimator = TorchLinearRegressor(alpha=estimator_params["alpha"], device="auto")
        elif gpu_supported and model_type == "linear":
            estimator = TorchLinearRegressor(fit_intercept=estimator_params["fit_intercept"], device="auto")
        else:
            estimator = model_class(**estimator_params)
        steps.append(("model", estimator))
    return Pipeline(steps)


def _metrics(y_true, predictions, train_rows, test_rows, params, stage, seconds):
    return {
        "stage": stage,
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "parameters": params,
        "seconds": round(float(seconds), 4),
    }


def _save_predictions(run, stage, y_test, predictions):
    rows = []
    for position, (actual, predicted) in enumerate(zip(y_test, predictions), start=1):
        actual = float(actual)
        predicted = float(predicted)
        error = abs(actual - predicted)
        rows.append(PredictionResult(
            run=run, stage=stage, row_number=position,
            actual_value=actual, predicted_value=predicted,
            absolute_error=error, squared_error=(actual - predicted) ** 2,
        ))
    PredictionResult.objects.bulk_create(rows, batch_size=1000)


def train_experiment(job_id):
    job = TrainingJob.objects.select_related("experiment", "experiment__dataset").get(pk=job_id)
    exp = job.experiment
    started = time.time()
    run = None
    try:
        job.status = "running"
        job.started_at = timezone.now()
        job.message = "Membaca dataset"
        job.progress = 3
        job.save()
        exp.status = "running"
        exp.save(update_fields=["status", "updated_at"])

        run_number = (exp.runs.order_by("-run_number").values_list("run_number", flat=True).first() or 0) + 1
        run = ExperimentRun.objects.create(
            experiment=exp, job=job, run_number=run_number,
            random_state=exp.random_state,
        )

        df = read_dataset(exp.dataset.file.path)
        if exp.target_column not in df.columns:
            raise ValueError(f"Kolom target '{exp.target_column}' tidak ditemukan.")
        missing = [c for c in exp.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom fitur tidak ditemukan: {missing}")
        if not exp.feature_columns:
            raise ValueError("Pilih minimal satu fitur.")

        data = df[exp.feature_columns + [exp.target_column]].dropna(subset=[exp.target_column]).copy()
        X, y = data[exp.feature_columns], data[exp.target_column]
        if not pd.api.types.is_numeric_dtype(y):
            y = pd.to_numeric(y, errors="coerce")
            valid = y.notna()
            X, y = X.loc[valid], y.loc[valid]
        if len(X) < max(10, exp.cv_folds * 2):
            raise ValueError("Dataset terlalu kecil untuk Stratified K-Fold.")

        # StratifiedKFold membutuhkan label kelas. Untuk target regresi,
        # kelompokkan target numerik ke dalam bin kuantil untuk stratifikasi.
        strata_count = min(10, len(X) // exp.cv_folds)
        try:
            y_strata = pd.qcut(y, q=strata_count, labels=False, duplicates="drop")
        except ValueError as exc:
            raise ValueError("Nilai target tidak cukup bervariasi untuk stratifikasi.") from exc
        if y_strata.nunique() < 2 or y_strata.value_counts().min() < exp.cv_folds:
            raise ValueError("Distribusi target tidak memungkinkan Stratified K-Fold dengan jumlah fold ini.")
        cv = StratifiedKFold(n_splits=exp.cv_folds, shuffle=True, random_state=exp.random_state)
        compute_device = worker_device()
        run.dataset_metadata = {
            "dataset_id": exp.dataset_id, "dataset_name": exp.dataset.name,
            "total_rows": int(len(data)), "feature_columns": exp.feature_columns,
            "target_column": exp.target_column,
        }
        run.split_metadata = {
            "train_rows_per_fold": int(len(X) - np.ceil(len(X) / exp.cv_folds)),
            "test_rows_per_fold": int(np.ceil(len(X) / exp.cv_folds)),
            "out_of_fold_rows": int(len(X)),
            "cv_folds": int(exp.cv_folds),
            "random_state": int(exp.random_state),
            "split_strategy": "StratifiedKFold",
            "cv_strategy": "StratifiedKFold",
            "stratification": "target quantile bins (regression)",
            "compute_device": compute_device,
            "gpu_accelerated_models": (
                ["linear", "polynomial", "ridge", "svr", "random_forest"]
                if compute_device == "cuda" and cuml_available()
                else ["linear", "polynomial", "ridge"]
                if compute_device in ("cuda", "mps") and torch_device() == compute_device
                else []
            ),
            "cv_shuffle": True,
            "cv_random_state": int(exp.random_state),
            "cv_scoring": "neg_root_mean_squared_error",
            "fitness_metric": "Mean CV RMSE (lebih rendah lebih baik)",
            "kma": {
                "algorithm": "Komodo Mlipir Algorithm (implementasi proyek)",
                "population_size": int(exp.population_size),
                "iterations": int(exp.iterations),
                "random_state": int(exp.random_state),
                "dimensions": len(MODEL_REGISTRY[exp.model_type]["space"]),
                "search_bounds": [list(map(float, bound)) for bound in bounds_for_space(MODEL_REGISTRY[exp.model_type]["space"])],
            },
        }
        run.save(update_fields=["dataset_metadata", "split_metadata"])

        # A. Baseline: estimator memakai parameter default, split yang sama dengan optimized.
        job.message = "Training dan evaluasi baseline (tanpa optimasi)"
        job.progress = 10
        job.save(update_fields=["message", "progress"])
        baseline_started = time.time()
        baseline_params = {
            "linear": {"fit_intercept": True},
            "polynomial": {"degree": 2},
            "ridge": {"alpha": 1.0},
            "svr": {"C": 1.0, "kernel": "rbf", "epsilon": 0.1},
            "random_forest": {"n_estimators": 100, "max_depth": None},
        }[exp.model_type]
        baseline_pipe = build_pipeline(exp.model_type, baseline_params, X)
        baseline_predictions = cross_val_predict(
            baseline_pipe, X, y, cv=cv.split(X, y_strata), n_jobs=1,
        )
        baseline_metrics = _metrics(
            y, baseline_predictions, int(len(X) - np.ceil(len(X) / exp.cv_folds)),
            int(np.ceil(len(X) / exp.cv_folds)), baseline_params,
            "baseline", time.time() - baseline_started,
        )
        _save_predictions(run, "baseline", y, baseline_predictions)
        run.baseline_parameters = baseline_params
        run.baseline_metrics = baseline_metrics
        run.save(update_fields=["baseline_parameters", "baseline_metrics"])

        # B. Optimasi KMA. Setiap evaluasi kandidat disimpan ke tabel database.
        spec = MODEL_REGISTRY[exp.model_type]
        bounds = bounds_for_space(spec["space"])
        candidate_sequence = 0
        best_so_far = float("inf")

        # Cache berdasarkan parameter efektif setelah decoding.
        # Beberapa posisi kontinu KMA dapat menghasilkan konfigurasi
        # parameter yang sama, terutama pada parameter choice dan SVR.
        fitness_cache = {}

        def objective(vector, iteration=0, sequence=0, phase="initial"):
            nonlocal candidate_sequence, best_so_far
            params = decode_parameters(vector, spec["space"])
            # Parameter yang tidak relevan untuk kernel SVR sudah dibuang
            # oleh decode_parameters(), sehingga cache key mewakili model
            # yang benar-benar akan dilatih.
            cache_key = json.dumps(
                params,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )

            if cache_key in fitness_cache:
                fitness, fold_rmse = fitness_cache[cache_key]
            else:
                fold_rmse = []

                try:
                    pipe = build_pipeline(
                        exp.model_type,
                        params,
                        X,
                    )

                    scores = cross_val_score(
                        pipe,
                        X,
                        y,
                        cv=cv.split(X, y_strata),
                        scoring="neg_root_mean_squared_error",
                        n_jobs=1,
                        error_score="raise",
                    )

                    fold_rmse = [float(-score) for score in scores]
                    fitness = float(np.mean(fold_rmse))

                    if not np.isfinite(fitness):
                        fitness = 1e12
                        fold_rmse = []

                except Exception:
                    # Kandidat yang gagal diberi penalti agar KMA dapat
                    # melanjutkan pencarian kandidat lainnya.
                    fitness = 1e12
                    fold_rmse = []

                fitness_cache[cache_key] = (fitness, fold_rmse)

            candidate_sequence += 1

            is_best = fitness < best_so_far
            if is_best:
                best_so_far = fitness

            # Semua kandidat tetap dicatat, termasuk yang memakai cache.
            OptimizationCandidate.objects.create(
                run=run,
                iteration=int(iteration),
                sequence=candidate_sequence,
                phase=phase,
                parameters=params,
                vector=[float(v) for v in vector],
                fitness=float(fitness),
                cv_scores=fold_rmse,
                is_best_so_far=is_best,
            )

            return float(fitness)

        # Snapsot ke DB
        def persist_iteration(iteration, population, fitness_values):
            snapshot = []
            for vector, fitness in zip(population, fitness_values):
                snapshot.append({
                    "vector": [float(v) for v in vector],
                    "fitness": float(fitness),
                    "parameters": decode_parameters(vector, spec["space"]),
                })
            OptimizationIteration.objects.update_or_create(
                run=run, iteration=int(iteration),
                defaults={
                    "best_fitness": float(np.min(fitness_values)),
                    "mean_fitness": float(np.mean(fitness_values)),
                    "worst_fitness": float(np.max(fitness_values)),
                    "population_snapshot": snapshot,
                },
            )

        job.message = "Optimasi hiperparameter Komodo Mlipir; seluruh kandidat dicatat"
        job.progress = 20
        job.save(update_fields=["message", "progress"])
        optimization_started = time.time()
        optimizer = KomodoMlipir(exp.population_size, exp.iterations, exp.random_state)
        print(bounds)
        best_vector, best_fitness, history = optimizer.optimize(
            objective, bounds, observer=persist_iteration
        )
        optimization_seconds = time.time() - optimization_started
        if not np.isfinite(best_fitness) or best_fitness >= 1e12:
            raise ValueError("Seluruh kandidat KMA gagal dievaluasi. Periksa dataset dan ruang hiperparameter.")
        best_params = decode_parameters(best_vector, spec["space"])

        # C. Evaluasi optimized dengan prediksi out-of-fold, lalu fit artifact pada seluruh data.
        job.message = "Training model dengan best parameter dan evaluasi akhir"
        job.progress = 80
        job.save(update_fields=["message", "progress"])
        optimized_started = time.time()
        final_pipeline = build_pipeline(exp.model_type, best_params, X)
        optimized_predictions = cross_val_predict(
            final_pipeline, X, y, cv=cv.split(X, y_strata), n_jobs=1,
        )
        optimized_metrics = _metrics(
            y, optimized_predictions,
            int(len(X) - np.ceil(len(X) / exp.cv_folds)),
            int(np.ceil(len(X) / exp.cv_folds)),
            best_params, "optimized", time.time() - optimized_started,
        )
        optimized_metrics.update({
            "cv_rmse": float(best_fitness),
            "fitness_name": "RMSE",
            "fitness_value": float(best_fitness),
            "training_seconds": optimized_metrics["seconds"],
            "features": exp.feature_columns,
            "target": exp.target_column,
            "model": exp.model_type,
            "model_label": spec.get("label", exp.model_type),
            "candidate_evaluations": int(candidate_sequence),
            "unique_configurations_evaluated": int(len(fitness_cache)),
            "fitness_cache_hits": int(candidate_sequence - len(fitness_cache)),
        })
        _save_predictions(run, "optimized", y, optimized_predictions)
        final_pipeline.fit(X, y)

        base_rmse = baseline_metrics["rmse"]
        opt_rmse = optimized_metrics["rmse"]
        run.optimized_parameters = best_params
        run.optimized_metrics = optimized_metrics
        run.best_fitness = float(best_fitness)
        run.optimization_seconds = round(optimization_seconds, 4)
        run.comparison = {
            "rmse_improvement_percent": (
                float((base_rmse - opt_rmse) / base_rmse * 100) if base_rmse else None
            ),
            "mae_improvement_percent": (
                float((baseline_metrics["mae"] - optimized_metrics["mae"]) /
                      baseline_metrics["mae"] * 100) if baseline_metrics["mae"] else None
            ),
            "r2_difference": float(optimized_metrics["r2"] - baseline_metrics["r2"]),
            "rmse_improved": bool(opt_rmse < base_rmse),
            "mae_improved": bool(optimized_metrics["mae"] < baseline_metrics["mae"]),
            "r2_improved": bool(optimized_metrics["r2"] > baseline_metrics["r2"]),
        }
        run.total_seconds = round(time.time() - started, 4)
        run.status = "completed"
        run.finished_at = timezone.now()
        run.save()

        # D. Persist model artifact and backward-compatible ModelVersion registry.
        version_number = (exp.versions.order_by("-version").values_list("version", flat=True).first() or 0) + 1
        tmp_dir = settings.MEDIA_ROOT / "tmp_models"
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = tmp_dir / f"job_{job.pk}.joblib"
        joblib.dump(final_pipeline, tmp_path)
        with open(tmp_path, "rb") as f:
            with transaction.atomic():
                ModelVersion.objects.filter(experiment=exp, is_active=True).update(is_active=False)
                version = ModelVersion(
                    experiment=exp, version=version_number,
                    metadata={
                        "history": history,
                        "library_versions": _library_versions(),
                        "experiment_run_id": run.pk,
                        "baseline_metrics": baseline_metrics,
                        "optimized_metrics": optimized_metrics,
                    },
                    best_parameters=best_params, metrics=optimized_metrics,
                    status="ready", is_active=True,
                )
                version.artifact.save(f"{exp.pk}_v{version_number}.joblib", File(f), save=False)
                version.save()
        os.remove(tmp_path)

        exp.status = "completed"
        exp.save(update_fields=["status", "updated_at"])
        job.status = "completed"
        job.progress = 100
        job.message = f"Training selesai. Baseline dan {OptimizationCandidate.objects.filter(run=run).count()} kandidat tersimpan. Model versi {version_number}."
        job.finished_at = timezone.now()
        job.save()
        return version

    except Exception as exc:
        if run:
            run.status = "failed"
            run.error = str(exc)
            run.finished_at = timezone.now()
            run.total_seconds = round(time.time() - started, 4)
            run.save(update_fields=["status", "error", "finished_at", "total_seconds"])
        exp.status = "failed"
        exp.save(update_fields=["status", "updated_at"])
        job.status = "failed"
        job.error = str(exc)
        job.message = "Training gagal"
        job.finished_at = timezone.now()
        job.save()
        raise


def _library_versions():
    import sklearn, numpy, pandas
    return {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
