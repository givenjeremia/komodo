import uuid
from django.conf import settings
from django.db import models

class DatasetTag(models.Model):
    name = models.CharField(max_length=80, unique=True)
    slug = models.SlugField(max_length=90, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name

class Dataset(models.Model):
    name = models.CharField(max_length=180)
    description = models.TextField(blank=True)
    file = models.FileField(upload_to="datasets/%Y/%m/")
    original_filename = models.CharField(max_length=255, blank=True)
    file_format = models.CharField(max_length=10, blank=True)
    rows = models.PositiveIntegerField(default=0)
    columns = models.PositiveIntegerField(default=0)
    column_names = models.JSONField(default=list, blank=True)
    tags = models.ManyToManyField(DatasetTag, blank=True, related_name="datasets")
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.name

class MLExperiment(models.Model):
    # Lima metode regresi sesuai ruang lingkup penelitian.
    MODEL_CHOICES = [
        ("linear", "Linear Regression"),
        ("polynomial", "Polynomial Regression"),
        ("ridge", "Ridge Regression"),
        ("svr", "Support Vector Regression (SVR)"),
        ("random_forest", "Random Forest Regression"),
    ]
    STATUS_CHOICES = [
        ("draft", "Draft"), ("queued", "Queued"), ("running", "Running"),
        ("completed", "Completed"), ("failed", "Failed"),
    ]
    name = models.CharField(max_length=180)
    dataset = models.ForeignKey(Dataset, on_delete=models.PROTECT, related_name="experiments")
    model_type = models.CharField(max_length=40, choices=MODEL_CHOICES)
    target_column = models.CharField(max_length=150)
    feature_columns = models.JSONField(default=list)
    test_size = models.FloatField(default=0.2)
    cv_folds = models.PositiveSmallIntegerField(default=3)
    population_size = models.PositiveSmallIntegerField(default=20)
    iterations = models.PositiveSmallIntegerField(default=30)
    random_state = models.PositiveIntegerField(default=42)
    scoring = models.CharField(max_length=30, default="neg_root_mean_squared_error")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="draft")
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.name

class TrainingJob(models.Model):
    STATUS_CHOICES = [
        ("pending", "Pending"), ("running", "Running"),
        ("completed", "Completed"), ("failed", "Failed"),
    ]
    experiment = models.ForeignKey(MLExperiment, on_delete=models.CASCADE, related_name="jobs")
    bulk_batch = models.ForeignKey("core.BulkExperimentBatch", on_delete=models.SET_NULL, null=True, blank=True, related_name="training_jobs")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    progress = models.PositiveSmallIntegerField(default=0)
    message = models.TextField(blank=True)
    error = models.TextField(blank=True)
    locked_at = models.DateTimeField(null=True, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]


class BulkExperimentBatch(models.Model):
    STATUS_CHOICES = [
        ("pending", "Menunggu worker"),
        ("running", "Sedang membuat eksperimen"),
        ("completed", "Selesai"),
        ("failed", "Gagal"),
        ("cancelled", "Dibatalkan"),
    ]
    dataset = models.ForeignKey(Dataset, on_delete=models.PROTECT, related_name="bulk_batches")
    config = models.JSONField(default=dict)
    total_combinations = models.PositiveIntegerField()
    created_count = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    error = models.TextField(blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Bulk batch #{self.pk} ({self.status})"


class ExperimentDeletionBatch(models.Model):
    STATUS_CHOICES = [
        ("pending", "Menunggu worker"),
        ("running", "Sedang menghapus"),
        ("completed", "Selesai"),
        ("failed", "Gagal"),
    ]
    total_experiments = models.PositiveIntegerField(default=0)
    deleted_count = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    error = models.TextField(blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Experiment deletion #{self.pk} ({self.status})"

class ModelVersion(models.Model):
    STATUS_CHOICES = [("ready", "Ready"), ("archived", "Archived"), ("failed", "Failed")]
    experiment = models.ForeignKey(MLExperiment, on_delete=models.CASCADE, related_name="versions")
    version = models.PositiveIntegerField()
    artifact = models.FileField(upload_to="ml_models/%Y/%m/")
    metadata = models.JSONField(default=dict, blank=True)
    best_parameters = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="ready")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-version"]
        constraints = [
            models.UniqueConstraint(fields=["experiment", "version"], name="unique_experiment_model_version")
        ]

    def __str__(self):
        return f"{self.experiment.name} v{self.version}"

class PredictionRun(models.Model):
    model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name="predictions")
    input_data = models.JSONField()
    predictions = models.JSONField(default=list)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)


class ModelAPIToken(models.Model):
    """Bearer token hashed at rest and scoped to one ModelVersion."""
    model_version = models.ForeignKey(ModelVersion, on_delete=models.CASCADE, related_name="api_tokens")
    name = models.CharField(max_length=100, default="Integration")
    token_prefix = models.CharField(max_length=16, unique=True, db_index=True)
    token_hash = models.CharField(max_length=64)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    last_used_at = models.DateTimeField(null=True, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    revoked_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.name} ({self.token_prefix}...)"




class ExperimentRun(models.Model):
    """Satu eksekusi penuh: baseline dan model setelah optimasi KMA."""
    STATUS_CHOICES = [
        ("running", "Running"), ("completed", "Completed"), ("failed", "Failed"),
    ]
    experiment = models.ForeignKey(MLExperiment, on_delete=models.CASCADE, related_name="runs")
    job = models.OneToOneField(TrainingJob, on_delete=models.CASCADE, related_name="run")
    run_number = models.PositiveIntegerField(default=1)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="running")
    random_state = models.PositiveIntegerField()
    split_metadata = models.JSONField(default=dict, blank=True)
    dataset_metadata = models.JSONField(default=dict, blank=True)
    baseline_parameters = models.JSONField(default=dict, blank=True)
    baseline_metrics = models.JSONField(default=dict, blank=True)
    optimized_parameters = models.JSONField(default=dict, blank=True)
    optimized_metrics = models.JSONField(default=dict, blank=True)
    comparison = models.JSONField(default=dict, blank=True)
    best_fitness = models.FloatField(null=True, blank=True)
    optimization_seconds = models.FloatField(default=0)
    total_seconds = models.FloatField(default=0)
    error = models.TextField(blank=True)
    started_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]
        constraints = [
            models.UniqueConstraint(fields=["experiment", "run_number"], name="unique_experiment_run_number")
        ]

    def __str__(self):
        return f"{self.experiment.name} - Run {self.run_number}"


class OptimizationIteration(models.Model):
    run = models.ForeignKey(ExperimentRun, on_delete=models.CASCADE, related_name="iterations")
    iteration = models.PositiveIntegerField()
    best_fitness = models.FloatField()
    mean_fitness = models.FloatField()
    worst_fitness = models.FloatField(null=True, blank=True)
    population_snapshot = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["iteration"]
        constraints = [
            models.UniqueConstraint(fields=["run", "iteration"], name="unique_run_iteration")
        ]


class OptimizationCandidate(models.Model):
    run = models.ForeignKey(ExperimentRun, on_delete=models.CASCADE, related_name="candidates")
    iteration = models.PositiveIntegerField(default=0)  # 0 = populasi awal
    sequence = models.PositiveIntegerField()
    phase = models.CharField(max_length=30, default="initial")
    parameters = models.JSONField(default=dict)
    vector = models.JSONField(default=list)
    fitness = models.FloatField()
    is_best_so_far = models.BooleanField(default=False)
    cv_scores = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["iteration", "sequence"]
        indexes = [models.Index(fields=["run", "iteration"], name="opt_run_iter_idx")]


class PredictionResult(models.Model):
    """Prediksi per baris test untuk baseline dan optimized."""
    run = models.ForeignKey(ExperimentRun, on_delete=models.CASCADE, related_name="prediction_results")
    stage = models.CharField(max_length=20, choices=[("baseline", "Baseline"), ("optimized", "Optimized")])
    row_number = models.PositiveIntegerField()
    actual_value = models.FloatField()
    predicted_value = models.FloatField()
    absolute_error = models.FloatField()
    squared_error = models.FloatField()

    class Meta:
        ordering = ["stage", "row_number"]
        indexes = [models.Index(fields=["run", "stage"], name="pred_run_stage_idx")]
