from django import forms
from .models import Dataset, MLExperiment, DatasetTag

class DatasetForm(forms.ModelForm):
    tags_text = forms.CharField(required=False, help_text="Pisahkan tag dengan koma, contoh: regresi, ekonomi")
    class Meta:
        model = Dataset
        fields = ["name", "description", "file"]

class ExperimentForm(forms.ModelForm):
    feature_columns = forms.MultipleChoiceField(choices=[], widget=forms.SelectMultiple(attrs={"size": 8}))
    class Meta:
        model = MLExperiment
        fields = ["name", "dataset", "model_type", "target_column", "feature_columns",
                  "test_size", "cv_folds", "population_size", "iterations", "random_state"]
        widgets = {
            "dataset": forms.Select(attrs={"class": "form-select"}),
            "model_type": forms.Select(attrs={"class": "form-select"}),
            "target_column": forms.TextInput(attrs={"class": "form-control"}),
        }
        labels = {
            "model_type": "Metode Regresi",
            "population_size": "Ukuran Populasi Komodo",
            "iterations": "Jumlah Iterasi KMA",
            "cv_folds": "Jumlah Fold Cross-Validation",
        }
        help_texts = {
            "model_type": "Pilih satu dari lima metode regresi. Hiperparameter akan dicari otomatis oleh KMA.",
            "cv_folds": "RMSE cross-validation digunakan sebagai fitness KMA.",
            "population_size": "Jumlah individu dalam populasi Komodo (minimal 5).",
            "iterations": "Jumlah iterasi optimasi Komodo Mlipir.",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dataset_id = self.data.get("dataset") or getattr(self.instance, "dataset_id", None)
        if dataset_id:
            try:
                ds = Dataset.objects.get(pk=dataset_id)
                self.fields["feature_columns"].choices = [(c, c) for c in ds.column_names]
            except Dataset.DoesNotExist:
                pass
