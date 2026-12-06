import joblib
import pandas as pd
from .dataset_service import read_dataset

def predict(model_version, payload):
    """
    payload accepts either:
      {"records": [{"feature_a": 1, "feature_b": "x"}]}
    or a single record:
      {"feature_a": 1, "feature_b": "x"}
    """
    artifact_path = model_version.artifact.path
    pipeline = joblib.load(artifact_path)
    records = payload.get("records") if isinstance(payload, dict) else None
    if records is None:
        records = [payload]
    if not isinstance(records, list) or not records:
        raise ValueError("Kirim object data atau {'records': [...]} yang tidak kosong.")
    frame = pd.DataFrame(records)
    expected = model_version.metrics.get("features", [])
    missing = [c for c in expected if c not in frame.columns]
    if missing:
        raise ValueError(f"Fitur wajib belum dikirim: {missing}")
    frame = frame[expected]
    values = pipeline.predict(frame)
    return [float(x) for x in values]
