import pandas as pd

def read_dataset(path):
    suffix = str(path).lower().rsplit(".", 1)[-1]
    if suffix == "csv":
        return pd.read_csv(path)
    if suffix in ("xlsx", "xls"):
        return pd.read_excel(path)
    raise ValueError("Format file harus CSV atau Excel (.xlsx/.xls).")
