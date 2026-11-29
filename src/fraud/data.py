import os
from pathlib import Path
import pandas as pd
import kagglehub

PAYSIM_USECOLS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]

PAYSIM_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
}

def find_data_file(root_dir):
    for p in Path(root_dir).rglob("*.csv"):
        if "paysim" in p.name.lower() or p.name.startswith("PS_"):
            return str(p)
    dataset_dir = kagglehub.dataset_download("ealaxi/paysim1")
    csv_files = [f for f in os.listdir(dataset_dir) if f.endswith(".csv")]
    return os.path.join(dataset_dir, csv_files[0])

def load_paysim(csv_path, chunksize=250_000):
    chunks = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=PAYSIM_USECOLS,
        dtype=PAYSIM_DTYPES,
        chunksize=chunksize,
    ):
        chunks.append(chunk[chunk["type"].isin(["TRANSFER", "CASH_OUT"])])
    return pd.concat(chunks, ignore_index=True)

RISKY_TYPES = ["TRANSFER", "CASH_OUT"]

def time_split(df, train_frac=0.70, valid_frac=0.15):
    ordered = df.sort_values("step").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    valid_end = int(n * (train_frac + valid_frac))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:valid_end].copy(),
        ordered.iloc[valid_end:].copy(),
    )
