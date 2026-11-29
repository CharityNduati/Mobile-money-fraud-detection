from dataclasses import dataclass
import pandas as pd
from fraud.features import FEATURES_NO_TIME, build_features

RISKY_TYPES = ["TRANSFER", "CASH_OUT"]

@dataclass
class SplitData:
    X: pd.DataFrame
    y: pd.Series
    step: pd.Series

def build_dataset(df, features=FEATURES_NO_TIME, risky_types=RISKY_TYPES):
    ordered = df[df["type"].isin(risky_types)].sort_values("step").copy()
    n = len(ordered)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)
    parts = {
        "train": ordered.iloc[:train_end].copy(),
        "valid": ordered.iloc[train_end:valid_end].copy(),
        "test": ordered.iloc[valid_end:].copy(),
    }
    splits = {}
    for name, part in parts.items():
        feat = build_features(part)[features].reset_index(drop=True)
        splits[name] = SplitData(
            X=feat,
            y=part["isFraud"].reset_index(drop=True),
            step=part["step"].reset_index(drop=True),
        )
    return splits

def describe_splits(splits):
    rows = []
    for name, s in splits.items():
        rows.append({
            "split": name,
            "rows": len(s.X),
            "fraud": int(s.y.sum()),
            "fraud_rate_%": round(float(s.y.mean() * 100), 4),
            "first_step": int(s.step.min()),
            "last_step": int(s.step.max()),
        })
    return pd.DataFrame(rows).set_index("split")
