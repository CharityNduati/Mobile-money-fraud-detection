import numpy as np
import pandas as pd

FEATURES_NO_TIME = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_to_orig_balance",
    "empties_account",
    "overdraft",
    "orig_balance_zero",
    "dest_balance_zero",
]

def build_features(df):
    feat = pd.DataFrame(index=df.index)
    if "type" in df.columns:
        dummies = pd.get_dummies(df["type"], prefix="type", dtype=int)
        feat = pd.concat([feat, dummies], axis=1)

    feat["amount"] = df["amount"]
    feat["oldbalanceOrg"] = df["oldbalanceOrg"]
    feat["newbalanceOrig"] = df["newbalanceOrig"]
    feat["oldbalanceDest"] = df["oldbalanceDest"]
    feat["newbalanceDest"] = df["newbalanceDest"]

    feat["amount_to_orig_balance"] = np.where(
        df["oldbalanceOrg"] > 0,
        df["amount"] / np.where(df["oldbalanceOrg"] > 0, df["oldbalanceOrg"], 1.0),
        0.0,
    )
    feat["empties_account"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int)
    feat["overdraft"] = (df["amount"] > df["oldbalanceOrg"]).astype(int)
    feat["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
    feat["dest_balance_zero"] = (df["oldbalanceDest"] == 0).astype(int)

    if "step" in df.columns:
        feat["hour_of_day"] = (df["step"] % 24).astype("int16")
    return feat
