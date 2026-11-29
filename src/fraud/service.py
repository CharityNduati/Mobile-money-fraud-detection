from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fraud.features import build_features, FEATURES_NO_TIME

class ValidationError(ValueError):
    """Raised when incoming client payload fails schema or value validation."""

class FraudScorer:
    def __init__(self, model_path=None, threshold=0.5, threshold_policy="fixed_0.5"):
        root = Path(__file__).resolve().parents[2]
        models_dir = root / "models"

        if model_path is None:
            for candidate in [
                models_dir / "candidate_hgb_robust.joblib",
                models_dir / "candidate_hgb_full.joblib",
                models_dir / "candidate_hgb_no_shortcut.joblib",
            ]:
                if candidate.exists():
                    model_path = candidate
                    break

        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(f"No trained model artifact found under {models_dir}")

        self.model_path = Path(model_path)
        self.model = joblib.load(self.model_path)
        self.threshold = float(threshold)
        self.config = {
            "model_name": self.model_path.stem,
            "model_path": str(self.model_path),
            "threshold_policy": threshold_policy,
        }

    def _normalize_payload(self, df):
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValidationError("Payload must be a non-empty pandas DataFrame.")

        required = ["transaction_type", "amount", "sender_balance_before", "receiver_balance_before"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValidationError(f"Missing required columns: {missing}")

        if (pd.to_numeric(df["amount"], errors="coerce") < 0).any():
            raise ValidationError("Transaction amount must be non-negative.")

        mapped = pd.DataFrame(index=df.index)
        mapped["type"] = df["transaction_type"].astype(str)
        mapped["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype(float)
        mapped["oldbalanceOrg"] = pd.to_numeric(df["sender_balance_before"], errors="coerce").astype(float)
        mapped["oldbalanceDest"] = pd.to_numeric(df["receiver_balance_before"], errors="coerce").astype(float)

        is_merchant = (
            df["receiver_is_merchant"].astype(bool).to_numpy()
            if "receiver_is_merchant" in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        # Approximate post-transfer balances when merchant destination balance is unrecorded
        mapped["newbalanceOrig"] = np.maximum(0.0, mapped["oldbalanceOrg"] - mapped["amount"])
        mapped["newbalanceDest"] = np.where(
            is_merchant,
            mapped["oldbalanceDest"],
            mapped["oldbalanceDest"] + mapped["amount"],
        )

        feat = build_features(mapped)
        expected_cols = getattr(self.model, "feature_names_in_", None)
        if expected_cols is not None:
            for col in expected_cols:
                if col not in feat.columns:
                    feat[col] = 0
            feat = feat[list(expected_cols)]
        else:
            cols = [c for c in FEATURES_NO_TIME if c in feat.columns]
            feat = feat[cols]
        return feat

    def predict_proba(self, df):
        X = self._normalize_payload(df)
        return self.model.predict_proba(X)[:, 1]

    def score(self, df):
        probs = self.predict_proba(df)
        alerts = probs >= self.threshold
        return pd.DataFrame(
            {
                "fraud_probability": probs,
                "alert": alerts,
            },
            index=df.index,
        )
