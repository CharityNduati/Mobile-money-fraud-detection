import numpy as np
import pandas as pd

def adapt_frauds(df, low=0.5, high=0.995, share=0.5, seed=2, preserve_balance=True):
    out = df.copy()
    rng = np.random.default_rng(seed)
    fraud_idx = out.index[out["isFraud"] == 1]
    n_adapt = int(round(len(fraud_idx) * share))
    if n_adapt > 0:
        chosen = rng.choice(fraud_idx, size=n_adapt, replace=False)
        scales = rng.uniform(low, high, size=n_adapt)
        new_amounts = (out.loc[chosen, "amount"].to_numpy(dtype=np.float64) * scales).astype(out["amount"].dtype)
        out.loc[chosen, "amount"] = new_amounts
        if preserve_balance and "newbalanceOrig" in out.columns and "oldbalanceOrg" in out.columns:
            orig = out.loc[chosen, "oldbalanceOrg"].to_numpy(dtype=np.float64)
            amt = out.loc[chosen, "amount"].to_numpy(dtype=np.float64)
            updated_new_orig = np.where(
                orig >= amt,
                np.maximum(0.0, orig - amt),
                out.loc[chosen, "newbalanceOrig"].to_numpy(dtype=np.float64),
            )
            out.loc[chosen, "newbalanceOrig"] = updated_new_orig.astype(out["newbalanceOrig"].dtype)
    return out
