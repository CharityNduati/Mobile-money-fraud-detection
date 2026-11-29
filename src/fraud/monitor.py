import numpy as np
import pandas as pd

def compare(ref_df, cur_df, cols=None):
    if cols is None:
        cols = [c for c in ref_df.columns if c in cur_df.columns and pd.api.types.is_numeric_dtype(ref_df[c])]
    rows = []
    for c in cols:
        r = pd.to_numeric(ref_df[c], errors="coerce").dropna()
        u = pd.to_numeric(cur_df[c], errors="coerce").dropna()
        r_mean = float(r.mean()) if len(r) else np.nan
        u_mean = float(u.mean()) if len(u) else np.nan
        rows.append({
            "column": c,
            "ref_mean": r_mean,
            "cur_mean": u_mean,
            "mean_shift": float(u_mean - r_mean) if np.isfinite(r_mean) and np.isfinite(u_mean) else np.nan,
            "ref_std": float(r.std()) if len(r) else np.nan,
            "cur_std": float(u.std()) if len(u) else np.nan,
        })
    return pd.DataFrame(rows).set_index("column")
