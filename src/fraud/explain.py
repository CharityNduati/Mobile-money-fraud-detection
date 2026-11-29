import numpy as np
import pandas as pd

def typical_honest_row(X_honest):
    return X_honest.median(numeric_only=True)

def explain_row(model, row, baseline, features, top_k=3):
    x_df = pd.DataFrame([row[features]], columns=features)
    base_score = float(model.predict_proba(x_df)[:, 1][0])

    impacts = []
    for col in features:
        if col not in baseline.index:
            continue
        mod_df = x_df.copy()
        mod_df[col] = baseline[col]
        new_score = float(model.predict_proba(mod_df)[:, 1][0])
        drop = float(base_score - new_score)
        impacts.append({
            "feature": col,
            "reason": f"{col}={row[col]:.4g} (baseline {baseline[col]:.4g})",
            "score_drop_if_normal": drop,
        })

    impacts.sort(key=lambda item: abs(item["score_drop_if_normal"]), reverse=True)
    return base_score, impacts[:top_k]

def reason_text(row, top_n=3):
    s = row.dropna()
    ranked = s.reindex(s.abs().sort_values(ascending=False).index).head(top_n)
    return [f"{k} = {v:.4g}" for k, v in ranked.items()]
