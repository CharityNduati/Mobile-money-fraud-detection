import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)

def summarize(y_true, y_prob, model_name="model"):
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    return {
        "model": model_name,
        "ROC-AUC": roc,
        "PR-AUC": pr,
        "roc_auc": roc,
        "pr_auc": pr,
    }

def rule_metrics(y_true, y_pred, name="rule"):
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred, dtype=bool)
    return {
        "model": name,
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "flagged": int(y_pred_arr.sum()),
    }

def hard_case_recall(y_true, y_score, hard_mask, max_fpr=0.01):
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    hard_fraud = np.asarray(hard_mask, dtype=bool) & (y_true_arr == 1)
    if hard_fraud.sum() == 0:
        return np.nan

    neg_scores = y_score_arr[y_true_arr == 0]
    threshold = 0.5 if len(neg_scores) == 0 else float(np.quantile(neg_scores, 1.0 - max_fpr))
    preds = y_score_arr >= threshold
    return float(preds[hard_fraud].mean())

def recall_at_fpr(y_true, y_score, max_fpr=0.01):
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    pos = y_true_arr == 1
    neg = y_true_arr == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    threshold = float(np.quantile(y_score_arr[neg], 1.0 - max_fpr))
    return float((y_score_arr[pos] >= threshold).mean())

def false_alarms_per_fraud_at_recall(y_true, y_score, target_recall=0.90):
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    pos_scores = y_score_arr[y_true_arr == 1]
    neg_scores = y_score_arr[y_true_arr == 0]
    if len(pos_scores) == 0:
        return np.nan

    # Highest threshold achieving at least target_recall on fraud cases
    quant = max(0.0, min(1.0, 1.0 - target_recall))
    threshold = float(np.quantile(pos_scores, quant))
    tp = int((pos_scores >= threshold).sum())
    fp = int((neg_scores >= threshold).sum())
    if tp == 0:
        return np.inf
    return float(fp / tp)

def threshold_for_fpr(y_true, y_score, max_fpr=0.01):
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    neg_scores = y_score_arr[y_true_arr == 0]
    if len(neg_scores) == 0:
        return 0.5
    return float(np.quantile(neg_scores, 1.0 - max_fpr))
