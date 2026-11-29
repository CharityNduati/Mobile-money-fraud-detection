# Model card: mobile-money fraud risk scorer (PaySim)

**Author:** Charity Nduati

## Intended use
Rank TRANSFER and CASH_OUT transactions by fraud risk so that a fraud analyst can review the highest-risk ones. This is a learning and portfolio project on **synthetic** data. It must **not** be used to block real customers or make real decisions.

## Model
hgb ROBUST: gradient-boosted trees (scikit-learn histogram implementation), class-weighted, using 10 features known before a transaction is approved. Trained on steps 1-323, validated on 323-377, tested once on 377-743. Half of the account-emptying frauds in training were altered so the model does not depend on one pattern.

## Alert rule
Raise an alert when the risk score is at least 0.8798. This threshold was set on validation data for a false-alarm budget of 0.1% of honest transactions.

## Test results (one run, threshold fixed in advance)
| Scenario | Recall | False alarms |
|---|---|---|
| Fraud as in PaySim | 100.0% | 400 |
| Fraudsters adapt (in the range seen in training) | 88.9% | 400 |
| Fraudsters adapt (outside the range seen in training) | 54.2% | 400 |

## Limits and risks
- Synthetic data: PaySim's fraud follows simple rules; real fraud is harder.
- The score is a **risk score**, not a calibrated probability.
- The fraud rate changes a lot over time in this data, so precision depends on the period.
- The alert threshold sits on a narrow edge of the score scale (scores crowd near 1.0), so a few high-value frauds can fall just below it; a margin rule and monitoring are needed.
- Fraudsters who change behaviour in ways not simulated here (for example moving only 5-40% of a balance) defeat every model tested; the model needs monitoring and retraining in any real use.
- No personal information is used. A human should make any blocking decision.
