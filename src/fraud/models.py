from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

def make_logreg(features=None, **kwargs):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **kwargs))

def make_hgb(features=None, **kwargs):
    params = {"random_state": 42}
    params.update(kwargs)
    return HistGradientBoostingClassifier(**params)
