'''Model components shared by the notebook and the web app (ffi = food insecurity forecasting).

Contents
- Winsorizer: clips each feature to its training-fold 1st and 99th percentiles (outlier handling).
- CorrelationFilter: drops one feature from every pair with |r| > 0.90 on the training fold (dimensionality reduction).
- make_model: builds the benchmark pipelines (logistic regression, logistic regression + PCA, random forest, XGBoost).
- TimeStack: the proposed spatio-temporal stacked ensemble (ST-Stack).
'''
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import recall_score

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

RNG = 42


class Winsorizer(BaseEstimator, TransformerMixin):
    '''Clip every column to quantiles learned on the training data only.'''
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    '''Greedy removal of near-duplicate features: for each pair with |r| > threshold, drop the later one.'''
    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.abs(np.corrcoef(X, rowvar=False))
        r = np.nan_to_num(r)
        keep = []
        for j in range(X.shape[1]):
            if all(r[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep)
        self.n_features_in_, self.n_features_out_ = X.shape[1], len(keep)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


def _int_or_none(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return int(v)


def _prep(scale=False, pca=False):
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True)),
             ("winsorize", Winsorizer()),
             ("decorrelate", CorrelationFilter(0.90))]
    if scale or pca:
        steps.append(("scale", StandardScaler()))
    if pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=RNG)))
    return steps


def make_model(name, pos_weight=1.0, **params):
    '''Benchmark models. Every pipeline imputes, winsorises and decorrelates inside the training fold.'''
    if name == "logreg":
        clf = LogisticRegression(C=params.get("C", 1.0), class_weight="balanced", max_iter=3000)
        return Pipeline(_prep(scale=True) + [("clf", clf)])
    if name == "logreg_pca":
        clf = LogisticRegression(C=params.get("C", 1.0), class_weight="balanced", max_iter=3000)
        return Pipeline(_prep(pca=True) + [("clf", clf)])
    if name == "rf":
        clf = RandomForestClassifier(n_estimators=int(params.get("n_estimators", 400)),
                                     max_depth=_int_or_none(params.get("max_depth", None)),
                                     min_samples_leaf=int(params.get("min_samples_leaf", 10)),
                                     max_features=params.get("max_features", "sqrt"),
                                     class_weight="balanced_subsample", n_jobs=-1, random_state=RNG)
        return Pipeline(_prep() + [("clf", clf)])
    if name == "xgb":
        if HAS_XGB:
            clf = XGBClassifier(n_estimators=int(params.get("n_estimators", 400)),
                                learning_rate=params.get("learning_rate", 0.05),
                                max_depth=int(params.get("max_depth", 4)),
                                subsample=params.get("subsample", 0.8),
                                colsample_bytree=params.get("colsample_bytree", 0.8),
                                min_child_weight=params.get("min_child_weight", 1),
                                scale_pos_weight=pos_weight, eval_metric="aucpr",
                                random_state=RNG, n_jobs=-1)
        else:  # fallback when xgboost is not installed
            clf = HistGradientBoostingClassifier(learning_rate=params.get("learning_rate", 0.05),
                                                 max_depth=int(params.get("max_depth", 4)),
                                                 max_iter=int(params.get("n_estimators", 400)),
                                                 class_weight="balanced", random_state=RNG)
        return Pipeline(_prep() + [("clf", clf)])
    raise ValueError(name)


def _pos_weight(y):
    p = float(np.mean(y))
    return (1 - p) / max(p, 1e-6)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class TimeStack:
    '''ST-Stack: spatio-temporal stacked ensemble (the study's proposed model).

    Level 0: logistic regression, random forest and XGBoost, each with its own pipeline.
    Time-ordered out-of-fold step: inside the training window, each of the last `inner_years`
    years is predicted by base models trained only on labels observed before that year, so the
    meta-learner never sees an in-sample base prediction.
    Level 1: a logistic meta-learner that receives the base learners' logits together with three
    regime features: whether the sub-county was in crisis at the last classification, how many
    months ago that classification was made, and the share of the county's sub-counties in crisis.
    The meta-learner can therefore learn when to trust persistence and when to trust the
    weather- and market-driven base learners, which is where onsets are decided.
    A cost-sensitive threshold is chosen on the out-of-fold predictions so that recall on crisis
    cases is at least `target_recall`.
    '''
    REGIME = ["crisis_last", "months_since_obs", "county_crisis_share_last"]

    def __init__(self, features, base=("logreg", "rf", "xgb"), base_params=None,
                 inner_years=3, target_recall=0.80):
        self.features, self.base = list(features), tuple(base)
        self.base_params = base_params or {}
        self.inner_years, self.target_recall = inner_years, target_recall

    def _meta_X(self, base_probs, d):
        Z = pd.DataFrame({f"logit_{m}": _logit(p) for m, p in base_probs.items()}, index=d.index)
        for c in self.REGIME:
            Z[c] = d[c].fillna(0).values if c in d else 0.0
        return Z

    def _fit_bases(self, d):
        return {m: make_model(m, pos_weight=_pos_weight(d["y"]), **self.base_params.get(m, {}))
                   .fit(d[self.features], d["y"]) for m in self.base}

    def fit(self, train):
        years = sorted(train["date"].dt.year.unique())
        oof_parts = []
        for vy in years[-self.inner_years:]:
            fit = train[train["target_date"] < pd.Timestamp(f"{vy}-01-01")]
            val = train[train["date"].dt.year == vy]
            if len(val) == 0 or fit["y"].nunique() < 2:
                continue
            bases = self._fit_bases(fit)
            probs = {m: b.predict_proba(val[self.features])[:, 1] for m, b in bases.items()}
            oof_parts.append((self._meta_X(probs, val), val["y"]))
        if not oof_parts:                       # too little history: fall back to equal weighting
            self.meta_ = None
        else:
            Zo = pd.concat([z for z, _ in oof_parts]); yo = pd.concat([y for _, y in oof_parts])
            if yo.nunique() < 2:
                self.meta_ = None
            else:
                self.meta_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Zo, yo)
                po = self.meta_.predict_proba(Zo)[:, 1]
                cands = np.unique(po)[::-1]
                ok = [t for t in cands if recall_score(yo, po >= t) >= self.target_recall]
                self.threshold_ = float(max(ok)) if ok else 0.5
        if self.meta_ is None:
            self.threshold_ = 0.5
        self.bases_ = self._fit_bases(train)    # final base learners use the whole training window
        return self

    def predict_proba(self, d):
        probs = {m: b.predict_proba(d[self.features])[:, 1] for m, b in self.bases_.items()}
        if self.meta_ is None:
            p = np.mean(list(probs.values()), axis=0)
        else:
            p = self.meta_.predict_proba(self._meta_X(probs, d))[:, 1]
        return np.column_stack([1 - p, p])

    def meta_weights(self):
        if self.meta_ is None:
            return None
        return pd.Series(self.meta_.coef_[0], index=self.meta_.feature_names_in_).round(3)
