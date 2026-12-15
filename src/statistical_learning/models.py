import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def estimator(name, seed=42, strategy="none", parameters=None, categorical=None):
    from imblearn.over_sampling import SMOTE, SMOTENC
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    weight = "balanced" if strategy == "weight" else None
    if strategy == "weight" and name not in ("lr", "xgb", "lgb", "rf", "tree"):
        raise ValueError("This architecture lacks the configured weighting protocol")
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "prevalence": DummyClassifier(strategy="prior"),
        "lr": LogisticRegression(max_iter=1000, class_weight=weight, random_state=seed),
        "tree": DecisionTreeClassifier(max_depth=6, class_weight=weight, random_state=seed),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight=weight, random_state=seed, n_jobs=1
        ),
        "xgb": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=1,
        ),
        "lgb": LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.05,
            class_weight=weight,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        ),
        "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=seed),
    }
    if name == "stack":
        if strategy != "none":
            raise ValueError("Stack requires fold-specific base pipelines")
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        return StackingClassifier(
            estimators=[(a, estimator(a, seed)) for a in ("lr", "rf", "xgb")],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=folds,
            stack_method="predict_proba",
            n_jobs=1,
        )
    model = models[name].set_params(**(parameters or {}))
    steps = [("impute", SimpleImputer(strategy="median"))]
    if strategy == "under":
        steps.append(("resample", RandomUnderSampler(random_state=seed)))
    elif strategy == "smote":
        steps.append(("resample", SMOTE(random_state=seed)))
    elif strategy == "smotenc":
        steps.append(("resample", SMOTENC(categorical_features=categorical, random_state=seed)))
    elif strategy not in ("none", "weight"):
        raise ValueError(strategy)
    if name in ("lr", "mlp"):
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


def fit_model(name, X, y, seed=42, strategy="none", parameters=None):
    model = estimator(name, seed, strategy, parameters)
    if name == "xgb" and strategy == "weight":
        model.set_params(model__scale_pos_weight=float(np.sum(y == 0) / np.sum(y == 1)))
    return model.fit(X, y)


def select(name, train, tune, features, target, cfg):
    best_value = -np.inf
    history = []
    for params in list(ParameterGrid(cfg["search"].get(name, {})))[: cfg["max_candidates"]]:
        model = fit_model(name, train[features], train[target], cfg["seed"], parameters=params)
        score = average_precision_score(tune[target], model.predict_proba(tune[features])[:, 1])
        history.append({"architecture": name, "params": str(params), "average_precision": score})
        if score > best_value:
            best_value, best = score, model
    return best, history
