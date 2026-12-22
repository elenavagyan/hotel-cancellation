"""Обучение и сравнение моделей. Лучшая сохраняется в models/model.joblib.

Запуск: python -m src.train (с --fast без подбора параметров)
"""
import json
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CATEGORICAL_FEATURES, FEATURES, METADATA_FILE, MODEL_COMPARISON_FILE, MODEL_FILE, MODELS_DIR,
    NUMERIC_FEATURES, RANDOM_STATE, REPORTS_DIR, TARGET, TRAIN_FILE, VAL_FILE,
)
from src.features import categorical_options


def build_pipeline(classifier) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", classifier)])


def classification_metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "F1": float(f1_score(y_true, pred)),
        "ROC_AUC": float(roc_auc_score(y_true, proba)),
    }


def best_threshold(y_true, proba) -> float:
    # порог, при котором F1 максимальный
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


BASELINES = {
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=25),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=1000, early_stopping=True, n_iter_no_change=30, random_state=RANDOM_STATE
    ),
}

P = "model__"
SEARCH_SPACES = {
    "Random Forest": {
        P + "n_estimators": randint(150, 300),
        P + "max_depth": [None, 20, 30],
        P + "min_samples_leaf": randint(2, 6),  # лист >= 2, чтобы модель не весила сотни МБ
        P + "max_features": ["sqrt", 0.3, 0.5],
    },
    "Gradient Boosting": {
        P + "learning_rate": loguniform(0.03, 0.3),
        P + "max_leaf_nodes": randint(31, 128),
        P + "min_samples_leaf": randint(10, 60),
        P + "l2_regularization": loguniform(1e-3, 10),
    },
}
TUNING_ITERATIONS = {"Random Forest": 6, "Gradient Boosting": 15}


def load_xy(path):
    df = pd.read_csv(path)
    return df, df[FEATURES], df[TARGET]


def evaluate(name, model, X_train, y_train, X_val, y_val, stage, fit_s):
    m_val = classification_metrics(y_val, model.predict_proba(X_val)[:, 1])
    # на train считаем по подвыборке, иначе KNN считает очень долго
    sample = X_train.sample(10_000, random_state=RANDOM_STATE)
    train_auc = roc_auc_score(y_train.loc[sample.index], model.predict_proba(sample)[:, 1])
    print(f"[train] {name:<32} val AUC={m_val['ROC_AUC']:.3f}  F1={m_val['F1']:.3f}  ({fit_s:.0f} с)")
    return {"model": name, "stage": stage, "train_ROC_AUC": float(train_auc), **m_val, "fit_sec": fit_s}


def compare_baselines(X_train, y_train, X_val, y_val) -> pd.DataFrame:
    rows = []
    for name, clf in BASELINES.items():
        t0 = time.perf_counter()
        model = build_pipeline(clf).fit(X_train, y_train)
        rows.append(evaluate(name, model, X_train, y_train, X_val, y_val, "baseline", time.perf_counter() - t0))
    return pd.DataFrame(rows)


def tune(name, X_train, y_train, X_val, y_val):
    # n_jobs=1: с параллельным перебором на Windows работало намного медленнее
    search = RandomizedSearchCV(
        build_pipeline(BASELINES[name]),
        SEARCH_SPACES[name],
        n_iter=TUNING_ITERATIONS[name],
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        scoring="roc_auc",
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    row = evaluate(f"{name} (подбор)", search.best_estimator_, X_train, y_train, X_val, y_val, "tuned",
                   time.perf_counter() - t0)
    row["cv_ROC_AUC"] = float(search.best_score_)
    params = {k.replace(P, ""): (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return row, params, search.best_estimator_


def main(fast: bool = False):
    train_df, X_train, y_train = load_xy(TRAIN_FILE)
    val_df, X_val, y_val = load_xy(VAL_FILE)
    print(f"[train] train={len(X_train)}  val={len(X_val)}  признаков={len(FEATURES)}")

    table = compare_baselines(X_train, y_train, X_val, y_val)
    best_name = table.sort_values("ROC_AUC", ascending=False).iloc[0]["model"]
    best_params: dict = {}

    if not fast:
        tuned = {name: tune(name, X_train, y_train, X_val, y_val) for name in SEARCH_SPACES}
        table = pd.concat([table, pd.DataFrame([r for r, _, _ in tuned.values()])], ignore_index=True)
        winner = max(tuned, key=lambda n: tuned[n][0]["ROC_AUC"])
        if tuned[winner][0]["ROC_AUC"] > table.loc[table.model == best_name, "ROC_AUC"].iloc[0]:
            best_name, best_params = winner, tuned[winner][1]

    base_name = best_name.replace(" (подбор)", "")
    print(f"[train] Лучшая модель: {base_name} {best_params}")

    # порог подбираем на validation, на модели, обученной только на train
    chosen = build_pipeline(sklearn.clone(BASELINES[base_name]).set_params(**best_params)).fit(X_train, y_train)
    val_proba = chosen.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_proba)
    print(f"[train] Порог по F1 на validation: {threshold:.3f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODEL_COMPARISON_FILE, index=False)

    # финальную модель учим на train + val
    full = pd.concat([train_df, val_df], ignore_index=True)
    final = build_pipeline(sklearn.clone(BASELINES[base_name]).set_params(**best_params))
    final.fit(full[FEATURES], full[TARGET])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_FILE, compress=3)

    metadata = {
        "model_name": base_name,
        "params": best_params,
        "threshold": threshold,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "n_train_rows": int(len(full)),
        "cancel_rate": float(full[TARGET].mean()),
        "validation_metrics": classification_metrics(y_val, val_proba, threshold),
        "options": categorical_options(full),
    }
    METADATA_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[train] Модель сохранена -> {MODEL_FILE}")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
