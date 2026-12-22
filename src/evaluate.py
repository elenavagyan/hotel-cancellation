"""Оценка модели на test, графики сохраняются в reports/figures.

Запуск: python -m src.evaluate
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, precision_recall_curve,
                             roc_curve)

from src.config import (FEATURES, FIGURES_DIR, METADATA_FILE, METRICS_FILE, MODEL_COMPARISON_FILE, MODEL_FILE,
                        RANDOM_STATE, TARGET, TEST_FILE, TRAIN_FILE)
from src.plotting import SEQ_CMAP, SERIES, TEXT, TEXT_2, apply_style
from src.train import classification_metrics

FEATURE_NAMES_RU = {
    "hotel": "Тип отеля", "meal": "Питание", "country": "Страна", "market_segment": "Сегмент рынка",
    "distribution_channel": "Канал продаж", "reserved_room_type": "Тип номера", "deposit_type": "Депозит",
    "customer_type": "Тип клиента", "lead_time": "Дней до заезда", "arrival_month": "Месяц заезда",
    "arrival_weekday": "День недели заезда", "weekend_nights": "Ночей в выходные", "week_nights": "Ночей в будни",
    "adults": "Взрослых", "children": "Детей", "babies": "Младенцев", "is_repeated_guest": "Постоянный гость",
    "previous_cancellations": "Прошлые отмены", "previous_bookings_not_canceled": "Прошлые брони без отмены",
    "adr": "Цена за ночь", "parking_spaces": "Парковка", "special_requests": "Особые пожелания",
    "has_agent": "Через агента", "has_company": "От компании",
}


def plot_model_comparison(table, path):
    t = table.sort_values("ROC_AUC")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [SERIES[1] if s == "tuned" else SERIES[0] for s in t["stage"]]
    ax.barh(t["model"], t["ROC_AUC"], color=colors, height=0.6)
    for y, (auc, f1) in enumerate(zip(t["ROC_AUC"], t["F1"])):
        ax.text(auc + 0.005, y, f"AUC {auc:.3f} · F1 {f1:.3f}", va="center", fontsize=8.5, color=TEXT_2)
    ax.set_xlim(0.5, 1.0)
    ax.set(xlabel="ROC-AUC на validation (больше — лучше)", title="Сравнение моделей")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=SERIES[0], label="по умолчанию"), Patch(color=SERIES[1], label="после подбора")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.savefig(path)
    plt.close(fig)


def plot_roc_pr(y, proba, auc, ap, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fpr, tpr, _ = roc_curve(y, proba)
    axes[0].plot(fpr, tpr, label=f"модель, AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--", label="случайное угадывание")
    axes[0].set(xlabel="Доля ложных тревог (FPR)", ylabel="Доля найденных отмен (TPR)", title="ROC-кривая")
    axes[0].legend(loc="lower right")
    prec, rec, _ = precision_recall_curve(y, proba)
    axes[1].plot(rec, prec, label=f"модель, AP = {ap:.3f}")
    axes[1].axhline(y.mean(), color=TEXT_2, lw=1, ls="--", label=f"доля отмен = {y.mean():.2f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall", ylim=(0, 1.02))
    axes[1].legend(loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def plot_threshold(y, proba, threshold, path):
    grid = np.linspace(0.05, 0.95, 91)
    rows = [classification_metrics(y, proba, t) for t in grid]
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, key in enumerate(["precision", "recall", "F1"]):
        ax.plot(grid, [r[key] for r in rows], color=SERIES[i], label=key)
    ax.axvline(threshold, color=TEXT_2, lw=1, ls="--")
    ax.text(threshold + 0.01, 0.05, f"выбранный порог {threshold:.2f}", color=TEXT_2, fontsize=9)
    ax.set(xlabel="Порог вероятности", ylabel="Значение метрики", title="Как метрики зависят от порога", ylim=(0, 1))
    ax.legend(loc="center right")
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, path):
    labels = ["не отменена", "отменена"]
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap=SEQ_CMAP)
    ax.grid(False)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set(xlabel="Прогноз", ylabel="Факт", title="Матрица ошибок (test)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() * 0.55 else TEXT)
    fig.savefig(path)
    plt.close(fig)


def plot_proba_hist(y, proba, threshold, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(proba[y == 0], bins=bins, alpha=0.75, color=SERIES[0], label="не отменили")
    ax.hist(proba[y == 1], bins=bins, alpha=0.75, color=SERIES[1], label="отменили")
    ax.axvline(threshold, color=TEXT_2, lw=1, ls="--")
    ax.set(xlabel="Предсказанная вероятность отмены", ylabel="Бронирований", title="Распределение вероятностей")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(imp: pd.Series, path):
    imp = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh([FEATURE_NAMES_RU.get(i, i) for i in imp.index], imp.values, color=SERIES[0], height=0.6)
    ax.set(xlabel="Падение ROC-AUC при перемешивании признака", title="Важность признаков (топ-15)")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    apply_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_FILE)
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    threshold = meta["threshold"]

    test = pd.read_csv(TEST_FILE)
    X, y = test[FEATURES], test[TARGET]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = classification_metrics(y, proba, threshold)
    metrics["PR_AUC"] = float(average_precision_score(y, proba))
    metrics["threshold"] = threshold
    metrics["at_0.5"] = classification_metrics(y, proba, 0.5)
    metrics["report"] = classification_report(y, pred, target_names=["не отменена", "отменена"], output_dict=True)
    cm = confusion_matrix(y, pred)
    metrics["confusion_matrix"] = cm.tolist()

    train = pd.read_csv(TRAIN_FILE).sample(10_000, random_state=RANDOM_STATE)
    metrics["train_ROC_AUC"] = classification_metrics(train[TARGET], model.predict_proba(train[FEATURES])[:, 1])["ROC_AUC"]

    sample = test.sample(4000, random_state=RANDOM_STATE)
    imp = permutation_importance(model, sample[FEATURES], sample[TARGET], scoring="roc_auc", n_repeats=3,
                                 random_state=RANDOM_STATE, n_jobs=1)
    importance = pd.Series(imp.importances_mean, index=FEATURES)
    metrics["permutation_importance"] = importance.sort_values(ascending=False).round(4).to_dict()
    metrics["model_name"] = meta["model_name"]
    metrics["n_test"] = int(len(test))
    METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_model_comparison(pd.read_csv(MODEL_COMPARISON_FILE), FIGURES_DIR / "model_comparison.png")
    plot_roc_pr(y, proba, metrics["ROC_AUC"], metrics["PR_AUC"], FIGURES_DIR / "roc_pr.png")
    plot_threshold(y, proba, threshold, FIGURES_DIR / "threshold.png")
    plot_confusion(cm, FIGURES_DIR / "confusion.png")
    plot_proba_hist(y.values, proba, threshold, FIGURES_DIR / "proba_hist.png")
    plot_importance(importance, FIGURES_DIR / "feature_importance.png")

    print(f"[evaluate] {meta['model_name']}, test n={len(test)}, порог {threshold:.3f}")
    print(f"[evaluate] ROC-AUC={metrics['ROC_AUC']:.3f}  PR-AUC={metrics['PR_AUC']:.3f}  accuracy={metrics['accuracy']:.3f}  "
          f"precision={metrics['precision']:.3f}  recall={metrics['recall']:.3f}  F1={metrics['F1']:.3f}")
    print(f"[evaluate] при пороге 0.5: F1={metrics['at_0.5']['F1']:.3f}, accuracy={metrics['at_0.5']['accuracy']:.3f}")
    print(classification_report(y, pred, target_names=["не отменена", "отменена"]))
    print(f"[evaluate] train ROC-AUC={metrics['train_ROC_AUC']:.3f}")


if __name__ == "__main__":
    main()
