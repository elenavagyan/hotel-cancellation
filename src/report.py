"""Генерирует reports/report.pdf (описание решения) и reports/slides.pdf.

Запуск: python -m src.report
"""
import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from src.config import (CLEAN_FILE, FIGURES_DIR, METADATA_FILE, METRICS_FILE, MODEL_COMPARISON_FILE, MODEL_FILE, RAW_FILE,
                        REPORTS_DIR, TEST_FILE, TRAIN_FILE, VAL_FILE)
from src.document import build_document
from src.plotting import SERIES, SURFACE, TEXT, TEXT_2, apply_style

TITLE = "Прогноз отмены бронирования отеля"
SUBTITLE = "Курсовой проект по Data Science"


def load_facts() -> dict:
    raw = pd.read_csv(RAW_FILE)
    clean = pd.read_csv(CLEAN_FILE)
    return {
        "raw_rows": len(raw), "raw_cols": raw.shape[1], "dups": int(raw.duplicated().sum()),
        "clean_rows": len(clean), "cancel_rate": float(clean["is_canceled"].mean()),
        "n_train": len(pd.read_csv(TRAIN_FILE)), "n_val": len(pd.read_csv(VAL_FILE)), "n_test": len(pd.read_csv(TEST_FILE)),
        "metrics": json.loads(METRICS_FILE.read_text(encoding="utf-8")),
        "meta": json.loads(METADATA_FILE.read_text(encoding="utf-8")),
        "comparison": pd.read_csv(MODEL_COMPARISON_FILE),
        "n_encoded": len(joblib.load(MODEL_FILE).named_steps["prep"].get_feature_names_out()),
    }


def num(x) -> str:
    return f"{x:,}".replace(",", " ")


def build_slides(f: dict, path: Path):
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    apply_style()
    m, meta = f["metrics"], f["meta"]
    W, H = 13.33, 7.5

    def slide(title):
        fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
        fig.text(0.05, 0.9, title, fontsize=26, fontweight="bold", color=TEXT, va="top")
        fig.add_artist(plt.Line2D([0.05, 0.95], [0.8, 0.8], color="#e4e3df", lw=1))
        return fig

    def bullets(fig, items, x=0.05, y=0.72, size=16, gap=0.09):
        for it in items:
            fig.text(x, y, "•", fontsize=size, color=SERIES[0], va="top")
            fig.text(x + 0.02, y, it, fontsize=size, color=TEXT, va="top")
            y -= gap

    def image(fig, name, rect):
        if (FIGURES_DIR / name).exists():
            ax = fig.add_axes(rect)
            ax.imshow(mpimg.imread(FIGURES_DIR / name))
            ax.axis("off")

    def stat(fig, x, y, value, text):
        fig.text(x, y, value, fontsize=34, fontweight="bold", color=TEXT, va="top")
        fig.text(x, y - 0.1, text, fontsize=13, color=TEXT_2, va="top")

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
        fig.text(0.05, 0.6, TITLE, fontsize=36, fontweight="bold", color=TEXT)
        fig.text(0.05, 0.51, SUBTITLE, fontsize=18, color=TEXT_2)
        fig.add_artist(plt.Line2D([0.05, 0.2], [0.45, 0.45], color=SERIES[0], lw=4))
        fig.text(0.05, 0.12, "Авагян Элен, DS · " + date.today().strftime("%d.%m.%Y"), fontsize=12, color=TEXT_2)
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Задача")
        bullets(fig, [
            "Отмены бронирований — потерянные деньги для отеля",
            "Хотим заранее знать, какую бронь скорее всего отменят",
            "Классификация: отменят / не отменят + вероятность",
        ])
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Данные и очистка")
        stat(fig, 0.05, 0.7, num(f["raw_rows"]), "бронирований в датасете")
        stat(fig, 0.37, 0.7, num(f["dups"]), "дубликатов")
        stat(fig, 0.66, 0.7, num(f["clean_rows"]), "осталось после очистки")
        bullets(fig, [
            "Удалили столбцы-утечки (статус брони, выданный номер)",
            "Undefined = SC, CN = CHN, редкие страны -> OTHER, пропуски детей -> 0",
            "Удалили брони без гостей, без ночей и с нереальной ценой",
        ], y=0.4, size=15)
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Что влияет на отмену")
        image(fig, "eda_lead_time.png", [0.03, 0.06, 0.6, 0.7])
        bullets(fig, ["Ранняя бронь — чаще отмена", "Особые пожелания —\nреже отмена",
                      "Городской отель —\nчаще отмена"], x=0.66, y=0.7, size=14, gap=0.14)
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Сравнение моделей")
        image(fig, "model_comparison.png", [0.03, 0.06, 0.6, 0.7])
        bullets(fig, ["6 алгоритмов", "Подбор параметров\nдля двух лучших", f"Выбрана:\n{meta['model_name']}"],
                x=0.66, y=0.7, size=14, gap=0.15)
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Результаты на test")
        stat(fig, 0.05, 0.7, f"{m['ROC_AUC']:.3f}", "ROC-AUC")
        stat(fig, 0.29, 0.7, f"{m['F1']:.3f}", "F1")
        stat(fig, 0.53, 0.7, f"{m['recall']:.0%}", "отмен найдено (recall)")
        stat(fig, 0.77, 0.7, f"{m['precision']:.0%}", "точность (precision)")
        fig.text(0.05, 0.38, f"Порог вероятности {meta['threshold']:.2f} подобран на validation по F1. "
                 f"Accuracy {m['accuracy']:.3f}.", fontsize=14, color=TEXT_2)
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Кривые и важность признаков")
        image(fig, "roc_pr.png", [0.02, 0.12, 0.55, 0.6])
        image(fig, "feature_importance.png", [0.58, 0.05, 0.4, 0.72])
        pdf.savefig(fig); plt.close(fig)

        fig = slide("Сервис")
        bullets(fig, [
            "FastAPI: страница с формой и API /predict",
            "Streamlit: форма и график вероятности",
            "Docker + docker compose",
            "AWS EC2: один скрипт для запуска",
        ])
        pdf.savefig(fig); plt.close(fig)


def main():
    f = load_facts()
    build_document(f, REPORTS_DIR / "report.pdf")
    build_slides(f, REPORTS_DIR / "slides.pdf")
    print(f"[report] -> {REPORTS_DIR}")


if __name__ == "__main__":
    main()
