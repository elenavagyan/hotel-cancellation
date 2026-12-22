# Прогноз отмены бронирования отеля

Курсовой проект по Data Science. Автор: Авагян Элен, DS.

Модель по данным брони (срок до заезда, страна, тип депозита, цена и т.д.) предсказывает, отменит ли гость бронирование.

- Данные: Hotel Booking Demand, 119 390 бронирований двух отелей в Португалии (2015–2017)
- Задача: бинарная классификация
- Модель: Gradient Boosting
- Результат на тесте: ROC-AUC = 0.90, F1 = 0.71

## Структура

```
hotel-cancellation/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── run_pipeline.py
├── data/
│   ├── raw/            # исходные данные, не редактируются
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_training.ipynb
│   └── 03_evaluation.ipynb
├── src/
│   ├── collect.py      # скачивание данных
│   ├── preprocess.py   # очистка
│   ├── train.py        # обучение
│   ├── evaluate.py     # оценка
│   └── report.py       # генерация pdf
├── models/
│   └── model.joblib
├── app/
│   ├── api.py          # FastAPI
│   └── ui.py           # Streamlit
├── deploy/             # деплой на AWS
├── tests/
└── reports/
    ├── report.pdf
    ├── slides.pdf
    └── presentation.pptx
```

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

Модель уже обучена, можно сразу запускать:

```bash
uvicorn app.api:app --port 8000
streamlit run app/ui.py
```

Сайт откроется на http://localhost:8000, Streamlit на http://localhost:8501.

Пересобрать всё заново (около 10 минут):

```bash
python run_pipeline.py
```

Тесты: `pytest`

## Docker

```bash
docker compose up -d --build
```

## Деплой

Инструкция в [deploy/AWS_DEPLOY.md](deploy/AWS_DEPLOY.md).

## Что сделано

**Сбор данных.** Датасет скачивается скриптом `src/collect.py` и сохраняется в `data/raw/`.

**Очистка.**
- удалены 31 994 дубликата
- удалены столбцы, которые известны только после заезда или отмены (`reservation_status`, `assigned_room_type`, `booking_changes` и др.) — иначе модель подглядывает в ответ
- `meal`: Undefined и SC — одно и то же, объединены
- Китай был записан как CHN и CN — объединены
- редкие страны (меньше 100 броней) → OTHER
- пропуски в `children` → 0, `agent` и `company` → признаки «через агента» / «от компании»
- дата заезда собрана из трёх столбцов, взяты месяц и день недели
- удалены брони без гостей, без ночей и с нереальной ценой (−6 € и 5400 €)

После очистки осталось 86 632 бронирования, из них отменено 27.7%. Разбиение train/val/test = 70/15/15.

**Модели.** Сравнение на validation:

| Модель | ROC-AUC | F1 |
|---|---|---|
| Gradient Boosting (после подбора параметров) | 0.899 | 0.680 |
| Random Forest (после подбора) | 0.896 | 0.676 |
| Random Forest | 0.895 | 0.662 |
| Gradient Boosting | 0.894 | 0.666 |
| Decision Tree | 0.865 | 0.633 |
| KNN | 0.841 | 0.587 |
| Logistic Regression | 0.834 | 0.551 |
| Naive Bayes | 0.741 | 0.509 |

F1 в таблице при пороге 0.5. Отмен меньше, чем обычных броней, поэтому порог подобран на validation по максимуму F1 — получилось 0.32.

**Оценка на тесте:**

| Метрика | Значение |
|---|---|
| ROC-AUC | 0.900 |
| Accuracy | 0.818 |
| Precision | 0.634 |
| Recall | 0.808 |
| F1 | 0.710 |

То есть модель находит 81% отмен, и из броней, которые она пометила как «отменят», отменяют 63%.

Больше всего на прогноз влияют сегмент рынка, страна, срок до заезда, парковка и цена.

**Сайт.** FastAPI отдаёт страницу с формой и API (`/predict`, документация на `/docs`). Есть ещё интерфейс на Streamlit. Всё упаковано в Docker.

## Пример запроса

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"hotel\":\"City Hotel\",\"arrival_date\":\"2026-07-15\",\"lead_time\":60,\"adr\":100}"
```

Остальные поля необязательные. Ответ: вероятность отмены, решение (отменят / нет) и уровень риска.

## Источник данных

Antonio, N., Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41–49. DOI: [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). Файл берётся из репозитория [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).
