"""Документ с описанием решения (reports/report.pdf): что сделано и почему так."""
from datetime import date
from pathlib import Path

import matplotlib

from src.config import FIGURES_DIR
from src.evaluate import FEATURE_NAMES_RU
from src.plotting import TEXT, TEXT_2

TITLE = "Прогноз отмены бронирования отеля"
SUBTITLE = "Описание решения и обоснование выбора"


def num(x) -> str:
    return f"{x:,}".replace(",", " ")


def pct(x) -> str:
    return f"{x:.0%}"


def build_document(f: dict, path: Path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(font_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(font_dir / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", str(font_dir / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique")

    ink, ink2, rule = colors.HexColor(TEXT), colors.HexColor(TEXT_2), colors.HexColor("#e4e3df")
    why_bg = colors.HexColor("#eef4fc")
    body = ParagraphStyle("body", fontName="DejaVu", fontSize=10, leading=14.5, textColor=ink, spaceAfter=6)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, textColor=ink2, spaceAfter=0)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11.5, spaceAfter=0)
    caption = ParagraphStyle("caption", parent=small, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
    h1 = ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=15, leading=19, textColor=ink, spaceBefore=10, spaceAfter=8)
    h2 = ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=ink, spaceBefore=8, spaceAfter=4)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
    why_style = ParagraphStyle("why", parent=body, spaceAfter=0)
    code = ParagraphStyle("code", fontName="DejaVuMono", fontSize=8, leading=10.5, textColor=ink, leftIndent=8)

    m, meta, cmp_ = f["metrics"], f["meta"], f["comparison"]
    width = A4[0] - 4 * cm
    mono = lambda t: f"<font name='DejaVuMono'>{t}</font>"  # noqa: E731

    def P(text, style=body):
        return Paragraph(text, style)

    def bullets(items):
        return [Paragraph(t, bullet, bulletText="•") for t in items]

    def why(text):
        # выделенный блок «Почему так»
        t = Table([[Paragraph(f"<b>Почему так.</b> {text}", why_style)]], colWidths=[width])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), why_bg), ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        return [Spacer(1, 2), t, Spacer(1, 8)]

    def figure(name, text, w=0.8):
        p = FIGURES_DIR / name
        if not p.exists():
            return []
        img = Image(str(p))
        img.drawHeight = width * w * img.imageHeight / img.imageWidth
        img.drawWidth = width * w
        return [KeepTogether([img, P(text, caption)])]

    def table(rows, widths, align_right=()):
        t = Table([[Paragraph(str(c), cell) for c in r] for r in rows], colWidths=widths, hAlign="LEFT", repeatRows=1)
        style = [
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, rule), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ink2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        t.setStyle(TableStyle(style))
        return t

    # --- титул
    s = [Spacer(1, 6.5 * cm),
         P(TITLE, ParagraphStyle("t", parent=h1, fontSize=22, leading=28, alignment=TA_CENTER)),
         P(SUBTITLE, ParagraphStyle("st", parent=body, fontSize=12, alignment=TA_CENTER, textColor=ink2)),
         Spacer(1, 1 * cm),
         P(f"Gradient Boosting · ROC-AUC на test {m['ROC_AUC']:.2f} · находит {pct(m['recall'])} отмен",
           ParagraphStyle("k", parent=body, alignment=TA_CENTER)),
         Spacer(1, 10 * cm),
         P("Авагян Элен, DS<br/>" + date.today().strftime("%d.%m.%Y"),
           ParagraphStyle("d", parent=small, alignment=TA_CENTER)),
         PageBreak()]

    # --- 1
    s += [P("Коротко", h1)] + bullets([
        "<b>Задача:</b> по данным бронирования предсказать, отменит ли гость бронь (бинарная классификация).",
        f"<b>Данные:</b> {num(f['raw_rows'])} реальных бронирований двух отелей в Португалии, 2015–2017.",
        f"<b>Очистка:</b> после удаления дубликатов, мусора и столбцов с утечкой осталось {num(f['clean_rows'])} строк.",
        f"<b>Модель:</b> Gradient Boosting, порог вероятности {meta['threshold']:.2f}.",
        f"<b>Результат на test:</b> ROC-AUC {m['ROC_AUC']:.3f}, F1 {m['F1']:.2f}, recall {pct(m['recall'])}, "
        f"precision {pct(m['precision'])}.",
        "<b>Сервис:</b> сайт на FastAPI, интерфейс на Streamlit, Docker, инструкция для AWS EC2.",
    ])

    s += [P("1. Задача", h1),
          P("Когда гость отменяет бронь, номер простаивает: продать его в последний момент сложно. Если заранее "
            "знать, какие брони скорее всего отменят, отель может разрешить овербукинг на эти даты, попросить "
            "депозит или напомнить гостю о поездке."),
          P("Модель получает данные, известные в момент бронирования, и выдаёт вероятность отмены. По порогу "
            "вероятность превращается в ответ «отменят / не отменят»."),
          *why("Тема выбрана вне списка готовых проектов курса. У неё понятная практическая польза и это "
               "классификация, поэтому можно честно применить метрики precision, recall и F1, которые требуются "
               "в задании. Датасет при этом достаточно грязный, чтобы этап очистки был содержательным.")]

    # --- 2
    s += [P("2. Данные", h1),
          P(f"Hotel Booking Demand (Antonio, Almeida, Nunes, журнал Data in Brief, 2019): {num(f['raw_rows'])} "
            f"бронирований городского и курортного отеля в Португалии с июля 2015 по август 2017, {f['raw_cols']} "
            f"столбца. Скрипт {mono('src/collect.py')} скачивает файл из репозитория TidyTuesday на GitHub (ссылка "
            f"закреплена на конкретный коммит), сверяет SHA-256 и кладёт его в {mono('data/raw/')}. Эта папка дальше не меняется."),
          table([
              ["Группа", "Столбцы"],
              ["Бронь", "hotel, lead_time (дней от брони до заезда), дата заезда, ночей в будни и выходные"],
              ["Гости", "adults, children, babies, country, is_repeated_guest, previous_cancellations"],
              ["Продажа", "market_segment, distribution_channel, agent, company, customer_type, deposit_type"],
              ["Номер и услуги", "reserved_room_type, meal, adr (цена за ночь, €), парковка, особые пожелания"],
              ["Ответ", "is_canceled (1 — отменили)"],
              ["После заезда", "reservation_status и его дата, assigned_room_type, booking_changes, days_in_waiting_list"],
          ], [3.2 * cm, width - 3.2 * cm]),
          Spacer(1, 6),
          *why("Данные реальные и опубликованы в научной статье: результаты можно сравнить с другими работами. "
               "Объём в 60 раз больше требуемого минимума в 2000 строк. Датасет открытый и скачивается без "
               "регистрации, поэтому весь проект воспроизводится одной командой.")]

    # --- 3
    s += [PageBreak(), P("3. Очистка данных", h1),
          P(f"Код в {mono('src/preprocess.py')}. Каждое изменение ниже — с причиной."),
          table([
              ["Проблема", "Решение", "Почему"],
              [f"{num(f['dups'])} полных дубликатов", "удалили",
               "иначе одна и та же бронь окажется и в train, и в test, и оценка будет завышена"],
              ["Столбцы, известные только после заезда", "удалили", "утечка ответа, подробно в разделе 4"],
              ["meal: «Undefined» и «SC»", "объединили в SC",
               "по описанию датасета оба значения означают «без питания»"],
              ["Китай: коды CHN и CN", "привели к CHN", "одна страна не должна быть двумя категориями"],
              ["177 стран, многие по 1–2 брони", "< 100 броней → OTHER",
               "по паре примеров модель ничему не научится, а лишние столбцы после one-hot только шумят"],
              ["children: 4 пропуска", "заменили на 0", "пропусков ничтожно мало, 0 — самое частое значение"],
              ["agent, company: номера, 14% и 94% пусто", "признаки «через агента», «от компании»",
               "сам номер агента ничего не значит как число; важен только факт"],
              ["Дата заезда в трёх столбцах, месяц словом", "собрали дату → месяц и день недели",
               "сезонность и выходные влияют на поездки; год не берём — модель должна работать и в будущем"],
              ["Брони без гостей или без ночей", "удалили", "это не настоящие брони"],
              ["Цена −6.38 € и 5400 € за ночь", "оставили 0–1000 €", "явные ошибки ввода"],
          ], [4.3 * cm, 3.6 * cm, width - 7.9 * cm]),
          Spacer(1, 6),
          P(f"После очистки {num(f['clean_rows'])} бронирований, пропусков нет, отменено {f['cancel_rate']:.1%}. "
            f"В сырых данных отмен 37% — разница из-за дубликатов, среди которых отмен больше."),
          P("Разбиение", h2),
          P(f"Train / validation / test = 70 / 15 / 15 % ({num(f['n_train'])} / {num(f['n_val'])} / "
            f"{num(f['n_test'])}), со стратификацией по ответу — доля отмен одинаковая во всех трёх частях."),
          *why("На train модель учится, на validation выбираем модель и порог, на test считаем итог один раз. "
               "Если выбирать модель по test, итоговая оценка будет оптимистичной. Стратификация нужна, потому что "
               "классы несбалансированы (28 / 72) и случайное разбиение могло бы сдвинуть долю отмен.")]

    # --- 4
    s += [P("4. Утечка данных", h1),
          P(f"Столбец {mono('reservation_status')} — это по сути сам ответ:"),
          table([
              ["reservation_status", "не отменена", "отменена"],
              ["Check-Out (заселился)", "75 166", "0"],
              ["Canceled", "0", "43 017"],
              ["No-Show (не приехал)", "0", "1 207"],
          ], [5 * cm, 3 * cm, 3 * cm]),
          Spacer(1, 6),
          P("С ним модель показала бы почти 100% точности, но в реальности была бы бесполезна: в момент брони "
            "статуса ещё нет. По той же логике удалены дата статуса, выданный номер (assigned_room_type), число "
            "изменений брони и дни в листе ожидания — всё это становится известно позже."),
          *why("Правило простое: модель видит только то, что известно в момент, когда нужен прогноз. Это "
               "частая ошибка в проектах на этом датасете.")]

    # --- 5
    s += [PageBreak(), P("5. Разведочный анализ", h1),
          P(f"Ноутбук {mono('notebooks/01_eda.ipynb')}.")]
    s += figure("eda_lead_time.png", "Рис. 1. Доля отмен в зависимости от срока между бронированием и заездом", 0.78)
    s += figure("eda_categories.png", "Рис. 2. Доля отмен по категориям", 1.0)
    s += bullets([
        "Срок до заезда — самый понятный фактор: за неделю отменяют 8% броней, за полгода и больше — около 40%.",
        "Городской отель отменяют чаще курортного (30% против 24%).",
        "Чем больше особых пожеланий, тем реже отмена: без пожеланий 34%, с тремя — 17%. Гость, который "
        "просит что-то заранее, действительно собирается приехать.",
        "Невозвратный депозит — 95% отмен. Выглядит нелогично; в работах по этому датасету это объясняют "
        "групповыми бронями турагентств. Признак оставили: он известен при бронировании.",
        "Брони с парковкой не отменяют ни разу (0 из 7 289). Это подозрительно, см. раздел 11.",
        "Классы несбалансированы: 28% отмен. Модель, которая всегда отвечает «не отменят», даёт accuracy 72%, "
        "поэтому accuracy не может быть главной метрикой.",
    ])

    # --- 6
    s += [PageBreak(), P("6. Признаки и подготовка", h1),
          P(f"Модель получает {len(meta['features'])} признаков: 8 категориальных (отель, питание, страна, сегмент рынка, "
            "канал продаж, тип номера, депозит, тип клиента) и 16 числовых (срок до заезда, месяц и день недели "
            "заезда, ночи, гости, история гостя, цена, парковка, пожелания, агент, компания)."),
          P(f"Категории кодируются one-hot, числа стандартизируются. После этого получается {f['n_encoded']} столбцов. "
            f"Кодирование и модель объединены в один {mono('sklearn Pipeline')} и сохраняются одним файлом "
            f"{mono('models/model.joblib')}."),
          *why("One-hot — потому что у категорий нет порядка (Португалия не «больше» Франции). Стандартизация нужна "
               "логистической регрессии и KNN, для деревьев она безвредна, поэтому подготовка одна для всех моделей "
               "и сравнение честное. Pipeline гарантирует, что в API данные готовятся ровно так же, как при обучении, "
               "и что статистики масштабирования считаются только по train.")]

    # --- 7
    s += [P("7. Выбор модели", h1),
          P("Сравнили шесть алгоритмов из курса — от простых к сложным — с параметрами по умолчанию, затем для "
            "двух лучших подобрали параметры через RandomizedSearchCV (3-fold кросс-валидация на train).")]
    rows = [["Модель", "ROC-AUC val", "ROC-AUC train", "F1 (0.5)", "Precision", "Recall"]]
    for _, r in cmp_.sort_values("ROC_AUC", ascending=False).iterrows():
        rows.append([r["model"], f"{r['ROC_AUC']:.3f}", f"{r['train_ROC_AUC']:.3f}", f"{r['F1']:.3f}",
                     f"{r['precision']:.3f}", f"{r['recall']:.3f}"])
    s += [table(rows, [5.2 * cm, 2.3 * cm, 2.3 * cm, 2 * cm, 2 * cm, width - 13.8 * cm]), Spacer(1, 8)]
    s += figure("model_comparison.png", "Рис. 3. ROC-AUC моделей на validation", 0.72)
    params = ", ".join(f"{k} = {round(v, 3) if isinstance(v, float) else v}" for k, v in meta["params"].items())
    s += [P(f"<b>Выбран Gradient Boosting</b> (HistGradientBoostingClassifier): {params}, early stopping."),
          *why("Модель выбирали по ROC-AUC на validation: эта метрика не зависит от порога и подходит для "
               "несбалансированных классов. Деревья выигрывают у линейной модели, потому что зависимости "
               "нелинейные и признаки взаимодействуют (например, срок брони по-разному влияет в разных сегментах). "
               "Бустинг и лес после подбора почти равны (0.899 и 0.896), поэтому решили практические причины: "
               "бустинг меньше переобучается (ROC-AUC на train 0.955 против 0.991 у леса) и его файл весит 2.7 МБ "
               "вместо ~40 МБ — это важно для Docker-образа и GitHub. Перебор параметров случайный, а не полный: "
               "при том же времени он покрывает пространство параметров лучше сетки. Три фолда вместо пяти — "
               "ради времени: данных много, и оценка и так стабильная.")]

    # --- 8
    s += [P("8. Выбор порога", h1),
          P("Модель выдаёт вероятность, а ответ «отменят» получается сравнением с порогом. По умолчанию это 0.5, "
            "но при 28% отмен модель с таким порогом осторожничает и пропускает каждую третью отмену. Порог подобран "
            f"на validation так, чтобы F1 был максимальным: <b>{meta['threshold']:.2f}</b>.")]
    a5 = m["at_0.5"]
    s += [table([
        ["На test", "Порог 0.5", f"Порог {meta['threshold']:.2f}"],
        ["Recall (доля найденных отмен)", pct(a5["recall"]), pct(m["recall"])],
        ["Precision (доля верных тревог)", pct(a5["precision"]), pct(m["precision"])],
        ["F1", f"{a5['F1']:.3f}", f"{m['F1']:.3f}"],
        ["Accuracy", f"{a5['accuracy']:.3f}", f"{m['accuracy']:.3f}"],
    ], [6 * cm, 3 * cm, 3 * cm]), Spacer(1, 8)]
    s += figure("threshold.png", "Рис. 4. Precision, recall и F1 в зависимости от порога (test)", 0.56)
    s += why("Для отеля пропустить отмену дороже, чем лишний раз перестраховаться: пустой номер — это потерянная "
             "выручка, а ложная тревога стоит максимум письма гостю. Поэтому нам важнее recall, но совсем "
             "пожертвовать precision тоже нельзя. F1 балансирует обе метрики. Accuracy при этом немного падает — "
             "это ожидаемо и не страшно. Порог подбирался на validation, а не на test, чтобы итоговая оценка "
             "осталась честной.")

    # --- 9
    cm_ = m["confusion_matrix"]
    s += [PageBreak(), P("9. Результаты на test", h1),
          P(f"Test — {num(m['n_test'])} бронирований, которые не участвовали ни в обучении, ни в выборе модели и порога."),
          table([
              ["Метрика", "Значение", "Что значит"],
              ["ROC-AUC", f"{m['ROC_AUC']:.3f}",
               "в 90% случаев отменённая бронь получает более высокую вероятность, чем неотменённая"],
              ["PR-AUC", f"{m['PR_AUC']:.3f}", "качество по классу «отмена»; у случайной модели было бы 0.28"],
              ["Recall", f"{m['recall']:.3f}", "доля найденных отмен"],
              ["Precision", f"{m['precision']:.3f}", "доля броней с прогнозом «отменят», которые правда отменили"],
              ["F1", f"{m['F1']:.3f}", "баланс precision и recall"],
              ["Accuracy", f"{m['accuracy']:.3f}", "доля верных ответов (для сравнения: «всегда нет» = 0.72)"],
              ["ROC-AUC на train", f"{m['train_ROC_AUC']:.3f}", "разница с test небольшая — сильного переобучения нет"],
          ], [3.4 * cm, 2.2 * cm, width - 5.6 * cm]),
          Spacer(1, 8)]
    s += figure("roc_pr.png", "Рис. 5. ROC-кривая и Precision-Recall кривая", 0.92)
    s += [KeepTogether(figure("confusion.png", "Рис. 6. Матрица ошибок", 0.42) + [
        P(f"Из {num(cm_[1][0] + cm_[1][1])} отмен модель нашла {num(cm_[1][1])} и пропустила {num(cm_[1][0])}. "
          f"Ложных тревог — {num(cm_[0][1])} из {num(cm_[0][0] + cm_[0][1])} неотменённых броней.")])]
    top = list(m["permutation_importance"].items())[:6]
    s += figure("feature_importance.png", "Рис. 7. Важность признаков (permutation importance)", 0.62)
    s += [P("Важнее всего для модели: " + ", ".join(f"{FEATURE_NAMES_RU.get(k, k).lower()} ({v:.3f})" for k, v in top)
            + ". Это совпадает с выводами EDA."),
          *why("Важность считали перестановками (permutation importance) на test: перемешиваем один признак и "
               "смотрим, насколько упал ROC-AUC. В отличие от встроенной важности деревьев, этот способ работает "
               "для любой модели и считается по исходным признакам, а не по 84 столбцам после one-hot.")]

    # --- 10
    s += [PageBreak(), P("10. Сервис и деплой", h1)] + bullets([
        f"<b>FastAPI</b> ({mono('app/api.py')}): страница с формой на «/», {mono('POST /predict')} и "
        f"{mono('/predict/batch')}, список значений для формы {mono('GET /options')}, проверка {mono('GET /health')}, "
        f"документация на {mono('/docs')}. Входные данные проверяет Pydantic: например, бронь без гостей вернёт ошибку 422.",
        f"<b>Ответ API:</b> вероятность отмены, решение по порогу и уровень риска (низкий &lt; 30%, средний до 60%, высокий).",
        f"<b>Streamlit</b> ({mono('app/ui.py')}): та же форма и график «вероятность отмены от срока брони».",
        f"<b>Docker:</b> один образ на python:3.11-slim с непривилегированным пользователем и healthcheck; "
        f"{mono('docker compose')} поднимает API (порт 8000) и Streamlit (8501).",
        f"<b>AWS:</b> {mono('deploy/AWS_DEPLOY.md')} — сервер EC2 (Ubuntu, t3.small), скрипт {mono('ec2_setup.sh')} "
        f"ставит Docker и запускает сервис на 80 порту.",
        f"<b>Тесты</b> ({mono('pytest')}, 12 шт.): очистка данных и все эндпоинты, включая проверки логики — "
        "бронь за год рискованнее брони за неделю, пожелания и парковка снижают риск.",
    ])
    s += why("FastAPI — современный и быстрый фреймворк, который сам генерирует документацию и проверяет ввод. "
             "Streamlit позволяет сделать интерактивный интерфейс без отдельного фронтенда. Docker нужен, чтобы на "
             "сервере всё работало так же, как на ноутбуке: те же версии Python и библиотек. EC2 — самый простой "
             "вариант в AWS: обычный сервер, один скрипт, без настройки управляемых сервисов.")
    s += [P("Пример запроса", h2),
          P('curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" '
            '-d \'{"hotel":"City Hotel","arrival_date":"2026-07-15","lead_time":60,"adr":100}\'', code),
          Spacer(1, 4),
          P('{"probability": 0.63, "will_cancel": true, "risk": "высокий", "threshold": 0.318}', code)]

    # --- 11
    s += [P("11. Ограничения и что дальше", h1)] + bullets([
        "<b>Данные старые и узкие:</b> два отеля в Португалии, 2015–2017 годы. Для другого отеля модель нужно "
        "переобучить на его данных.",
        "<b>Парковка — возможная утечка.</b> Брони с парковкой не отменяют ни разу, и модель считает этот признак "
        "одним из важных. Возможно, поле заполняют уже при заезде. Следующий шаг — обучить модель без него и "
        "сравнить качество.",
        "<b>Невозвратный депозит</b> с 95% отмен — особенность данных, которую в реальном отеле нужно проверить.",
        "<b>Вероятности не калиброваны:</b> 0.6 у бустинга не обязательно значит «60 из 100». Можно добавить "
        "калибровку (CalibratedClassifierCV), если отелю нужны точные вероятности.",
        "<b>Другие модели:</b> CatBoost или LightGBM с нативной обработкой категорий могут дать немного больше.",
    ])

    s += [P("Приложение. Как запустить", h2),
          P("pip install -r requirements-dev.txt<br/>"
            "python run_pipeline.py&nbsp;&nbsp;&nbsp;&nbsp;# данные → очистка → обучение → оценка, ~10 минут<br/>"
            "uvicorn app.api:app --port 8000&nbsp;&nbsp;&nbsp;&nbsp;# сайт<br/>"
            "streamlit run app/ui.py&nbsp;&nbsp;&nbsp;&nbsp;# интерфейс<br/>"
            "docker compose up -d --build&nbsp;&nbsp;&nbsp;&nbsp;# всё в Docker<br/>"
            "pytest&nbsp;&nbsp;&nbsp;&nbsp;# тесты", code)]

    def on_page(canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(ink2)
        canvas.drawString(2 * cm, 1.2 * cm, TITLE)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=TITLE, author="Авагян Элен")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
