"""Русские подписи для значений из датасета."""

LABELS = {
    "hotel": {"City Hotel": "Городской отель", "Resort Hotel": "Курортный отель"},
    "meal": {"BB": "Завтрак", "HB": "Полупансион", "FB": "Полный пансион", "SC": "Без питания"},
    "market_segment": {
        "Online TA": "Онлайн-агентство", "Offline TA/TO": "Офлайн-агентство", "Groups": "Группа",
        "Direct": "Напрямую", "Corporate": "Корпоративный", "Complementary": "Бесплатно", "Aviation": "Авиакомпания",
    },
    "distribution_channel": {"TA/TO": "Турагентство", "Direct": "Напрямую", "Corporate": "Корпоративный", "GDS": "GDS"},
    "deposit_type": {"No Deposit": "Без депозита", "Non Refund": "Невозвратный", "Refundable": "Возвратный"},
    "customer_type": {
        "Transient": "Обычный", "Transient-Party": "Связан с другой бронью", "Contract": "По договору", "Group": "Группа",
    },
    "country": {
        "PRT": "Португалия", "GBR": "Великобритания", "FRA": "Франция", "ESP": "Испания", "DEU": "Германия",
        "ITA": "Италия", "IRL": "Ирландия", "BEL": "Бельгия", "BRA": "Бразилия", "NLD": "Нидерланды", "USA": "США",
        "CHE": "Швейцария", "CHN": "Китай", "AUT": "Австрия", "SWE": "Швеция", "POL": "Польша", "RUS": "Россия",
        "NOR": "Норвегия", "ROU": "Румыния", "FIN": "Финляндия", "ISR": "Израиль", "DNK": "Дания", "AUS": "Австралия",
        "AGO": "Ангола", "LUX": "Люксембург", "MAR": "Марокко", "TUR": "Турция", "ARG": "Аргентина", "HUN": "Венгрия",
        "JPN": "Япония", "IND": "Индия", "CZE": "Чехия", "KOR": "Южная Корея", "GRC": "Греция", "OTHER": "Другая",
    },
    "reserved_room_type": {},
}


def label(field: str, value: str) -> str:
    return LABELS.get(field, {}).get(value, value)
