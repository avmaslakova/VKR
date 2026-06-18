import re
from typing import Dict, List


class ValidationError(Exception):
    pass


def validate_text(text: str) -> None:
    """
    Проверка пользовательского текста.
    """

    if text is None:
        raise ValidationError("Текст отсутствует.")

    text = text.strip()

    if len(text) == 0:
        raise ValidationError("Введите текст публикации.")

    if len(text) < 10:
        raise ValidationError(
            "Текст слишком короткий (минимум 10 символов)."
        )

    # Проверка на русский язык
    russian_chars = re.findall(r"[а-яА-ЯёЁ]", text)

    if len(russian_chars) < 3:
        raise ValidationError(
            "Сервис поддерживает только русский язык."
        )

    # Только ссылки
    if re.fullmatch(r"(https?://\S+\s*)+", text):
        raise ValidationError(
            "Текст не должен состоять только из ссылок."
        )

    # Только emoji / спецсимволы
    alnum_chars = re.findall(r"\w", text)

    if len(alnum_chars) < 3:
        raise ValidationError(
            "Текст содержит недостаточно информативного содержимого."
        )


def validate_metadata(meta: Dict) -> None:
    """
    Проверка метаданных публикации.
    """

    required_fields = [
        "hour",
        "members_count_log",
        "activity"
    ]

    for field in required_fields:
        if field not in meta:
            raise ValidationError(
                f"Отсутствует обязательное поле: {field}"
            )

    hour = meta["hour"]

    if not (0 <= hour <= 23):
        raise ValidationError(
            "Час публикации должен быть в диапазоне [0; 23]."
        )

    members = meta["members_count_log"]

    if members < 0:
        raise ValidationError(
            "Количество подписчиков не может быть отрицательным."
        )

    activity = str(meta["activity"]).strip()

    if len(activity) == 0:
        raise ValidationError(
            "Не выбран тип активности сообщества."
        )