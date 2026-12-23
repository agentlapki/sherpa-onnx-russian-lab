"""Модуль для общих утилит"""
import re
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from config import DEFAULT_OUTPUT_DIR, BASE_DIR, pl_conf

def get_output_dir() -> Path:
    """Определяет путь к папке для хранения файлов с распознанным текстом"""
    raw_val = pl_conf.runtime.output_dir or DEFAULT_OUTPUT_DIR
    return (BASE_DIR / raw_val).resolve()

def format_timestamp(seconds: float) -> str:
    """Красивый таймкод  HH:MM:SS.mmm"""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000.0))
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def parse_time_spec(value: str) -> float:
    """
    Парсит время в формате [HH:]MM:SS[.mmm] и возвращает секунды (float).

    Допустимые формы:
    - SS
    - MM:SS
    - HH:MM:SS
    - С опциональными миллисекундами: .mmm (1-3 цифры)
    """
    text = value.strip()
    if not text:
        raise ValueError("Пустое значение времени")

    m = re.fullmatch(r"(?:(?:(\d+):)?(\d{1,2}):)?(\d{1,2})(?:\.(\d{1,3}))?", text)
    if not m:
        raise ValueError(
            f"Некорректный формат времени '{value}'. Ожидается [HH:]MM:SS[.mmm] (например 23:45, 01:23:45.678)"
        )

    hours_str, minutes_str, seconds_str, ms_str = m.groups()
    # Форма SS (без двоеточий) допустима? По задаче примеры с минутами/часами; оставим гибко.
    # Если указан только SS (hours None, minutes None), трактуем как секунды.
    if hours_str is None and minutes_str is None:
        hours = 0
        minutes = 0
        seconds = int(seconds_str)
    elif hours_str is None:
        hours = 0
        minutes = int(minutes_str)
        seconds = int(seconds_str)
    else:
        hours = int(hours_str)
        minutes = int(minutes_str)
        seconds = int(seconds_str)

    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Некорректное время '{value}': минуты/секунды должны быть < 60")

    millis = int((ms_str or "0").ljust(3, "0"))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def format_time_for_filename(seconds: float | None) -> str:
    """
    Форматирует секунды в имя файла: HHMMSS_mmm.
    Часы/миллисекунды опциональны на входе, но в имени всегда присутствуют.
    """
    if seconds is None:
        return ""
    if seconds < 0:
        raise ValueError("Время не может быть отрицательным")
    ms_total = int(round(seconds * 1000.0))
    s_total, ms = divmod(ms_total, 1000)
    m_total, s = divmod(s_total, 60)
    h, m = divmod(m_total, 60)
    return f"{h:02d}{m:02d}{s:02d}_{ms:03d}"


def make_output_filename(audio_name: str, start_sec: float | None, end_sec: float | None) -> str:
    """Формирует имя файла результата с учетом диапазона распознавания."""
    base = Path(audio_name).name
    if start_sec is None and end_sec is None:
        return f"{base}.txt"
    from_part = format_time_for_filename(start_sec) if start_sec is not None else ""
    to_part = format_time_for_filename(end_sec) if end_sec is not None else ""
    if start_sec is not None and end_sec is None:
        suffix = f"-{from_part}"
    elif start_sec is not None and end_sec is not None:
        suffix = f"-{from_part}-{to_part}"
    else:
        suffix = f"--{to_part}"
    return f"{base}{suffix}.txt"

def get_package_version(package_name: str) -> str | None:
    """
    Функция возвращает версию пакета по его имени, без его импорта.
    Если пакет не найден, возвращается None
    """
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None
