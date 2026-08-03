"""Модуль с общими функциями и данными для генерации отчетов"""
from benchmark.experiment_entities import PipelineResultExperiment

# Константа для пустых или отсутствующих значений в таблицах
EMPTY_CELL: str = "-"

# Словарь с метаанными аудиофайлов
AUDIO_METADATA = {
    "speaker001.opus": {
        "clean_id": "spk01",
        "scenario": "1S-M",
        "speakers": 1
    },
    "speaker002.opus": {
        "clean_id": "spk02",
        "scenario": "1S-M",
        "speakers": 1
    },
    "speaker003.opus": {
        "clean_id": "spk03",
        "scenario": "1S-M",
        "speakers": 1
    },
    "speaker004.opus": {
        "clean_id": "spk04",
        "scenario": "1S-M",
        "speakers": 1
    },
    "scenario_recipe_1spk_monologue.opus": {
        "clean_id": "rec01",
        "scenario": "1S-M",
        "speakers": 1
    },
    "scenario_recipe_2spk_dialogue.opus": {
        "clean_id": "rec02",
        "scenario": "2S-LL",
        "speakers": 2
    },
    "scenario_recipe_2spk_long_monologue_short_response.opus": {
        "clean_id": "rec03",
        "scenario": "2S-LS",
        "speakers": 2
    },
    "scenario_recipe_4spk_12dialogue_34short.opus": {
        "clean_id": "rec04",
        "scenario": "4S-2L2S",
        "speakers": 4
    },
    "scenario_recipe_4spk_round_table.opus": {
        "clean_id": "rec05",
        "scenario": "4S-4L",
        "speakers": 4
    },
}

def get_eval_str(pl_res_exp: PipelineResultExperiment, short: bool = False) -> str:
    """Формирует строку с описание режима оценки"""
    eval_str = ""
    if pl_res_exp.pl_config.vad.use_oracle:
        eval_str += "VAD "
    if pl_res_exp.pl_config.asr.use_oracle:
        eval_str += "ASR "
    if pl_res_exp.pl_config.diar_vad.use_oracle:
        eval_str += "DIAR "
    if short:
        if eval_str:
            eval_str = "Orc " + eval_str
        else:
            eval_str = "Sys"
    else:
        if eval_str:
            eval_str = "Oracle " + eval_str
        else:
            eval_str = "System"

    return eval_str

def format_pct(value: float | None) -> str:
    """Безопасное форматирование процентов до 4 знаков после запятой."""
    if value is None:
        return EMPTY_CELL
    # Если метрика в долях (0.1532), переводим в проценты (15.3200%)
    # Если в вашем раннере они уже в диапазоне 0-100, уберите умножение на 100
    val_to_format = value * 100.0 if value <= 1.0 else value
    return f"{val_to_format:.2f}%"


def format_float(value: float | None, suffix: str = "") -> str:
    """Безопасное форматирование вещественных чисел до 4 знаков."""
    if value is None:
        return EMPTY_CELL
    return f"{value:.2f}{suffix}"


def format_int(value: int | None) -> str:
    """Безопасное форматирование целых чисел."""
    if value is None:
        return EMPTY_CELL
    return str(value)
