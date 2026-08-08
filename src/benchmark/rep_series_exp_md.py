"""Модуль генерирует отчет в Markdown для серии экспериментов"""
# Запуск: PYTHONPATH=src python src/benchmark/rep_series_exp_md.py
from dataclasses import dataclass, asdict
from typing import Any
import os
from pathlib import Path
from config import PipelineConfig
from benchmark.experiment_entities import (
    PipelineResultExperiment,
    MetricExpWER,
    MetricExpDER
)
from benchmark.experiment_storage import (
    EXP_SINGLE_RUNS_BASE_DIR,
    EXP_REPORTS_BASE_DIR,
    EXP_SERIES_REPORT_FILE_NAME,
    load_plres_exp_from_yaml,
    load_metrics_der_from_yaml,
    load_metrics_wer_from_yaml,
)
from benchmark.rep_utils import (
    AUDIO_METADATA,
    # EMPTY_CELL,
    get_eval_str,
    # format_pct
)

@dataclass
class ExperimentResult:
    """Хранилище данных одного эксперимента."""
    exp_id: str
    pl_res_exp: PipelineResultExperiment
    wer: MetricExpWER | None
    der: MetricExpDER | None

def get_dict_diff(
    base_dict: dict[str, Any],
    exp_dict: dict[str, Any],
    path: str = ""
) -> dict[str, Any]:
    """Рекурсивно находит отличия exp_dict от base_dict.
    Возвращает плоский словарь вида: {'путь.к.полю': (базовое_знач, новое_знач)}
    """
    diff = {}
    for key, exp_val in exp_dict.items():
        base_val = base_dict.get(key)
        current_path = f"{path}.{key}" if path else key

        # Если это вложенный словарь — спускаемся глубже
        if isinstance(exp_val, dict) and isinstance(base_val, dict):
            nested_diff = get_dict_diff(base_val, exp_val, current_path)
            diff.update(nested_diff)
        # Если значения отличаются — фиксируем разницу
        elif exp_val != base_val:
            diff[current_path] = (base_val, exp_val)

    return diff

def get_pl_conf_diff(base_pl_conf: PipelineConfig, exp_pl_conf: PipelineConfig) -> dict[str, Any]:
    """Определяет и возвращает в виде словаря разницу между конфигурациями"""
    base_dict = asdict(base_pl_conf)
    exp_dict = asdict(exp_pl_conf)

    return get_dict_diff(base_dict=base_dict, exp_dict=exp_dict)

def generate_series_markdown_report(
    exp_id_list: list[str] | None = None,
    base_pl_conf: PipelineConfig | None = None
) -> None:
    """Генерирует отчет по результатам эксперимента в формате Markdown."""
    # Если не указан список ИД экспериментов, то берем все из папки EXP_SINGLE_RUNS_BASE_DIR
    if exp_id_list is None:
        exp_id_list = [entry.name for entry in EXP_SINGLE_RUNS_BASE_DIR.iterdir() if entry.is_dir()]
    exp_id_list = sorted(exp_id_list, key=lambda x: x)

    # Загружаем данные по экспериментам из списка
    exp_res_list: list[ExperimentResult] = []
    for exp_id in exp_id_list:
        # Проверяем наличие сохраненного результата эксперимента для отладки расчетов метрик
        runs_dir_path = EXP_SINGLE_RUNS_BASE_DIR / exp_id
        print(f"Начинаем загрузку данных для эксперимента: {exp_id}")
        if not runs_dir_path.exists():
            # Сохраненных результатов нет
            raise ValueError(f"Не найдены результаты эксперимента: {exp_id}")
        # Сохраненные результаты есть
        pl_res_exp = load_plres_exp_from_yaml(exp_id = exp_id)
        metric_wer = load_metrics_wer_from_yaml(exp_id = exp_id)
        metric_der = load_metrics_der_from_yaml(exp_id = exp_id)
        print(f"Загружены результаты эксперимента: {exp_id}")
        if pl_res_exp is None:
            raise ValueError(f"Не найдены результаты эксперимента: {exp_id}")
        # Если не указан базовый конфиг пайплайна, то берем конфиг из первого эксперимента
        if base_pl_conf is None:
            base_pl_conf = pl_res_exp.pl_config
        # Добавляем результаты в список
        exp_res_list.append(
            ExperimentResult(
                exp_id=exp_id,
                pl_res_exp=pl_res_exp,
                wer=metric_wer,
                der=metric_der
            )
        )

    # Сборка тела Markdown
    md: list[str] = []
    md.append("# Отчет по группе экспериментов")
    md.append("## Список экспериментов отчета")
    md.append("| Код | Полный ID экперимента |")
    md.append("|:---|:---|")
    for idx, exp_res in enumerate(exp_res_list):
        md.append(f"| E{idx} | {exp_res.exp_id} |")

    md.append("## Краткая сводка")
    md.append("| Код | Режим | Время обраб. | Время аудио | WER | CER | DER | SMR |")
    md.append("|:---|:---|---:|---:|---:|---:|---:|---:|")
    for idx, exp_res in enumerate(exp_res_list):
        md.append(
            f"| E{idx} "
            f"| {get_eval_str(pl_res_exp=exp_res.pl_res_exp, short=True)} "
            f"| {exp_res.pl_res_exp.proc_time:.1f} "
            f"| {exp_res.pl_res_exp.audio_time:.1f} "
            f"| {(exp_res.wer.wer_exp.wer * 100):.2f} "
            f"| {(exp_res.wer.cer_exp.cer * 100):.2f} "
            f"| {(exp_res.der.der * 100):.2f} "
            f"| {(exp_res.der.smr * 100):.2f} |"
        )


    md.append("## Детализация по экспериментам")
    md.append(
        "| ID / аудио | Конфиг. | WER (S/D/I) | CER (S/D/I) | DER (SE/MS/FA) | SMR (UE/ME) |"
    )
    md.append("|:---|:---|:---|:---|:---|:---|")
    for idx, exp_res in enumerate(exp_res_list):
        # Подготовка текста для ID колонки
        audio_file_name = Path(pl_res_exp.file.file_path).name
        audio_file_scenario = AUDIO_METADATA.get(audio_file_name, {}).get("scenario", "")
        id_text = (
            f"**E{idx}**<br>"
            f"<small>{audio_file_scenario}, "
            f"{exp_res.pl_res_exp.audio_time:.1f}с<br>"
            f"{len(exp_res.pl_res_exp.markup_segments)}сег</small>"
        )

        # Изменение конфигурации по эксперименту
        diff = get_pl_conf_diff(
            base_pl_conf=base_pl_conf,
            exp_pl_conf=exp_res.pl_res_exp.pl_config
        )
        if not diff:
            conf_text = "<small>Базовая</small>"
        else:
            conf_text = ""
            for param_path, (old_v, new_v) in diff.items():
                if conf_text:
                    conf_text += "<br>"
                # Наглядно показываем, откуда взялся параметр и как изменился
                if isinstance(new_v, float):
                    conf_text += f"{param_path}:<br>{old_v} -> {new_v:.4f}".rstrip('0').rstrip('.')
                else:
                    conf_text += f"{param_path}:<br>{old_v} -> {new_v}"
            if conf_text:
                conf_text = "<small>" + conf_text + "</small>"

        # Текст для WER колонки
        wer_text = (
            f"**{(exp_res.wer.wer_exp.wer * 100):.2f}%**<br>"
            f"<small>GT:&nbsp;{exp_res.wer.wer_exp.gt_words_count}<br>"
            f"({exp_res.wer.wer_exp.substitutions}/{exp_res.wer.wer_exp.deletions}"
            f"/{exp_res.wer.wer_exp.insertions})</small>"
        )

        # Текст для CER колонки
        cer_text = (
            f"**{(exp_res.wer.cer_exp.cer * 100):.2f}%**<br>"
            f"<small>GT:&nbsp;{exp_res.wer.cer_exp.gt_chars_count}<br>"
            f"({exp_res.wer.cer_exp.substitutions}"
            f"/{exp_res.wer.cer_exp.deletions}"
            f"/{exp_res.wer.cer_exp.insertions})</small>"
        )

        # Текст для DER колонки
        der_text = (
            f"**{(exp_res.der.der * 100):.2f}%**<br>"
            f"<small>GT:&nbsp;{exp_res.der.total_ref_speech_time_frames:.1f}c<br>"
            f"({exp_res.der.confusion_time:.1f}"
            f"/{exp_res.der.missed_speech_time:.1f}"
            f"/{exp_res.der.false_alarm_time:.1f})</small>"
        )

        # Текст для SMR колонки
        smr_text = (
            f"**{(exp_res.der.smr * 100):.2f}%**<br>"
            f"<small>GT:&nbsp;{exp_res.der.total_ref_speech_time_segments:.1f}c<br>"
            f"({exp_res.der.unassigned_speech_time:.1f}"
            f"/{exp_res.der.speaker_substitution_time:.1f})</small>"
        )

        # Сборка строки таблицы
        md.append(
            f"| {id_text} | {conf_text} | {wer_text} | {cer_text} | {der_text} | {smr_text} |"
        )


    # Запись в файл
    output_path = str(EXP_REPORTS_BASE_DIR / EXP_SERIES_REPORT_FILE_NAME)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    """Точка входа для тестирования"""
    exp_id_list = [entry.name for entry in EXP_SINGLE_RUNS_BASE_DIR.iterdir() if entry.is_dir()]

    generate_series_markdown_report(exp_id_list=exp_id_list)

    print("Отчет по группе экспериментов готов")

if __name__ == "__main__":
    main()
