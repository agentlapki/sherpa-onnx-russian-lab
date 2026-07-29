"""Модуль генерирует отчет в Markdown для одного эксперимента"""
# Запуск: PYTHONPATH=src python src/benchmark/rep_exp_md.py
import os
from typing import Any
import re
import yaml
from entities import AudioSegment
from benchmark.experiment_storage import (
    EXP_RUNS_BASE_DIR,
    EXP_SINGLE_REPORT_FILE_NAME,
    load_plres_exp_from_yaml,
    load_metrics_der_from_yaml,
    load_metrics_wer_from_yaml,
    serialize_pl_config,
)
from benchmark.experiment_entities import PipelineResultExperiment, MetricExpWER, MetricExpDER
from benchmark.scorer_der import FRAME_STEP

# Константа для пустых или отсутствующих значений в таблицах
EMPTY_CELL: str = "-"
MAX_WIDTH = 60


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

def get_exp_spec_yaml_str(pl_res_exp: PipelineResultExperiment) -> str:
    """Формирует строку с yaml конфигурации эксперимента для отчета"""
    yaml_payload: dict[str, Any] = {
        "experiment_metadata": {
            "exp_id": pl_res_exp.exp_id or EMPTY_CELL,
            "spec_id": pl_res_exp.exp_spec.spec_id or EMPTY_CELL,
            "profile": pl_res_exp.exp_spec.profile or EMPTY_CELL,
            "dataset_version": (
                pl_res_exp.exp_spec.dataset_version or EMPTY_CELL
            ),
            "dataset_view": pl_res_exp.exp_spec.dataset_view or EMPTY_CELL,
            "custom_metadata": pl_res_exp.exp_spec.metadata or EMPTY_CELL,
        },
        "models_matrix": {
            "asr": pl_res_exp.exp_spec.asr_model_name or EMPTY_CELL,
            "embed": pl_res_exp.exp_spec.embed_model_name or EMPTY_CELL,
            "vad": pl_res_exp.exp_spec.vad_model_name or EMPTY_CELL,
            "segmentation": (
                pl_res_exp.exp_spec.segmentation_model_name or EMPTY_CELL
            ),
        },
        "oracles": {
            "use_oracle_vad": pl_res_exp.exp_spec.use_oracle_vad,
            "use_oracle_asr": pl_res_exp.exp_spec.use_oracle_asr,
            "use_oracle_diarization": pl_res_exp.exp_spec.use_oracle_diarization,
        },
    }

    yaml_string: str = yaml.dump(
        yaml_payload,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )

    return yaml_string

def get_pl_conf_yaml_str(pl_res_exp: PipelineResultExperiment) -> str:
    """Формирует строку с yaml конфигурации эксперимента и пайплайна"""
    yaml_payload: dict[str, Any] = {
        "pipeline_config": serialize_pl_config(pl_config=pl_res_exp.pl_config),
    }

    yaml_string: str = yaml.dump(
        yaml_payload,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )

    return yaml_string


def wrap_jiwer_alignment(alignment_str: str, max_width: int = MAX_WIDTH) -> str:
    """
    Парсит сырую строку выравнивания jiwer и режет её на блоки по границам
    слов эталона (REF), соблюдая максимальную длину строки.
    """
    # 1. Извлекаем чистые строки REF, HYP и ERR с помощью регулярных выражений
    ref_match = re.search(r'^REF:\s*(.*)$', alignment_str, re.MULTILINE)
    hyp_match = re.search(r'^HYP:\s*(.*)$', alignment_str, re.MULTILINE)

    # Строка ошибок идет сразу после HYP, либо ищем её по специфичным символам (S, D, I, пробелы)
    # Так как у строки ошибок нет префикса, берем строку, следующую за HYP
    lines = alignment_str.split('\n')
    err_str = ""
    for i, line in enumerate(lines):
        if line.startswith("HYP:"):
            if i + 1 < len(lines):
                err_str = lines[i + 1]
            break

    if not ref_match or not hyp_match:
        return "Ошибка: не удалось распознать формат выравнивания jiwer."

    ref_str = ref_match.group(1)
    hyp_str = hyp_match.group(1)

    # Приводим все 3 строки к одной длине на случай скрытых пробелов в конце
    max_len = max(len(ref_str), len(hyp_str), len(err_str))
    ref_str = ref_str.ljust(max_len)
    hyp_str = hyp_str.ljust(max_len)
    err_str = err_str.ljust(max_len)

    # 2. Поиск заголовка (например, "=== SENTENCE 1 ===")
    header_match = re.search(r'(=== SENTENCE \d+ ===)', alignment_str)
    header = header_match.group(1) if header_match else "=== ALIGNMENT ==="

    # 3. Нарезка на синхронные блоки по границам слов в REF
    output_blocks = [header, ""]
    start = 0

    while start < max_len:
        end = start + max_width

        if end >= max_len:
            end = max_len
        else:
            # Ищем ближайший пробел СЛЕВА в строке REF, чтобы не разрывать слова
            last_space = -1
            for i in range(end, start, -1):
                if ref_str[i - 1] == ' ':
                    last_space = i
                    break

            # Если пробел найден, режем по нему, иначе жестко по max_width
            if last_space != -1:
                end = last_space

        # Вырезаем синхронные фрагменты
        ref_chunk = ref_str[start:end].rstrip()
        hyp_chunk = hyp_str[start:end].rstrip()
        err_chunk = err_str[start:end].rstrip()

        # Формируем текстовый блок
        output_blocks.append(f"REF: {ref_chunk}")
        output_blocks.append(f"HYP: {hyp_chunk}")
        output_blocks.append(f"ERR: {err_chunk}")
        output_blocks.append("")  # Разделитель между блоками

        start = end

    return "\n".join(output_blocks)


def format_text_as_spoiler(summary: str, text: str, no_code: bool = False) -> str:
    """Форматирует саммари и текст как спойлер в Маркдаун"""
    if no_code:
        spoiler = (
            f"\n<details>"
            f"\n<summary>{summary}</summary>"
            f"\n{text}"
            f"\n</details>"
        )
    else:
        spoiler = (
            f"\n<details>"
            f"\n<summary>{summary}</summary>"
            f"\n<pre><code class=\"language-yaml\">"
            f"\n{text}"
            f"\n</code></pre>"
            f"\n</details>"
        )
    return spoiler

def calc_cos_sim(segments: list[AudioSegment]) -> dict[int | None, dict[str, Any]]:
    """
    Рассчитывает агрегированную косинусную схожесть по спикерам
    Возвращает: dict[speaker_id, [var_name, value]]
    """
    # Шаг 1: Cбор предварительных данных
    raw_stats = {}

    for seg in segments:
        duration = seg.end_time - seg.start_time
        # Игнорируем некорректные сегменты (например, артефакты VAD)
        if duration <= 0:
            continue

        # Пропускаем сегменты, которые не удалось привязать к спикеру
        # if seg.speaker_id is None:
        #     continue

        spk_id = seg.speaker_id

        if spk_id not in raw_stats:
            raw_stats[spk_id] = {
                "total_duration": 0.0,
                "weighted_sim_sum": 0.0,
                "min_sim": seg.cos_similarity,
                "max_sim": seg.cos_similarity
            }

        spk_data = raw_stats[spk_id]
        spk_data["total_duration"] += duration
        spk_data["weighted_sim_sum"] += seg.cos_similarity * duration
        spk_data["min_sim"] = min(spk_data["min_sim"], seg.cos_similarity)
        spk_data["max_sim"] = max(spk_data["max_sim"], seg.cos_similarity)

    # Шаг 2: Финальный расчет метрик и формирование структуры
    report: dict[int | None, dict[str, Any]] = {}
    for spk_id, data in raw_stats.items():
        total_time = data["total_duration"]
        weighted_avg = data["weighted_sim_sum"] / total_time if total_time > 0 else 0.0

        report[spk_id] = {
            "speaker_id": spk_id,
            "total_duration": round(total_time, 2),
            "weighted_cos_similarity": round(weighted_avg, 4),
            "min_cos_similarity": round(data["min_sim"], 4),
            "max_cos_similarity": round(data["max_sim"], 4)
        }

    return report


# --- Секция функций генерирующих части отчета ---
def get_cart_md(pl_res_exp: PipelineResultExperiment) -> list[str]:
    """Формирует карточку отчета"""
    md: list[str] = []
    spec = pl_res_exp.exp_spec

    spec_id_str = spec.spec_id if spec is not None else "Без имени"
    md.append(f"> **Спецификация эксперимента:** `{spec_id_str}`")
    md.append(f"> **ID Эксперимента (папка):** `{pl_res_exp.exp_id}`")

    pipeline_type_str = (str(spec.pipeline_type) if spec is not None else "Не указан")
    sherpa_version_str = pl_res_exp.sherpa_version
    md.append(f"> **Тип пайплайна:** {pipeline_type_str}")
    md.append(f"> **Версия sherpa-onnx:** {sherpa_version_str}")
    md.append(
        f"> **Время запуска эксперимента:** {pl_res_exp.start_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    return md

def get_config_md(pl_res_exp: PipelineResultExperiment) -> list[str]:
    """Генерирует секцию с конфигурацией эксперимента"""
    md: list[str] = []

    # Формируем динамический YAML блок для конфигурации
    yaml_exp_spec_string = get_exp_spec_yaml_str(pl_res_exp=pl_res_exp)
    yaml_pl_conf_string = get_pl_conf_yaml_str(pl_res_exp=pl_res_exp)

    md.append("\n## 1. Конфигурация эксперимента и пайплайна")
    md.append(
        format_text_as_spoiler(
            summary="Спецификация эксперимента в формате yaml",
            text=yaml_exp_spec_string
        )
    )
    md.append(
        format_text_as_spoiler(
            summary="Конфигурация пайплайна в формате yaml",
            text=yaml_pl_conf_string
        )
    )
    return md

def get_performance_md(pl_res_exp: PipelineResultExperiment) -> list[str]:
    """Генерирует секцию производительности и ресурсов эксперимента"""
    md: list[str] = []

    # Расчет RTF (Real Time Factor)
    rtf_str = EMPTY_CELL
    proc_time = pl_res_exp.proc_time
    audio_time = pl_res_exp.audio_time
    if proc_time is not None and audio_time is not None and audio_time > 0:
        rtf_str = f"{proc_time / audio_time:.4f}"

    md.append("\n## 2. Производительность и ресурсы")
    md.append(
        f"* **Длительность аудио (`audio_time`):** {format_float(audio_time, ' сек')}"
    )
    md.append(
        f"* **Время обработки (`proc_time`):** {format_float(proc_time, ' сек')}"
    )
    md.append(f"* **Фактор реального времени (`RTF`):** {rtf_str}")
    md.append(
        f"* **Пиковое потребление ОЗУ, МБ:** "
        f"{format_float(pl_res_exp.total_ram)}"
    )
    if pl_res_exp.markup_segments is not None:
        seg_mark_count_str = format_int(len(pl_res_exp.markup_segments))
    else:
        seg_mark_count_str = "-"
    if pl_res_exp.segments is not None:
        seg_hyp_count_str = format_int(len(pl_res_exp.segments))
    else:
        seg_hyp_count_str = "-"
    md.append(f"* **Количество сегментов речи в эталоне:** {seg_mark_count_str}")
    md.append(f"* **Количество сегментов речи в гипотезе:** {seg_hyp_count_str}")

    return md

def get_asr_metrics_md(metric_wer: MetricExpWER) -> list[str]:
    """Генерирует секцию ASR метрик эксперимента"""
    md: list[str] = []

    # --- Метрики WER и CER ---
    md.append("\n## 3. Метрики распознавания текста (ASR Metrics)")
    if metric_wer is None:
        md.append("*Метрики ASR не рассчитывались в данном эксперименте.*")
    else:
        # Таблица WER
        md.append("\n### Ошибки по словам (Word Error Rate - WER)")
        md.append(
            "| Режим оценки | WER | Ошибки (Всего) | Замены (S) | Удаления (D) "
            "| Вставки (I) | Слов в GT |"
        )
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

        # Если включен режим Оракула VAD
        if metric_wer.wer_oracle_vad is not None:
            sub = metric_wer.wer_oracle_vad.substitutions
            del_val = metric_wer.wer_oracle_vad.deletions
            ins = metric_wer.wer_oracle_vad.insertions
            total_err = sub + del_val + ins
            gt_words = metric_wer.wer_oracle_vad.gt_words_count
            wer_val = metric_wer.wer_oracle_vad.wer

            md.append(
                f"| **Oracle VAD** | {format_pct(wer_val)} | {total_err} | {sub} | {del_val} "
                f"| {ins} | {gt_words} |"
            )
        else:
            md.append(
                f"| **Evaluated VAD** | {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} "
                f"| {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} |"
            )

        # Если режим evaluated
        if metric_wer.wer_evaluated_vad is not None:
            sub = metric_wer.wer_evaluated_vad.substitutions
            del_val = metric_wer.wer_evaluated_vad.deletions
            ins = metric_wer.wer_evaluated_vad.insertions
            total_err = sub + del_val + ins
            gt_words = metric_wer.wer_evaluated_vad.gt_words_count
            wer_val = metric_wer.wer_evaluated_vad.wer

            md.append(
                f"| **Evaluated VAD** | {format_pct(wer_val)} | {total_err} | {sub} | {del_val} "
                f"| {ins} | {gt_words} |"
            )
        else:
            md.append(
                f"| **Oracle VAD** | {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} "
                f"| {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} |"
            )

        # Aligment WER
        # Если включен режим Оракула VAD
        if metric_wer.wer_oracle_vad is not None:
            if metric_wer.err_segments_wer is not None:
                full_alignment = (
                    "\n".join(
                        [obj.alignment for obj in metric_wer.err_segments_wer if obj.alignment]
                    )
                )
                full_alignment = full_alignment.replace("=== SENTENCE 1 ===\n\n", "")
                md.append(
                    format_text_as_spoiler(
                        summary="Ошибки по словам, по сегментам, подробно",
                        text=full_alignment
                    )
                )
        # Если режим evaluated
        if metric_wer.wer_evaluated_vad is not None:
            if metric_wer.wer_evaluated_vad.alignment is not None:
                md.append(
                    format_text_as_spoiler(
                        summary="Ошибки по словам, подробно",
                        text=wrap_jiwer_alignment(
                            alignment_str=metric_wer.wer_evaluated_vad.alignment,
                            max_width=MAX_WIDTH
                        )
                    )
                )


        # Таблица CER
        md.append("\n### Ошибки по символам (Character Error Rate - CER)")
        md.append(
            "| Режим оценки | CER | Ошибки (Всего) | Замены (S) | Удаления (D) "
            "| Вставки (I) | Знаков в GT |"
        )
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

        if metric_wer.cer_oracle_vad is not None:
            sub = metric_wer.cer_oracle_vad.substitutions
            del_val = metric_wer.cer_oracle_vad.deletions
            ins = metric_wer.cer_oracle_vad.insertions
            total_err = sub + del_val + ins
            gt_chars = metric_wer.cer_oracle_vad.gt_chars_count
            cer_val = metric_wer.cer_oracle_vad.cer

            md.append(
                f"| **Oracle VAD** | {format_pct(cer_val)} | {total_err} | {sub} | {del_val} "
                f"| {ins} | {gt_chars} |"
            )
        else:
            md.append(
                f"| **Evaluated VAD** | {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} "
                f"| {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} |"
            )
        if metric_wer.cer_evaluated_vad is not None:
            sub = metric_wer.cer_evaluated_vad.substitutions
            del_val = metric_wer.cer_evaluated_vad.deletions
            ins = metric_wer.cer_evaluated_vad.insertions
            total_err = sub + del_val + ins
            gt_chars = metric_wer.cer_evaluated_vad.gt_chars_count
            cer_val = metric_wer.cer_evaluated_vad.cer

            md.append(
                f"| **Evaluated VAD** | {format_pct(cer_val)} | {total_err} | {sub} | {del_val} "
                f"| {ins} | {gt_chars} |"
            )
        else:
            md.append(
                f"| **Oracle VAD** | {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} "
                f"| {EMPTY_CELL} | {EMPTY_CELL} | {EMPTY_CELL} |"
            )

        # Aligment CER
        # Если включен режим Оракула VAD
        if metric_wer.cer_oracle_vad is not None:
            if metric_wer.err_segments_cer is not None:
                full_alignment = (
                    "\n".join(
                        [obj.alignment for obj in metric_wer.err_segments_cer if obj.alignment]
                    )
                )
                full_alignment = full_alignment.replace("=== SENTENCE 1 ===\n\n", "")
                md.append(
                    format_text_as_spoiler(
                        summary="Ошибки по символам, по сегментам, подробно",
                        text=full_alignment
                    )
                )
        # Если режим evaluate
        if metric_wer.cer_evaluated_vad is not None:
            if metric_wer.cer_evaluated_vad.alignment is not None:
                md.append(
                    format_text_as_spoiler(
                        summary="Ошибки по символам, подробно",
                        text=wrap_jiwer_alignment(
                            alignment_str=metric_wer.cer_evaluated_vad.alignment,
                            max_width=MAX_WIDTH
                        )
                    )
                )

    return md

def get_diarization_metrics_md(
    pl_res_exp: PipelineResultExperiment,
    metric_der: MetricExpDER
) -> list[str]:
    """Генерирует секцию метрик DER эксперимента"""
    md: list[str] = []

    # --- СЕКЦИЯ ДИАРИЗАЦИИ ---
    md.append("\n## 4. Метрики диаризации")
    if metric_der is None:
        md.append("*Метрики диаризации не рассчитывались в данном эксперименте.*")
    else:
        if pl_res_exp.segments is not None:
            cos_sim_data = calc_cos_sim(segments=pl_res_exp.segments)
            # Сортируем данные по возрастанию ИД спикера
            sorted_items = sorted(
                cos_sim_data.items(),
                key=lambda item: item[0] if item[0] is not None else float('inf')
            )
            md.append("\n### Косинусная схожесть по спикерам")
            md.append("| ИД Спик. | Время | Усредненная | Минимальная | Максимальная |")
            md.append("|:---|---:|---:|---:|---:|")
            for _, speaker_cos_sim_data in sorted_items:
                md.append(
                    f"| {speaker_cos_sim_data["speaker_id"]} "
                    f"| {speaker_cos_sim_data["total_duration"]} "
                    f"| {speaker_cos_sim_data["weighted_cos_similarity"]} "
                    f"| {speaker_cos_sim_data["min_cos_similarity"]} "
                    f"| {speaker_cos_sim_data["max_cos_similarity"]} |"
                )

        md.append("\n### Анализ по сегментам, SMR (Speaker Mismatch Rate)")
        md.append(
            f"* Суммарное время эталона (посегментное), сек: "
            f"{format_float(metric_der.total_ref_speech_time_segments)}"
        )
        md.append(
            f"* Время ошибочного определения спикеров (`speaker_mismatch_time`), сек: "
            f"{format_float(metric_der.speaker_mismatch_time)}"
        )
        md.append(
            f"* SMR Oracle VAD (`smr_oracle_vad`): "
            f"{format_pct(metric_der.smr_oracle_vad)}"
        )
        md.append(
            f"* SMR Evaluation (`smr_evaluated_vad`): "
            f"{format_pct(metric_der.smr_evaluated_vad)}"
        )

        md.append("\n### Анализ по фреймам, DER (Diarization Error Rate)")
        md.append(
            f"* Размер фрейма, сек: "
            f"{format_float(FRAME_STEP)}"
        )
        md.append(
            f"* Суммарное время эталона (пофреймовое), сек: "
            f"{format_float(metric_der.total_ref_speech_time_frames)}"
        )
        md.append(
            f"* Суммарное время ошибок (`total_error_time`), сек: "
            f"{format_float(metric_der.total_error_time)}"
        )
        md.append(
            f"    * Время путаницы спикеров (`confusion_time`), сек: "
            f"{format_float(metric_der.confusion_time)}"
        )
        md.append(
            f"    * Время пропущенной речи (`missed_speech_time`), сек: "
            f"{format_float(metric_der.missed_speech_time)}"
        )
        md.append(
            f"    * Время ложной тревоги (`false_alarm_time`), сек: "
            f"{format_float(metric_der.false_alarm_time)}"
        )


        # :--- левый край для текста, ---: правый край для чисел
        md.append(
            "\n| Режим оценки | DER | SCR (Confusion) | MSR (Miss) | FAR (False Alarm) |"
        )
        md.append("| :--- | ---: | ---: | ---: | ---: |")
        md.append(
            f"| **Oracle VAD** | {format_pct(metric_der.der_oracle_vad)} "
            f"| {format_pct(metric_der.scr_oracle_vad)} "
            f"| {format_pct(metric_der.msr_oracle_vad)} "
            f"| {format_pct(metric_der.far_oracle_vad)} |"
        )
        md.append(
            f"| **Evaluated VAD** | {format_pct(metric_der.der_evaluated_vad)} "
            f"| {format_pct(metric_der.scr_evaluated_vad)} "
            f"| {format_pct(metric_der.msr_evaluated_vad)} "
            f"| {format_pct(metric_der.far_evaluated_vad)} |"
        )

        # Подготовка данных для детализации ошибок по фреймам
        if metric_der.frame_errors is not None:
            frame_errors_text = ""
            for frame_error in metric_der.frame_errors:
                if frame_error.error_type == "OK":
                    continue
                if frame_error.segment_id is not None:
                    # Ошибка внутри сегмента эталона
                    frame_errors_text += (
                        f"\n<tr><td style=\"white-space: nowrap;\">"
                            f"{frame_error.start_time:.1f}-{frame_error.end_time:.1f}</td>"
                        f"<td>{frame_error.duration:.2f}</td>"
                        f"<td>{frame_error.frame_count}</td>"
                        f"<td>{frame_error.error_type[:4]}</td>"
                        f"<td>{frame_error.segment_id + 1}</td>"
                        f"<td>{frame_error.speaker_id}</td>"
                        f"<td>{frame_error.segment_text}</td>"
                    )
                else:
                    # Ошибка в тишине (False Alarm)
                    frame_errors_text += (
                        f"\n<tr><td style=\"white-space: nowrap;\">"
                            f"{frame_error.start_time:.1f}-{frame_error.end_time:.1f}</td>"
                        f"<td>{frame_error.duration:.2f}</td>"
                        f"<td>{frame_error.frame_count}</td>"
                        f"<td>{frame_error.error_type[:4]}</td>"
                        f"<td></td><td></td>"
                        f"<td>ВНЕ РАЗМЕТКИ (Тишина)</td>"
                    )
            if frame_errors_text:
                header = (
                    "<table>\n"
                    "    <thead>\n"
                    "        <tr>\n"
                    "        <th title=\"Время начала и окончания\">Время</th>\n"
                    "        <th title=\"Длительность\">Дл</th>\n"
                    "        <th title=\"Количество фреймов\">Фр</th>\n"
                    "        <th title=\"Тип ошибки\">Тип</th>\n"
                    "        <th title=\"ИД сегмента\">Сегм</th>\n"
                    "        <th title=\"ИД спикера\">Спк</th>\n"
                    "        <th title=\"Текст сегмента\">Текст</th>\n"
                    "        </tr>\n"
                    "    </thead>\n"
                )
                footer = "\n</table>\n"
                md.append(
                    format_text_as_spoiler(
                        summary="Ошибки по фреймам, подробно",
                        text=header + frame_errors_text + footer,
                        no_code=True
                    )
                )

    return md

def get_hypothesis_md(pl_res_exp: PipelineResultExperiment) -> list[str]:
    """Генерирует секцию с данными гипотезы"""
    md: list[str] = []

    # --- Секция данных гипотезы ---
    # Подготовка данных гипотезы
    if pl_res_exp.segments is not None:
        segments_table_text = ""
        for seg in pl_res_exp.segments:
            segments_table_text += (
                f"\n<tr><td>{seg.id}</td>"
                # f"<td>{seg.audio_file_id}</td>"
                f"<td>{seg.start_time:.2f}</td>"
                f"<td>{seg.end_time:.2f}</td>"
                f"<td>{seg.speaker_id or '?'}</td>"
                f"<td>{seg.cos_similarity:.2f}</td>"
                f"<td>{seg.text}</td>"
            )
        if segments_table_text:
            header = (
                "<table>\n"
                "    <thead>\n"
                "        <tr>\n"
                "        <th title=\"ИД сегменте\">ИД</th>\n"
                # "        <th title=\"ИД аудиофайла\">ИД аф</th>\n"
                "        <th title=\"Время начала\">Нач</th>\n"
                "        <th title=\"Время окончания\">Кон</th>\n"
                "        <th title=\"ИД спикера\">Спк</th>\n"
                "        <th title=\"Косинусная схожесть с центроидом\">Cos</th>\n"
                "        <th title=\"Текст сегмента\">Текст</th>\n"
                "        </tr>\n"
                "    </thead>\n"
            )
            footer = "\n</table>\n"
            md.append("\n## 5. Сегменты гипотезы")
            md.append(
                format_text_as_spoiler(
                    summary="Сегменты гипотезы, подробно",
                    text=header + segments_table_text + footer,
                    no_code=True
                )
            )

    return md


def generate_markdown_report(
    pl_res_exp: PipelineResultExperiment,
    metric_wer: MetricExpWER,
    metric_der: MetricExpDER
) -> None:
    """Генерирует отчет по результатам эксперимента в формате Markdown."""
    # Сборка тела Markdown
    md: list[str] = []
    md.append("# Отчет по эксперименту")

    md += get_cart_md(pl_res_exp=pl_res_exp)
    md += get_config_md(pl_res_exp=pl_res_exp)
    md += get_performance_md(pl_res_exp=pl_res_exp)
    md += get_asr_metrics_md(metric_wer=metric_wer)
    md += get_diarization_metrics_md(pl_res_exp=pl_res_exp, metric_der=metric_der)
    md += get_hypothesis_md(pl_res_exp=pl_res_exp)

    # Запись в файл
    if pl_res_exp.exp_id is None:
        raise ValueError("pl_res_exp.exp_id не должен быть None")
    output_path = str(EXP_RUNS_BASE_DIR / pl_res_exp.exp_id / EXP_SINGLE_REPORT_FILE_NAME)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    """Точка входа для тестирования"""
    # exp_id_list = [
    #     "20260724-222538_unknown_dcentr_sil_gig3pu8_3deres",
    #     "20260724-222614_unknown_dcentr_sil_gig3pu8_3deres"
    # ]
    exp_id_list = [entry.name for entry in EXP_RUNS_BASE_DIR.iterdir() if entry.is_dir()]

    for exp_id in exp_id_list:
        # Проверяем наличие сохраненного результата эксперимента для отладки расчетов метрик
        runs_dir_path = EXP_RUNS_BASE_DIR / exp_id
        print(f"Начинаем генерацию отчета для эксперимента: {exp_id}")
        # runs_dir_path = EXP_REPORTS_BASE_DIR
        if not runs_dir_path.exists():
            # Сохраненных результатов нет
            print(f"Не найдены результаты эксперимента: {exp_id}")
            continue
        # Сохраненные результаты есть
        pl_res_exp = load_plres_exp_from_yaml(exp_id = exp_id)
        metric_wer = load_metrics_wer_from_yaml(exp_id = exp_id)
        metric_der = load_metrics_der_from_yaml(exp_id = exp_id)
        print(f"Загружены результаты эксперимента: {exp_id}")
        if pl_res_exp is None:
            raise ValueError(f"Не найдены результаты эксперимента: {exp_id}")

        generate_markdown_report(
            pl_res_exp = pl_res_exp,
            metric_wer = metric_wer,
            metric_der = metric_der
        )

        print("Отчет готов")

if __name__ == "__main__":
    main()
