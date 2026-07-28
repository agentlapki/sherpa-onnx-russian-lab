"""
Модуль рассчитывает метрики распознавания речи:
- DER (Diarization Error Rate) - Показывает общую точность. Помогает сразу отсеять слабые модели.
"""
import itertools
from collections import defaultdict
from entities import AudioSegment
from benchmark.experiment_entities import (
    PipelineResultExperiment, MetricExpDER, FrameGroupErrorInfo,
)

FRAME_STEP = 0.1

def get_speaker_mapping(
    reference: list[AudioSegment],
    hypothesis: list[AudioSegment]
) -> dict[int, int]:
    """
    Строит маппинг ID спикеров из гипотезы в ID спикеров эталона (reference).
    Возвращает словарь: {hyp_speaker_id: ref_speaker_id}
    """
    # Шаг 1: Собираем матрицу пересечений по времени
    # Структура: { ref_id: { hyp_id: общая_длительность_в_секундах } }
    overlap_matrix: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

    for ref_seg in reference:
        if ref_seg.speaker_id is None:
            continue

        for hyp_seg in hypothesis:
            if hyp_seg.speaker_id is None:
                continue

            # Вычисляем пересечение интервалов [start, end]
            overlap_start = max(ref_seg.start_time, hyp_seg.start_time)
            overlap_end = min(ref_seg.end_time, hyp_seg.end_time)
            overlap_duration = overlap_end - overlap_start

            if overlap_duration > 0:
                overlap_matrix[ref_seg.speaker_id][hyp_seg.speaker_id] += overlap_duration

    # Шаг 2: Жадный поиск максимальных совпадений
    mapping: dict[int, int] = {}
    used_ref_speakers: set[int] = set()

    # Собираем плоский список всех возможных пар и сортируем их по убыванию длительности
    all_pairs = []
    for ref_id, hyp_dict in overlap_matrix.items():
        for hyp_id, duration in hyp_dict.items():
            all_pairs.append((duration, ref_id, hyp_id))

    # Сортируем: самые длинные совпадения будут первыми
    all_pairs.sort(key=lambda x: x[0], reverse=True)

    # Распределяем роли
    for _, ref_id, hyp_id in all_pairs:
        # Если этот спикер из гипотезы или эталона уже "занят", пропускаем парную связь
        if hyp_id in mapping or ref_id in used_ref_speakers:
            continue

        mapping[hyp_id] = ref_id
        used_ref_speakers.add(ref_id)

    return mapping

def calculate_speaker_confusion(pl_res_exp: PipelineResultExperiment) -> MetricExpDER:
    """
    Высчитывает процент ошибочно определенного времени спикеров.
    Расчет производится посегментно и игнорирует ошибки VAD
    """
    if pl_res_exp.markup_segments is None or pl_res_exp.segments is None:
        raise ValueError(
            "Необходимо наличие обоих объектов: pl_res_exp.markup_segments и pl_res_exp.segments"
        )
    # Получаем маппинг спикеров з эталона и гипотезы
    speaker_mapping: dict[int, int] = get_speaker_mapping(
        reference = pl_res_exp.markup_segments, hypothesis = pl_res_exp.segments
    )
    total_ref_speech_time = 0.0
    speaker_mismatch_time = 0.0

    for ref_seg in pl_res_exp.markup_segments:
        if ref_seg.speaker_id is None:
            continue

        ref_duration = ref_seg.end_time - ref_seg.start_time
        total_ref_speech_time += ref_duration

        # Ищем, что напророчила гипотеза в этот же промежуток времени
        for hyp_seg in pl_res_exp.segments:
            overlap_start = max(ref_seg.start_time, hyp_seg.start_time)
            overlap_end = min(ref_seg.end_time, hyp_seg.end_time)
            overlap_duration = overlap_end - overlap_start

            if overlap_duration > 0:
                # Переводим ID гипотезы в реальный ID через маппинг
                mapped_hyp_speaker = (
                    speaker_mapping.get(hyp_seg.speaker_id)
                    if hyp_seg.speaker_id is not None else None
                )

                # Если спикер не определен (Unknown) или определен неверно — это ошибка
                if mapped_hyp_speaker != ref_seg.speaker_id:
                    speaker_mismatch_time += overlap_duration

    speaker_mismatch_rate = (
        (speaker_mismatch_time / total_ref_speech_time) if total_ref_speech_time != 0
        else None
    )

    if pl_res_exp.exp_spec is None:
        raise ValueError("Необходимо наличие объекта pl_res_exp.exp_spec")
    if pl_res_exp.exp_spec.use_oracle_vad:
        smr_oracle_vad = speaker_mismatch_rate
        smr_evaluated_vad = None
    else:
        smr_oracle_vad = None
        smr_evaluated_vad = speaker_mismatch_rate

    total_der = MetricExpDER(
        obj_id = str(pl_res_exp.exp_id),
        speaker_mismatch_time = speaker_mismatch_time,
        total_ref_speech_time_segments = total_ref_speech_time,
        smr_evaluated_vad = smr_evaluated_vad,
        smr_oracle_vad = smr_oracle_vad,
    )

    return total_der


def calculate_frame_based_der(
    pl_res_exp: PipelineResultExperiment,
    frame_step: float = FRAME_STEP,
    detailed_errors: bool = False
) -> MetricExpDER:
    """Расчитывает покадровый DER (включая FA, MS и Confusion)."""
    if pl_res_exp.markup_segments is None or pl_res_exp.segments is None:
        raise ValueError(
            "Необходимо наличие обоих объектов: pl_res_exp.markup_segments и pl_res_exp.segments"
        )
    # 1. Получаем маппинг спикеров из эталона и гипотезы
    speaker_mapping: dict[int, int] = get_speaker_mapping(
        reference=pl_res_exp.markup_segments,
        hypothesis=pl_res_exp.segments
    )

    # 2. Определяем общую длину аудио для создания временной сетки
    # Находим максимальную временную точку среди эталона и гипотезы
    max_time = 0.0
    for seg in pl_res_exp.markup_segments + pl_res_exp.segments:
        if seg.end_time > max_time:
            max_time = seg.end_time

    total_frames = int(max_time / frame_step) + 1

    # Инициализируем массивы для фреймов (None означает тишину)
    ref_frames: list[str | None] = [None] * total_frames
    hyp_frames: list[str | None] = [None] * total_frames

    # 3. Заполняем сетку эталона (Reference)
    for ref_seg in pl_res_exp.markup_segments:
        # Если в самом эталоне спикер None, трактуем это как тишину/неразмеченный кусок
        if ref_seg.speaker_id is None:
            continue
        start_idx = int(ref_seg.start_time / frame_step)
        end_idx = int(ref_seg.end_time / frame_step)
        for i in range(start_idx, end_idx):
            if 0 <= i < total_frames:
                ref_frames[i] = str(ref_seg.speaker_id)

    # 4. Заполняем сетку гипотезы (Hypothesis) с учетом уникальных технических ID для None
    # Каждому физическому сегменту с None присваиваем уникальный маркер "UNKNOWN_{idx}"
    for idx, hyp_seg in enumerate(pl_res_exp.segments):
        start_idx = int(hyp_seg.start_time / frame_step)
        end_idx = int(hyp_seg.end_time / frame_step)

        # Если спикер None, генерируем для этого конкретного сегмента уникальную строку
        if hyp_seg.speaker_id is None:
            hyp_speaker = f"UNKNOWN_{idx}"
        else:
            # Сразу применяем маппинг, переводя гипотетический ID в эталонный
            hyp_speaker = str(speaker_mapping.get(hyp_seg.speaker_id))

        for i in range(start_idx, end_idx):
            if 0 <= i < total_frames:
                hyp_frames[i] = hyp_speaker

    # 5. Считаем метрики по кадрам
    total_ref_speech_frames = 0
    missed_speech_frames = 0
    false_alarm_frames = 0
    confusion_frames = 0
    if detailed_errors:
        error_types = ["OK"] * total_frames # Список фреймов для фиксации ошибок
    else:
        error_types = None

    for frame_idx, (r_spk, h_spk) in enumerate(zip(ref_frames, hyp_frames)):
        is_ref_speech = r_spk is not None
        is_hyp_speech = h_spk is not None

        if is_ref_speech:
            total_ref_speech_frames += 1

        # Сценарий А: В эталоне говорят, в гипотезе — тишина (пропуск речи)
        if is_ref_speech and not is_hyp_speech:
            missed_speech_frames += 1
            if error_types:
                error_types[frame_idx] = "MISSED"

        # Сценарий Б: В эталоне тишина, в гипотезе система нашла речь (ложная тревога)
        elif not is_ref_speech and is_hyp_speech:
            false_alarm_frames += 1
            if error_types:
                error_types[frame_idx] = "FALSE_ALARM"

        # Сценарий В: Речь есть и там, и там, но спикеры не совпали (путаница)
        # Сюда же автоматически прилетят строки "UNKNOWN_XYZ", так как они никогда не равны r_spk
        elif is_ref_speech and is_hyp_speech:
            if r_spk != h_spk:
                confusion_frames += 1
                if error_types:
                    error_types[frame_idx] = "CONFUSION"

    # Переводим кадры обратно в секунды
    total_ref_speech_time = total_ref_speech_frames * frame_step
    missed_speech_time = missed_speech_frames * frame_step
    false_alarm_time = false_alarm_frames * frame_step
    confusion_time = confusion_frames * frame_step

    total_error_time = missed_speech_time + false_alarm_time + confusion_time

    # Speaker Confusion Rate
    scr = (confusion_time / total_ref_speech_time) if total_ref_speech_time != 0 else None
    # Missed Speech Rate
    msr = (missed_speech_time / total_ref_speech_time) if total_ref_speech_time != 0 else None
    # False Alarm Rate
    far = (false_alarm_time / total_ref_speech_time) if total_ref_speech_time != 0 else None
    # Diarixation Error Rate
    der = (total_error_time / total_ref_speech_time) if total_ref_speech_time != 0 else None

    # Рассчет Speaker Mismach Rate на базе сегментов
    smr = calculate_speaker_confusion(pl_res_exp = pl_res_exp)

    if pl_res_exp.exp_spec is None:
        raise ValueError("Необходимо наличие объекта pl_res_exp.exp_spec")

    if error_types:
        # Если создан список ошибок по фреймам, тосчитаем его в сгруппированном виде
        frame_grouped_errors = prepear_grouped_error_timeline_data(
            markup_segments=pl_res_exp.markup_segments,
            frame_errors=error_types,
            frame_step=frame_step
        )
    else:
        frame_grouped_errors = None

    if pl_res_exp.exp_spec.use_oracle_vad:
        return MetricExpDER(
            obj_id = str(pl_res_exp.exp_id),
            # Метрики SMR на основе сравнения эталонной разметки сегментов и гипотезы
            speaker_mismatch_time = smr.speaker_mismatch_time,
            total_ref_speech_time_segments = smr.total_ref_speech_time_segments,
            smr_oracle_vad = smr.smr_oracle_vad,
            # Исходные метрики для расчета DER на основе фреймов
            confusion_time = confusion_time,
            missed_speech_time = missed_speech_time,
            false_alarm_time = false_alarm_time,
            total_error_time = total_error_time,
            total_ref_speech_time_frames = total_ref_speech_time,
            scr_oracle_vad = scr,
            msr_oracle_vad = msr,
            far_oracle_vad = far,
            # Метрика DER
            der_oracle_vad = der,
            # Пофреймовый список типов ошибок
            # error_types = error_types,
            frame_errors=frame_grouped_errors
        )
    else:
        return MetricExpDER(
            obj_id = str(pl_res_exp.exp_id),
            # Метрики SMR на основе сравнения эталонной разметки сегментов и гипотезы
            speaker_mismatch_time = smr.speaker_mismatch_time,
            total_ref_speech_time_segments = smr.total_ref_speech_time_segments,
            smr_evaluated_vad = smr.smr_evaluated_vad,
            # Исходные метрики для расчета DER на основе фреймов
            confusion_time = confusion_time,
            missed_speech_time = missed_speech_time,
            false_alarm_time = false_alarm_time,
            total_error_time = total_error_time,
            total_ref_speech_time_frames = total_ref_speech_time,
            scr_evaluated_vad = scr,
            msr_evaluated_vad = msr,
            far_evaluated_vad = far,
            # Метрика DER
            der_evaluated_vad = der,
            # Пофреймовый список типов ошибок
            # error_types = error_types,
            frame_errors=frame_grouped_errors
        )


def prepear_grouped_error_timeline_data(
    markup_segments: list[AudioSegment],
    frame_errors: list[str],
    frame_step: float
) -> list[FrameGroupErrorInfo]:
    """Подготавливает список сгруппированных данных об ошибках по фреймам"""
    # Гарантируем, что сегменты отсортированы по времени начала
    sorted_segments = sorted(markup_segments, key=lambda s: s.start_time)

    # 1. Обогащаем каждый фрейм информацией о его сегменте
    # Формат: (индекс_фрейма, тип_ошибки, индекс_аудио_сегмента или None)
    enriched_frames: list[tuple[int, str, int | None]] = []

    # Находим соответствие индекса фрейма и ИД аудиосегмента
    segment_idx = 0
    num_segments = len(sorted_segments)
    for frame_idx, error_type in enumerate(frame_errors):
        # Вычисляем физическое время центра (или начала) фрейма
        frame_time = frame_idx * frame_step
        current_segment_idx: int | None = None
        # Двигаем указатель сегментов вперед, если текущий фрейм уже перерос по времени прошлые
        # сегменты
        while segment_idx < num_segments and sorted_segments[segment_idx].end_time <= frame_time:
            segment_idx += 1
        # Проверяем, попадает ли фрейм в текущий сегмент
        if segment_idx < num_segments:
            seg = sorted_segments[segment_idx]
            if seg.start_time <= frame_time < seg.end_time:
                current_segment_idx = segment_idx
        enriched_frames.append((frame_idx, error_type, current_segment_idx))

    # 2. Группировка с помощью itertools.groupby по составному ключу
    report_items: list[FrameGroupErrorInfo] = []

    for (error_type, seg_idx), group in itertools.groupby(
            enriched_frames, key=lambda x: (x[1], x[2] # Возвращает tuple[str, int | None]
        )
    ):
        # Пропускаем строки без ошибок
        if error_type == "OK":
            continue

        group_list = list(group)

        first_frame_idx = group_list[0][0]
        last_frame_idx = group_list[-1][0]
        frame_count = len(group_list)

        # Расчет таймингов для всей серии подряд идущих одинаковых ошибок
        start_time = first_frame_idx * frame_step
        end_time = (last_frame_idx + 1) * frame_step
        duration = frame_count * frame_step

        report_items.append(
            FrameGroupErrorInfo(
                error_type=error_type,
                start_time=start_time,
                end_time=end_time,
                duration=duration,
                frame_count=frame_count,
                segment_id=sorted_segments[seg_idx].id if seg_idx is not None else None,
                speaker_id=sorted_segments[seg_idx].speaker_id if seg_idx is not None else None,
                segment_text=sorted_segments[seg_idx].text if seg_idx is not None else None
            )
        )

    return report_items
