"""Модуль содержит функции вывода результатов эксперимента в консоли (терминале)"""
from entities import AudioSegment
from benchmark.experiment_entities import (
    MetricExpWER, MetricExpDER, FrameGroupErrorInfo, PipelineResultExperiment
)

def print_exp_wer_report(pl_res_exp: PipelineResultExperiment, total_wer: MetricExpWER) -> None:
    """Выводит в консоль отчет по WER эксперимента"""
    print(f"Количество ref: {len(pl_res_exp.markup_segments)} hyp: {len(pl_res_exp.segments)}")

    if total_wer.err_segments_wer is not None:
        print("========== Детализация ошибок по фразам ==========")
        for idx, seg in enumerate(total_wer.err_segments_wer):
            err_count = seg.deletions + seg.insertions + seg.substitutions
            print(
                f"[Фраза: {idx}] Найдено ошибок: {err_count}"
            )
            # Печатаем красивое выравнивание
            print(seg.alignment)
            print("-" * 40)

    print("\n--- ИТОГОВАЯ СТАТИСТИКА КОРПУСА ---")
    if total_wer.wer_oracle_vad:
        print(f"Общий WER корпуса (Оракул VAD): {total_wer.wer_oracle_vad.wer:.4f}")
        print(f"Всего слов в эталоне: {total_wer.wer_oracle_vad.gt_words_count}")
        print(f"Всего замен (S): {total_wer.wer_oracle_vad.substitutions}")
        print(f"Всего удалений (D): {total_wer.wer_oracle_vad.deletions}")
        print(f"Всего вставок (I): {total_wer.wer_oracle_vad.insertions}")
    if total_wer.wer_evaluated_vad:
        print(f"Общий WER корпуса: {total_wer.wer_evaluated_vad.wer:.4f}")
        print(f"Всего слов в эталоне: {total_wer.wer_evaluated_vad.gt_words_count}")
        print(f"Всего замен (S): {total_wer.wer_evaluated_vad.substitutions}")
        print(f"Всего удалений (D): {total_wer.wer_evaluated_vad.deletions}")
        print(f"Всего вставок (I): {total_wer.wer_evaluated_vad.insertions}")
    if total_wer.err_segments_wer:
        print(
            f"Всего строк с ошибками: {len(total_wer.err_segments_wer)} "
            f"из {total_wer.seg_count}"
        )

    if total_wer.cer_oracle_vad:
        print(f"Общий CER корпуса (Оракул VAD): {total_wer.cer_oracle_vad.cer:.4f}")
        print(f"Всего символов в эталоне: {total_wer.cer_oracle_vad.gt_chars_count}")
        print(f"Всего замен (S): {total_wer.cer_oracle_vad.substitutions}")
        print(f"Всего удалений (D): {total_wer.cer_oracle_vad.deletions}")
        print(f"Всего вставок (I): {total_wer.cer_oracle_vad.insertions}")
    if total_wer.cer_evaluated_vad:
        print(f"Общий CER корпуса: {total_wer.cer_evaluated_vad.cer:.4f}")
        print(f"Всего символов в эталоне: {total_wer.cer_evaluated_vad.gt_chars_count}")
        print(f"Всего замен (S): {total_wer.cer_evaluated_vad.substitutions}")
        print(f"Всего удалений (D): {total_wer.cer_evaluated_vad.deletions}")
        print(f"Всего вставок (I): {total_wer.cer_evaluated_vad.insertions}")


def print_grouped_frame_error_timeline(
    frame_errors: list[FrameGroupErrorInfo]
) -> None:
    """Выводит в консоль детальный отчет об ошибках по фреймам"""
    print("=== СГРУППИРОВАННЫЙ ТАЙМЛАЙН ОШИБОК ===")

    for frame_error in frame_errors:
        if frame_error.error_type == "OK":
            continue
        if frame_error.segment_id is not None:
            # Ошибка внутри сегмента эталона
            print(
                f"[{frame_error.start_time:.1f}s - {frame_error.end_time:.1f}s] "
                f"({frame_error.duration:.2f}с) | Фреймов: {frame_error.frame_count} | "
                f"Ошибка: {frame_error.error_type} | Сегмент #{frame_error.segment_id + 1} "
                f"(Спикер: {frame_error.speaker_id}) | "
                f"Текст: '{frame_error.segment_text}'"
            )
        else:
            # Ошибка в тишине (False Alarm)
            print(
                f"[{frame_error.start_time:.1f}s - {frame_error.end_time:.1f}s] "
                f"({frame_error.duration:.2f}с) | Фреймов: {frame_error.frame_count} | "
                f"Ошибка: {frame_error.error_type} | ВНЕ РАЗМЕТКИ (Тишина)"
            )

def print_exp_der_report(total_der: MetricExpDER) -> None:
    """Выводит в консоль отчет по DER эксперимента"""
    if total_der.scr_oracle_vad is not None:
        print(f"Общий SCR корпуса (Оракул VAD): {total_der.scr_oracle_vad:.4f}")
    if total_der.scr_evaluated_vad is not None:
        print(f"Общий SCR корпуса: {total_der.scr_evaluated_vad:.4f}")
    if total_der.der_oracle_vad is not None:
        print(f"Общий DER корпуса (Оракул VAD): {total_der.der_oracle_vad:.4f}")
    if total_der.der_evaluated_vad is not None:
        print(f"Общий DER корпуса: {total_der.der_evaluated_vad:.4f}")
    print(f"Всего времени в эталонной разметке: {total_der.total_ref_speech_time_frames:.2f}")
    print(f"Время аудио с ошибочными спикерами: {total_der.confusion_time:.2f}")
    if total_der.missed_speech_time is not None:
        print(f"Время пропущенной речи: {total_der.missed_speech_time:.2f}")
    if total_der.false_alarm_time is not None:
        print(f"Время ложного обнаружения речи: {total_der.false_alarm_time:.2f}")
    if total_der.total_error_time is not None:
        print(f"Время ошибок обнаружения речи: {total_der.total_error_time:.2f}")
    if total_der.frame_errors is not None:
        print_grouped_frame_error_timeline(frame_errors = total_der.frame_errors)
