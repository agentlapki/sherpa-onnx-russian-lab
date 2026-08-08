"""Модуль настраивает эксперименты, определяет типы метрик для них, считает и сохраняет их"""
# Запуск: PYTHONPATH=src python src/benchmark/experiment_manager.py

from pathlib import Path
from config import PipelineType, SpeakerRepoType, BASE_DIR, AUDIO_PATH_ORACLE_EMPTY
from benchmark.experiment_runner import ExperimentRunner
from benchmark.experiment_entities import (
    ExperimentSpec,
)
from benchmark.experiment_storage import (
    load_plres_exp_from_yaml, export_plres_exp_to_yaml,
    export_metrics_wer_to_yaml,
    export_metrics_der_to_yaml,
    EXP_SINGLE_RUNS_BASE_DIR
)
from benchmark.scorer_wer import calc_wer_total
from benchmark.scorer_der import (
    calculate_frame_based_der,
)
from benchmark.rep_exp_con import print_exp_wer_report, print_exp_der_report
from benchmark.rep_exp_md import generate_simple_markdown_report
from benchmark.rep_series_exp_md import generate_series_markdown_report

def main() -> None:
    """Точка входа для тестирования"""
    exp_id = "20260703_150916_unknown_asr_sil_gig3pu8_3deres"

    # Проверяем наличие сохраненного результата эксперимента для отладки расчетов метрик
    runs_dir_path = EXP_SINGLE_RUNS_BASE_DIR / exp_id
    if runs_dir_path.exists(): # Сохраненные результаты есть
        pl_result = load_plres_exp_from_yaml(exp_id = exp_id)
        print(f"Загружены результаты эксперимента: {exp_id}")
        if pl_result is None:
            raise ValueError(f"Не найдены результаты эксперимента: {exp_id}")
        if pl_result.exp_spec.use_wer:
            total_wer = calc_wer_total(pl_res_exp = pl_result)
    else: # Сохраненного результата нет, запускаем бенчмарк и сохраняем результаты
        print("Сохраненные результаты отсутствуют, запускается бенчмарк...")
        audio_path = BASE_DIR / "dataset" / "speaker001.opus"
        # audio_path = Path(AUDIO_PATH_ORACLE_EMPTY)
        gt_file = BASE_DIR / "dataset" / "speaker001.opus.yaml"
        exp_specs = [
            ExperimentSpec(
                spec_id = f"{audio_path.stem}_oracle_vad_only",
                audio_path = str(audio_path),
                ground_truth_path = str(gt_file),
                use_oracle_vad = True,
                # use_oracle_asr = True,
                # use_oracle_diarization = True,
                # pipeline_type = PipelineType.ASR_PIPELINE,
                pipeline_type = PipelineType.CENTRIOD_DIARIZ_PIPELINE,
                use_wer = True,
                use_der = True,
                # speaker_repo_type = SpeakerRepoType.DB_SQLITE,
            ),
            ExperimentSpec(
                spec_id = f"{audio_path.stem}_evaluation",
                audio_path = str(audio_path),
                ground_truth_path = str(gt_file),
                # use_oracle_vad = True,
                # use_oracle_asr = True,
                # use_oracle_diarization = True,
                # pipeline_type = PipelineType.ASR_PIPELINE,
                pipeline_type = PipelineType.CENTRIOD_DIARIZ_PIPELINE,
                use_wer = True,
                use_der = True,
                # speaker_repo_type = SpeakerRepoType.DB_SQLITE,
            ),
        ]

        # Отправляем exp_specs в очередь на выполнение...
        exp_runner = ExperimentRunner(exp_specs)
        for pl_result in exp_runner.run_single_combination():
            exp_id = pl_result.exp_id

            # Сохраняем результат в папку runs
            export_plres_exp_to_yaml(plres = pl_result)
            print(f"Кэш сохранен в папке: {EXP_SINGLE_RUNS_BASE_DIR / exp_id}")

            # Запускаем расчет метрик
            if pl_result.exp_spec.use_wer:
                total_wer = calc_wer_total(pl_res_exp = pl_result)
                # Сохраняем рассчитанные метрики wer
                export_metrics_wer_to_yaml(metrics_exp_wer = total_wer, exp_id = exp_id)
                # print_exp_wer_report(pl_res_exp=pl_result, total_wer=total_wer)
            if pl_result.exp_spec.use_der:
                # total_der = calculate_speaker_confusion(pl_res_exp = pl_result)
                total_der = calculate_frame_based_der(
                    pl_res_exp = pl_result,
                    detailed_errors = True
                )
                # Сохраняем рассчитанные метрики der
                export_metrics_der_to_yaml(metrics_exp_der = total_der, exp_id = exp_id)
                # print_exp_der_report(total_der=total_der)

            # Запускаем генерацию отчета по эксперименту и его сохранение
            generate_simple_markdown_report(
                pl_res_exp=pl_result,
                metric_wer=total_wer,
                metric_der=total_der
            )

            generate_series_markdown_report()


if __name__ == "__main__":
    main()
