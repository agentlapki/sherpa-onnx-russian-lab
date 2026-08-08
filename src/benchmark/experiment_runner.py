"""Модуль с раннером бенчмарков"""
# Запуск: PYTHONPATH=src python src/benchmark/experiment_runner.py
from pathlib import Path
from collections.abc import Generator
from config import PipelineType, PipelineConfig, config
from pipeline_vad import (
    BaseVadPipeline,
    AsrPipeline,
    CentroidDiarizationPipeline,
)
import common_utils
from benchmark.dataset_entities import AudioSegmentMarkup
from benchmark.dataset_storage import (
    load_scenario_from_yaml,
    load_markup_from_yaml,
)
from benchmark.experiment_entities import (
    ExperimentSpec,
    ExperimentTask,
    PipelineResultExperiment,
)


class ExperimentRunner:
    """Класс обеспечивает запуск бенчмарков"""
    def __init__(self) -> None:
        self.experiment_tasks: list[ExperimentTask] = []

    def load_ground_truth(self, gt_file_path: str) -> list[AudioSegmentMarkup]:
        """Загружает эталонную разметку по пути к файлу с разметкой"""
        gt_markup: list[AudioSegmentMarkup]
        if "speaker00" in gt_file_path and ".opus.yaml" in gt_file_path:
            # Если в имени файла есть фрагменты имени исходных аудиофайлов
            # То загружаем эталонную разметку из рзметки исходного аудиофайла
            _, audio_file = load_markup_from_yaml(gt_file_path)
            gt_markup = audio_file.segments
            # Создаем новый список без объектов с phrase_id == 0
            # gt_markup = [seg for seg in gt_markup if seg.phrase_id != 0]
        else:
            gt_markup = []
            # Загружаем эталонную размету из сценария
            gt_scenario = load_scenario_from_yaml(gt_file_path)
            # Конвертируем эталонную разметку в список AudioSegment
            for gt_episode in gt_scenario.episodes:
                for gt_event in gt_episode.events:
                    gt_markup.append(
                        AudioSegmentMarkup(
                            # ToDo: исправить костыль, из за отсутствия speaker_id в разметке
                            speaker_id = gt_event.file_id,
                            audio_file_id = gt_event.file_id,
                            start_time = gt_event.start,
                            end_time = gt_event.end,
                            text = gt_event.text,
                        )
                    )
        return gt_markup

    def add_experiment_task(self, exp_spec: ExperimentSpec) -> ExperimentTask:
        """Создает задачу эксперимента на основе спецификации бенчмарка"""
        pl_config = config.get_new_pipeline_config(
            vad_model_name = exp_spec.vad_model_name,
            asr_model_name = exp_spec.asr_model_name,
            embed_model_name = exp_spec.embed_model_name,
            segmentation_model_name = exp_spec.segmentation_model_name,
        )
        pl_config.vad.use_oracle = exp_spec.use_oracle_vad
        pl_config.asr.use_oracle = exp_spec.use_oracle_asr
        pl_config.diar_vad.use_oracle = exp_spec.use_oracle_diarization
        pl_config.diar_vad.speaker_repo_type = exp_spec.speaker_repo_type
        pl_config.runtime.pipeline_type = exp_spec.pipeline_type

        exp_task = ExperimentTask(
            exp_spec=exp_spec,
            pl_config=pl_config
        )
        self.experiment_tasks.append(exp_task)

        return exp_task

    def get_result_exp_id(self, plres: PipelineResultExperiment) -> str:
        """Конструирует имя папки на основе данных из результатов эксперимента"""
        time = plres.start_time.strftime("%Y%m%d-%H%M%S")
        dataset = plres.exp_spec.dataset_view
        pl_type = plres.pl_config.runtime.pipeline_type.value
        if plres.pl_config.vad.use_oracle:
            vad = "vadorc"
        else:
            vad = plres.pl_config.vad.model_short_name
        if plres.pl_config.asr.use_oracle:
            asr = "asrorc"
        else:
            asr = plres.pl_config.asr.model_short_name
        if plres.pl_config.diar_vad.use_oracle:
            embed = "emborc"
        else:
            embed = plres.pl_config.embed.model_short_name
        exp_id = f"{time}_{dataset}_{pl_type}_{vad}_{asr}_{embed}"
        return exp_id

    def run_experiment_task(self, exp_task: ExperimentTask) -> PipelineResultExperiment:
        """Запуск и выполнение одной задачи эксперимента"""
        print(f"Начинаем эксперимент: {exp_task.exp_spec.spec_id}")
        audio_path = exp_task.exp_spec.audio_path
        print(f"Путь к аудио: {audio_path}")

        # Создаем пайплайн под конкретный аудиофайл с его GT (для оракулов)
        pl_config = exp_task.pl_config
        pl: BaseVadPipeline
        if pl_config.runtime.pipeline_type is PipelineType.ASR_PIPELINE:
            pl = AsrPipeline(pl_config = pl_config)
        elif pl_config.runtime.pipeline_type is PipelineType.CENTRIOD_DIARIZ_PIPELINE:
            pl = CentroidDiarizationPipeline(pl_config = pl_config)
        else:
            raise ValueError(f"Неизвестный тип пайплайна: {pl_config.runtime.pipeline_type}")

        # Если задана эталонная разметка, то загружаем ее
        if exp_task.exp_spec.ground_truth_path is not None:
            gt_markup = self.load_ground_truth(exp_task.exp_spec.ground_truth_path)
        else:
            gt_markup = None

        # Выполняем инференс
        print("Запускаем пайплайн...")
        for seg in pl.run_as_stream(audio_path = audio_path, markup_segments = gt_markup):
            ts_start = common_utils.format_timestamp(seg.start_time)
            ts_end = common_utils.format_timestamp(seg.end_time)
            if seg.speaker:
                print(
                    f"[{ts_start}-{ts_end}] {seg.speaker.name} ({seg.cos_similarity:.2f}): "
                    f"{seg.text}"
                )
            else:
                print(f"[{ts_start}-{ts_end}] Unknown ({seg.cos_similarity:.2f}): {seg.text}")
        # Конвертирует результат пайплайна в PipelineResultExperiment
        pipeline_result_exp = PipelineResultExperiment(**pl.pipeline_result.__dict__)
        pipeline_result_exp.exp_spec = exp_task.exp_spec
        pipeline_result_exp.exp_id = self.get_result_exp_id(plres = pipeline_result_exp)

        print(f"Время распознавания: {pipeline_result_exp.proc_time:.6f} секунд")

        return pipeline_result_exp

    def run_all_experiment_tasks(self) -> Generator[PipelineResultExperiment, None, None]:
        """Запуск и выполнение всех задач эксперимента"""
        print(f"Начинаем перебор и запуск всех experiment_specs, {len(self.experiment_tasks)} штук")
        curr_exp_task_number = 0
        for exp_task in self.experiment_tasks:
            curr_exp_task_number += 1
            print(f"Эксперимент {curr_exp_task_number} из {len(self.experiment_tasks)}")
            pipeline_result_exp = self.run_experiment_task(exp_task=exp_task)
            yield pipeline_result_exp

def main() -> None:
    """Точка входа для тестирования в ходе разработки"""
    # Оркестратор просто итерируется по плоскому списку спецификаций
    # audio_path = "dataset/scenario_recipe_1spk_monologue.opus"
    # gt_file = "dataset/scenario_recipe_1spk_monologue.yaml"
    audio_path = "dataset/speaker002.opus"
    gt_file = "dataset/speaker002.opus.yaml"
    exp_runner = ExperimentRunner()
    exp_task = exp_runner.add_experiment_task(
        exp_spec=ExperimentSpec(
            spec_id = f"{Path(audio_path).stem}_oracle_vad_only",
            audio_path = audio_path,
            ground_truth_path = gt_file,
            use_oracle_vad = True,
            pipeline_type = PipelineType.ASR_PIPELINE,
        )
    )

    # Запускаем задачи эксперимента на выполнение...
    exp_runner.run_all_experiment_tasks()

if __name__ == "__main__":
    main()
