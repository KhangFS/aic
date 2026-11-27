from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool, cpu_count
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent / "project" / "VIDEO"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import soundfile as sf
except ImportError:
    print("Lỗi: Thư viện 'soundfile' chưa được cài đặt. Vui lòng chạy: pip install soundfile")
    sys.exit(1)

try:
    from modules.asr.extract_audio import extract_audio
    from modules.asr.transcribe import build_model, transcribe, post_process_text
except ImportError as e:
    if "faster_whisper" in str(e):
        print("Lỗi: Thư viện 'faster-whisper' chưa được cài đặt. Vui lòng chạy: pip install faster-whisper")
    else:
        print(f"Lỗi import trong ASR: {e}. Hãy chắc chắn bạn đã chạy 'pip install -r requirements.txt'")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


@dataclass
class ASRTaskResult:
    video_id: str
    status: str
    audio_duration: float = 0.0
    segment_count: int = 0
    processing_time: float = 0.0
    error_message: str | None = None
    data: list[dict[str, Any]] | None = None


@dataclass
class GlobalStats:
    total_videos: int = 0
    processed_videos: int = 0
    skipped_videos: int = 0
    failed_videos: int = 0
    total_audio_duration: float = 0.0
    total_segments: int = 0
    start_time: float = field(default_factory=time.time)

    def update(self, result: ASRTaskResult) -> None:
        if result.status == "success":
            self.processed_videos += 1
            self.total_audio_duration += result.audio_duration
            self.total_segments += result.segment_count
        elif result.status == "skipped":
            self.skipped_videos += 1
        elif result.status == "failed":
            self.failed_videos += 1

    def display(self) -> None:
        total_duration = time.time() - self.start_time

        print("\n" + "=" * 50)
        print("--- ASR Pipeline Summary ---")
        print(f"Total execution time: {total_duration:.2f} seconds")
        print("-" * 25)
        print(f"Videos Found:         {self.total_videos}")
        print(f"Videos Processed:     {self.processed_videos}")
        print(f"Videos Skipped:       {self.skipped_videos}")
        print(f"Videos Failed:        {self.failed_videos}")
        print("-" * 25)
        print(f"Total Audio Duration: {self.total_audio_duration / 60:.2f} minutes")
        print(f"Total Segments Found: {self.total_segments}")
        print("=" * 50)


def process_video_asr(
    video_id: str,
    video_path: Path,
    audio_dir: Path,
    metadata_dir: Path,
    force: bool,
) -> ASRTaskResult:
    start_time = time.time()
    audio_path = audio_dir / f"{video_id}.wav"

    output_json_path = metadata_dir / f"{video_id}.asr.json"
    if output_json_path.exists() and not force:
        logger.info("ASR results for '%s' already exist. Skipping.", video_id)
        try:
            with open(output_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ASRTaskResult(video_id=video_id, status="success", data=data)
        except Exception as e:
            logger.warning("Failed to load existing ASR JSON for '%s': %s. Re-processing.", video_id, e)

    try:
        if video_path:
            if not audio_path.exists() or force:
                logger.info("Extracting audio from '%s'...", video_path.name)
                audio_result = extract_audio(video_path, audio_path)
                if not audio_result["success"]:
                    raise RuntimeError(f"Audio extraction failed: {audio_result['error']}")
            else:
                logger.info("Audio file for '%s' already exists, skipping extraction.", video_id)
        else:
            logger.info("Processing existing audio file: '%s'", audio_path.name)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for '{video_id}' and no video source provided.")

        # --- Tham số VAD: nhạy hơn, không ngắt câu vụn ---
        vad_parameters = {
            "threshold": 0.5,               # Hạ từ 0.9 -> 0.5 để bắt trọn giọng nói nhỏ
            "min_silence_duration_ms": 500,  # Tăng từ 80 -> 500ms để ghép câu hoàn chỉnh
            "speech_pad_ms": 200,            # Đệm 200ms đầu/cuối câu thoại
        }

        # --- Tham số Whisper tối ưu cho tiếng Việt ---
        transcription_options = {
            "language": "vi",
            "beam_size": 5,
            "initial_prompt": "Đây là một đoạn ghi âm giọng đọc tiếng Việt, rõ ràng và mạch lạc.",
            "condition_on_previous_text": True, # Bật lại để có ngữ cảnh tốt hơn cho giọng đọc
            "repetition_penalty": 1.05, # Giảm nhẹ vì giọng đọc ít lặp từ hơn
            "temperature": (0.0, 0.2), # Giảm nhiệt độ để kết quả nhất quán hơn
            "no_speech_threshold": 0.5, # Giảm nhẹ để nhạy hơn với giọng nói
            "log_prob_threshold": -0.9, # Tăng nhẹ ngưỡng tin cậy
        }

        transcribed_segments = transcribe(
            audio_path, model, show_progress=False,
            vad_filter=True, vad_parameters=vad_parameters,
            **transcription_options
        )

        # Lọc và định dạng các segment đầu ra
        # Chỉ giữ lại segment có confidence >= 0.4 (avg_logprob >= -0.916)
        MIN_CONFIDENCE = 0.4
        formatted_segments = []
        for seg in transcribed_segments:
            confidence = math.exp(seg["avg_logprob"]) if seg.get("avg_logprob") is not None else 0.0
            if confidence < MIN_CONFIDENCE:
                logger.debug(
                    "Dropping low-confidence segment [%.2f->%.2f]: confidence=%.3f",
                    seg.get("start", 0), seg.get("end", 0), confidence,
                )
                continue
            formatted_segments.append({
                "start_second": seg.get("start"),
                "end_second": seg.get("end"),
                # Áp dụng xử lý hậu kỳ để sửa lỗi và chuẩn hóa văn bản
                "text": post_process_text(seg.get("text", "").strip()),
                "confidence": round(confidence, 4),
            })


        duration = 0.0
        try:
            info = sf.info(str(audio_path))
            duration = info.duration
        except Exception as e:
            logger.warning("Could not read audio duration for '%s': %s", video_id, e)

        processing_time = time.time() - start_time

        # Lưu file JSON kết quả cho video này để hỗ trợ resume
        try:
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(formatted_segments, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Could not save intermediate JSON for '%s': %s", video_id, e)

        result = ASRTaskResult(
            video_id=video_id,
            status="success",
            audio_duration=duration,
            segment_count=len(formatted_segments),
            processing_time=processing_time,
            data=formatted_segments,
        )
        logger.info(
            "Processed '%s' (%.2fs audio, %d segments) in %.2fs",
            video_id, result.audio_duration, result.segment_count, result.processing_time
        )
        return result

    except Exception as e:
        logger.error("Failed to process video '%s': %s", video_id, e, exc_info=False)
        return ASRTaskResult(video_id=video_id, status="failed", error_message=str(e))


def init_worker(model_size: str, device: str, gpu_devices: list[int]) -> None:
    global model
    import os
    from multiprocessing import current_process

    proc_identity = current_process()._identity
    worker_idx = proc_identity[0] - 1 if proc_identity else 0
    assigned_gpu = gpu_devices[worker_idx % len(gpu_devices)]

    if device == "cuda" and assigned_gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(assigned_gpu)
        effective_gpu_idx = 0
    else:
        effective_gpu_idx = assigned_gpu

    logger.info(
        "Initializing worker process with model '%s' on %s (physical GPU %d)",
        model_size,
        device,
        assigned_gpu,
    )
    model = build_model(model_size, device, device_index=effective_gpu_idx)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full ASR pipeline on all videos."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("/mlcv1/Datasets/HCMAI25/full/"),
        help="Directory containing raw video files.",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=PROJECT_ROOT / "storage" / "audio",
        help="Directory to store intermediate audio files.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=PROJECT_ROOT / "storage" / "metadata",
        help="Directory to save the output ASR JSON files.",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="medium",
        help="Faster-Whisper model size (e.g., 'tiny', 'base', 'medium', 'large-v3').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run the model on ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--gpu-device",
        type=int,
        default=0,
        help="The specific GPU device index to use (e.g., 0, 1). Only used if --device is 'cuda'.",
    )
    parser.add_argument(
        "--gpu-devices",
        type=int,
        nargs="+",
        default=None,
        help="List of GPU device indices to distribute workers across (e.g., 0 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() // 4),
        help="Number of parallel processes to use.",
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Force reprocessing of all files."
    )
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=Path("./key_frame"),
        help="Directory containing target keyframe subdirectories (e.g., ./key_frame). Only these videos will be processed.",
    )
    # Parse arguments only if the script is run directly
    # When imported, we'll use the default values.
    args = parser.parse_args(args=None if __name__ == "__main__" else [])

    gpu_devices_list = args.gpu_devices if args.gpu_devices else [args.gpu_device]

    if not args.videos_dir.is_dir():
        logger.critical("Videos directory not found: %s", args.videos_dir)
        sys.exit(1)

    video_paths = {p.stem: p for p in args.videos_dir.glob("*.mp4")}
    audio_paths = {p.stem: p for p in args.audio_dir.glob("*.wav")}
    all_ids = sorted(list(video_paths.keys() | audio_paths.keys()))

    if args.keyframes_dir.is_dir():
        target_ids = {d.name for d in args.keyframes_dir.iterdir() if d.is_dir()}
        if target_ids:
            all_ids = sorted([vid for vid in all_ids if vid in target_ids])
            logger.info("Restricting ASR to %d target video(s) found in %s.", len(all_ids), args.keyframes_dir)

    if not all_ids:
        logger.warning("No target video/audio files found to process.")
        sys.exit(0)

    stats = GlobalStats(total_videos=len(all_ids))
    logger.info(
        "Found %d unique items to process from %d video(s) and %d audio file(s). Using %d worker(s) across GPU(s) %s.",
        len(all_ids), len(video_paths), len(audio_paths), args.workers, gpu_devices_list
    )

    tasks = []
    for video_id in all_ids:
        video_path = video_paths.get(video_id)
        tasks.append((video_id, video_path, args.audio_dir, args.metadata_dir, args.force))

    device = args.device
    if device == "auto":
        from modules.asr.transcribe import resolve_device
        device = resolve_device()

    with Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(args.model_size, device, gpu_devices_list),
    ) as pool:
        results = list(
            tqdm(
                pool.starmap(process_video_asr, tasks),
                total=len(tasks),
                desc="Transcribing Videos",
            )
        )

    for result in results:
        stats.update(result)

    successful_results = {
        res.video_id: res.data for res in results if res.status == "success" and res.data
    }

    if successful_results:
        args.metadata_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = args.metadata_dir / "asr_results.json"
        logger.info("Saving combined ASR results for %d item(s) to %s", len(successful_results), final_output_path)
        with final_output_path.open("w", encoding="utf-8") as f:
            json.dump(successful_results, f, ensure_ascii=False, indent=2)

        # Lưu bản sao ra ./Storage/asr_results.json và ./asr_results.json
        storage_dir = Path("./Storage")
        storage_dir.mkdir(parents=True, exist_ok=True)
        try:
            for extra_path in [storage_dir / "asr_results.json", Path("./asr_results.json")]:
                with extra_path.open("w", encoding="utf-8") as f:
                    json.dump(successful_results, f, ensure_ascii=False, indent=2)
                logger.info("✅ Đã lưu kết quả ASR tại: %s", extra_path)
        except Exception as e:
            logger.warning("Không thể tạo bản sao ASR tại storage: %s", e)

    stats.display()

    if stats.failed_videos > 0:
        logger.error("%d video(s) failed to process. Check logs for details.", stats.failed_videos)
        sys.exit(1)


if __name__ == "__main__":
    import multiprocessing
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()