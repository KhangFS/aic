from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings

import os
import sys

# Ensure PARSeq strhub module is available to all workers
PARSE_PATH = "/home/huytg/.cache/torch/hub/baudm_parseq_main"
if PARSE_PATH not in sys.path:
    sys.path.insert(0, PARSE_PATH)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONPATH"] = f"{PARSE_PATH}:{os.environ.get('PYTHONPATH', '')}"

warnings.filterwarnings("ignore", message=".*torch.quantize_per_tensor.*")
warnings.filterwarnings("ignore", message=".*'pin_memory' argument is set as true.*")
from dataclasses import dataclass, field
from multiprocessing import Pool, cpu_count, current_process
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent / "project" / "VIDEO"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from modules.ocr.ocr_engine import OCREngine
    from modules.ocr.deduplicate import deduplicate_ocr_results
except ImportError as e:
    if "cv2" in str(e):
        print("Lỗi: Thư viện 'opencv-python' chưa được cài đặt. Vui lòng chạy: pip install opencv-python")
    else:
        print(f"Lỗi import trong OCR: {e}. Hãy chắc chắn bạn đã chạy 'pip install -r requirements.txt'")
    sys.exit(1)

SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp"]

main_logger = logging.getLogger(__name__)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
main_logger.addHandler(handler)
main_logger.setLevel(logging.INFO)


@dataclass
class OCRTaskResult:
    video_id: str
    status: str  # "success", "skipped", "failed"
    frame_count: int = 0
    ocr_success_frames: int = 0
    deduplicated_count: int = 0
    avg_confidence: float = 0.0
    avg_ocr_time: float = 0.0
    error_message: str | None = None
    data: dict | None = None


@dataclass
class GlobalStats:
    total_videos: int = 0
    processed_videos: int = 0
    skipped_videos: int = 0
    failed_videos: int = 0
    total_frames: int = 0
    total_ocr_success_frames: int = 0
    total_deduplicated_ocr: int = 0
    total_processing_time: float = 0.0
    start_time: float = field(default_factory=time.time)

    def update(self, result: OCRTaskResult) -> None:
        if result.status == "success":
            self.processed_videos += 1
            self.total_frames += result.frame_count
            self.total_ocr_success_frames += result.ocr_success_frames
            self.total_deduplicated_ocr += result.deduplicated_count
            self.total_processing_time += result.avg_ocr_time * result.frame_count
        elif result.status == "skipped":
            self.skipped_videos += 1
        elif result.status == "failed":
            self.failed_videos += 1

    def display(self) -> None:
        end_time = time.time()
        duration = end_time - self.start_time

        print("\n" + "=" * 50)
        print("--- OCR Pipeline Summary ---")
        print(f"Total execution time: {duration:.2f} seconds")
        print("-" * 25)
        print(f"Videos Found:         {self.total_videos}")
        print(f"Videos Processed:     {self.processed_videos}")
        print(f"Videos Skipped:       {self.skipped_videos}")
        print(f"Videos Failed:        {self.failed_videos}")
        print("-" * 25)
        print(f"Total Frames Processed: {self.total_frames}")
        print(f"Frames with OCR:      {self.total_ocr_success_frames}")
        print(f"Deduplicated Texts:   {self.total_deduplicated_ocr}")
        print("=" * 50)


def init_worker(debug_mode: bool, silent_mode: bool, gpu_devices: list[int]) -> None:
    global ocr_engine
    import os
    proc_identity = current_process()._identity
    worker_idx = proc_identity[0] - 1 if proc_identity else 0
    assigned_gpu = gpu_devices[worker_idx % len(gpu_devices)]

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        if assigned_gpu >= 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(assigned_gpu)
            effective_gpu = 0
        else:
            effective_gpu = -1
    else:
        effective_gpu = 0

    if silent_mode:
        logging.getLogger("easyocr").setLevel(logging.WARNING)
    main_logger.info("Initializing worker process %s on physical GPU %s...", current_process().pid, assigned_gpu)
    config = {
        "provider": "deepsolo_parseq",
        "gpu_device": effective_gpu,
        "debug": debug_mode,
        "cache_enabled": False 
    }
    ocr_engine = OCREngine(config=config)
    main_logger.info("Worker %s initialized successfully on physical GPU %s.", current_process().pid, assigned_gpu)

def process_video_ocr(
    video_id: str,
    video_keyframes_dir: Path,
    metadata_dir: Path,
    log_to_file: bool,
    debug_mode: bool,
    force: bool,
    silent_mode: bool,
) -> OCRTaskResult:
    output_path = metadata_dir / f"{video_id}.ocr.json"
    if output_path.exists() and not force:
        return OCRTaskResult(video_id=video_id, status="skipped")

    worker_logger = logging.getLogger(f"worker.{current_process().pid}")
    worker_logger.propagate = False

    if log_to_file:
        log_dir = PROJECT_ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / f"ocr_{video_id}.log"

        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        worker_logger.addHandler(file_handler)
        worker_logger.setLevel(logging.DEBUG if debug_mode else logging.INFO)
    else:
        worker_logger.addHandler(logging.NullHandler())

    image_paths = sorted([
        p for p in video_keyframes_dir.glob("*") if p.suffix.lower() in SUPPORTED_IMAGE_FORMATS
    ])

    if not image_paths:
        worker_logger.warning("Skipping '%s': No image files found in %s.", video_id, video_keyframes_dir)
        worker_logger.debug("Folder scanned: %s", video_keyframes_dir)
        worker_logger.debug("Number of jpg files: %d", len(list(video_keyframes_dir.glob('*.jpg'))))
        worker_logger.debug("Number of jpeg files: %d", len(list(video_keyframes_dir.glob('*.jpeg'))))
        worker_logger.debug("Number of png files: %d", len(list(video_keyframes_dir.glob('*.png'))))
        worker_logger.debug("Number of bmp files: %d", len(list(video_keyframes_dir.glob('*.bmp'))))

        return OCRTaskResult(video_id=video_id, status="skipped", error_message="No image files found")

    if not log_to_file:
        print("\n" + "=" * 50)
        print(f"Processing Video: {video_id}")
        print(f"Frames Found: {len(image_paths)}")

    try:
        formatted_results = {}
        total_ocr_time = 0
        ocr_success_frames = 0

        for image_path in tqdm(image_paths, desc=f"OCRing '{video_id}'", leave=False, disable=(silent_mode or log_to_file)):
            frame_result = ocr_engine.process_image(image_path, video_name=video_id)
            if frame_result:
                if frame_result.text_blocks:
                    # Frame có chứa text
                    combined_text = " | ".join(block.text for block in frame_result.text_blocks)
                    avg_confidence = sum(block.confidence for block in frame_result.text_blocks) / len(frame_result.text_blocks)

                    formatted_results[frame_result.frame_name] = {
                        "text": combined_text,
                        "confidence": avg_confidence
                    }
                    ocr_success_frames += 1
                else:
                    # Frame không có text
                    formatted_results[frame_result.frame_name] = {
                        "text": "",
                        "confidence": 0.0
                    }
                total_ocr_time += frame_result.processing_time
            else:
                # Lỗi xử lý frame
                # Bỏ qua các frame bị lỗi xử lý để không ghi vào JSON
                continue

        frame_count = len(image_paths)
        avg_ocr_time = total_ocr_time / ocr_success_frames if ocr_success_frames > 0 else 0

        all_confidences = [
            res['confidence'] for res in formatted_results.values()
        ]
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0

        worker_logger.info("--- Video %s Summary ---", video_id)
        worker_logger.info("Total Frames: %d", frame_count)
        worker_logger.info("Frames with OCR: %d", ocr_success_frames)
        worker_logger.info("Frames without OCR: %d", frame_count - ocr_success_frames)
        worker_logger.info("Average OCR Time per Frame: %.3fs", avg_ocr_time)
        worker_logger.info("Average Text Block Confidence: %.2f", avg_confidence)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump({video_id: formatted_results}, f, ensure_ascii=False, indent=2)

        return OCRTaskResult(
            video_id=video_id,
            status="success",
            frame_count=frame_count,
            ocr_success_frames=ocr_success_frames,
            deduplicated_count=len(formatted_results),
            avg_confidence=avg_confidence,
            avg_ocr_time=avg_ocr_time,
            data=formatted_results,
        )
    except Exception as e:
        worker_logger.critical("A critical error occurred while processing video '%s'.", video_id, exc_info=True)
        return OCRTaskResult(video_id=video_id, status="failed", error_message=str(e))


def process_video_ocr_star(args_tuple):
    return process_video_ocr(*args_tuple)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full OCR pipeline on all videos in the keyframes directory."
    )
    default_kf_dir = Path("./key_frame") if Path("./key_frame").exists() else (Path("./new_frame2") if Path("./new_frame2").exists() else PROJECT_ROOT / "storage" / "keyframes")
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=default_kf_dir,
        help="Directory containing video keyframe subdirectories.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=PROJECT_ROOT / "storage" / "metadata",
        help="Directory to save the output OCR JSON files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() // 2),
        help="Number of parallel processes to use.",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force reprocessing of videos that already have an output file.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging for worker processes.",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Suppress initialization logs and only show progress bars.",
    )
    parser.add_argument(
        "--gpu-device",
        type=int,
        default=0,
        help="The specific GPU device index to use (e.g., 0, 1).",
    )
    parser.add_argument(
        "--gpu-devices",
        type=int,
        nargs="+",
        default=None,
        help="List of GPU device indices to distribute workers across.",
    )
    parser.add_argument(
        "--slice-index",
        type=int,
        default=0,
        help="Index of current slice (0-indexed).",
    )
    parser.add_argument(
        "--num-slices",
        type=int,
        default=1,
        help="Total number of data slices.",
    )
    # Parse arguments only if the script is run directly
    # When imported, we'll use the default values.
    args = parser.parse_args(args=None if __name__ == "__main__" else [])

    gpu_devices_list = args.gpu_devices if args.gpu_devices else [args.gpu_device]

    if not args.keyframes_dir.is_dir():
        main_logger.critical("Keyframes directory not found: %s", args.keyframes_dir)
        sys.exit(1)

    video_dirs = []
    with os.scandir(args.keyframes_dir) as it:
        for entry in it:
            if entry.is_dir() and not entry.name.startswith("."):
                video_dirs.append(Path(entry.path))
    video_dirs.sort()

    if not video_dirs:
        main_logger.warning("No video directories containing keyframes found in %s.", args.keyframes_dir)
        sys.exit(0)

    # Slice video directories if specified
    if args.num_slices > 1:
        video_dirs = [d for i, d in enumerate(video_dirs) if i % args.num_slices == args.slice_index]

    storage_path = Path(f"./Storage/ocr_results_{args.slice_index}.json") if args.num_slices > 1 else Path("./Storage/ocr_results.json")
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    saved_dict = {}
    if storage_path.exists():
        try:
            with storage_path.open("r", encoding="utf-8") as f:
                saved_dict = json.load(f)
        except Exception:
            saved_dict = {}

    pending_dirs = [d for d in video_dirs if args.force or d.name not in saved_dict]
    stats = GlobalStats(total_videos=len(video_dirs))
    main_logger.info(
        "Found %d video directories for slice %d/%d (%d already completed, %d pending). Using GPU %s.",
        len(video_dirs),
        args.slice_index + 1,
        args.num_slices,
        len(video_dirs) - len(pending_dirs),
        len(pending_dirs),
        gpu_devices_list,
    )

    if args.debug:
        main_logger.info("DEBUG mode is enabled. Worker logs will be verbose.")

    if not pending_dirs:
        main_logger.info("🎉 Tất cả các video trong slice đã được OCR hoàn tất trước đó!")
        sys.exit(0)

    tasks = [
        (d.name, d, args.metadata_dir, args.workers > 1, args.debug, args.force, args.silent)
        for d in pending_dirs
    ]

    results = []

    if args.workers > 1:
        main_logger.info("Running in parallel mode with real-time logging and incremental saving to %s", storage_path)
        sys.stdout.flush()
        with Pool(
            processes=args.workers,
            initializer=init_worker,
            initargs=(args.debug, args.silent, gpu_devices_list),
        ) as pool:
            for idx, res in enumerate(pool.imap_unordered(process_video_ocr_star, tasks, chunksize=1), 1):
                results.append(res)
                if res.status == "success" and res.data:
                    saved_dict[res.video_id] = res.data
                    try:
                        with storage_path.open("w", encoding="utf-8") as f:
                            json.dump(saved_dict, f, ensure_ascii=False, indent=2)
                    except Exception as e:
                        main_logger.warning("Could not incrementally save to %s: %s", storage_path, e)

                    msg = f"🎬 [{idx}/{len(tasks)}] Finished OCR for '{res.video_id}' | Text frames: {res.ocr_success_frames}/{res.frame_count} (Saved total: {len(saved_dict)} videos)"
                    print(msg, flush=True)
                    main_logger.info(msg)
                else:
                    msg = f"⚠️ [{idx}/{len(tasks)}] Video '{res.video_id}' status: {res.status}"
                    print(msg, flush=True)
                    main_logger.warning(msg)
                sys.stdout.flush()
    else:
        main_logger.info("Running in dedicated single-GPU worker mode.")
        init_worker(args.debug, args.silent, gpu_devices_list)
        for idx, task_args in enumerate(tasks, 1):
            res = process_video_ocr(*task_args)
            results.append(res)
            if res.status == "success" and res.data:
                saved_dict[res.video_id] = res.data
                try:
                    with storage_path.open("w", encoding="utf-8") as f:
                        json.dump(saved_dict, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    main_logger.warning("Could not incrementally save to %s: %s", storage_path, e)
                msg = f"🎬 [Slice {args.slice_index+1}/{args.num_slices}] [{idx}/{len(tasks)}] Finished OCR for '{res.video_id}' | Text frames: {res.ocr_success_frames}/{res.frame_count} (Total in slice: {len(saved_dict)})"
                print(msg, flush=True)
                main_logger.info(msg)
            else:
                msg = f"⚠️ [Slice {args.slice_index+1}/{args.num_slices}] [{idx}/{len(tasks)}] Video '{res.video_id}' status: {res.status}"
                print(msg, flush=True)
            sys.stdout.flush()

    for result in results:
        stats.update(result)

    successful_results = {}
    for json_file in args.metadata_dir.glob("*.ocr.json"):
        if json_file.name == "ocr_results.json":
            continue
        try:
            with json_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
                successful_results.update(data)
        except Exception:
            pass


    if successful_results:
        args.metadata_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = args.metadata_dir / "ocr_results.json"
        main_logger.info("Saving combined OCR results for %d video(s) to %s", len(successful_results), final_output_path)
        with final_output_path.open("w", encoding="utf-8") as f:
            json.dump(successful_results, f, ensure_ascii=False, indent=2)

        # Lưu bản sao ra ./Storage/ocr_results.json, ./key_frame/ocr_results.json và ./ocr_results.json
        storage_dir = Path("./Storage")
        storage_dir.mkdir(parents=True, exist_ok=True)
        try:
            for extra_path in [storage_dir / "ocr_results.json", Path("./key_frame/ocr_results.json"), Path("./ocr_results.json")]:
                with extra_path.open("w", encoding="utf-8") as f:
                    json.dump(successful_results, f, ensure_ascii=False, indent=2)
                main_logger.info("✅ Đã lưu kết quả OCR tại: %s", extra_path)
        except Exception as e:
            main_logger.warning("Không thể tạo bản sao OCR tại storage: %s", e)

    stats.display()

    if stats.failed_videos > 0:
        main_logger.error("%d video(s) failed to process. Check 'logs/' directory for details.", stats.failed_videos)
        sys.exit(1)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except Exception:
        pass
    main()