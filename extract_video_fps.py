"""
extract_video_fps.py
Kiểm tra và tạo bảng tra cứu FPS thực tế riêng cho các video thuộc nhóm L* (L00_V000, L01_V001,...).
Tự động lưu 'video_fps_mapping.json' để dùng làm chuẩn tính Frame ID:
Frame ID = int(round(timestamp * fps))
"""

from __future__ import annotations
import os
import json
import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FPS_FILE = os.path.join(BASE_DIR, "video_fps_mapping.json")
VIDEO_SEARCH_DIRS = [
    "/mlcv1/Datasets/HCMAI25/full/",
    os.path.join(BASE_DIR, "project/VIDEO/storage/videos"),
    os.path.join(BASE_DIR, "Storage/videos")
]
METADATA_PATH = os.path.join(BASE_DIR, "metadata.json")

def is_target_video(video_id: str) -> bool:
    """Chỉ lọc duy nhất các video thuộc tập L* (Ví dụ: L00_V000, L01_V028, L10_V001,...)."""
    if not video_id:
        return False
    v_id = str(video_id).strip().upper()
    return v_id.startswith("L")

def calculate_fps_from_metadata(metadata_path: str) -> Dict[str, float]:
    """Tính toán FPS thực tế của từng video L* dựa theo mốc frame_idx và timestamp trong metadata."""
    fps_est_map = {}
    if not os.path.exists(metadata_path):
        return fps_est_map

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        v_ratios = {}
        for item in metadata:
            v_id = item.get("video_id")
            if not is_target_video(v_id):
                continue

            f_idx = item.get("frame_idx", 0)
            ts = item.get("timestamp", 0.0)

            if f_idx > 0 and ts > 0.0:
                ratio = float(f_idx) / float(ts)
                if 1.0 <= ratio <= 120.0:
                    if v_id not in v_ratios:
                        v_ratios[v_id] = []
                    v_ratios[v_id].append(ratio)

        for v_id, ratios in v_ratios.items():
            if ratios:
                ratios.sort()
                median_fps = ratios[len(ratios) // 2]
                fps_est_map[v_id] = round(median_fps, 2)

    except Exception as e:
        logger.error(f"Lỗi đọc metadata.json: {e}")

    return fps_est_map

def scan_video_paths() -> Dict[str, str]:
    """Quét tìm đường dẫn file video gốc L*."""
    video_paths = {}
    valid_exts = {".mp4", ".mkv", ".avi", ".mov"}

    for folder in VIDEO_SEARCH_DIRS:
        if not os.path.exists(folder):
            continue
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in valid_exts:
                            v_id = os.path.splitext(entry.name)[0]
                            if is_target_video(v_id):
                                video_paths[v_id] = entry.path.replace("\\", "/")
                    elif entry.is_dir(follow_symlinks=False):
                        try:
                            with os.scandir(entry.path) as sub_entries:
                                for sub_entry in sub_entries:
                                    if sub_entry.is_file(follow_symlinks=False):
                                        ext = os.path.splitext(sub_entry.name)[1].lower()
                                        if ext in valid_exts:
                                            v_id = os.path.splitext(sub_entry.name)[0]
                                            if is_target_video(v_id):
                                                video_paths[v_id] = sub_entry.path.replace("\\", "/")
                        except Exception:
                            pass
        except Exception as e:
            logger.warning(f"Lỗi khi quét {folder}: {e}")

    return video_paths

def build_fps_mapping() -> Dict[str, float]:
    """Xây dựng và lưu bảng tra cứu FPS chỉ cho các video L*."""
    logger.info("⚡ Đang phân tích chỉ mục FPS riêng cho tập video L*...")
    
    # 1. Tính toán FPS từ metadata gốc cho video L*
    fps_map = calculate_fps_from_metadata(METADATA_PATH)
    logger.info(f"✅ Đã trích xuất FPS chuẩn từ metadata cho {len(fps_map)} video L*.")

    # 2. Thử cập nhật OpenCV FPS cho các video L* nếu có file gốc
    video_paths = scan_video_paths()
    try:
        import cv2
        sample_count = 0
        for v_id, v_path in list(video_paths.items()):
            if v_id not in fps_map:
                try:
                    cap = cv2.VideoCapture(v_path)
                    if cap.isOpened():
                        fps = float(cap.get(cv2.CAP_PROP_FPS))
                        cap.release()
                        if 1.0 <= fps <= 120.0:
                            fps_map[v_id] = round(fps, 2)
                            sample_count += 1
                except Exception:
                    pass
        if sample_count > 0:
            logger.info(f"🎬 Đã bổ sung OpenCV FPS cho {sample_count} video L*.")
    except Exception:
        pass

    # Lưu kết quả ra file JSON
    with open(OUTPUT_FPS_FILE, "w", encoding="utf-8") as f:
        json.dump(fps_map, f, indent=2, ensure_ascii=False)

    logger.info(f"🎉 Đã lưu file '{OUTPUT_FPS_FILE}' cho {len(fps_map)} video L*!")
    return fps_map

_CACHED_FPS_MAP = None

def get_video_fps(video_id: str, default_fps: float = 25.0) -> float:
    """Tra cứu FPS chính xác của video L* từ file video_fps_mapping.json."""
    global _CACHED_FPS_MAP
    if _CACHED_FPS_MAP is None:
        if os.path.exists(OUTPUT_FPS_FILE):
            try:
                with open(OUTPUT_FPS_FILE, "r", encoding="utf-8") as f:
                    _CACHED_FPS_MAP = json.load(f)
            except Exception:
                _CACHED_FPS_MAP = {}
        else:
            _CACHED_FPS_MAP = build_fps_mapping()

    return float(_CACHED_FPS_MAP.get(video_id, default_fps))

def calculate_frame_id(video_id: str, timestamp: float, default_fps: float = 25.0) -> int:
    """Tính Frame ID chuẩn = int(round(timestamp * fps)) dành riêng cho video L*."""
    fps = get_video_fps(video_id, default_fps=default_fps)
    return max(0, int(round(float(timestamp) * fps)))

if __name__ == "__main__":
    build_fps_mapping()
