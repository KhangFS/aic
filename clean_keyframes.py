import os
import glob
import json
import cv2
import numpy as np
from PIL import Image

import sys

# Tự động bật line-buffering để hỗ trợ ghi log thời gian thực khi chạy ngầm
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

def select_best_free_gpu():
    """
    Tự động kiểm tra và chọn GPU có VRAM rảnh nhiều nhất trước khi chạy.
    """
    try:
        import torch
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            best_gpu = 0
            max_free = 0
            for i in range(num_gpus):
                try:
                    free_mem, _ = torch.cuda.mem_get_info(i)
                    if free_mem > max_free:
                        max_free = free_mem
                        best_gpu = i
                except Exception:
                    pass
            torch.cuda.set_device(best_gpu)
            device_name = torch.cuda.get_device_name(best_gpu)
            free_gb = max_free / (1024 ** 3)
            print(f"🎯 [Auto GPU Selection] Chọn GPU {best_gpu} ({device_name}) | VRAM trống: {free_gb:.2f} GB", flush=True)
            return best_gpu
    except Exception as e:
        print(f"⚠️ Không thể kiểm tra GPU: {e}", flush=True)
    return None

JUNK_OCR_KEYWORDS = [
    "quảng cáo", "quang cao", "hotline", "tổng đài", "tong dai",
    "liên hệ quảng cáo", "liên hệ", "trang web", "website",
    "bản quyền", "copyright", "kính mời", "nhà tài trợ"
]

def compute_phash(image, hash_size=8):
    """
    Tính Perceptual Hash (pHash) cho 1 ảnh để so sánh độ tương đồng cấu trúc.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_lowfreq = dct[:hash_size, :hash_size]
    med = np.median(dct_lowfreq)
    diff = dct_lowfreq > med
    return diff

def hamming_distance(hash1, hash2):
    """
    Tính khoảng cách Hamming giữa 2 pHash.
    """
    return np.count_nonzero(hash1 != hash2)

def is_low_quality_frame(image, min_lum_var=15.0, min_sharpness=20.0):
    """
    Kiểm tra xem frame có bị lỗi toàn đen, toàn trắng, mờ/nhòe hay không.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 1. Kiểm tra độ sắc nét (Laplacian Variance)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < min_sharpness:
        return True, f"Mờ/Nhòe (Sharpness={sharpness:.1f})"

    # 2. Kiểm tra biến thiên độ sáng (Luminance Variance)
    std_dev = np.std(gray)
    if std_dev < min_lum_var:
        return True, f"Ảnh đơn sắc/Đen/Trắng (StdDev={std_dev:.1f})"

    return False, "OK"

def contains_junk_ocr(text):
    """
    Kiểm tra xem đoạn văn bản OCR của frame có chứa từ khóa quảng cáo/intro/outro hay không.
    """
    if not text:
        return False
    text_lower = text.lower()
    for kw in JUNK_OCR_KEYWORDS:
        if kw in text_lower:
            return True
    return False

import shutil

def clean_keyframes_folder(
    image_folder="./new_frame2",
    output_folder="./key_frame",
    metadata_json="./new_frame2/shots_metadata.json",
    phash_threshold=16
):
    """
    Quét toàn bộ keyframes từ image_folder, lọc bỏ frame rác/trùng lặp, 
    và lưu kết quả đã lọc vào thư mục mới output_folder (cấu trúc theo subfolders từng video_id) 
    cùng với file key_frame_metadata.json.
    """
    select_best_free_gpu()
    print(f"🧹 [Tiền xử lý] Đang quét dọn và lọc frame rác tại '{image_folder}'...", flush=True)
    print(f"📁 Ket qua se duoc luu vao thu muc moi: '{output_folder}'...", flush=True)

    # Tìm ảnh ở cả cấp thư mục phẳng và cấu trúc thư mục con video (subfolders)
    image_paths = sorted(
        glob.glob(os.path.join(image_folder, "*", "*.jpg")) +
        glob.glob(os.path.join(image_folder, "*.jpg")) +
        glob.glob(os.path.join(image_folder, "*", "*.png")) +
        glob.glob(os.path.join(image_folder, "*.png"))
    )

    if not image_paths:
        print("Không tìm thấy keyframes để lọc.", flush=True)
        return []

    os.makedirs(output_folder, exist_ok=True)

    valid_keyframes_map = {}  # mapping: normpath(old_path) -> new_relative_path
    removed_count = 0
    dup_count = 0

    # Gom nhóm theo đúng video_id chuẩn (Ví dụ: L21_V001, L21_V002, L30_V092)
    video_frames_map = {}
    for p in image_paths:
        parent_dir = os.path.basename(os.path.dirname(p))
        filename = os.path.basename(p)

        # Lấy video_id từ tên thư mục con nếu có (ví dụ: new_frame2/L21_V001/...)
        if parent_dir and parent_dir != os.path.basename(image_folder) and parent_dir != ".":
            video_id = parent_dir
        else:
            # Lấy video_id từ tên file phẳng (ví dụ: L21_V001_0045.jpg -> L21_V001)
            parts = filename.split("_")
            if len(parts) >= 3:
                video_id = f"{parts[0]}_{parts[1]}"
            elif len(parts) == 2:
                video_id = f"{parts[0]}_{parts[1]}"
            else:
                video_id = parts[0]

        if video_id not in video_frames_map:
            video_frames_map[video_id] = []
        video_frames_map[video_id].append(p)

    total_videos = len(video_frames_map)
    for v_idx, (video_id, paths) in enumerate(video_frames_map.items(), 1):
        # Tạo thư mục con tương ứng với video_id (Ví dụ: ./key_frame/L30_V092)
        video_out_dir = os.path.join(output_folder, video_id)
        os.makedirs(video_out_dir, exist_ok=True)

        retained_hashes = []
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue

            # 1. Lọc frame chất lượng kém (mờ, nhòe, đen toàn bộ, v.v.)
            is_bad, reason = is_low_quality_frame(img)
            if is_bad:
                removed_count += 1
                continue

            # 2. Lọc frame trùng lặp trong cửa sổ 10 frame lân cận gần nhất (Window size = 10)
            curr_phash = compute_phash(img)
            is_duplicate = False
            for past_hash in retained_hashes[-10:]:
                if hamming_distance(past_hash, curr_phash) <= phash_threshold:
                    is_duplicate = True
                    break

            if is_duplicate:
                dup_count += 1
                continue

            retained_hashes.append(curr_phash)

            # Sao chép frame hợp lệ sang thư mục mới: ./key_frame/{video_id}/{filename}
            filename = os.path.basename(p)
            dest_path = os.path.join(video_out_dir, filename).replace("\\", "/")
            shutil.copy2(p, dest_path)

            valid_keyframes_map[os.path.normpath(p)] = dest_path

        if v_idx % 20 == 0 or v_idx == total_videos:
            print(f"🎬 [{v_idx}/{total_videos}] Đã xử lý xong video '{video_id}' | Tổng frame hợp lệ: {len(valid_keyframes_map)}", flush=True)

    print(f"✅ Lọc hoàn tất!", flush=True)
    print(f"   - Số frame hợp lệ đã lưu vào '{output_folder}': {len(valid_keyframes_map)} / {len(image_paths)}", flush=True)
    print(f"   - Số frame chất lượng kém bị loại: {removed_count}", flush=True)
    print(f"   - Số frame trùng lặp bị gộp/loại: {dup_count}", flush=True)

    # 3. Tạo key_frame_metadata.json mới dành riêng cho folder key_frame
    new_meta_file = os.path.join(output_folder, "key_frame_metadata.json").replace("\\", "/")
    if metadata_json and os.path.exists(metadata_json):
        try:
            with open(metadata_json, "r", encoding="utf-8") as f:
                meta_data = json.load(f)

            filtered_meta = []
            for item in meta_data:
                old_p = os.path.normpath(item.get("path", ""))
                if old_p in valid_keyframes_map:
                    new_item = dict(item)
                    new_item["path"] = valid_keyframes_map[old_p]
                    filtered_meta.append(new_item)

            with open(new_meta_file, "w", encoding="utf-8") as f:
                json.dump(filtered_meta, f, ensure_ascii=False, indent=2)
            print(f"📝 Đã tạo metadata mới '{new_meta_file}' chứa {len(filtered_meta)} items hợp lệ!", flush=True)
        except Exception as e:
            print(f"⚠️ Cảnh báo khi tạo key_frame_metadata.json: {e}", flush=True)

    return list(valid_keyframes_map.values())

if __name__ == "__main__":
    src_folder = sys.argv[1] if len(sys.argv) > 1 else "./new_frame2"
    out_folder = sys.argv[2] if len(sys.argv) > 2 else "./key_frame"

    meta_file = os.path.join(src_folder, "shots_metadata.json")
    clean_keyframes_folder(image_folder=src_folder, output_folder=out_folder, metadata_json=meta_file)
