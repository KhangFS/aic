import os
import sys 
import glob
import json
import cv2
import numpy as np

# Ẩn các cảnh báo thông thường của OpenCV / FFmpeg
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

# Tự động bật line-buffering để hỗ trợ ghi log thời gian thực khi chạy ngầm (nohup / background)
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

# =========================================================================
# ⚙️ CẤU HÌNH ĐƯỜNG DẪN FOLDER (BẠN SỬA ĐƯỜNG DẪN TẠI ĐÂY)
# =========================================================================
DEFAULT_VIDEO_DIR = "/mlcv1/Datasets/HCMAI25/full/"   # Đường dẫn thư mục chứa video đầu vào
DEFAULT_OUTPUT_DIR = "./new_frame2"   # Đường dẫn thư mục lưu ảnh keyframes xuất ra theo subfolder

def calculate_sharpness(frame):
    """
    Tính độ sắc nét của frame bằng Laplacian Variance.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def detect_shots_and_extract_keyframes(
    video_path,
    output_dir=DEFAULT_OUTPUT_DIR
):
    """
    Trích xuất keyframes siêu tốc theo mốc 6 giây và lưu vào từng thư mục con của video.
    """
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    video_out_dir = os.path.join(output_dir, video_id)
    os.makedirs(video_out_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames <= 0:
        print(f"⚠️ Không thể đọc khung hình từ video {video_id}.")
        cap.release()
        return []

    # Phân đoạn mốc 6s siêu tốc (thay cho PySceneDetect quét CPU 20 phút)
    step = int(fps * 6)
    scenes = []
    for f_idx in range(0, total_frames, step):
        scenes.append((f_idx, min(f_idx + step, total_frames)))

    print(f"🎬 Video '{video_id}': Tìm thấy {len(scenes)} shots (chuẩn 6s siêu tốc). Đang trích xuất Keyframes...")
    extracted_keyframes = []

    for shot_idx, (start_f, end_f) in enumerate(scenes):
        shot_len = end_f - start_f
        if shot_len <= 0:
            continue

        # Chọn 2 điểm lấy mẫu trong khoảng 6s để chọn ra frame nét nhất (tối ưu tốc độ Seek)
        mid = start_f + shot_len // 2
        candidate_indices = [mid, min(mid + int(fps), end_f - 1)]

        best_frame = None
        best_sharpness = -1
        best_f_idx = candidate_indices[0]

        for f_idx in candidate_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            sharpness = calculate_sharpness(frame)
            if sharpness > best_sharpness:
                best_sharpness = sharpness
                best_frame = frame
                best_f_idx = f_idx

        if best_frame is not None:
            out_filename = f"{video_id}_{best_f_idx:04d}.jpg"
            out_path = os.path.join(video_out_dir, out_filename).replace("\\", "/")
            cv2.imwrite(out_path, best_frame)

            timestamp = float(best_f_idx) / fps
            extracted_keyframes.append({
                "video_id": str(video_id),
                "shot_index": int(shot_idx),
                "frame_idx": int(best_f_idx),
                "timestamp": float(timestamp),
                "sharpness": float(best_sharpness),
                "path": str(out_path)
            })

    cap.release()
    print(f"✅ Đã trích xuất {len(extracted_keyframes)} keyframes cho '{video_id}'.")
    return extracted_keyframes

def process_all_videos(video_dir=DEFAULT_VIDEO_DIR, output_dir=DEFAULT_OUTPUT_DIR, prefix="L", skip_existing=True):
    """
    Cắt shot cho danh sách video. Tự động bỏ qua các video đã xử lý để tiếp tục khi bị ngắt ngang.
    :param video_dir: Thư mục chứa video gốc.
    :param output_dir: Thư mục lưu ảnh keyframes xuất ra.
    :param prefix: Tiền tố tên file cần lọc (ví dụ 'L' để chỉ cắt các video L22_V028.mp4).
    :param skip_existing: Nếu True, bỏ qua các video đã có ảnh keyframe trong output_dir.
    """
    select_best_free_gpu()
    raw_video_files = glob.glob(os.path.join(video_dir, "*.mp4")) + glob.glob(os.path.join(video_dir, "*.mkv"))
    
    if prefix:
        video_files = [f for f in raw_video_files if os.path.basename(f).startswith(prefix)]
        print(f"🔍 Đã tìm thấy {len(video_files)} video bắt đầu bằng tiền tố '{prefix}' tại '{video_dir}'.", flush=True)
    else:
        video_files = raw_video_files
        print(f"🔍 Xử lý tất cả {len(video_files)} video tại '{video_dir}'.", flush=True)

    os.makedirs(output_dir, exist_ok=True)
    meta_file = os.path.join(output_dir, "shots_metadata.json")
    
    # Nạp metadata đã xử lý trước đó nếu có
    all_metadata = []
    processed_video_ids = set()
    if os.path.exists(meta_file):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                all_metadata = json.load(f)
                processed_video_ids = {item["video_id"] for item in all_metadata if "video_id" in item}
            print(f"📂 Đã nạp metadata hiện có ({len(processed_video_ids)} video đã cắt trước đó).", flush=True)
        except Exception:
            all_metadata = []

    for v_path in video_files:
        video_id = os.path.splitext(os.path.basename(v_path))[0]
        
        # Bỏ qua chỉ khi video đã có > 1 keyframe xuất ra thành công trên đĩa
        video_out_dir = os.path.join(output_dir, video_id)
        existing_frames = glob.glob(os.path.join(video_out_dir, "*.jpg")) + glob.glob(os.path.join(output_dir, f"{video_id}_*.jpg"))
        if skip_existing and len(existing_frames) > 1:
            print(f"⏩ [Skip] Video '{video_id}' đã có {len(existing_frames)} keyframes trong '{output_dir}'. Bỏ qua để chạy tiếp!", flush=True)
            processed_video_ids.add(video_id)
            continue

        kf_list = detect_shots_and_extract_keyframes(v_path, output_dir=output_dir)
        all_metadata.extend(kf_list)
        processed_video_ids.add(video_id)

        # Cập nhật liên tục metadata để không mất dữ liệu nếu bị ngắt đột ngột
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(
                all_metadata,
                f,
                ensure_ascii=False,
                indent=2,
                default=lambda obj: int(obj) if isinstance(obj, (np.integer, np.int64)) else float(obj) if isinstance(obj, (np.floating, np.float64)) else str(obj)
            )

    print(f"🎉 Hoàn tất cắt shot! Tổng số keyframes: {len(all_metadata)}. Đã lưu metadata vào '{meta_file}'.", flush=True)

if __name__ == "__main__":
    target_prefix = sys.argv[1] if len(sys.argv) > 1 else "L"
    process_all_videos(prefix=target_prefix)
