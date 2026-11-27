import os
import sys
import subprocess
import time

def run_step(description, command):
    print(f"\n==================================================")
    print(f"🚀 [TỰ ĐỘNG HÓA] {description}")
    print(f"==================================================")
    start_time = time.time()
    try:
        res = subprocess.run(command, shell=True, check=True)
        print(f"✅ Finished in {time.time() - start_time:.2f}s")
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Cảnh báo tại bước '{description}': {e}")

def main():
    print("🌟 BẮT ĐẦU QUY TRÌNH TỰ ĐỘNG HÓA TOÀN BỘ HỆ THỐNG (FULL PIPELINE)...")
    
    # 1. Trích xuất ASR từ Video
    run_step(
        "Giai đoạn 1: Trích xuất giọng nói (ASR) bằng Faster-Whisper",
        f"{sys.executable} project/VIDEO/scripts/run_asr.py"
    )

    # 2. Trích xuất OCR từ Keyframes
    run_step(
        "Giai đoạn 2: Trích xuất chữ trên ảnh (OCR) bằng PaddleOCR",
        f"{sys.executable} project/VIDEO/scripts/run_ocr.py"
    )

    # 3. Trích xuất Đặc trưng Hình ảnh & Qwen2-VL Captions
    run_step(
        "Giai đoạn 3: Trích xuất Vector Keyframes (CLIP B/32 & ViT-H/14 & Qwen2-VL)",
        f"{sys.executable} extract_features.py"
    )

    # 4. Gộp Database & Tạo BM25 Index
    run_step(
        "Giai đoạn 4: Gộp dữ liệu Đa phương thức & Tạo BM25 Text Index",
        f"{sys.executable} project/VIDEO/scripts/build_db.py"
    )

    # 5. Tạo Dense Vector Index cho ASR
    run_step(
        "Giai đoạn 5: Tạo FAISS Vector Index cho ASR Text Embeddings",
        f"{sys.executable} build_asr_index.py"
    )

    print("\n==================================================")
    print("🎉 TẤT CẢ CÁC BƯỚC ĐÃ TỰ ĐỘNG HÓA HOÀN TẤT!")
    print("Sẵn sàng khởi chạy giao diện tìm kiếm bằng lệnh: streamlit run UI.py")
    print("==================================================")

if __name__ == "__main__":
    main()
