#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HỆ THỐNG TRÍCH XUẤT EMBEDDING ĐA CARD CHO AIC VIDEO RETRIEVAL (new_embedding.py)
-------------------------------------------------------------------------------
- Nguồn Keyframe: Thư mục chứa các folder con theo video (L21_V001/L21_V001_10169.jpg)
- Model: google/siglip-so400m-patch14-384 (SOTA 1152-dim) với FP16 Mixed Precision
- Kiến trúc: PyTorch Dataset + DataLoader đa luồng (fast I/O)
- Phân tải đa GPU: Hỗ trợ --slice-index và --num-slices để chạy song song nhiều card
- Chỉ mục tìm kiếm: FAISS IndexFlatIP + Metadata JSON
"""

import os
import re
import sys
import time
import json
import shutil
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
import torch
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel

# Thiết lập logging
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("NewEmbedding")

# =========================================================================
# 1. DATASET & XỬ LÝ ẢNH
# =========================================================================
def parse_frame_info(file_path: Path, fps: float = 25.0) -> Dict[str, Any]:
    """
    Trích xuất video_id, frame_idx và timestamp từ tên file.
    Ví dụ: 'L21_V001_10169.jpg' -> video_id: 'L21_V001', frame_idx: 10169, timestamp: 406.76s
    """
    stem = file_path.stem
    match = re.match(r"^(.*)_(\d+)$", stem)
    if match:
        video_id = match.group(1)
        frame_idx = int(match.group(2))
    else:
        video_id = file_path.parent.name if file_path.parent.name else stem
        frame_idx = 0

    timestamp = round(frame_idx / fps, 2) if fps > 0 else float(frame_idx)

    return {
        "path": str(file_path).replace("\\", "/"),
        "video_id": video_id,
        "frame_idx": frame_idx,
        "timestamp": timestamp
    }


class KeyframeDataset(Dataset):
    """PyTorch Dataset nạp ảnh đa luồng và tiền xử lý qua SigLIP ImageProcessor."""
    def __init__(self, image_paths: List[Path], processor):
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert("RGB")
            processed = self.processor(images=image, return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(0)
            return pixel_values, idx, True
        except Exception as e:
            logger.warning(f"Lỗi đọc ảnh {path}: {e}")
            return torch.zeros((3, 384, 384), dtype=torch.float32), idx, False


# =========================================================================
# 2. HÀM TRÍCH XUẤT EMBEDDING CHO 1 SLICE
# =========================================================================
def run_extraction(
    keyframe_dir: Path,
    output_dir: Path,
    model_name: str = "google/siglip-so400m-patch14-384",
    batch_size: int = 32,
    num_workers: int = 4,
    gpu_id: str = "0",
    slice_index: int = 0,
    num_slices: int = 1,
    enable_dedup: bool = False,
    dedup_thresh: float = 0.94
):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() and gpu_id != "cpu" else "cpu")
    logger.info(f"🚀 Bắt đầu worker trên thiết bị: {device} | Slice: {slice_index + 1}/{num_slices}")

    if not keyframe_dir.exists():
        logger.error(f"Thư mục nguồn không tồn tại: {keyframe_dir}")
        return

    try:
        with os.scandir(keyframe_dir) as it:
            all_video_dirs = sorted([Path(entry.path) for entry in it if entry.is_dir()])
    except Exception as e:
        logger.error(f"Lỗi đọc thư mục {keyframe_dir}: {e}")
        return
    if not all_video_dirs:
        all_video_dirs = [keyframe_dir]

    total_videos = len(all_video_dirs)
    
    if num_slices > 1:
        assigned_video_dirs = [d for i, d in enumerate(all_video_dirs) if i % num_slices == slice_index]
    else:
        assigned_video_dirs = all_video_dirs

    logger.info(f"📁 Tổng số video trong hệ thống: {total_videos} | Phân bổ cho Slice {slice_index + 1}: {len(assigned_video_dirs)} video.")

    image_paths: List[Path] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for v_dir in assigned_video_dirs:
        try:
            with os.scandir(v_dir) as it:
                for entry in it:
                    if entry.is_file():
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in valid_exts:
                            image_paths.append(Path(entry.path))
        except Exception as e:
            logger.warning(f"Lỗi đọc thư mục {v_dir}: {e}")

    total_images = len(image_paths)
    logger.info(f"📸 Tìm thấy {total_images} keyframes hợp lệ cần trích xuất cho Slice {slice_index + 1}.")
    if total_images == 0:
        logger.warning("Không có ảnh để xử lý.")
        return

    logger.info(f"🤖 Đang nạp mô hình Visual SOTA: {model_name}...")
    processor = AutoImageProcessor.from_pretrained(model_name)
    
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    dataset = KeyframeDataset(image_paths, processor)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        shuffle=False,
        prefetch_factor=2 if num_workers > 0 else None
    )

    all_embeddings_list = []
    metadata_list = []
    
    start_time = time.time()
    logger.info(f"⚡ Đang trích xuất đặc trưng FP16 (Batch size = {batch_size})...")

    with torch.no_grad():
        for pixel_values, batch_indices, valid_mask in tqdm(dataloader, desc=f"Slice {slice_index+1}/{num_slices}"):
            pixel_values = pixel_values.to(device, dtype=dtype)
            
            if hasattr(model, "get_image_features"):
                outputs = model.get_image_features(pixel_values=pixel_values)
            else:
                outputs = model.vision_model(pixel_values=pixel_values).pooler_output
            
            outputs = outputs / outputs.norm(p=2, dim=-1, keepdim=True)
            batch_vecs = outputs.cpu().float().numpy()

            for vec, idx_val, is_valid in zip(batch_vecs, batch_indices.tolist(), valid_mask.tolist()):
                if not is_valid:
                    continue
                p = image_paths[idx_val]
                all_embeddings_list.append(vec)
                metadata_list.append(parse_frame_info(p))

    elapsed = time.time() - start_time
    fps_speed = len(all_embeddings_list) / max(elapsed, 0.001)
    logger.info(f"✅ Hoàn tất trích xuất Slice {slice_index + 1}! Thời gian: {elapsed:.2f}s ({fps_speed:.1f} frames/s)")

    if not all_embeddings_list:
        logger.error("Không có embedding nào được trích xuất thành công.")
        return

    vectors = np.vstack(all_embeddings_list).astype("float32")

    if enable_dedup:
        logger.info(f"🧠 [Semantic Deduplication] Đang lọc trùng ngữ nghĩa (Cosine Sim >= {dedup_thresh})...")
        dedup_vectors = []
        dedup_meta = []
        
        video_groups: Dict[str, List[int]] = {}
        for i, meta in enumerate(metadata_list):
            v_id = meta["video_id"]
            video_groups.setdefault(v_id, []).append(i)

        removed_count = 0
        for v_id, idx_list in video_groups.items():
            kept_recent_vecs = []
            for idx in idx_list:
                v = vectors[idx]
                m = metadata_list[idx]
                is_dup = False
                for past_v in kept_recent_vecs[-4:]:
                    sim = float(np.dot(v, past_v))
                    if sim >= dedup_thresh:
                        is_dup = True
                        break
                if is_dup:
                    removed_count += 1
                    continue
                kept_recent_vecs.append(v)
                dedup_vectors.append(v)
                dedup_meta.append(m)

        logger.info(f"🎯 Đã loại bỏ {removed_count} frame trùng lặp, giữ lại {len(dedup_vectors)} keyframes.")
        vectors = np.vstack(dedup_vectors).astype("float32")
        metadata_list = dedup_meta

    output_dir.mkdir(parents=True, exist_ok=True)
    slice_embed_path = output_dir / f"slice_{slice_index}_embeddings.npy"
    slice_meta_path = output_dir / f"slice_{slice_index}_metadata.json"

    np.save(slice_embed_path, vectors)
    with slice_meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)

    logger.info(f"💾 Đã lưu slice: {slice_embed_path} (Shape: {vectors.shape}) và {slice_meta_path}")

    if num_slices == 1:
        merge_slices(num_slices=1, metadata_dir=output_dir)


# =========================================================================
# 3. HỢP NHẤT TẤT CẢ SLICES (CONSOLIDATION & FAISS INDEXING)
# =========================================================================
def merge_slices(num_slices: int, metadata_dir: Path):
    """Hợp nhất các file slice thành index.faiss, metadata.json và siglip_embeddings.npy."""
    logger.info("=" * 60)
    logger.info("🔄 Đang tiến hành HỢP NHẤT kết quả từ tất cả các Slices...")
    logger.info("=" * 60)

    all_vectors = []
    all_metadata = []

    for s_idx in range(num_slices):
        slice_embed_path = metadata_dir / f"slice_{s_idx}_embeddings.npy"
        slice_meta_path = metadata_dir / f"slice_{s_idx}_metadata.json"

        if not slice_embed_path.exists() or not slice_meta_path.exists():
            logger.warning(f"⚠️ Thiếu file của Slice {s_idx}: {slice_embed_path}")
            continue

        vecs = np.load(slice_embed_path)
        with slice_meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        logger.info(f"  - Slice {s_idx}: {len(meta)} keyframes | Vector shape: {vecs.shape}")
        all_vectors.append(vecs)
        all_metadata.extend(meta)

    if not all_vectors:
        logger.error("Không tìm thấy dữ liệu slice nào để hợp nhất.")
        return

    final_vectors = np.vstack(all_vectors).astype("float32")
    
    for idx, item in enumerate(all_metadata):
        item["id"] = idx

    logger.info(f"🎉 Tổng hợp thành công: {len(all_metadata)} keyframes | Shape: {final_vectors.shape}")

    dim = final_vectors.shape[1]
    logger.info(f"⚡ Khởi tạo FAISS IndexFlatIP (Dimension = {dim})...")
    index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap(index)
    index.add_with_ids(final_vectors, np.array(range(len(final_vectors)), dtype=np.int64))

    faiss_out = metadata_dir / "index.faiss"
    meta_out = metadata_dir / "metadata.json"
    embed_out = metadata_dir / "siglip_embeddings.npy"
    filelist_out = metadata_dir / "image_files.txt"

    faiss.write_index(index, str(faiss_out))
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)
    np.save(embed_out, final_vectors)
    with filelist_out.open("w", encoding="utf-8") as f:
        for m in all_metadata:
            f.write(m["path"] + "\n")

    logger.info(f"✅ Đã lưu FAISS Index: {faiss_out}")
    logger.info(f"✅ Đã lưu Metadata JSON: {meta_out}")
    logger.info(f"✅ Đã lưu Pre-computed Embeddings: {embed_out}")

    try:
        root_dir = Path(".")
        shutil.copy(faiss_out, root_dir / "index.faiss")
        shutil.copy(meta_out, root_dir / "metadata.json")
        shutil.copy(embed_out, root_dir / "siglip_embeddings.npy")
        shutil.copy(filelist_out, root_dir / "image_files.txt")
        logger.info("✅ Đã sao chép các file chỉ mục ra thư mục gốc (./index.faiss, ./metadata.json, ./siglip_embeddings.npy)")
    except Exception as e:
        logger.warning(f"Không thể sao chép ra thư mục gốc: {e}")

    logger.info("=" * 60)
    logger.info("🏁 TOÀN BỘ QUÁ TRÌNH TRÍCH XUẤT VÀ TẠO CHỈ MỤC EMBEDDING ĐÃ HOÀN TẤT!")
    logger.info("=" * 60)


# =========================================================================
# 4. ENTRY POINT & CLI PARSER
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Hệ thống Trích xuất Embedding Đa card (new_embedding.py)")
    parser.add_argument(
        "--keyframe-dir",
        type=str,
        default="/AIClub_NAS/WorkingSpace/Personal/huytg/AIC_System/key_frame",
        help="Đường dẫn thư mục gốc chứa các video keyframe."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./Storage/metadata",
        help="Thư mục lưu trữ kết quả FAISS và Metadata."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="google/siglip-so400m-patch14-384",
        help="Tên mô hình Visual trên HuggingFace."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Kích thước batch khi forward GPU."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Số CPU worker nạp ảnh song song cho DataLoader."
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="GPU Device ID (ví dụ: '0', '3', '5')."
    )
    parser.add_argument(
        "--slice-index",
        type=int,
        default=0,
        help="Chỉ số slice hiện tại (0-indexed)."
    )
    parser.add_argument(
        "--num-slices",
        type=int,
        default=1,
        help="Tổng số slice phân chia."
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Bật lọc trùng lặp ngữ nghĩa (Semantic Deduplication)."
    )
    parser.add_argument(
        "--dedup-thresh",
        type=float,
        default=0.94,
        help="Ngưỡng Cosine Similarity để loại bỏ frame trùng."
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Chỉ thực hiện merge các file slice mà không chạy trích xuất."
    )

    args = parser.parse_args()

    keyframe_dir = Path(args.keyframe_dir)
    output_dir = Path(args.output_dir)

    if args.merge_only:
        merge_slices(num_slices=args.num_slices, metadata_dir=output_dir)
        return

    run_extraction(
        keyframe_dir=keyframe_dir,
        output_dir=output_dir,
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        gpu_id=args.gpu,
        slice_index=args.slice_index,
        num_slices=args.num_slices,
        enable_dedup=args.dedup,
        dedup_thresh=args.dedup_thresh
    )


if __name__ == "__main__":
    main()
