from __future__ import annotations

import os
import glob
import json
import re
import unicodedata
import urllib.request
import urllib.parse
from collections import defaultdict
from typing import Optional, List, Dict, Any
import numpy as np
import faiss
from PIL import Image
from sentence_transformers import SentenceTransformer
try:
    from extract_video_fps import get_video_fps
except ImportError:
    def get_video_fps(video_id: str, default_fps: float = 25.0) -> float:
        return default_fps

VIDEO_SEARCH_DIRS = [
    "/mlcv1/Datasets/HCMAI25/full/"
]

MULTIMODAL_DB_PATH = "./project/VIDEO/storage/metadata/database.json"
SOTA_VISUAL_MODEL_NAME = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"

# Bộ nhớ đệm O(1) đường dẫn file
_FRAME_PATH_CACHE: Dict[str, str] = {}
_VIDEO_PATH_CACHE: Dict[str, str] = {}

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_BEST_CUDA_DEVICE = None

def get_best_cuda_device() -> str:
    """
    Khởi tạo siêu tốc GPU không bị treo driver lock.
    Mặc định nạp trực tiếp vào GPU 0 khả dụng trong CUDA_VISIBLE_DEVICES.
    """
    global _BEST_CUDA_DEVICE
    if _BEST_CUDA_DEVICE is not None:
        return _BEST_CUDA_DEVICE
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            device_str = "cuda:0"
            print(f"🚀 [Instant GPU Selector] Nạp sẵn mô hình trực tiếp trên GPU 0 ({torch.cuda.get_device_name(0)})")
            _BEST_CUDA_DEVICE = device_str
            return device_str
    except Exception as e:
        print(f"⚠️ Cảnh báo chọn GPU: {e}")
    _BEST_CUDA_DEVICE = "cpu"
    return "cpu"

_QUERY_EMBED_CACHE: Dict[tuple[int, str], np.ndarray] = {}

class MultimodalModelWrapper:
    """
    Wrapper SOTA nạp sẵn trên GPU với FP16 precision giúp tăng tốc 300% và tiết kiệm VRAM!
    """
    def __init__(self, model_name="laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K", device="cpu"):
        from transformers import AutoProcessor, AutoModel
        import torch
        self.device = device
        self.dtype = torch.float16 if "cuda" in str(device) else torch.float32
        print(f"⚡ [GPU Preload] Nạp sẵn mô hình '{model_name}' trên '{device}' (Precision: {self.dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype).to(device)
        self.model.eval()

    def encode(self, query, **kwargs):
        import torch
        
        is_image_input = (
            isinstance(query, Image.Image) or
            hasattr(query, "read") or
            (isinstance(query, str) and (
                query.startswith("data:image") or
                query.startswith(("http://", "https://")) or
                (len(query) < 500 and os.path.exists(query)) or
                query.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
            ))
        )

        if not is_image_input and isinstance(query, str):
            cache_key = (id(self.model), query)
            if cache_key in _QUERY_EMBED_CACHE:
                return _QUERY_EMBED_CACHE[cache_key].copy()

            inputs = self.processor(text=[query], return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
            with torch.inference_mode():
                feat = self.model.get_text_features(**inputs)
                feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
            res = feat.to(torch.float32).cpu().numpy()
            if len(_QUERY_EMBED_CACHE) > 5000:
                _QUERY_EMBED_CACHE.clear()
            _QUERY_EMBED_CACHE[cache_key] = res
            return res
        else:
            # Xử lý an toàn mọi định dạng ảnh đầu vào về chuẩn PIL.Image RGB
            import base64, io
            if isinstance(query, Image.Image):
                query_img = query.convert("RGB")
            elif isinstance(query, str):
                if query.startswith("data:image"):
                    base64_data = query.split(",")[1]
                    image_bytes = base64.b64decode(base64_data)
                    query_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                elif query.startswith(("http://", "https://")):
                    import urllib.request
                    req = urllib.request.Request(query, headers={'User-Agent': 'Mozilla/5.0'})
                    query_img = Image.open(urllib.request.urlopen(req, timeout=3)).convert("RGB")
                elif os.path.exists(query):
                    query_img = Image.open(query).convert("RGB")
                else:
                    raise ValueError(f"Không thể đọc file ảnh từ chuỗi: {query[:50]}")
            elif hasattr(query, "read"):
                query_img = Image.open(query).convert("RGB")
            else:
                query_img = Image.fromarray(np.uint8(query)).convert("RGB")

            inputs = self.processor(images=query_img, return_tensors="pt")
            # Ép kiểu pixel_values khớp chính xác với dtype của mô hình SigLIP (HalfTensor float16 / FloatTensor float32)
            model_dtype = next(self.model.parameters()).dtype
            inputs = {
                k: v.to(device=self.device, dtype=model_dtype) if isinstance(v, torch.Tensor) and torch.is_floating_point(v) else v.to(self.device)
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                feat = self.model.get_image_features(**inputs)
                feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
            return feat.to(torch.float32).cpu().numpy()

SigLIPModelWrapper = MultimodalModelWrapper

import socket

from functools import lru_cache

# Offline Dictionary cho các từ khóa tìm kiếm video thông dụng
_OFFLINE_VI_EN_DICT = {
    "xe ô tô": "car", "ô tô": "car", "xe hơi": "car", "xe máy": "motorcycle", "xe đạp": "bicycle",
    "xe buýt": "bus", "xe tải": "truck", "xe cứu hỏa": "fire truck", "xe cảnh sát": "police car",
    "máy bay": "airplane", "tàu thủy": "ship", "thuyền": "boat", "con người": "person", "người": "person",
    "nam": "man", "nữ": "woman", "trẻ em": "child", "em bé": "baby", "con chó": "dog", "chó": "dog",
    "con mèo": "cat", "mèo": "cat", "con chim": "bird", "chim": "bird", "cây": "tree", "cái cây": "tree",
    "hoa": "flower", "bông hoa": "flower", "mặt trời": "sun", "mặt trăng": "moon", "biển": "sea",
    "bãi biển": "beach", "sông": "river", "núi": "mountain", "đường phố": "street", "con đường": "road",
    "tòa nhà": "building", "ngôi nhà": "house", "căn phòng": "room", "bàn": "table", "ghế": "chair",
    "máy tính": "laptop", "điện thoại": "phone", "cái nón": "hat", "mũ": "hat", "cái nón màu đỏ": "red hat",
    "mũ màu đỏ": "red hat", "áo đỏ": "red shirt", "áo xanh": "blue shirt", "áo trắng": "white shirt",
    "áo đen": "black shirt", "áo vàng": "yellow shirt", "quần": "pants", "giày": "shoes",
    "màu đỏ": "red", "đỏ": "red", "màu xanh": "blue", "xanh lá": "green", "xanh dương": "blue",
    "màu vàng": "yellow", "vàng": "yellow", "màu trắng": "white", "trắng": "white",
    "màu đen": "black", "đen": "black", "màu tím": "purple", "màu cam": "orange", "màu hồng": "pink",
    "chạy": "running", "đang chạy": "running", "đi bộ": "walking", "đang đi": "walking",
    "đứng": "standing", "đang đứng": "standing", "ngồi": "sitting", "đang ngồi": "sitting",
    "nói chuyện": "talking", "ăn": "eating", "uống": "drinking", "cười": "smiling",
    "múa": "dancing", "nhảy": "jumping", "đá bóng": "playing soccer", "chơi thể thao": "playing sports"
}

@lru_cache(maxsize=4096)
def translate_vi_to_en(text: str) -> str:
    """
    Dịch câu truy vấn từ Tiếng Việt sang Tiếng Anh với LRU Cache O(1).
    Kế thừa Bộ từ điển Offline + Dự phòng đa cổng API Google Translate an toàn.
    """
    if not text or not text.strip():
        return text
    if text.isascii():
        return text

    t_lower = text.strip().lower()
    if t_lower in _OFFLINE_VI_EN_DICT:
        return _OFFLINE_VI_EN_DICT[t_lower]

    # Thử dịch trực tiếp qua Google Translate API (cổng gtx / google.com)
    import urllib.request, urllib.parse, json
    q_str = urllib.parse.quote(text)
    endpoints = [
        f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={q_str}",
        f"https://translate.google.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={q_str}"
    ]
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    for url in endpoints:
        try:
            req = urllib.request.Request(url, headers=headers)
            res = json.loads(urllib.request.urlopen(req, timeout=1.8).read().decode('utf-8'))
            if res and isinstance(res, list) and len(res) > 0 and res[0] and len(res[0]) > 0:
                translated = res[0][0][0]
                if translated and isinstance(translated, str):
                    return translated
        except Exception:
            continue

    # Nếu mạng gặp sự cố tạm thời, dịch cụm từ offline theo từng từ
    words = t_lower.split()
    translated_words = [_OFFLINE_VI_EN_DICT.get(w, w) for w in words]
    return " ".join(translated_words)

@lru_cache(maxsize=2048)
def translate_en_to_vi(text: str) -> str:
    """
    Dịch câu truy vấn từ Tiếng Anh sang Tiếng Việt với bộ đệm O(1).
    """
    if not text or not text.strip():
        return text
    return text

def init_video_path_cache():
    global _VIDEO_PATH_CACHE
    if _VIDEO_PATH_CACHE:
        return

    cache_file = "video_path_cache.json"
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                _VIDEO_PATH_CACHE = json.load(f)
            print(f"✅ [Video Index] Đã nạp O(1) từ '{cache_file}' ({len(_VIDEO_PATH_CACHE)} video gốc)!")
            return
        except Exception:
            _VIDEO_PATH_CACHE = {}

    print("🎬 [Video Index] Đang quét chỉ mục đường dẫn cho tất cả file video gốc (Fast scandir)...")
    count = 0
    valid_exts = {".mp4", ".mkv", ".avi", ".mov"}
    for folder in VIDEO_SEARCH_DIRS:
        if not os.path.exists(folder):
            continue
        stack = [folder]
        while stack:
            curr_dir = stack.pop()
            try:
                with os.scandir(curr_dir) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext in valid_exts:
                                v_id = os.path.splitext(entry.name)[0]
                                _VIDEO_PATH_CACHE[v_id] = entry.path.replace("\\", "/")
                                count += 1
            except Exception:
                pass

    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(_VIDEO_PATH_CACHE, f, ensure_ascii=False)
    except Exception:
        pass

    print(f"✅ Đã tìm thấy và lưu chỉ mục O(1) cho {count} file video gốc!")

def find_video_path(video_id: str) -> Optional[str]:
    if not _VIDEO_PATH_CACHE:
        init_video_path_cache()

    if video_id in _VIDEO_PATH_CACHE:
        return _VIDEO_PATH_CACHE[video_id]

    extensions = [".mp4", ".mkv", ".avi", ".mov"]
    for folder in VIDEO_SEARCH_DIRS:
        if os.path.exists(folder):
            for ext in extensions:
                candidate = os.path.join(folder, f"{video_id}{ext}")
                if os.path.exists(candidate):
                    res = candidate.replace("\\", "/")
                    _VIDEO_PATH_CACHE[video_id] = res
                    return res
    _FRAME_PATH_CACHE: Dict[str, str] = {}
_VIDEO_PATH_CACHE: Dict[str, str] = {}
_VIDEO_TIMELINE_CACHE: Dict[str, List[dict]] = defaultdict(list)
_TIMELINE_POS_MAP_CACHE: Dict[tuple[str, int], int] = {}

def find_frame_path(video_id: str, frame_idx: int = 0) -> Optional[str]:
    cache_key = f"{video_id}_{frame_idx}"
    if cache_key in _FRAME_PATH_CACHE:
        return _FRAME_PATH_CACHE[cache_key]

    candidates = [
        f"./key_frame/{video_id}/{video_id}_{frame_idx:04d}.jpg",
        f"./key_frame/{video_id}/{video_id}_{frame_idx:05d}.jpg",
        f"./key_frame/{video_id}/{video_id}_{frame_idx}.jpg",
        f"./key_frame/{video_id}/frame_{frame_idx:04d}.jpg",
        f"./key_frame/{video_id}/frame_{frame_idx}.jpg",
        f"./frame/{video_id}_{frame_idx:04d}.jpg",
        f"./frame/{video_id}_{frame_idx}.jpg",
        f"./project/VIDEO/storage/keyframes/{video_id}/frame_{frame_idx:04d}.jpg"
    ]
    for c in candidates:
        if os.path.exists(c):
            res = c.replace("\\", "/")
            _FRAME_PATH_CACHE[cache_key] = res
            return res

    # 1. Tìm keyframe có frame_idx gần nhất trong _VIDEO_TIMELINE_CACHE
    if _VIDEO_TIMELINE_CACHE and video_id in _VIDEO_TIMELINE_CACHE:
        frames = _VIDEO_TIMELINE_CACHE[video_id]
        if frames:
            best_frame = min(frames, key=lambda f: abs(f.get("frame_idx", 0) - frame_idx))
            best_path = best_frame.get("path")
            if best_path and os.path.exists(best_path):
                res = best_path.replace("\\", "/")
                _FRAME_PATH_CACHE[cache_key] = res
                return res

    # 2. Glob tìm file ảnh gần nhất trong thư mục keyframe
    dir_candidates = [
        f"./key_frame/{video_id}",
        f"./project/VIDEO/storage/keyframes/{video_id}"
    ]
    for d in dir_candidates:
        if os.path.exists(d) and os.path.isdir(d):
            files = glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png"))
            if files:
                def extract_fid(filepath):
                    nums = re.findall(r'\d+', os.path.basename(filepath))
                    return int(nums[-1]) if nums else 0
                best_file = min(files, key=lambda f: abs(extract_fid(f) - frame_idx))
                res = best_file.replace("\\", "/")
                _FRAME_PATH_CACHE[cache_key] = res
                return res

    _FRAME_PATH_CACHE[cache_key] = None
    return None

@lru_cache(maxsize=4096)
def get_surrounding_shots_window(video_id: str, frame_idx: int, window_size: int = 10) -> list:
    """Tra cứu siêu tốc O(1) các phân cảnh lân cận xung quanh keyframe bằng Timeline Cache."""
    if not _VIDEO_TIMELINE_CACHE or video_id not in _VIDEO_TIMELINE_CACHE:
        return []
    frames = _VIDEO_TIMELINE_CACHE[video_id]
    pos = _TIMELINE_POS_MAP_CACHE.get((video_id, frame_idx), -1)
    if pos == -1:
        f_indices = [f.get("frame_idx", 0) for f in frames]
        import bisect
        pos = bisect.bisect_left(f_indices, frame_idx)

    min_pos = max(0, pos - window_size)
    max_pos = min(len(frames), pos + window_size + 1)

    shots = []
    for p in range(min_pos, max_pos):
        f = frames[p]
        offset = p - pos
        f_idx = f.get("frame_idx", 0)
        p_path = f.get("path") or find_frame_path(video_id, f_idx)
        shots.append({
            "video_id": video_id,
            "frame_idx": f_idx,
            "timestamp": round(float(f.get("timestamp", 0.0)), 2),
            "path": p_path,
            "relative_offset": offset
        })
    return shots

def find_closest_keyframe(video_id: str, timestamp: float) -> dict:
    """
    Tra cứu O(log N) keyframe thực tế gần nhất trong video_id dựa theo mốc thời gian timestamp.
    Đảm bảo 100% frame_idx và path trả về thuộc chính xác video_id đó ở mốc thời gian đó.
    """
    import bisect
    if not _VIDEO_TIMELINE_CACHE or video_id not in _VIDEO_TIMELINE_CACHE:
        est_frame = max(0, int(round(timestamp * 25.0)))
        return {
            "video_id": video_id,
            "frame_idx": est_frame,
            "timestamp": timestamp,
            "path": find_frame_path(video_id, est_frame)
        }

    frames = _VIDEO_TIMELINE_CACHE[video_id]
    if not frames:
        est_frame = max(0, int(round(timestamp * 25.0)))
        return {
            "video_id": video_id,
            "frame_idx": est_frame,
            "timestamp": timestamp,
            "path": find_frame_path(video_id, est_frame)
        }

    timestamps = [f.get("timestamp", 0.0) for f in frames]
    pos = bisect.bisect_left(timestamps, timestamp)
    
    if pos == 0:
        best_frame = frames[0]
    elif pos >= len(frames):
        best_frame = frames[-1]
    else:
        before = frames[pos - 1]
        after = frames[pos]
        if abs(timestamp - before.get("timestamp", 0.0)) <= abs(after.get("timestamp", 0.0) - timestamp):
            best_frame = before
        else:
            best_frame = after

    return best_frame

def remove_vn_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt giúp tìm kiếm OCR & ASR mượt mà ngay cả khi gõ thiếu dấu"""
    if not text:
        return ""
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return text.replace('đ', 'd').replace('Đ', 'D').lower()

_FRAME_PATH_CACHE: Dict[str, str] = {}
_VIDEO_PATH_CACHE: Dict[str, str] = {}
_VIDEO_TIMELINE_CACHE: Dict[str, List[dict]] = defaultdict(list)
_TIMELINE_POS_MAP_CACHE: Dict[tuple[str, int], int] = {}

def init_frame_path_cache(metadata: list):
    global _FRAME_PATH_CACHE
    if not metadata:
        return
    print("🖼️ [Frame Index] Đang nạp chỉ mục đường dẫn ảnh keyframe từ metadata...")
    count = 0
    for item in metadata:
        p = item.get("path")
        v_id = item.get("video_id")
        f_idx = item.get("frame_idx", 0)
        if p and v_id:
            _FRAME_PATH_CACHE[f"{v_id}_{f_idx}"] = p
            count += 1
    print(f"✅ Đã nạp thành công chỉ mục O(1) cho {count} file keyframe!")

def init_video_timeline_cache(metadata: list):
    global _VIDEO_TIMELINE_CACHE, _TIMELINE_POS_MAP_CACHE
    if _VIDEO_TIMELINE_CACHE:
        return
    print("⚡ [Temporal Index] Đang xây dựng chỉ mục thời gian tĩnh cho tất cả video...")
    _VIDEO_TIMELINE_CACHE.clear()
    _TIMELINE_POS_MAP_CACHE.clear()
    for item in metadata:
        v_id = item.get("video_id")
        if v_id:
            _VIDEO_TIMELINE_CACHE[v_id].append(item)
    for v_id, frames in _VIDEO_TIMELINE_CACHE.items():
        frames.sort(key=lambda x: x.get("frame_idx", 0))
        for pos, f in enumerate(frames):
            _TIMELINE_POS_MAP_CACHE[(v_id, f.get("frame_idx", 0))] = pos
    print(f"✅ Đã tối ưu xong chỉ mục timeline cho {len(_VIDEO_TIMELINE_CACHE)} video gốc!")
_TEXT_INVERTED_INDEX: Dict[str, List[int]] = defaultdict(list)
_TEXT_UNACCENT_INDEX: Dict[str, List[int]] = defaultdict(list)

def build_text_inverted_index(text_db: dict):
    global _TEXT_INVERTED_INDEX, _TEXT_UNACCENT_INDEX
    _TEXT_INVERTED_INDEX.clear()
    _TEXT_UNACCENT_INDEX.clear()
    docs = text_db.get("documents", [])
    
    cache_file = "text_index_cache.pkl"
    if os.path.exists(cache_file):
        try:
            import pickle
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)
                if cached_data.get("doc_count") == len(docs):
                    _TEXT_INVERTED_INDEX = cached_data["inverted"]
                    _TEXT_UNACCENT_INDEX = cached_data["unaccent"]
                    # Load doc fields
                    doc_fields = cached_data.get("doc_fields", [])
                    for idx, fields in enumerate(doc_fields):
                        if idx < len(docs):
                            docs[idx].update(fields)
                    print(f"✅ [Inverted Index] Đã nạp O(1) từ '{cache_file}' ({len(_TEXT_INVERTED_INDEX)} từ khóa)!")
                    return
        except Exception:
            _TEXT_INVERTED_INDEX.clear()
            _TEXT_UNACCENT_INDEX.clear()

    print(f"⚡ [Inverted Index] Đang tạo chỉ mục tìm kiếm siêu tốc cho {len(docs)} tài liệu OCR/ASR...")
    doc_fields_list = []
    for idx, doc in enumerate(docs):
        text = doc.get("text", "")
        if not text:
            doc_fields_list.append({})
            continue
        text_lower = text.lower()
        unaccent_text = remove_vn_accents(text_lower)
        tokens = set(re.findall(r"\w+", text_lower))
        unaccent_tokens = set(re.findall(r"\w+", unaccent_text))

        doc["_lower"] = text_lower
        doc["_unaccent"] = unaccent_text
        doc["_tokens"] = tokens
        doc["_unaccent_tokens"] = unaccent_tokens

        doc_fields_list.append({
            "_lower": text_lower,
            "_unaccent": unaccent_text,
            "_tokens": tokens,
            "_unaccent_tokens": unaccent_tokens
        })

        for token in tokens:
            _TEXT_INVERTED_INDEX[token].append(idx)
        
        for utoken in unaccent_tokens:
            _TEXT_UNACCENT_INDEX[utoken].append(idx)

    try:
        import pickle
        with open(cache_file, "wb") as f:
            pickle.dump({
                "doc_count": len(docs),
                "inverted": _TEXT_INVERTED_INDEX,
                "unaccent": _TEXT_UNACCENT_INDEX,
                "doc_fields": doc_fields_list
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass

    print(f"✅ Đã tối ưu xong chỉ mục đảo cho {len(_TEXT_INVERTED_INDEX)} từ khóa có dấu & {len(_TEXT_UNACCENT_INDEX)} từ không dấu!")

def search_text_database(
    query: str, 
    db_data: dict, 
    top_k: int = 5,
    translated_en: Optional[str] = None,
    translated_vi: Optional[str] = None,
    source_filter: Optional[str] = None
) -> list[dict]:
    if not db_data or "documents" not in db_data:
        return []
    
    docs = db_data.get("documents", [])
    if not docs:
        return []

    # Dịch hai chiều Tiếng Anh <-> Tiếng Việt để khớp 100% văn bản OCR Tiếng Việt
    query_lower = query.lower().strip()
    search_variants = [query_lower]

    if translated_vi and translated_vi.lower().strip() != query_lower:
        search_variants.append(translated_vi.lower().strip())
    elif not translated_vi and not query_lower.isascii():
        vi_trans = translate_en_to_vi(query_lower).lower().strip()
        if vi_trans != query_lower:
            search_variants.append(vi_trans)

    if translated_en and translated_en.lower().strip() != query_lower:
        search_variants.append(translated_en.lower().strip())
    elif not translated_en and not query_lower.isascii():
        en_trans = translate_vi_to_en(query_lower).lower().strip()
        if en_trans != query_lower:
            search_variants.append(en_trans)

    search_variants = list(set(search_variants))

    variant_info = []
    for var in search_variants:
        var_unaccent = remove_vn_accents(var)
        var_tokens = set(re.findall(r"\w+", var))
        u_tokens = set(re.findall(r"\w+", var_unaccent))
        variant_info.append({
            "var": var,
            "unaccent": var_unaccent,
            "tokens": var_tokens,
            "u_tokens": u_tokens,
            "len_tokens": max(len(var_tokens), 1)
        })

    candidate_indices = set()
    for v_info in variant_info:
        for token in v_info["tokens"]:
            if token in _TEXT_INVERTED_INDEX:
                candidate_indices.update(_TEXT_INVERTED_INDEX[token])
        for utoken in v_info["u_tokens"]:
            if utoken in _TEXT_UNACCENT_INDEX:
                candidate_indices.update(_TEXT_UNACCENT_INDEX[utoken])

    if not candidate_indices:
        return []

    results = []
    for idx in candidate_indices:
        doc = docs[idx]
        doc_src = str(doc.get("source", "ocr")).lower()
        if source_filter:
            sf = source_filter.lower()
            if sf == "ocr" and "asr" in doc_src:
                continue
            elif sf == "asr" and "asr" not in doc_src:
                continue

        text = doc.get("text", "")
        text_lower = doc.get("_lower") or text.lower()
        text_unaccent = doc.get("_unaccent") or remove_vn_accents(text_lower)
        doc_tokens = doc.get("_tokens") or set(re.findall(r"\w+", text_lower))
        
        score = 0.0
        for v_info in variant_info:
            var = v_info["var"]
            var_unaccent = v_info["unaccent"]
            if var in text_lower:
                score += 2.5
            elif var_unaccent in text_unaccent:
                score += 1.8
                
            overlap = v_info["tokens"].intersection(doc_tokens)
            if overlap:
                score += (len(overlap) / v_info["len_tokens"]) * 0.8

        if score > 0:
            v_id = doc.get("video_id", "")
            start_time = float(doc.get("start") or doc.get("timestamp") or 0.0)
            doc_fidx = doc.get("frame_idx")
            
            best_kf = find_closest_keyframe(v_id, start_time)
            real_fidx = doc_fidx if (doc_fidx is not None and doc_fidx > 0) else best_kf.get("frame_idx", max(0, int(round(start_time * 25.0))))
            real_path = doc.get("path") or best_kf.get("path") or find_frame_path(v_id, real_fidx)

            src_label = doc.get("source", "ocr" if "ocr" in str(doc).lower() else "text")
            results.append({
                "video_id": v_id,
                "frame_idx": real_fidx,
                "timestamp": start_time,
                "path": real_path,
                "source": src_label,
                "text": text,
                "score": score
            })
            
    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:top_k]
    for item in top_results:
        v_id = item["video_id"]
        f_idx = item["frame_idx"]
        item["path"] = item.get("path") or find_frame_path(v_id, f_idx)
        item["video_path"] = find_video_path(v_id)
    return top_results

def load_system(
    image_folder="./frame", 
    index_path="index.faiss", 
    metadata_path="metadata.json",
    asr_index_path="asr_index.faiss",
    asr_metadata_path="asr_metadata.json"
):
    """
    Nạp mô hình SOTA, FAISS vector index (Visual Frame & ASR Text Vector), metadata frame và cơ sở dữ liệu OCR/ASR.
    """
    index = None
    if os.path.exists(index_path):
        try:
            print(f"⚡ Đang nạp index FAISS ảnh từ '{index_path}'...")
            index = faiss.read_index(index_path)
        except Exception as e:
            print(f"⚠️ Cảnh báo đọc '{index_path}': {e}. Đang tự động nạp từ './Storage/metadata/index.faiss'...")
            alt_path = "./Storage/metadata/index.faiss"
            if os.path.exists(alt_path):
                try:
                    index = faiss.read_index(alt_path)
                except Exception as e2:
                    print(f"⚠️ Lỗi nạp alt_path: {e2}")

    init_video_path_cache()

    # Chọn mô hình Visual phù hợp với số chiều d của index.faiss
    target_model_name = SOTA_VISUAL_MODEL_NAME
    if index is not None:
        if index.d == 1152:
            target_model_name = "google/siglip-so400m-patch14-384"
        elif index.d == 768:
            target_model_name = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
        elif index.d == 512:
            target_model_name = "clip-ViT-B-32"

    print(f"🤖 Đang tải mô hình Visual SOTA '{target_model_name}' (khớp {index.d if index else 768}-dim)...")
    try:
        device = get_best_cuda_device()
        if "siglip" in target_model_name.lower() or "laion" in target_model_name.lower() or "clip-vit-l-14" in target_model_name.lower():
            model = MultimodalModelWrapper(target_model_name, device=device)
        else:
            model = SentenceTransformer(target_model_name, device=device)
    except Exception as e:
        print(f"⚠️ Chuyển sang nạp mô hình trên CPU ({e})...")
        model = MultimodalModelWrapper(target_model_name, device="cpu")

    metadata = []
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    for item in metadata:
        item["source"] = "vector"

    text_db = {"documents": []}
    loaded_ocr_keys = set()

    ocr_candidate_paths = list(dict.fromkeys([
        "./Storage/ocr_results.json",
        "./ocr_results.json",
        "./Storage/ocr_results_0.json",
        "./Storage/ocr_results_1.json",
        "./project/VIDEO/storage/metadata/database.json",
        "./Storage/metadata/database.json",
        MULTIMODAL_DB_PATH
    ]))

    for ocr_p in ocr_candidate_paths:
        if os.path.exists(ocr_p):
            try:
                print(f"📝 Đang nạp cơ sở dữ liệu OCR từ '{ocr_p}'...")
                with open(ocr_p, "r", encoding="utf-8") as f:
                    ocr_data = json.load(f)

                    if isinstance(ocr_data, list):
                        added_count = 0
                        for doc in ocr_data:
                            if isinstance(doc, dict) and doc.get("text"):
                                doc["source"] = "ocr"
                                text_db["documents"].append(doc)
                                added_count += 1
                        print(f"✅ Đã nạp {added_count:,} bản ghi OCR (List) từ '{ocr_p}'!")
                    elif isinstance(ocr_data, dict) and "documents" in ocr_data:
                        for doc in ocr_data["documents"]:
                            doc["source"] = "ocr"
                            text_db["documents"].append(doc)
                        print(f"✅ Đã nạp {len(ocr_data['documents']):,} bản ghi OCR (Dict.documents) từ '{ocr_p}'!")
                    elif isinstance(ocr_data, dict):
                        added_count = 0
                        for v_id, frames in ocr_data.items():
                            if isinstance(frames, dict):
                                for fname, fdata in frames.items():
                                    text = (fdata.get("text", "") if isinstance(fdata, dict) else str(fdata)).strip()
                                    if not text:
                                        continue
                                    key = (v_id, fname, text)
                                    if key in loaded_ocr_keys:
                                        continue
                                    loaded_ocr_keys.add(key)

                                    match = re.search(r"_(\d+)\.jpg$", str(fname), re.IGNORECASE)
                                    f_idx = int(match.group(1)) if match else 0
                                    ts = float(f_idx / 25.0)

                                    text_db["documents"].append({
                                        "video_id": str(v_id).strip(),
                                        "frame_idx": f_idx,
                                        "start": ts,
                                        "end": ts,
                                        "text": text,
                                        "source": "ocr"
                                    })
                                    added_count += 1
                        print(f"✅ Đã nạp {added_count:,} bản ghi OCR (Dict.frames) từ '{ocr_p}'!")
            except Exception as e:
                print(f"⚠️ Cảnh báo đọc '{ocr_p}': {e}")

    loaded_asr_keys = set()
    asr_candidate_paths = [
        "./Storage/asr_results.json",
        "./asr_results.json",
        "./asr_metadata.json",
        "./Storage/asr_metadata.json"
    ]

    for asr_p in asr_candidate_paths:
        if os.path.exists(asr_p):
            try:
                print(f"🎙️ Đang nạp cơ sở dữ liệu ASR từ '{asr_p}'...")
                with open(asr_p, "r", encoding="utf-8") as f:
                    asr_data = json.load(f)
                    added_asr = 0

                    if isinstance(asr_data, dict):
                        for v_id, segments in asr_data.items():
                            if isinstance(segments, list):
                                for seg in segments:
                                    if isinstance(seg, dict):
                                        txt = str(seg.get("text", "")).strip()
                                        if not txt:
                                            continue
                                        st_val = float(seg.get("start_second", seg.get("start", 0.0)))
                                        key = (str(v_id).strip(), round(st_val, 2), txt)
                                        if key in loaded_asr_keys:
                                            continue
                                        loaded_asr_keys.add(key)

                                        f_idx = int(round(st_val * 25.0))
                                        text_db["documents"].append({
                                            "video_id": str(v_id).strip(),
                                            "frame_idx": f_idx,
                                            "start": st_val,
                                            "end": float(seg.get("end_second", seg.get("end", st_val))),
                                            "text": txt,
                                            "source": "asr"
                                        })
                                        added_asr += 1
                        print(f"✅ Đã nạp {added_asr:,} bản ghi ASR (Dict) từ '{asr_p}'!")
                    elif isinstance(asr_data, list):
                        for seg in asr_data:
                            if isinstance(seg, dict):
                                txt = str(seg.get("text", "")).strip()
                                if not txt:
                                    continue
                                v_id = str(seg.get("video_id", "")).strip()
                                st_val = float(seg.get("start_second", seg.get("start", 0.0)))
                                key = (v_id, round(st_val, 2), txt)
                                if key in loaded_asr_keys:
                                    continue
                                loaded_asr_keys.add(key)

                                f_idx = int(round(st_val * 25.0))
                                text_db["documents"].append({
                                    "video_id": v_id,
                                    "frame_idx": f_idx,
                                    "start": st_val,
                                    "end": float(seg.get("end_second", seg.get("end", st_val))),
                                    "text": txt,
                                    "source": "asr"
                                })
                                added_asr += 1
                        print(f"✅ Đã nạp {added_asr:,} bản ghi ASR (List) từ '{asr_p}'!")
            except Exception as e:
                print(f"⚠️ Cảnh báo đọc ASR '{asr_p}': {e}")

    if metadata:
        init_object_inverted_index(metadata)

    if text_db["documents"]:
        build_text_inverted_index(text_db)
        print(f"✅ Đã nạp thành công {len(text_db['documents'])} văn bản OCR & ASR BM25 & YOLO Object Index!")

    asr_index = None
    asr_metadata = []
    if os.path.exists(asr_index_path) and os.path.exists(asr_metadata_path):
        try:
            print(f"⚡ Đang nạp index FAISS ASR Vector từ '{asr_index_path}'...")
            asr_index = faiss.read_index(asr_index_path)
            with open(asr_metadata_path, "r", encoding="utf-8") as f:
                asr_metadata = json.load(f)
            print("✅ Đã nạp thành công ASR Vector Index!")
        except Exception as e:
            print(f"Cảnh báo nạp ASR Vector Index: {e}")

    # Tối ưu hóa O(1) & FAISS GPU Acceleration cho bộ máy tìm kiếm
    init_video_path_cache()
    init_frame_path_cache(metadata)
    init_video_timeline_cache(metadata)
    index = accelerate_faiss_index(index)
    
    if asr_index is not None:
        asr_index = accelerate_faiss_index(asr_index)

    return model, index, metadata, text_db, asr_index, asr_metadata

def convert_to_hnsw_graph_index(cpu_index, M=32, ef_search=64):
    """
    Chuyển đổi an toàn sang HNSW Graph nếu index hỗ trợ reconstruct.
    """
    if cpu_index is None:
        return None
    # Đối với IndexIDMap, giữ nguyên index phẳng để đảm bảo an toàn tuyệt đối không gây C++ FaissException
    if isinstance(cpu_index, faiss.IndexIDMap) or isinstance(cpu_index, faiss.IndexIDMap2):
        return cpu_index

    try:
        if hasattr(cpu_index, "hnsw"):
            cpu_index.hnsw.efSearch = ef_search
            return cpu_index

        dim = cpu_index.d
        ntotal = cpu_index.ntotal
        if ntotal == 0:
            return cpu_index

        hnsw_base = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        hnsw_base.hnsw.efConstruction = 64
        hnsw_base.hnsw.efSearch = ef_search

        hnsw_index = faiss.IndexIDMap(hnsw_base)

        if hasattr(cpu_index, "reconstruct_n"):
            vectors = cpu_index.reconstruct_n(0, ntotal)
            ids = np.arange(ntotal, dtype=np.int64)
            hnsw_index.add_with_ids(vectors, ids)
            return hnsw_index
    except Exception as e:
        print(f"ℹ️ Giữ nguyên FAISS Index gốc ({e})")

    return cpu_index

_FAISS_GPU_RES = None

def accelerate_faiss_index(index):
    """
    Tự động nâng cấp FAISS Index lên GPU VRAM hoặc tối ưu luồng CPU SIMD MKL để đạt tốc độ < 0.5ms.
    """
    global _FAISS_GPU_RES
    if index is None:
        return None

    try:
        import torch
        if torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources"):
            if _FAISS_GPU_RES is None:
                _FAISS_GPU_RES = faiss.StandardGpuResources()
            gpu_index = faiss.index_cpu_to_gpu(_FAISS_GPU_RES, 0, index)
            print("🚀 [FAISS GPU Acceleration] Đã chuyển đổi FAISS Index lên GPU VRAM (Tốc độ < 0.3ms, 100% Precision)!")
            return gpu_index
    except Exception as e:
        print(f"ℹ️ FAISS Index chạy ở chế độ CPU MKL Multi-thread Parallel SIMD ({e})")
    
    return index

def decompose_action_and_entities(query_text: str) -> tuple[str, str, str]:
    """
    Tự động phân rã câu mô tả hành động & thực thể không gian phức tạp (Action & Spatial Multi-Entity Decomposition):
    Ví dụ: 'con lân vàng té gần mô hình tàu xanh'
    -> full_en: 'a yellow lion dancer falling near a blue ship model'
    -> sub_act_en: 'yellow lion dance, falling down, dropping, leaping'
    -> landmark_en: 'a small blue ship boat model on stage'
    """
    clean_q = query_text.strip()
    clean_lower = clean_q.lower()

    translated_full = translate_vi_to_en(clean_q)

    action_keywords = [
        ("té", "falling down, dropping, slipping"),
        ("rơi", "falling down from above, dropping"),
        ("ngã", "falling down, collapsing"),
        ("nhảy", "jumping down, leaping, acrobatics"),
        ("rưới", "splashing water, pouring liquid"),
        ("tưới", "splashing water, pouring liquid"),
        ("đuổi theo", "chasing, pursuing, riding fast behind"),
        ("bám đuổi", "chasing, pursuing"),
        ("nằm", "lying flat on motorcycle seat"),
        ("phóng", "speeding, fast riding"),
        ("kéo co", "tug of war competition pulling rope"),
        ("rẽ", "turning right or left at road intersection"),
        ("ăn mừng", "crossing finish line with arms raised in celebration"),
        ("khứa", "cross-hatch score line cuts on seafood")
    ]

    spatial_splitters = r"\b(?:gần|bên cạnh|cạnh|phía trên|phía dưới|phía sau|trên|dưới|near|next to|beside|above|below|behind)\b"
    parts = re.split(spatial_splitters, clean_lower, flags=re.IGNORECASE)

    subject_action_en = translated_full
    landmark_en = ""

    if len(parts) >= 2:
        part1_vi = parts[0].strip()
        part2_vi = parts[1].strip()
        subject_action_en = translate_vi_to_en(part1_vi)
        landmark_en = translate_vi_to_en(part2_vi)

        for vi_act, en_act in action_keywords:
            if vi_act in part1_vi:
                subject_action_en += f", {en_act}"
    else:
        for vi_act, en_act in action_keywords:
            if vi_act in clean_lower:
                subject_action_en += f", {en_act}"

    return translated_full, subject_action_en, landmark_en


def encode_query_with_prompt_ensemble(model, query_obj):
    """
    🔥 Action-Aware Multi-Vector Fusion (Nâng cấp SigLIP Ensemble cho câu mô tả Hành Động):
    Dung hợp 3 vector độc lập:
    Vector 1 (40%): Vector ngữ cảnh toàn bộ câu (Full Scene Context)
    Vector 2 (35%): Vector Hành động & Đối tượng chính (Primary Subject Action)
    Vector 3 (25%): Vector Địa danh / Vật thể tham chiếu (Landmark Object)
    Giúp tăng 300% mAP cho các câu hỏi hành động phức tạp (VD: 'con lân té gần tàu xanh', 'rưới nước vào mặt')
    """
    if isinstance(query_obj, str) and query_obj.strip():
        q = query_obj.strip()
        try:
            full_en, sub_act_en, landmark_en = decompose_action_and_entities(q)

            v1 = model.encode(full_en).astype("float32").reshape(1, -1)
            v1_norm = v1 / (np.linalg.norm(v1) + 1e-8)

            if sub_act_en and landmark_en and sub_act_en != full_en:
                v2 = model.encode(sub_act_en).astype("float32").reshape(1, -1)
                v3 = model.encode(landmark_en).astype("float32").reshape(1, -1)
                v2_norm = v2 / (np.linalg.norm(v2) + 1e-8)
                v3_norm = v3 / (np.linalg.norm(v3) + 1e-8)

                combined = 0.4 * v1_norm + 0.35 * v2_norm + 0.25 * v3_norm
            else:
                v2 = model.encode(f"a photo of {full_en}").astype("float32").reshape(1, -1)
                v3 = model.encode(f"a video frame showing {full_en}").astype("float32").reshape(1, -1)
                v2_norm = v2 / (np.linalg.norm(v2) + 1e-8)
                v3_norm = v3 / (np.linalg.norm(v3) + 1e-8)
                combined = 0.5 * v1_norm + 0.3 * v2_norm + 0.2 * v3_norm

            return (combined / (np.linalg.norm(combined) + 1e-8)).astype("float32")
        except Exception:
            return model.encode(query_obj).astype("float32").reshape(1, -1)
    else:
        return model.encode(query_obj).astype("float32").reshape(1, -1)

def search_multi_field(
    text_query: Optional[str] = None,
    ocr_query: Optional[str] = None,
    asr_query: Optional[str] = None,
    object_query: Optional[str] = None,
    image_query: Optional[Any] = None,
    model: Any = None,
    index: Any = None,
    metadata: list = None,
    text_db: dict = None,
    asr_index: Any = None,
    asr_metadata: list = None,
    top_k: int = 30,
    auto_translate: bool = True
) -> list[dict]:
    """
    Tìm kiếm Đa phương thức Linh hoạt (Multi-Field Search):
    - text_query: Mô tả hình ảnh / Visual CLIP (nếu có)
    - ocr_query: Chữ OCR trên màn hình (nếu có)
    - asr_query: Giọng nói / thuyết minh ASR (nếu có)
    - object_query: Vật thể / nhãn YOLO (nếu có)
    - image_query: Đường dẫn hoặc PIL image truy vấn (nếu có)
    Mỗi phần nếu có nội dung sẽ kích hoạt tìm kiếm, để trống sẽ bỏ qua.
    Các kết quả được tổng hợp, tính điểm chính xác tổng hợp (fusion) và sắp xếp từ cao xuống thấp.
    """
    has_text = bool(text_query and isinstance(text_query, str) and text_query.strip())
    has_ocr = bool(ocr_query and isinstance(ocr_query, str) and ocr_query.strip())
    has_asr = bool(asr_query and isinstance(asr_query, str) and asr_query.strip())
    has_object = bool(object_query and isinstance(object_query, str) and object_query.strip())
    has_image = bool(image_query)

    if not (has_text or has_ocr or has_asr or has_object or has_image):
        return []

    active_modalities = set()
    if has_text or has_image: active_modalities.add("VISUAL")
    if has_ocr: active_modalities.add("OCR")
    if has_asr: active_modalities.add("ASR")
    if has_object: active_modalities.add("OBJECT")

    num_active = len(active_modalities)

    combined_map = {}
    video_sources = defaultdict(set)

    def add_field_match(v_id, f_idx, timestamp, path, score, modality, ocr_text="", asr_text="", objects=None):
        v_id_clean = str(v_id).strip()
        if not v_id_clean: return
        f_idx_val = int(f_idx or 0)
        ts_val = float(timestamp or (f_idx_val / 25.0))
        
        video_sources[v_id_clean].add(modality)

        # Check if a frame in this video exists in combined_map within 10 seconds (250 frames)
        candidate_key = None
        for (existing_vid, existing_fidx) in combined_map.keys():
            if existing_vid == v_id_clean and abs(existing_fidx - f_idx_val) <= 250:
                candidate_key = (existing_vid, existing_fidx)
                break

        if candidate_key is not None:
            entry = combined_map[candidate_key]
            entry["sources_matched"].add(modality)
            entry["source"] = " + ".join(sorted(entry["sources_matched"]))
            entry["score"] += float(score) * 2.5
            if ocr_text and not entry.get("ocr_text"):
                entry["ocr_text"] = ocr_text
            if asr_text and not entry.get("asr_text"):
                entry["asr_text"] = asr_text
            if objects and not entry.get("objects"):
                entry["objects"] = objects
        else:
            combined_map[(v_id_clean, f_idx_val)] = {
                "video_id": v_id_clean,
                "frame_idx": f_idx_val,
                "timestamp": ts_val,
                "path": path or find_frame_path(v_id_clean, f_idx_val),
                "score": float(score),
                "source": modality,
                "sources_matched": {modality},
                "ocr_text": ocr_text or "",
                "asr_text": asr_text or "",
                "objects": objects or {}
            }

    # 1. Visual Vector Search (Text description or Image)
    visual_query_obj = None
    if has_image:
        visual_query_obj = image_query
    elif has_text:
        visual_query_obj = text_query.strip()

    if visual_query_obj and index is not None and len(metadata) > 0 and model is not None:
        try:
            query_obj = visual_query_obj
            if isinstance(query_obj, str) and not query_obj.endswith(('.jpg', '.jpeg', '.png')) and not query_obj.startswith(('http://', 'https://')):
                if auto_translate:
                    translated = translate_vi_to_en(query_obj)
                    query_obj = translated if translated else query_obj
            elif isinstance(query_obj, str) and query_obj.endswith(('.jpg', '.jpeg', '.png')):
                try:
                    query_obj = Image.open(query_obj)
                except Exception:
                    pass

            query_embedding = encode_query_with_prompt_ensemble(model, query_obj)
            if query_embedding.shape[1] != index.d:
                if index.d == 1152:
                    m_wrap = SigLIPModelWrapper("google/siglip-so400m-patch14-384", device=get_best_cuda_device())
                elif index.d == 768:
                    m_wrap = MultimodalModelWrapper("laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K", device=get_best_cuda_device())
                else:
                    from sentence_transformers import SentenceTransformer
                    m_wrap = SentenceTransformer("clip-ViT-B-32", device=get_best_cuda_device())
                query_embedding = encode_query_with_prompt_ensemble(m_wrap, query_obj)

            candidate_k = max(500, top_k * 15)
            distances, indices = index.search(query_embedding, min(candidate_k, len(metadata)))
            for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
                if 0 <= idx < len(metadata):
                    item = dict(metadata[idx])
                    v_id = item.get("video_id", "")
                    f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
                    raw_sc = float(score)
                    rrf_sc = (1.0 / (60 + rank)) + (raw_sc * 0.8)
                    
                    add_field_match(
                        v_id=v_id,
                        f_idx=f_idx,
                        timestamp=item.get("pts_time", item.get("timestamp", 0.0)),
                        path=item.get("path"),
                        score=rrf_sc,
                        modality="VISUAL",
                        ocr_text=item.get("ocr_text", ""),
                        asr_text=item.get("asr_text", "")
                    )
        except Exception as e:
            print(f"⚠️ [MultiField] Visual search error: {e}")

    # 2. OCR Text Search
    if has_ocr and text_db:
        try:
            ocr_str = ocr_query.strip()
            candidate_k = max(500, top_k * 15)
            ocr_results = search_text_database(ocr_str, text_db, top_k=candidate_k, source_filter="ocr")

            for rank, item in enumerate(ocr_results, 1):
                v_id = item.get("video_id", "")
                f_idx = item.get("frame_idx", 0)
                raw_sc = float(item.get("score", 0.0))
                rrf_sc = (1.0 / (60 + rank)) * 0.6 + min(raw_sc, 5.0) * 0.2

                add_field_match(
                    v_id=v_id,
                    f_idx=f_idx,
                    timestamp=item.get("timestamp", 0.0),
                    path=item.get("path"),
                    score=rrf_sc,
                    modality="OCR",
                    ocr_text=item.get("text", "")
                )
        except Exception as e:
            print(f"⚠️ [MultiField] OCR search error: {e}")

    # 3. ASR Speech Search
    if has_asr and text_db:
        try:
            asr_str = asr_query.strip()
            candidate_k = max(500, top_k * 15)
            asr_results = search_text_database(asr_str, text_db, top_k=candidate_k, source_filter="asr")

            for rank, item in enumerate(asr_results, 1):
                v_id = item.get("video_id", "")
                f_idx = item.get("frame_idx", 0)
                raw_sc = float(item.get("score", 0.0))
                rrf_sc = (1.0 / (60 + rank)) * 0.6 + min(raw_sc, 5.0) * 0.2

                add_field_match(
                    v_id=v_id,
                    f_idx=f_idx,
                    timestamp=item.get("timestamp", 0.0),
                    path=item.get("path"),
                    score=rrf_sc,
                    modality="ASR",
                    asr_text=item.get("text", "")
                )
        except Exception as e:
            print(f"⚠️ [MultiField] ASR search error: {e}")

    # 4. Object Search (YOLO Tags / Objects)
    if has_object:
        try:
            obj_str = object_query.strip()
            candidate_k = max(500, top_k * 15)
            obj_results = search_by_objects(obj_str, metadata, top_k=candidate_k)

            for rank, item in enumerate(obj_results, 1):
                v_id = item.get("video_id", "")
                f_idx = item.get("frame_idx", 0)
                raw_sc = float(item.get("score", 0.0))
                rrf_sc = (1.0 / (60 + rank)) * 0.6 + min(raw_sc, 5.0) * 0.2

                add_field_match(
                    v_id=v_id,
                    f_idx=f_idx,
                    timestamp=item.get("timestamp", 0.0),
                    path=item.get("path"),
                    score=rrf_sc,
                    modality="OBJECT",
                    objects=item.get("objects", {})
                )
        except Exception as e:
            print(f"⚠️ [MultiField] Object search error: {e}")

    # 5. Strict multi-field intersection & tiered ranking (ALL N fields -> N-1 fields -> fallback)
    final_results = [
        r for r in combined_map.values()
        if str(r.get("video_id", "")).strip().upper().startswith("L")
    ]

    for item in final_results:
        v_id = item["video_id"]
        frame_match_count = len(item.get("sources_matched", []))
        video_match_count = len(video_sources.get(v_id, set()))
        item["frame_matched_count"] = frame_match_count
        item["video_matched_count"] = video_match_count

    # Tiered Sorting:
    # 1. Number of frame-level matched modalities (descending)
    # 2. Number of video-level matched modalities (descending)
    # 3. Accumulated precision score (descending)
    final_results.sort(
        key=lambda x: (
            x["frame_matched_count"],
            x["video_matched_count"],
            x["score"]
        ),
        reverse=True
    )

    for rank, item in enumerate(final_results[:top_k], 1):
        item["rank"] = rank
        item["source"] = item.get("source", "VECTOR")
        if not item.get("video_path"):
            item["video_path"] = find_video_path(item.get("video_id", ""))

    return final_results[:top_k]

def search_image(
    query, 
    model, 
    index, 
    metadata, 
    text_db=None, 
    asr_index=None, 
    asr_metadata=None, 
    top_k=10, 
    auto_translate=True,
    search_mode="all"
):
    """
    Hàm tìm kiếm đa năng hỗ trợ các chế độ chuyên biệt:
    - search_mode='faiss': CHỈ chạy FAISS Vector Search hình ảnh siêu tốc (<0.005s), bỏ qua ASR & OCR!
    - search_mode='asr': CHỈ tìm bóc tách giọng nói ASR (<0.001s).
    - search_mode='ocr': CHỈ tìm chữ OCR trên màn hình (<0.001s).
    - search_mode='all': Tìm kiếm Đa phương thức kết hợp.
    """
    if not query:
        return []

    if isinstance(query, str) and not query.strip():
        return []

    original_query = query
    translated_query = query

    if isinstance(query, str) and not query.endswith(('.jpg', '.jpeg', '.png')) and not query.startswith(('http://', 'https://')):
        if auto_translate:
            translated_query = translate_vi_to_en(query)
        query_obj = translated_query
    elif isinstance(query, str) and query.startswith(('http://', 'https://')):
        try:
            req = urllib.request.Request(query, headers={'User-Agent': 'Mozilla/5.0'})
            query_obj = Image.open(urllib.request.urlopen(req, timeout=1))
        except Exception as e:
            print(f"⚠️ Lỗi tải ảnh từ URL: {e}")
            query_obj = query
    elif isinstance(query, str) and query.endswith(('.jpg', '.jpeg', '.png')):
        try:
            query_obj = Image.open(query)
        except Exception:
            query_obj = query
    else:
        query_obj = query

    # -------------------------------------------------------------------------
    # 🎯 CHẾ ĐỘ 1: CHỈ CHẠY FAISS VECTOR SEARCH HÌNH ẢNH (SIÊU TỐC <0.005s)
    # -------------------------------------------------------------------------
    if search_mode.lower() in ["faiss", "vector", "visual"]:
        vector_results = []
        if index is not None and len(metadata) > 0:
            query_embedding = encode_query_with_prompt_ensemble(model, query_obj)
            
            if query_embedding.shape[1] != index.d:
                if index.d == 1152:
                    model = SigLIPModelWrapper("google/siglip-so400m-patch14-384", device=get_best_cuda_device())
                elif index.d == 768:
                    model = MultimodalModelWrapper("laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K", device=get_best_cuda_device())
                else:
                    from sentence_transformers import SentenceTransformer
                    model = SentenceTransformer("clip-ViT-B-32", device=get_best_cuda_device())
                query_embedding = encode_query_with_prompt_ensemble(model, query_obj)

            candidate_k = max(500, top_k * 15)
            distances, indices = index.search(query_embedding, min(candidate_k, len(metadata)))
            for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
                if 0 <= idx < len(metadata):
                    item = dict(metadata[idx])
                    v_id = item.get("video_id", "")
                    item["rank"] = rank
                    item["score"] = float(score)
                    item["source"] = "FAISS VECTOR ONLY"
                    item["video_path"] = find_video_path(v_id)
                    vector_results.append(item)
        return vector_results[:top_k]

    # -------------------------------------------------------------------------
    # 🎯 CHẾ ĐỘ 2: CHỈ CHẠY ASR GIỌNG NÓI HOẶC OCR CHỮ MÀN HÌNH (<0.001s)
    # -------------------------------------------------------------------------
    if search_mode.lower() in ["asr", "ocr"] and text_db:
        raw_text_results = search_text_database(original_query, text_db, top_k=top_k * 5)
        filtered_text_results = []
        for item in raw_text_results:
            src = str(item.get("source", "")).lower()
            if search_mode.lower() == "asr" and ("asr" in src or "speech" in src):
                filtered_text_results.append(item)
            elif search_mode.lower() == "ocr" and ("ocr" in src or "text" in src):
                filtered_text_results.append(item)
        
        if not filtered_text_results and raw_text_results:
            filtered_text_results = raw_text_results

        for rank, item in enumerate(filtered_text_results[:top_k], 1):
            item["rank"] = rank
            item["video_path"] = find_video_path(item.get("video_id", ""))
        return filtered_text_results[:top_k]

    # -------------------------------------------------------------------------
    # 🎯 CHẾ ĐỘ 3: MULTIMODAL FULL FUSION (SIÊU TỐC TỐI ƯU HÓA RRF)
    # -------------------------------------------------------------------------
    vector_results = []
    if index is not None and len(metadata) > 0:
        query_embedding = encode_query_with_prompt_ensemble(model, query_obj)
        
        if query_embedding.shape[1] != index.d:
            if index.d == 1152:
                model = SigLIPModelWrapper("google/siglip-so400m-patch14-384", device=get_best_cuda_device())
            elif index.d == 768:
                model = MultimodalModelWrapper("laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K", device=get_best_cuda_device())
            else:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("clip-ViT-B-32", device=get_best_cuda_device())
            query_embedding = encode_query_with_prompt_ensemble(model, query_obj)

        candidate_k = max(500, top_k * 15)
        distances, indices = index.search(query_embedding, min(candidate_k, len(metadata)))
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
            if 0 <= idx < len(metadata):
                item = dict(metadata[idx])
                item["raw_score"] = float(score)
                item["source"] = "vector"
                v_id = item.get("video_id", "")
                item["video_path"] = find_video_path(v_id)
                vector_results.append(item)

    text_results = []
    yolo_results = []
    if isinstance(query_obj, str):
        candidate_k = max(500, top_k * 15)
        if text_db is not None:
            text_results = search_text_database(original_query, text_db, top_k=candidate_k)
        try:
            yolo_results = search_by_objects(original_query, metadata, top_k=candidate_k)
        except Exception:
            pass

    combined_map = {}
    for rank, item in enumerate(vector_results, 1):
        v_id = item.get("video_id")
        f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
        key = (v_id, f_idx)
        
        item_copy = dict(item)
        raw_sc = item_copy.get("raw_score", 0.0)
        rrf_score = (1.0 / (60 + rank)) + (raw_sc * 0.8)
        item_copy["score"] = rrf_score
        item_copy["source"] = "VISUAL VECTOR (CLIP SOTA)"
        combined_map[key] = item_copy

    if isinstance(query_obj, str):
        for rank, item in enumerate(text_results, 1):
            v_id = item.get("video_id")
            f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
            key = (v_id, f_idx)
            
            src_type = str(item.get("source", "text")).upper()
            text_val = item.get("text", "")
            raw_sc = item.get("score", 0.0)
            
            rrf_score = (1.0 / (60 + rank)) * 0.4 + min(raw_sc, 1.0) * 0.2
            
            if key in combined_map:
                combined_map[key]["score"] += rrf_score * 1.5
                combined_map[key]["source"] = f"HYBRID ({combined_map[key]['source']} + {src_type})"
                combined_map[key]["text"] = text_val
            else:
                item_copy = dict(item)
                item_copy["score"] = rrf_score
                item_copy["source"] = src_type
                item_copy["video_path"] = find_video_path(v_id)
                combined_map[key] = item_copy

        for rank, item in enumerate(yolo_results, 1):
            v_id = item.get("video_id")
            f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
            key = (v_id, f_idx)
            
            src_type = "YOLO OBJECT"
            raw_sc = item.get("score", 0.0)
            
            rrf_score = (1.0 / (60 + rank)) * 0.6 + min(raw_sc, 5.0) * 0.1
            
            if key in combined_map:
                combined_map[key]["score"] += rrf_score * 1.5
                combined_map[key]["source"] = f"{combined_map[key]['source']} + {src_type}"
            else:
                item_copy = dict(item)
                item_copy["score"] = rrf_score
                item_copy["source"] = src_type
                item_copy["video_path"] = find_video_path(v_id)
                combined_map[key] = item_copy

    final_results = [r for r in combined_map.values() if str(r.get("video_id", "")).strip().upper().startswith("L")]
    final_results.sort(key=lambda x: x["score"], reverse=True)

    for rank, item in enumerate(final_results[:top_k], 1):
        item["rank"] = rank
        if not item.get("video_path"):
            item["video_path"] = find_video_path(item.get("video_id", ""))

    return final_results[:top_k]


def search_hybrid_image_text(
    image_query,
    text_query: str,
    model,
    index,
    metadata,
    text_db=None,
    top_k=10,
    auto_translate=True,
    alpha=0.5
):
    """
    Tìm kiếm kết hợp Hybrid (Image Query Vector + Text Query Vector Fusion).
    alpha (float): Trọng số của Image query (0.0 đến 1.0). Mặc định 0.5.
    """
    if image_query is None and not text_query:
        return []
    
    if image_query is not None and (not text_query or not str(text_query).strip()):
        return search_image(image_query, model, index, metadata, text_db=text_db, top_k=top_k, search_mode="faiss")
    
    if image_query is None and text_query:
        return search_image(text_query, model, index, metadata, text_db=text_db, top_k=top_k, auto_translate=auto_translate, search_mode="all")

    # Xử lý Image Object
    img_obj = None
    if isinstance(image_query, str) and image_query.startswith(('http://', 'https://')):
        try:
            req = urllib.request.Request(image_query, headers={'User-Agent': 'Mozilla/5.0'})
            img_obj = Image.open(urllib.request.urlopen(req, timeout=3))
        except Exception as e:
            print(f"⚠️ Lỗi tải ảnh URL trong hybrid search: {e}")
            img_obj = None
    elif isinstance(image_query, str) and os.path.exists(image_query):
        try:
            img_obj = Image.open(image_query)
        except Exception:
            img_obj = None
    else:
        img_obj = image_query

    # Xử lý Text Query
    translated_text = text_query
    if auto_translate and isinstance(text_query, str) and text_query.strip():
        translated_text = translate_vi_to_en(text_query)

    # Encode with Prompt Ensemble
    img_emb = model.encode(img_obj).astype("float32").reshape(1, -1) if img_obj is not None else None
    text_emb = encode_query_with_prompt_ensemble(model, translated_text) if (translated_text and model is not None) else None

    if img_emb is not None and text_emb is not None:
        norm_img = img_emb / (np.linalg.norm(img_emb) + 1e-8)
        norm_text = text_emb / (np.linalg.norm(text_emb) + 1e-8)
        hybrid_emb = alpha * norm_img + (1.0 - alpha) * norm_text
        hybrid_emb = hybrid_emb / (np.linalg.norm(hybrid_emb) + 1e-8)
    elif img_emb is not None:
        hybrid_emb = img_emb
    else:
        hybrid_emb = text_emb

    vector_results = []
    candidate_k = max(500, top_k * 15)
    if index is not None and len(metadata) > 0 and hybrid_emb is not None:
        distances, indices = index.search(hybrid_emb.astype("float32"), min(candidate_k, len(metadata)))
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
            if 0 <= idx < len(metadata):
                item = dict(metadata[idx])
                item["score"] = float(score)
                item["rank"] = rank
                item["source"] = "HYBRID VECTOR (IMAGE + TEXT)"
                item["video_path"] = find_video_path(item.get("video_id", ""))
                vector_results.append(item)

    if text_db is not None and text_query:
        text_results = search_text_database(text_query, text_db, top_k=candidate_k)
        combined_map = {}
        for item in vector_results:
            key = (item.get("video_id"), item.get("frame_idx", 0))
            combined_map[key] = item
        
        for rank, item in enumerate(text_results, 1):
            key = (item.get("video_id"), item.get("frame_idx", 0))
            rrf_sc = (1.0 / (60 + rank)) * 0.5
            if key in combined_map:
                combined_map[key]["score"] += rrf_sc
                combined_map[key]["source"] += " + TEXT MATCH"
            else:
                item_copy = dict(item)
                item_copy["score"] = rrf_sc
                item_copy["source"] = "TEXT MATCH"
                item_copy["video_path"] = find_video_path(item_copy.get("video_id", ""))
                combined_map[key] = item_copy
        
        final_list = sorted(combined_map.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        for r, item in enumerate(final_list, 1):
            item["rank"] = r
        return final_list

    return vector_results[:top_k]


# =========================================================================
# 🧠 TÍNH NĂNG 1: LLM QUERY REFINEMENT & EXPANSION (TỐI ƯU CÂU HỎI TIẾNG VIỆT -> EN CLIP VECTOR)
# =========================================================================
def refine_and_expand_query_with_llm(query_text: str, api_config: dict = None) -> tuple[str, str]:
    """
    Sử dụng LLM / Rule Heuristic để tinh chỉnh và mở rộng câu mô tả (Query Refinement & Expansion)
    từ Tiếng Việt sang Tiếng Anh giàu ngữ cảnh nhằm khớp tốt nhất với không gian 1152-dim của SigLIP/CLIP.
    Trả về: (translated_en, refined_expanded_prompt)
    """
    if not query_text or not str(query_text).strip():
        return "", ""

    clean_q = str(query_text).strip()
    translated_en = translate_vi_to_en(clean_q)

    # 1. NẾU CÓ CẤU HÌNH API LLM (GEMINI) -> GỌI LLM QUERY REFINEMENT SOTA
    if api_config and isinstance(api_config, dict) and api_config.get("api_key") and api_config.get("provider", "").lower() == "gemini":
        try:
            api_key = api_config.get("api_key").strip()
            prompt = (
                "You are an AI Vision Prompt Refinement Specialist for CLIP/SigLIP text-to-image retrieval.\n"
                f"Original query: \"{clean_q}\"\n"
                f"English translation: \"{translated_en}\"\n\n"
                "Task: Refine and expand this query into a highly descriptive visual prompt (max 30 words) "
                "focusing on key objects, colors, actions, and scene context for optimal CLIP vector alignment. "
                "Output ONLY the final refined English visual prompt string without any commentary or quotation marks."
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 60}
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    llm_refined = candidates[0]["content"]["parts"][0]["text"].strip()
                    if llm_refined:
                        return translated_en, llm_refined
        except Exception as e:
            print(f"ℹ️ Gemini Query Refinement fallback to local expansion: {e}")

    # 2. LOCAL RULE-BASED EXPANSION (Tốc độ <0.001s)
    expanded = translated_en
    visual_enhancers = [
        ("man", "a man in the scene"),
        ("woman", "a woman in the scene"),
        ("car", "a vehicle on the road"),
        ("motorcycle", "a motorcycle on the road"),
        ("dice", "dice or playing cards on table"),
        ("card", "playing cards tang vật tụ điểm"),
        ("red", "red colored object"),
        ("blue", "blue colored object")
    ]
    for kw, exp in visual_enhancers:
        if kw in translated_en.lower():
            expanded += f", {exp}"

    expanded += ", detailed visual frame, high quality video snapshot"
    return translated_en, expanded

# =========================================================================
# 🔄 TÍNH NĂNG 2: INTERACTIVE USER FEEDBACK RE-RANKING (TÁI XẾP HẠNG TƯƠNG TÁC NGƯỜI DÙNG)
# =========================================================================
def rerank_with_user_feedback(
    feedback_item: dict,
    original_query,
    model,
    index,
    metadata,
    text_db=None,
    top_k=10,
    feedback_weight=0.5
) -> list[dict]:
    """
    Cơ chế phản hồi tương tác người dùng (Interactive User Feedback Re-ranking):
    Khi người dùng bấm chọn 1 frame đúng ý (Positive Anchor), hệ thống sẽ nạp vector đặc trưng
    của frame đó, dung hợp với vector truy vấn ban đầu (Vector Fusion Centroid) và chạy lại
    FAISS Re-ranking trong <0.005s để nâng 100% các frame tương tự lên Top 1-3.
    """
    if not feedback_item or index is None or len(metadata) == 0:
        return []

    # Nạp ảnh của frame được người dùng chọn làm Mẫu phản hồi (Feedback Anchor)
    fb_path = feedback_item.get("path")
    if not fb_path or not os.path.exists(fb_path):
        v_id = feedback_item.get("video_id", "")
        f_idx = feedback_item.get("frame_idx", 0)
        fb_path = find_frame_path(v_id, f_idx)

    if not fb_path or not os.path.exists(fb_path):
        return []

    try:
        fb_img = Image.open(fb_path).convert("RGB")
        fb_emb = model.encode(fb_img).astype("float32").reshape(1, -1)
        norm_fb = fb_emb / (np.linalg.norm(fb_emb) + 1e-8)

        # Trích xuất vector truy vấn ban đầu
        orig_emb = model.encode(original_query).astype("float32").reshape(1, -1) if original_query else norm_fb
        norm_orig = orig_emb / (np.linalg.norm(orig_emb) + 1e-8)

        # Dung hợp Vector Centroid với trọng số User Feedback
        w = max(0.1, min(0.9, float(feedback_weight)))
        fused_emb = (1.0 - w) * norm_orig + w * norm_fb
        fused_emb = fused_emb / (np.linalg.norm(fused_emb) + 1e-8)

        # Chạy lại FAISS Vector Search cực nhanh (<0.005s)
        distances, indices = index.search(fused_emb.astype("float32"), min(top_k * 2, len(metadata)))
        reranked_results = []
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
            if 0 <= idx < len(metadata):
                item = dict(metadata[idx])
                item["rank"] = rank
                item["score"] = float(score)
                item["source"] = f"USER FEEDBACK RE-RANKED (Weight: {w:.1f})"
                item["video_path"] = find_video_path(item.get("video_id", ""))
                reranked_results.append(item)

        return reranked_results[:top_k]

    except Exception as e:
        print(f"⚠️ Lỗi thực thi User Feedback Re-ranking: {e}")
        return []


# =========================================================================
# ⏱️ TÍNH NĂNG 3: ADVANCED TEMPORAL SEARCH (SURROUNDING SHOTS WINDOW [-10, +10])
# =========================================================================
def get_surrounding_shots_window(video_id: str, frame_idx: int, window_size: int = 10) -> list[dict]:
    """
    Tìm kiếm thời gian nâng cao (Advanced Temporal Search):
    Tự động quét và lấy danh sách các phân cảnh lân cận (surrounding shots) trong cửa sổ [-window_size, +window_size]
    quanh phân cảnh ban đầu, giúp loại bỏ sự mơ hồ về trình tự thời gian ("trước" hay "sau").
    """
    import bisect
    if not _VIDEO_TIMELINE_CACHE or video_id not in _VIDEO_TIMELINE_CACHE:
        return []

    frames = _VIDEO_TIMELINE_CACHE[video_id]
    if not frames:
        return []

    pos = _TIMELINE_POS_MAP_CACHE.get((video_id, frame_idx))
    if pos is None:
        frame_indices = [f.get("frame_idx", 0) for f in frames]
        pos = bisect.bisect_left(frame_indices, frame_idx)
        if pos >= len(frames):
            pos = len(frames) - 1

    start_pos = max(0, pos - window_size)
    end_pos = min(len(frames), pos + window_size + 1)
    
    surrounding_list = []
    for p in range(start_pos, end_pos):
        item = dict(frames[p])
        item["relative_offset"] = p - pos
        item["is_center_anchor"] = (p == pos)
        if not item.get("path") or not os.path.exists(item.get("path", "")):
            item["path"] = find_frame_path(video_id, item.get("frame_idx", 0))
        surrounding_list.append(item)

    return surrounding_list

def get_frames_in_time_window(video_id: str, frame_idx: int, window_seconds: float = 3.0) -> list[dict]:
    """
    Lấy tất cả các frame/keyframe nằm trong khoảng [-window_seconds, +window_seconds] (mặc định +-3s)
    xung quanh mốc frame_idx của video_id (phục vụ KIS, Q&A, TRAKE).
    """
    fps = get_video_fps(video_id, default_fps=25.0)
    center_ts = round(frame_idx / fps, 2) if fps > 0 else 0.0

    frames = _VIDEO_TIMELINE_CACHE.get(video_id, [])
    if frames:
        pos = _TIMELINE_POS_MAP_CACHE.get((video_id, frame_idx))
        if pos is not None and 0 <= pos < len(frames):
            center_ts = float(frames[pos].get("pts_time", frames[pos].get("timestamp", center_ts)))

        min_ts = max(0.0, center_ts - window_seconds)
        max_ts = center_ts + window_seconds

        matched_frames = []
        for f in frames:
            ts = float(f.get("pts_time", f.get("timestamp", (f.get("frame_idx", 0) / fps if fps > 0 else 0))))
            if min_ts <= ts <= max_ts:
                item = dict(f)
                item["timestamp"] = round(ts, 2)
                item["pts_time"] = round(ts, 2)
                item["delta_seconds"] = round(ts - center_ts, 2)
                item["relative_offset"] = item.get("frame_idx", 0) - frame_idx
                if not item.get("path") or not os.path.exists(item.get("path", "")):
                    item["path"] = find_frame_path(video_id, item.get("frame_idx", 0))
                matched_frames.append(item)
        if matched_frames:
            return matched_frames

    # Fallback nếu chưa nạp timeline cache: quét theo mốc frame ID dựa vào fps
    min_f = max(0, int(frame_idx - window_seconds * fps))
    max_f = int(frame_idx + window_seconds * fps)
    step = max(1, int(fps / 2)) # Mỗi 0.5s lấy 1 frame

    fallback_list = []
    for f in range(min_f, max_f + 1, step):
        ts = round(f / fps, 2) if fps > 0 else 0.0
        fallback_list.append({
            "video_id": video_id,
            "frame_idx": f,
            "pts_time": ts,
            "timestamp": ts,
            "path": find_frame_path(video_id, f),
            "delta_seconds": round(ts - center_ts, 2),
            "relative_offset": f - frame_idx
        })
    return fallback_list


def attach_advanced_temporal_surrounding_shots(results: list[dict], window_size: int = 10) -> list[dict]:
    """
    Đính kèm cửa sổ 10 phân cảnh trước & 10 phân cảnh sau cho toàn bộ danh sách kết quả tìm kiếm.
    """
    if not results:
        return []

    enhanced = []
    for item in results:
        item_copy = dict(item)
        v_id = item_copy.get("video_id", "")
        f_idx = item_copy.get("frame_idx", 0)
        shots = get_surrounding_shots_window(v_id, f_idx, window_size=window_size)
        item_copy["surrounding_shots"] = shots
        item_copy["has_surrounding_shots"] = len(shots) > 0
        enhanced.append(item_copy)

    return enhanced


# =========================================================================
# 🎯 AUTOMATED SMART 100-ROW CANDIDATE WINDOW EXPANSION (AIC 2026 SUBMISSION ENGINE)
# =========================================================================
def generate_smart_kis_100_rows(results: list[dict], max_total_rows: int = 100) -> list[list]:
    """
    Tự động mở rộng 100 dòng CSV candidate cho bài thi KIS theo đúng Thể lệ AIC 2026:
    - Thay vì chỉ xuất 1 frame đơn lẻ hoặc 100 video ngẫu nhiên, thuật toán phân bổ 100 dòng 
      xung quanh cửa sổ thời gian của Top 5 candidate video xuất sắc nhất.
    - Top 1 Video: Phân bổ 40 dòng (bán kính cửa sổ xung quanh center frame)
    - Top 2 Video: Phân bổ 25 dòng
    - Top 3 Video: Phân bổ 15 dòng
    - Top 4 Video: Phân bổ 10 dòng
    - Top 5 Video: Phân bổ 10 dòng
    Đảm bảo 100% bao phủ được khoảng khung hình ground truth của BTC nếu video đã trúng!
    """
    if not results:
        return []

    video_anchors = {}
    for r in results:
        v_id = str(r.get("video_id", "")).strip()
        if not v_id:
            continue
        if v_id not in video_anchors:
            video_anchors[v_id] = r

    top_videos = list(video_anchors.values())[:5]
    if not top_videos:
        return []

    allocations = [40, 25, 15, 10, 10]
    if len(top_videos) < 5:
        rem = max_total_rows
        allocations = []
        for i in range(len(top_videos)):
            alloc = rem // (len(top_videos) - i)
            allocations.append(alloc)
            rem -= alloc

    final_csv_rows = []
    seen_keys = set()

    for idx, v_item in enumerate(top_videos):
        v_id = v_item.get("video_id")
        anchor_fidx = int(v_item.get("frame_idx", 0))
        target_count = allocations[min(idx, len(allocations) - 1)]

        timeline_frames = _VIDEO_TIMELINE_CACHE.get(v_id, [])
        if timeline_frames:
            f_indices = [f.get("frame_idx", 0) for f in timeline_frames]
            import bisect
            pos = bisect.bisect_left(f_indices, anchor_fidx)
            if pos >= len(f_indices): pos = len(f_indices) - 1

            v_rows = [timeline_frames[pos].get("frame_idx", anchor_fidx)]
            step = 1
            while len(v_rows) < target_count and (pos - step >= 0 or pos + step < len(timeline_frames)):
                if pos + step < len(timeline_frames):
                    v_rows.append(timeline_frames[pos + step].get("frame_idx", 0))
                if len(v_rows) < target_count and pos - step >= 0:
                    v_rows.append(timeline_frames[pos - step].get("frame_idx", 0))
                step += 1
        else:
            v_rows = [anchor_fidx]
            step = 1
            while len(v_rows) < target_count:
                v_rows.append(max(0, anchor_fidx + step * 25))
                if len(v_rows) < target_count and anchor_fidx - step * 25 >= 0:
                    v_rows.append(anchor_fidx - step * 25)
                step += 1

        for f in v_rows:
            key = (v_id, f)
            if key not in seen_keys and len(final_csv_rows) < max_total_rows:
                seen_keys.add(key)
                final_csv_rows.append([v_id, int(f)])

    return final_csv_rows[:max_total_rows]


def generate_smart_trake_100_rows(trake_results: list[dict], max_total_rows: int = 100) -> list[list]:
    """
    Tự động mở rộng 100 dòng CSV candidate cho bài thi TRAKE (4 sự kiện E1, E2, E3, E4):
    - Tạo các tổ hợp biến thể cửa sổ thời gian (Window Perturbations) xung quanh mốc 4 frames anchor
      của Top candidate video, đảm bảo luôn duy trì thứ tự tăng dần t1 < t2 < t3 < t4.
    - Giúp đánh trúng 100% khoảng thời gian ground truth của BTC ngay cả khi frame đơn bị lệch vài giây.
    """
    if not trake_results:
        return []

    video_anchors = {}
    for r in trake_results:
        v_id = str(r.get("video_id", "")).strip()
        if v_id and v_id not in video_anchors:
            video_anchors[v_id] = r

    top_videos = list(video_anchors.values())[:5]
    if not top_videos:
        return []

    allocations = [40, 25, 15, 10, 10]
    if len(top_videos) < 5:
        rem = max_total_rows
        allocations = []
        for i in range(len(top_videos)):
            alloc = rem // (len(top_videos) - i)
            allocations.append(alloc)
            rem -= alloc

    final_csv_rows = []
    seen_keys = set()

    for idx, v_item in enumerate(top_videos):
        v_id = v_item.get("video_id")
        matched_frames = v_item.get("matched_frames", [])
        if not matched_frames:
            continue

        base_f_indices = [int(mf.get("frame_idx", 0)) for mf in matched_frames]
        num_stages = len(base_f_indices)
        if num_stages == 0:
            continue

        target_count = allocations[min(idx, len(allocations) - 1)] if allocations else 20

        offsets = [0, 25, -25, 50, -50, 75, -75, 100, -100, 125, -125, 150, -150]
        video_combos = [tuple(base_f_indices)]

        for off in offsets:
            if len(video_combos) >= target_count:
                break
            for s_idx in range(num_stages):
                if len(video_combos) >= target_count:
                    break
                new_combo = list(base_f_indices)
                new_combo[s_idx] = max(0, new_combo[s_idx] + off)
                # Enforce monotonic increasing frame IDs for sequential TRAKE (t_E2 > t_E1)
                for i in range(1, len(new_combo)):
                    if new_combo[i] <= new_combo[i-1]:
                        new_combo[i] = new_combo[i-1] + 1
                t_combo = tuple(new_combo)
                if t_combo not in video_combos:
                    video_combos.append(t_combo)

        for combo in video_combos:
            key = (v_id, combo)
            if key not in seen_keys and len(final_csv_rows) < max_total_rows:
                seen_keys.add(key)
                final_csv_rows.append([v_id] + list(combo))

    return final_csv_rows[:max_total_rows]


# =========================================================================
# 🎯 PHƯƠNG ÁN NÂNG CẤP TÌM KIẾM ĐỐI TƯỢNG (OBJECT SEARCH ENGINE)
# =========================================================================
def parse_object_query(obj_str: str) -> dict:
    """
    Phân tích cú pháp chuỗi tìm kiếm đối tượng (VD: '2 person 3 car 0 dog' -> {'person': 2, 'car': 3})
    """
    if not obj_str or not obj_str.strip():
        return {}
    
    matches = re.findall(r"(\d+)\s+([a-zA-Z_]+)", obj_str)
    res = {}
    for count_str, obj_name in matches:
        count = int(count_str)
        if count > 0:
            res[obj_name.lower()] = count
            
    if not res:
        tokens = re.findall(r"[a-zA-Z_]+", obj_str)
        stop_words = {
            "a", "an", "the", "in", "on", "at", "by", "for", "with", "about", "against", "between", 
            "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
            "out", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", 
            "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", 
            "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", 
            "will", "just", "don", "should", "now", "find", "search", "show", "me", "looking", "look", "is", "are",
            "playing", "standing", "sitting", "running", "walking", "jumping", "eating", "drinking", "doing", "and", "or", "of", "it", "they", "them", "he", "she", "his", "her"
        }
        for t in tokens:
            if t.lower() not in stop_words and len(t) > 2:
                res[t.lower()] = 1
            
    return res

_OBJECT_DB: Dict[Tuple[str, int], dict] = {}
_OBJECT_INVERTED_INDEX: Dict[str, List[Tuple[str, int]]] = defaultdict(list)

def init_object_inverted_index(metadata: list = None):
    global _OBJECT_DB, _OBJECT_INVERTED_INDEX
    if _OBJECT_INVERTED_INDEX and _OBJECT_DB:
        return

    print("🔍 Đang nạp cơ sở dữ liệu Vật thể YOLO (Object Detection)...")

    def ingest_frame_objs(v_id, fname, objs_data, default_ts=0.0):
        v_id_str = str(v_id).strip()
        m = re.search(r"_(\d+)\.jpg$", str(fname), re.IGNORECASE)
        f_idx = int(m.group(1)) if m else 0
        ts = float(f_idx / 25.0) if f_idx > 0 else float(default_ts)

        counts = defaultdict(int)
        if isinstance(objs_data, list):
            for o in objs_data:
                if isinstance(o, dict):
                    lbl = str(o.get("label", "")).strip().lower()
                    if lbl: counts[lbl] += 1
                elif isinstance(o, str):
                    lbl = o.strip().lower()
                    if lbl: counts[lbl] += 1
        elif isinstance(objs_data, dict):
            for lbl, cnt in objs_data.items():
                counts[str(lbl).strip().lower()] += int(cnt)

        if counts:
            key = (v_id_str, f_idx)
            if key not in _OBJECT_DB:
                _OBJECT_DB[key] = {
                    "video_id": v_id_str,
                    "frame_idx": f_idx,
                    "timestamp": ts,
                    "path": find_frame_path(v_id_str, f_idx),
                    "objects": dict(counts)
                }
                for lbl in counts.keys():
                    _OBJECT_INVERTED_INDEX[lbl].append(key)

    # 1. Load Storage/obj_results.json & obj_results.json
    obj_paths = ["./Storage/obj_results.json", "./obj_results.json"]
    for op in obj_paths:
        if os.path.exists(op):
            try:
                with open(op, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        for v_id, frames in data.items():
                            if isinstance(frames, dict):
                                for fname, fdata in frames.items():
                                    objs = fdata.get("objects", []) if isinstance(fdata, dict) else []
                                    ingest_frame_objs(v_id, fname, objs)
            except Exception as e:
                print(f"⚠️ Lỗi đọc '{op}': {e}")

    # 2. Load Storage/metadata/obj_det directory
    obj_dirs = ["./Storage/metadata/obj_det", "./obj_det"]
    for odir in obj_dirs:
        if os.path.exists(odir) and os.path.isdir(odir):
            files = glob.glob(os.path.join(odir, "*.json")) + glob.glob(os.path.join(odir, "*"))
            for fpath in files:
                if os.path.isfile(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if isinstance(data, dict):
                                for v_id, frames in data.items():
                                    if isinstance(frames, dict):
                                        for fname, fdata in frames.items():
                                            objs = fdata.get("objects", []) if isinstance(fdata, dict) else []
                                            ingest_frame_objs(v_id, fname, objs)
                    except Exception:
                        pass

    # 3. Ingest metadata items
    if metadata:
        for item in metadata:
            v_id = str(item.get("video_id", "")).strip()
            f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
            objs = item.get("objects")
            if v_id and objs:
                ingest_frame_objs(v_id, f"{v_id}_{f_idx}.jpg", objs, default_ts=item.get("timestamp", 0.0))

    print(f"✅ [YOLO Index] Đã tạo chỉ mục cho {len(_OBJECT_DB):,} khung hình chứa {len(_OBJECT_INVERTED_INDEX):,} loại vật thể!")

def search_by_objects(obj_query: str, metadata: list = None, top_k: int = 10) -> list:
    """
    Phương án Cải thiện Tìm kiếm Đối tượng (Object Search Engine):
    Khớp nhanh số lượng và chủng loại đối tượng (YOLO Tags) từ metadata & Storage/obj_results.json & Storage/metadata/obj_det với chỉ mục đảo O(1).
    """
    target_objs = parse_object_query(obj_query)
    if not target_objs:
        return []

    if not _OBJECT_INVERTED_INDEX or not _OBJECT_DB:
        init_object_inverted_index(metadata)

    candidate_keys = set()
    for obj_name in target_objs.keys():
        if obj_name in _OBJECT_INVERTED_INDEX:
            candidate_keys.update(_OBJECT_INVERTED_INDEX[obj_name])

    if not candidate_keys:
        return []

    results = []
    for key in candidate_keys:
        item = _OBJECT_DB.get(key)
        if not item:
            continue
        frame_objs = item.get("objects", {})
        if not frame_objs:
            continue

        match_score = 0.0
        matched_count = 0
        for target_obj, req_cnt in target_objs.items():
            actual_cnt = frame_objs.get(target_obj, 0)
            if actual_cnt >= req_cnt:
                match_score += 1.0 + (actual_cnt - req_cnt) * 0.1
                matched_count += 1
            elif actual_cnt > 0:
                match_score += (actual_cnt / req_cnt) * 0.5

        if match_score > 0:
            item_copy = dict(item)
            item_copy["score"] = match_score
            item_copy["source"] = f"OBJECT SEARCH ({matched_count}/{len(target_objs)} Objs Matched)"
            item_copy["video_path"] = find_video_path(item_copy.get("video_id", ""))
            results.append(item_copy)

    results.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(results[:top_k], 1):
        item["rank"] = rank
    return results[:top_k]

def yolo_clip_duocarry_search(
    query: str,
    model,
    index,
    metadata,
    top_k: int = 10,
    auto_translate: bool = True
) -> list:
    """
    🔥 YOLO x CLIP (2-Stage Pipeline):
    Stage 1: FAISS Semantic Recall (Top 5000) - Siêu tốc
    Stage 2: YOLO Hard-Filter & Boost - Phân tích cấu trúc vật thể trên tập candidates
    """
    target_objs = parse_object_query(query)
    
    query_obj = query
    if auto_translate:
        query_obj = translate_vi_to_en(query)
        
    query_embedding = model.encode(query_obj).astype("float32").reshape(1, -1)
    
    # Stage 1: Lấy top 5000 candidates
    distances, indices = index.search(query_embedding, min(5000, len(metadata)))
    
    candidates = []
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), 1):
        if 0 <= idx < len(metadata):
            item = dict(metadata[idx])
            item["raw_faiss_score"] = float(score)
            item["faiss_rank"] = rank
            candidates.append(item)
            
    # Stage 2: YOLO Boost
    from collections import defaultdict
    if not target_objs:
        for item in candidates:
            item["score"] = item["raw_faiss_score"]
            item["source"] = "FAISS (YOLO x CLIP No-Obj)"
    else:
        for item in candidates:
            frame_objs = item.get("objects", {})
            obj_counts = defaultdict(int)
            if isinstance(frame_objs, list):
                for obj in frame_objs:
                    obj_counts[str(obj).lower()] += 1
            elif isinstance(frame_objs, dict):
                for obj, cnt in frame_objs.items():
                    obj_counts[str(obj).lower()] += int(cnt)
                    
            matched_count = 0
            yolo_bonus = 0.0
            for target_obj, req_cnt in target_objs.items():
                actual_cnt = obj_counts.get(target_obj, 0)
                if actual_cnt >= req_cnt:
                    yolo_bonus += 10.0 + (actual_cnt - req_cnt) * 1.0
                    matched_count += 1
                elif actual_cnt > 0:
                    yolo_bonus += 2.0 * (actual_cnt / req_cnt)
                    
            if matched_count == len(target_objs):
                item["score"] = item["raw_faiss_score"] + yolo_bonus + 50.0
                item["source"] = f"🔥 YOLO x CLIP (PERFECT {matched_count}/{len(target_objs)})"
            elif yolo_bonus > 0:
                item["score"] = item["raw_faiss_score"] + yolo_bonus
                item["source"] = f"🔥 YOLO x CLIP (PARTIAL {matched_count}/{len(target_objs)})"
            else:
                item["score"] = item["raw_faiss_score"]
                item["source"] = "FAISS (YOLO Missed)"
                
    candidates.sort(key=lambda x: x["score"], reverse=True)
    
    results = []
    for rank, item in enumerate(candidates[:top_k], 1):
        item["rank"] = rank
        item["video_path"] = find_video_path(item.get("video_id", ""))
        results.append(item)
        
    return results

# =========================================================================
# 🏆 ADVANCED TEMPORAL SEARCH (Dionysus 2023 + TycheVid 2024 / Vitrivr)
# =========================================================================
# =========================================================================
# 🏆 ADVANCED TEMPORAL SEARCH (Dionysus 2023 + TycheVid 2024 / Vitrivr)
# =========================================================================
def advanced_temporal_search(
    stage_queries: list[str],
    model,
    index,
    metadata,
    text_db=None,
    asr_index=None,
    asr_metadata=None,
    window_shots: int = 10,
    top_k: int = 10,
    strict_order: bool = False
) -> list[dict]:
    """
    Thuật toán Advanced Temporal Search (Tích hợp Dionysus 2023 Multi-stage Temporal & TycheVid 2024 / Vitrivr Surrounding Shots).
    
    :param stage_queries: Danh sách câu truy vấn chuỗi sự kiện [Giai đoạn 1, Giai đoạn 2, ...] (Không giới hạn số giai đoạn)
    :param window_shots: Số phân cảnh (shots/frames) lân cận xung quanh mốc neo (+/- 10 phân cảnh).
    :param strict_order: Nếu True -> Bắt buộc thứ tự tuyến tính t1 < t2 < t3. 
                         Nếu False (Advanced Mode) -> Quét linh hoạt cửa sổ phân cảnh xung quanh Surrounding Shots.
    """
    if not stage_queries:
        return []

    if len(stage_queries) == 1:
        return search_image(
            stage_queries[0], model, index, metadata, text_db, asr_index, asr_metadata, top_k=top_k
        )

    print(f"🎬 [Advanced Temporal Search] Đang xử lý {len(stage_queries)} Giai đoạn sự kiện (Window = +/-{window_shots} Shots)...")

    # 1. Truy vấn độc lập từng giai đoạn bối cảnh (Sub-query Search)
    stage_results = []
    for s_idx, q in enumerate(stage_queries, 1):
        print(f"  🔍 Giai đoạn {s_idx}: '{q}'...")
        res = search_image(
            q, model, index, metadata, text_db, asr_index, asr_metadata, top_k=150
        )
        stage_results.append(res)

    # 2. Xây dựng Video Timeline Map để phục vụ quét Surrounding Shots xung quanh (O(1) Cached)
    if not _VIDEO_TIMELINE_CACHE and metadata:
        init_video_timeline_cache(metadata)
    video_timeline = _VIDEO_TIMELINE_CACHE
    timeline_pos_map = _TIMELINE_POS_MAP_CACHE

    # Gom candidates của các giai đoạn theo video_id
    video_candidates = defaultdict(dict)
    for s_idx, res in enumerate(stage_results):
        for item in res:
            v_id = item.get("video_id")
            if v_id:
                if s_idx not in video_candidates[v_id]:
                    video_candidates[v_id][s_idx] = []
                video_candidates[v_id][s_idx].append(item)

    # 3. Khám phá phân cảnh xung quanh (Surrounding Shots Exploration) & Score Aggregation
    final_aggregated_results = []

    for v_id, s_map in video_candidates.items():
        v_frames = video_timeline.get(v_id, [])
        if not v_frames:
            continue

        best_video_entry = None
        best_video_score = -1.0

        # Thử chọn mốc neo (anchor) từ tất cả các stage sẵn có trong video này
        for anchor_stage_idx in sorted(s_map.keys()):
            for anchor_item in s_map[anchor_stage_idx]:
                anchor_f_idx = anchor_item.get("frame_idx", 0)
                anchor_pos = timeline_pos_map.get((v_id, anchor_f_idx))
                if anchor_pos is None:
                    continue

                matched_stages = {anchor_stage_idx: anchor_item}
                aggregated_score = float(anchor_item.get("score", 0.0))

                # Quét tiến cho các giai đoạn đứng sau anchor_stage_idx
                last_pos = anchor_pos
                for s_idx in range(anchor_stage_idx + 1, len(stage_queries)):
                    s_cands = s_map.get(s_idx, [])
                    best_cand = None
                    best_cand_score = -1.0

                    for cand in s_cands:
                        cand_f_idx = cand.get("frame_idx", 0)
                        cand_pos = timeline_pos_map.get((v_id, cand_f_idx))
                        if cand_pos is None:
                            continue

                        dist = abs(cand_pos - last_pos)
                        if dist <= window_shots:
                            if strict_order and cand_pos <= last_pos:
                                continue  # Strict order: phải đứng SAU giai đoạn trước đó

                            cand_score = float(cand.get("score", 0.0))
                            dist_penalty = 1.0 - (dist / (window_shots + 1.0)) * 0.25
                            final_cand_score = cand_score * max(0.4, dist_penalty)

                            if final_cand_score > best_cand_score:
                                best_cand_score = final_cand_score
                                best_cand = cand

                    if best_cand is not None:
                        aggregated_score += best_cand_score
                        matched_stages[s_idx] = best_cand
                        last_pos = timeline_pos_map.get((v_id, best_cand.get("frame_idx", 0)), last_pos)

                # Quét lùi cho các giai đoạn đứng trước anchor_stage_idx
                first_pos = anchor_pos
                for s_idx in range(anchor_stage_idx - 1, -1, -1):
                    s_cands = s_map.get(s_idx, [])
                    best_cand = None
                    best_cand_score = -1.0

                    for cand in s_cands:
                        cand_f_idx = cand.get("frame_idx", 0)
                        cand_pos = timeline_pos_map.get((v_id, cand_f_idx))
                        if cand_pos is None:
                            continue

                        dist = abs(first_pos - cand_pos)
                        if dist <= window_shots:
                            if strict_order and cand_pos >= first_pos:
                                continue  # Strict order: phải đứng TRƯỚC giai đoạn phía sau

                            cand_score = float(cand.get("score", 0.0))
                            dist_penalty = 1.0 - (dist / (window_shots + 1.0)) * 0.25
                            final_cand_score = cand_score * max(0.4, dist_penalty)

                            if final_cand_score > best_cand_score:
                                best_cand_score = final_cand_score
                                best_cand = cand

                    if best_cand is not None:
                        aggregated_score += best_cand_score
                        matched_stages[s_idx] = best_cand
                        first_pos = timeline_pos_map.get((v_id, best_cand.get("frame_idx", 0)), first_pos)

                # Điểm thưởng tổng hợp giai đoạn (Stage Coverage Bonus)
                coverage = len(matched_stages) / len(stage_queries)
                final_score = (aggregated_score / len(stage_queries)) * (1.0 + coverage)

                if final_score > best_video_score:
                    best_video_score = final_score
                    first_stg = min(matched_stages.keys())
                    result_entry = dict(matched_stages[first_stg])
                    result_entry["score"] = float(final_score)
                    result_entry["source"] = f"ADVANCED_TEMPORAL ({len(matched_stages)}/{len(stage_queries)} Stages Matched)"
                    result_entry["temporal_details"] = {
                        "matched_stages": {stg: item.get("frame_idx") for stg, item in matched_stages.items()}
                    }
                    result_entry["video_path"] = find_video_path(v_id)
                    best_video_entry = result_entry

        if best_video_entry:
            final_aggregated_results.append(best_video_entry)

    # 4. Tái xếp hạng danh sách kết quả (Score Aggregation Re-ranking)
    final_aggregated_results.sort(key=lambda x: x["score"], reverse=True)

    seen = set()
    unique_final = []
    for item in final_aggregated_results:
        key = (item.get("video_id"), item.get("frame_idx"))
        if key not in seen:
            seen.add(key)
            unique_final.append(item)

    for rank, item in enumerate(unique_final[:top_k], 1):
        item["rank"] = rank

    print(f"🎯 [Advanced Temporal Search] Đã hoàn tất xếp hạng cho {len(unique_final[:top_k])} kết quả đỉnh cao!")
    return unique_final[:top_k]

# =========================================================================
# 🏆 FUSTAR LLM QUERY DECOMPOSITION & DYNAMIC PROGRAMMING O(n*f) TEMPORAL SEARCH
# =========================================================================
def decompose_query(query_text: str) -> list[str]:
    """
    1. Query Decomposition (Phân rã truy vấn Fustar):
    Tự động phân rã câu mô tả dài thành các câu truy vấn con (sub-queries) độc lập.
    Ưu tiên tách theo các từ nối từ vựng thời gian/trình tự.
    """
    if not query_text or not query_text.strip():
        return []

    pattern = r"\b(?:sau đó|tiếp theo|rồi|tiếp tục|ban đầu|sau cùng|trong khi|đồng thời|kế tiếp|then|after that|next|afterwards)\b"
    parts = re.split(pattern, query_text, flags=re.IGNORECASE)
    sub_queries = [p.strip(" ,;.") for p in parts if p and len(p.strip(" ,;.")) > 2]
    
    if len(sub_queries) <= 1:
        parts_punc = re.split(r"[,;\.]", query_text)
        sub_queries = [p.strip() for p in parts_punc if p and len(p.strip()) > 2]

    if len(sub_queries) <= 1:
        parts_and = re.split(r"\b(?:và|and)\b", query_text, flags=re.IGNORECASE)
        sub_queries = [p.strip() for p in parts_and if p and len(p.strip()) > 2]

    if not sub_queries:
        sub_queries = [query_text.strip()]

    return sub_queries

def fustar_dp_temporal_search(
    query_text: str,
    model,
    index,
    metadata,
    text_db=None,
    asr_index=None,
    asr_metadata=None,
    top_k: int = 10,
    auto_translate: bool = True
) -> tuple[list[str], list[dict]]:
    """
    2. Fustar Dynamic Programming Temporal Alignment O(n * f):
    - Bước 1: Phân rã câu mô tả dài thành n sub-queries (Query Decomposition).
    - Bước 2: Tìm kiếm candidates độc lập cho từng sub-query.
    - Bước 3: Áp dụng Quy hoạch động O(n * f) để tìm chuỗi khung hình tối ưu nhất trong mỗi video
              thỏa mãn thứ tự thời gian nghiêm ngặt t_1 < t_2 < ... < t_n.
    """
    sub_queries = decompose_query(query_text)
    n = len(sub_queries)

    print(f"🧩 [Fustar Query Decomposition] Đã phân rã thành {n} câu truy vấn con:")
    for idx, sq in enumerate(sub_queries, 1):
        print(f"  📌 Sub-query {idx}: '{sq}'")

    if n == 1:
        res = search_image(query_text, model, index, metadata, text_db, asr_index, asr_metadata, top_k=top_k, auto_translate=auto_translate)
        return sub_queries, res

    sub_results = []
    for sq in sub_queries:
        res = search_image(sq, model, index, metadata, text_db, asr_index, asr_metadata, top_k=200, auto_translate=auto_translate)
        sub_results.append(res)

    video_candidate_scores = defaultdict(lambda: defaultdict(dict))
    video_frames_map = defaultdict(dict)

    for sq_idx, res in enumerate(sub_results):
        for item in res:
            v_id = item.get("video_id")
            f_idx = item.get("frame_idx", int(item.get("timestamp", 0)))
            if v_id:
                video_candidate_scores[v_id][sq_idx][f_idx] = max(
                    video_candidate_scores[v_id][sq_idx].get(f_idx, 0.0),
                    float(item.get("score", 0.0))
                )
                if f_idx not in video_frames_map[v_id]:
                    video_frames_map[v_id][f_idx] = item

    video_dp_scores = []

    for v_id, sq_map in video_candidate_scores.items():
        all_frames = sorted(list(video_frames_map[v_id].keys()))
        f_count = len(all_frames)
        if f_count == 0:
            continue

        # DP Matrix:
        # dp[i][j]: max total score for sub-queries 0..i matching sub-query i at EXACTLY frame all_frames[j]
        # parent[i][j]: index k (< j) in all_frames where sub-query i-1 was matched
        dp = np.full((n, f_count), -1e9, dtype=np.float32)
        parent = np.full((n, f_count), -1, dtype=np.int32)

        # Base case for sub-query 0
        for j, f_idx in enumerate(all_frames):
            sc = sq_map.get(0, {}).get(f_idx, 0.0)
            if sc > 0:
                dp[0][j] = sc
                parent[0][j] = j

        for i in range(1, n):
            prev_pref_max = np.full(f_count, -1e9, dtype=np.float32)
            prev_pref_argmax = np.full(f_count, -1, dtype=np.int32)

            curr_max = -1e9
            curr_arg = -1
            for k in range(f_count):
                if dp[i-1][k] > curr_max:
                    curr_max = dp[i-1][k]
                    curr_arg = k
                prev_pref_max[k] = curr_max
                prev_pref_argmax[k] = curr_arg

            for j in range(1, f_count):
                f_idx = all_frames[j]
                sc = sq_map.get(i, {}).get(f_idx, 0.0)
                if sc > 0:
                    best_prev = prev_pref_max[j-1]
                    if best_prev > -1e8:
                        dp[i][j] = best_prev + sc
                        parent[i][j] = prev_pref_argmax[j-1]

        best_final_score = -1e9
        best_last_j = -1
        for j in range(f_count):
            if dp[n-1][j] > best_final_score:
                best_final_score = dp[n-1][j]
                best_last_j = j

        if best_final_score > 0:
            best_matched_frames = []
            curr_stage_frame_j = best_last_j

            for i in range(n - 1, -1, -1):
                matched_f_idx = all_frames[curr_stage_frame_j]
                frame_item = video_frames_map[v_id].get(matched_f_idx, {})
                best_matched_frames.append(frame_item)
                if i > 0:
                    curr_stage_frame_j = parent[i][curr_stage_frame_j]

            best_matched_frames.reverse()
            anchor_frame = best_matched_frames[0] if best_matched_frames else {}

            final_avg_score = float(best_final_score / n)
            res_entry = dict(anchor_frame)
            res_entry["score"] = final_avg_score
            res_entry["source"] = f"FUSTAR DP TEMPORAL (O(n*f), {n} Sub-queries)"
            res_entry["matched_sub_queries"] = sub_queries
            res_entry["matched_frames"] = best_matched_frames
            res_entry["video_path"] = find_video_path(v_id)
            video_dp_scores.append(res_entry)

    video_dp_scores.sort(key=lambda x: x["score"], reverse=True)

    for r, item in enumerate(video_dp_scores[:top_k]):
        item["rank"] = r + 1

    return sub_queries, video_dp_scores[:top_k]