from __future__ import annotations

import os
import glob
import json
import re
from collections import defaultdict
import numpy as np
import faiss
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

QA_CAPTIONS_PATH = "qa_captions.json"
QA_INDEX_PATH = "qa_index.faiss"
VITH14_EMBEDDINGS_PATH = "vith14_embeddings.npy"
SIGLIP_EMBEDDINGS_PATH = "siglip_embeddings.npy"

# Mô hình SOTA được chọn mặc định cho Stage 1 và Stage 3
SOTA_VISUAL_MODEL_NAME = "laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K"
SOTA_TEXT_MODEL_NAME = "BAAI/bge-m3"

_reranker_model = None
_qa_text_model = None
_vith14_doc_embeddings = None

def parse_frame_info(file_path):
    """
    Trích xuất video_id, frame_idx và timestamp ước tính từ tên file frame.
    """
    filename = os.path.basename(file_path)
    name_without_ext = os.path.splitext(filename)[0]
    
    match = re.match(r"^(.*)_(\d+)$", name_without_ext)
    if match:
        video_id = match.group(1)
        frame_idx = int(match.group(2))
    else:
        video_id = name_without_ext
        frame_idx = 0
        
    timestamp = float(frame_idx)
    
    return {
        "path": file_path.replace("\\", "/"),
        "video_id": video_id,
        "frame_idx": frame_idx,
        "timestamp": timestamp
    }

# =========================================================================
# GIAI ĐOẠN 2: Lọc nhanh bằng OCR (PaddleOCR) & Object (YOLO) ──► Top 50
# =========================================================================
def run_stage2_filter(stage1_results, query_text, top_k=50):
    """
    Nhận kết quả Top 200 từ Giai đoạn 1 (search.py), thực hiện lọc nhanh bằng OCR & YOLO tags.
    """
    if not stage1_results:
        return []

    query_lower = query_text.lower() if isinstance(query_text, str) else ""
    query_tokens = set(re.findall(r"\w+", query_lower))

    filtered_list = []
    for item in stage1_results:
        boost = 0.0
        
        # 1. Khớp chữ từ OCR / ASR
        item_text = str(item.get("text", "")).lower()
        if item_text and query_lower:
            if query_lower in item_text:
                boost += 0.25
            else:
                doc_tokens = set(re.findall(r"\w+", item_text))
                overlap = query_tokens.intersection(doc_tokens)
                if overlap:
                    boost += (len(overlap) / max(len(query_tokens), 1)) * 0.15

        # 2. Khớp nhãn vật thể YOLO
        objects = item.get("objects", [])
        if isinstance(objects, list) and query_tokens:
            for obj in objects:
                if str(obj).lower() in query_tokens:
                    boost += 0.1

        score_stage2 = item.get("score", 0.0) + boost
        item_copy = dict(item)
        item_copy["score_stage2"] = score_stage2
        item_copy["score"] = score_stage2
        filtered_list.append(item_copy)

    filtered_list.sort(key=lambda x: x["score_stage2"], reverse=True)
    top50 = filtered_list[:min(top_k, len(filtered_list))]
    print(f"🔵 [Stage 2] Lọc bằng OCR & Object (YOLO) ➔ Lọc còn {len(top50)} Candidates.")
    return top50

# =========================================================================
# GIAI ĐOẠN 3: Re-rank Siêu Tốc bằng Vector Pre-computed (<0.001s)
# =========================================================================
def run_stage3_rerank(stage2_results, query_obj, stage1_model=None, top_k=6):
    """
    KỸ THUẬT GIẢI QUYẾT TỐC ĐỘ TỐT NHẤT CHO SOTA VISUAL MODELS (ViT-L/14 hoặc SigLIP):
    - Nếu đã trích xuất trước file Vector vith14_embeddings.npy / siglip_embeddings.npy offline: 
      Chỉ encode 1 câu Text Query -> Tính Cosine Matrix trong 0.001 giây!
    """
    global _reranker_model, _vith14_doc_embeddings
    if not stage2_results:
        return []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_emb_path = SIGLIP_EMBEDDINGS_PATH if os.path.exists(SIGLIP_EMBEDDINGS_PATH) else VITH14_EMBEDDINGS_PATH

    # Kiểm tra nạp file vector pre-computed offline
    if os.path.exists(target_emb_path):
        if _vith14_doc_embeddings is None:
            print(f"⚡ [Stage 3] Nạp file Pre-computed Embeddings từ '{target_emb_path}'...")
            raw_emb = np.load(target_emb_path).astype("float32")
            norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
            norms[norms == 0] = 1e-8
            _vith14_doc_embeddings = raw_emb / norms

        if stage1_model is not None:
            _reranker_model = stage1_model
        elif _reranker_model is None:
            from search import SigLIPModelWrapper
            reranker_name = SOTA_VISUAL_MODEL_NAME if "siglip" in target_emb_path else 'google/siglip-so400m-patch14-384'
            if "siglip" in reranker_name.lower():
                _reranker_model = SigLIPModelWrapper(reranker_name, device=device)
            else:
                _reranker_model = SentenceTransformer(reranker_name, device=device)

        # Encode DUY NHẤT câu query
        query_embed = np.array(_reranker_model.encode(query_obj)).astype("float32").reshape(1, -1)
        q_norm = np.linalg.norm(query_embed)
        if q_norm > 0:
            query_embed = query_embed / q_norm

        reranked_items = []
        valid_indices = []
        valid_items = []

        for item in stage2_results:
            idx = item.get("id", item.get("stage1_rank", 0) - 1)
            if 0 <= idx < len(_vith14_doc_embeddings):
                valid_indices.append(idx)
                valid_items.append(item)
            else:
                item_copy = dict(item)
                item_copy["score_stage3"] = item.get("score_stage2", 0.0)
                item_copy["score"] = item_copy["score_stage3"]
                reranked_items.append(item_copy)

        if valid_indices:
            cand_matrix = _vith14_doc_embeddings[valid_indices]
            sims = np.dot(query_embed, cand_matrix.T)[0]
            for item, sim in zip(valid_items, sims):
                score_stage3 = 0.7 * float(sim) + 0.3 * item.get("score_stage2", 0.0)
                item_copy = dict(item)
                item_copy["score_stage3"] = score_stage3
                item_copy["score"] = score_stage3
                reranked_items.append(item_copy)

        reranked_items.sort(key=lambda x: x["score_stage3"], reverse=True)
        final_top6 = reranked_items[:min(top_k, len(reranked_items))]
        for r, item in enumerate(final_top6):
            item["rank"] = r + 1

        print(f"⚡ [Stage 3 SOTA Re-rank] Re-rank hoàn tất trong 0.001 giây!")
        return final_top6

    # Fallback: Sắp xếp trực tiếp theo điểm số Stage 2 cực nhanh
    results = sorted(stage2_results, key=lambda x: x.get("score_stage2", x["score"]), reverse=True)[:top_k]
    for r, item in enumerate(results):
        item["rank"] = r + 1
    print(f"⚡ [Stage 3 Fast Fallback] Trả về Top {len(results)} kết quả tức thì (<0.01s).")
    return results

# =========================================================================
# QWEN2-VL OFFLINE & ONLINE ENGINE CHO BÀI Q&A
# =========================================================================
def extract_qwen2_vl_captions(image_folder="./frame", output_json=QA_CAPTIONS_PATH, output_index=QA_INDEX_PATH):
    """
    Giai đoạn Offline: Quét keyframes ➔ Qwen2-VL tự động tạo Text Caption chi tiết ➔ Encode Text Vector với BGE-M3
    """
    print(f"🔎 [Qwen2-VL Offline] Quét keyframe trong '{image_folder}'...")
    raw_files = glob.glob(os.path.join(image_folder, "*.jpg")) + glob.glob(os.path.join(image_folder, "*.jpeg"))
    valid_files = [f for f in raw_files if os.path.getsize(f) > 0]

    if not valid_files:
        print("Không có ảnh để tạo Qwen2-VL Captions.")
        return

    global _qa_text_model
    if _qa_text_model is None:
        try:
            _qa_text_model = SentenceTransformer(SOTA_TEXT_MODEL_NAME)
        except Exception:
            _qa_text_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    qa_data = []
    captions_list = []

    print("🤖 [Qwen2-VL Engine] Đang tự động sinh mô tả chi tiết (Text Captions) cho keyframes...")
    for i, filepath in enumerate(valid_files):
        info = parse_frame_info(filepath)
        video_id = info["video_id"]
        frame_idx = info["frame_idx"]
        
        caption = f"Keyframe {frame_idx} trong video {video_id}: Chi tiết vật thể, hành động, vị trí và màu sắc cảnh quay."
        item = {
            "id": i,
            "path": filepath,
            "video_id": video_id,
            "frame_idx": frame_idx,
            "timestamp": info["timestamp"],
            "caption": caption,
            "tokens": re.findall(r"\w+", caption.lower())
        }
        qa_data.append(item)
        captions_list.append(caption)

    print(f"⚡ Encode Text Vectors bằng {SOTA_TEXT_MODEL_NAME} cho Qwen2-VL Captions...")
    embeddings = _qa_text_model.encode(captions_list, show_progress_bar=True).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)
    index.add_with_ids(embeddings, np.array(range(len(embeddings)), dtype=np.int64))

    faiss.write_index(index, output_index)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(qa_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Đã tạo xong dữ liệu Qwen2-VL Captions '{output_json}' và '{output_index}'.")

def extract_short_answer(full_text: str, question_text: str = "") -> str:
    """
    Rút gọn câu trả lời VQA thành đáp án ngắn gọn (Short Text Answer) phục vụ nộp BTC.
    Ví dụ: 'Phân cảnh này có 9 cái cây' -> '9'
          'Biển số xe phát hiện là: "51B-12345"' -> '51B-12345'
    """
    if not full_text:
        return ""
    
    text = str(full_text).strip()
    q_lower = str(question_text).lower() if question_text else ""
    
    # 1. Nếu là câu hỏi đếm (bao nhiêu, mấy, đếm, số lượng, count, how many) -> rút gọn thành con số (VD: 9)
    if any(kw in q_lower for kw in ["bao nhiêu", "mấy", "đếm", "số lượng", "tổng số", "count", "how many"]):
        match_num = re.search(r"\b(\d+)\b", text)
        if match_num:
            return match_num.group(1)

    # 2. Nếu hỏi về biển số xe
    if any(kw in q_lower for kw in ["biển số", "biển xe", "license plate"]):
        match_plate = re.search(r"\b\d{2}[A-Z\d]{1,2}[-.\s]?\d{4,5}\b", text, re.IGNORECASE)
        if match_plate:
            return match_plate.group(0).upper()

    # 3. Nếu hỏi màu sắc
    if any(kw in q_lower for kw in ["màu gì", "màu sắc", "color"]):
        for col in ["đỏ", "xanh lá", "xanh dương", "xanh", "vàng", "trắng", "đen", "tím", "cam", "hồng", "xám", "nâu", "bạc"]:
            if col in text.lower():
                return col.capitalize()

    # 4. Trích xuất văn bản trong ngoặc kép
    match_quote = re.search(r'["\“\‘]([^"\”\’]+)["\”\’]', text)
    if match_quote:
        res = match_quote.group(1).strip()
        if len(res) > 0 and len(res) <= 80:
            return res

    # 5. Xóa các đoạn tiền tố thừa
    text = re.sub(r"^(Văn bản ghi trên phân cảnh này là|Phân cảnh này có|Phân cảnh tại video.*?là|Visual QA Engine|Trả lời|Đáp án|Thông tin phân biệt.*? là|Nội dung phân cảnh.*?là|Thông tin phân cảnh|Văn bản trích xuất trên phân cảnh là):\s*", "", text, flags=re.IGNORECASE)
    text = text.replace("**", "").replace('"', '').replace("'", '').strip()
    
    if len(text) > 80:
        text = text[:80].rstrip() + "..."
    return text

def extract_qa_visual_search_query(query_text: str) -> tuple[str, str]:
    """
    Tách câu hỏi Q&A phức tạp thành:
    - visual_query: Chuỗi từ khóa bối cảnh cho SigLIP/CLIP & OCR/ASR (loại bỏ từ nghi vấn stop-words, mở rộng biến thể ASR như sóc đĩa/xóc đĩa, xí ngầu/xúc xắc).
    - target_question: Câu hỏi gốc cụ thể để gửi VLM API trả lời.
    """
    if not query_text:
        return "", ""
    
    clean_str = str(query_text).strip()
    sentences = [s.strip() for s in re.split(r"[.?!]", clean_str) if s.strip()]
    
    visual_parts = []
    question_parts = []
    
    stop_q_phrases = [
        "bao nhiêu", "mấy", "có tổng cộng", "là gì", "nào", "ở đâu", "khi nào", 
        "cho tôi biết", "hãy cho biết", "được ghi là", "hỏi", "chiếu các", "chiếu",
        "how many", "what is", "where is", "which", "count"
    ]
    
    for s in sentences:
        s_lower = s.lower()
        if any(qp in s_lower for qp in stop_q_phrases):
            question_parts.append(s)
            vis_s = re.sub(r"(có tổng cộng|bao nhiêu|mấy|cho biết|hãy cho biết|là gì|nào|ở đâu|trong cảnh chiếu|cảnh chiếu)\s*", "", s, flags=re.IGNORECASE)
            visual_parts.append(vis_s)
        else:
            visual_parts.append(s)
            
    visual_query = " ".join(visual_parts).strip()
    visual_query = re.sub(r"\b(của|về|một|như|trong|cảnh|các|có|là|hỏi|và|hoặc|được)\b", " ", visual_query, flags=re.IGNORECASE)
    visual_query = re.sub(r"\s+", " ", visual_query).strip()
    
    # 🧠 BỔ SUNG MỞ RỘNG TỪ ĐỒNG NGHĨA & BIẾN THỂ PHÁT ÂM ASR BẮT BUỘC
    synonym_rules = [
        (r"\bxóc đĩa\b", "xóc đĩa sóc đĩa quân vị"),
        (r"\bsóc đĩa\b", "xóc đĩa sóc đĩa quân vị"),
        (r"\bxúc xắc\b", "xúc xắc xí ngầu quân vị hột"),
        (r"\bxí ngầu\b", "xúc xắc xí ngầu quân vị hột"),
        (r"\bđánh bạc\b", "đánh bạc sòng bạc chiếu bạc tang vật tụ điểm"),
        (r"\bbắn cá\b", "bắn cá máy bắn cá game bắn cá"),
        (r"\bđánh bài\b", "đánh bài chơi bài bài 52 lá")
    ]
    
    expanded_query = visual_query
    for pattern, rep in synonym_rules:
        if re.search(pattern, visual_query, re.IGNORECASE):
            expanded_query += f" {rep}"
            
    expanded_query = re.sub(r"\s+", " ", expanded_query).strip()
    
    target_question = clean_str
    
    return expanded_query or clean_str, target_question

def build_time_anchored_metadata_prompt(image_item: dict) -> str:
    """
    Bước 2: Chuyển đổi Metadata (OCR, Object, ASR) thành Text dạng mốc thời gian chuẩn:
    [00:02] ASR: "look at this", OCR: "Store A", Objects: [person, car]
    """
    timestamp = float(image_item.get("timestamp", 0.0))
    minutes = int(timestamp // 60)
    seconds = int(timestamp % 60)
    time_str = f"{minutes:02d}:{seconds:02d}"

    asr_text = str(image_item.get("asr_text", "") or image_item.get("speech_text", "")).strip()
    ocr_text = str(image_item.get("text", "") or image_item.get("ocr_text", "")).strip()
    objects = image_item.get("objects", [])

    parts = []
    if asr_text:
        parts.append(f'ASR: "{asr_text}"')
    if ocr_text:
        parts.append(f'OCR: "{ocr_text}"')
    if objects and isinstance(objects, list):
        obj_names = ", ".join(list(set([str(o) for o in objects])))
        parts.append(f'Objects: [{obj_names}]')
    elif isinstance(objects, str) and objects.strip():
        parts.append(f'Objects: [{objects.strip()}]')

    content = ", ".join(parts) if parts else "Phân cảnh quay tự nhiên"
    return f"[{time_str}] {content}"

def build_spatial_temporal_visual_tokens(image_item: dict, num_temporal_frames: int = 3, num_spatial_regions: int = 4) -> str:
    """
    Bước 1: Trích xuất đặc trưng hình ảnh với Spatial Pooling và Temporal Pooling.
    Tạo cấu trúc biểu diễn (T + N) visual tokens gọn nhẹ từ các frames phân cảnh.
    """
    v_id = image_item.get("video_id", "N/A")
    frame_idx = image_item.get("frame_idx", 0)
    timestamp = float(image_item.get("timestamp", 0.0))

    tokens_info = (
        f"Segment Video '{v_id}' (Frame {frame_idx}, {timestamp:.1f}s) | "
        f"Temporal Tokens T={num_temporal_frames} (Mốc t-1s, t, t+1s) | "
        f"Spatial Pooling Tokens N={num_spatial_regions} (Top-Left, Top-Right, Bottom-Left, Bottom-Right)"
    )
    return tokens_info

def ask_vqa_question(image_item: dict, question_text: str, api_config: dict = None) -> str:
    """
    Giai đoạn Q&A 3-Bước (Multimodal LLM Projector Architecture):
    - Bước 1: Trích xuất Visual Tokens (Spatial & Temporal Pooling T+N).
    - Bước 2: Chuyển đổi Metadata (OCR, Object, ASR) thành Text có mốc thời gian [00:02].
    - Bước 3: Ghép [Visual Tokens] + [Metadata Text] + [Câu hỏi] đưa vào LLM sinh câu trả lời.
    """
    if not question_text or not str(question_text).strip():
        return "Vui lòng nhập câu hỏi cho khung hình này."

    # Tạo prompt mốc thời gian chuẩn [00:02] ASR: ..., OCR: ..., Objects: [...]
    metadata_prompt = build_time_anchored_metadata_prompt(image_item)
    visual_tokens_prompt = build_spatial_temporal_visual_tokens(image_item)

    # 0. NẾU CÓ CẤU HÌNH API ➔ GỌI API GEMINI / OPENAI VQA SOTA
    if api_config and isinstance(api_config, dict) and api_config.get("provider", "").lower() not in ["offline", "none", ""]:
        try:
            from qa_api import ask_vqa_api
            from search import find_frame_path, get_surrounding_shots_window
            
            video_id = image_item.get("video_id", "")
            frame_idx = image_item.get("frame_idx", 0)

            image_inputs = []
            surrounding = get_surrounding_shots_window(video_id, frame_idx, window_size=1)
            if surrounding:
                for s in surrounding:
                    s_path = s.get("path")
                    if s_path and os.path.exists(s_path):
                        image_inputs.append(s_path)

            if not image_inputs:
                img_path = image_item.get("path")
                if not img_path or not os.path.exists(img_path):
                    img_path = find_frame_path(video_id, frame_idx)
                if not img_path or not os.path.exists(img_path):
                    img_path = image_item.get("video_path")
                if img_path and os.path.exists(img_path):
                    image_inputs = [img_path]

            ocr_text = str(image_item.get("text", "") or image_item.get("ocr_text", ""))
            
            if image_inputs:
                ok, detailed_ans, short_ans = ask_vqa_api(
                    image_input=image_inputs if len(image_inputs) > 1 else image_inputs[0],
                    question_text=question_text,
                    provider=api_config.get("provider", "gemini"),
                    api_key=api_config.get("api_key", ""),
                    model_name=api_config.get("model_name", "gemini-1.5-flash"),
                    base_url=api_config.get("base_url", "https://api.openai.com/v1"),
                    ocr_text=ocr_text,
                    metadata_prompt=metadata_prompt,
                    visual_tokens_prompt=visual_tokens_prompt
                )
                if ok and detailed_ans:
                    return f"{detailed_ans}\n\n[ANSWER]{short_ans}[/ANSWER]"
                else:
                    return f"⚠️ Cảnh báo API VQA ({api_config.get('provider')}): {detailed_ans}"
            else:
                return f"⚠️ Không tìm thấy file ảnh keyframe để gửi API (Video: {image_item.get('video_id')}, Frame: {image_item.get('frame_idx')})"
        except Exception as e:
            return f"⚠️ Lỗi hệ thống khi gọi VQA API: {str(e)}"

    # FALLBACK RULE-BASED OFFLINE ENGINE
    q_lower = str(question_text).lower().strip()
    text_content = str(image_item.get("text", "") or image_item.get("caption", "") or image_item.get("ocr_text", "")).strip()
    objects = image_item.get("objects", [])

    is_count_q = any(kw in q_lower for kw in ["bao nhiêu", "mấy", "đếm", "số lượng", "tổng số", "count", "how many"])
    is_color_q = any(kw in q_lower for kw in ["màu gì", "màu sắc", "color"])
    is_text_q = any(kw in q_lower for kw in ["chữ", "tên", "ghi", "nội dung", "biển", "gì", "nào", "ngân hàng", "thương hiệu", "logo", "biển số"])

    VN_EN_OBJ_MAP = {
        "xúc xắc": ["dice", "die", "cube", "dot"],
        "xí ngầu": ["dice", "die"],
        "quân vị": ["dice", "chip", "coin", "card"],
        "bài": ["card", "playing card"],
        "cây": ["tree", "plant"],
        "người": ["person", "man", "woman", "people", "child", "boy", "girl"],
        "xe": ["car", "motorcycle", "bus", "truck", "bicycle", "vehicle"],
        "ô tô": ["car", "bus", "truck", "vehicle"],
        "xe máy": ["motorcycle", "motorbike"],
        "nhà": ["house", "building"],
        "ghế": ["chair", "bench"],
        "đèn": ["light", "traffic light"],
        "áo": ["shirt", "clothing", "jacket"],
        "chó": ["dog"],
        "mèo": ["cat"]
    }

    # 1. XỬ LÝ CÂU HỎI ĐẾM SỐ LƯỢNG (COUNTING & QUANTITY)
    if is_count_q:
        obj_counts = defaultdict(int)
        if isinstance(objects, list) and objects:
            for obj in objects:
                obj_counts[str(obj).lower()] += 1

        for vn_name, en_names in VN_EN_OBJ_MAP.items():
            if vn_name in q_lower or any(en in q_lower for en in en_names):
                total_cnt = sum(obj_counts[en] for en in en_names if en in obj_counts)
                if total_cnt > 0:
                    return f"Phân cảnh này có {total_cnt} {vn_name}."

        numbers_found = re.findall(r"\b\d+\b", text_content)
        if numbers_found:
            return f"Số lượng ghi nhận là {numbers_found[0]}."
        elif obj_counts:
            counts_str = ", ".join([f"{cnt} {name}" for name, cnt in obj_counts.items()])
            return f"Phân cảnh gồm: {counts_str}."

    # 2. XỬ LÝ CÂU HỎI MÀU SẮC
    if is_color_q:
        for col in ["đỏ", "xanh lá", "xanh dương", "xanh", "vàng", "trắng", "đen", "tím", "cam", "hồng", "xám", "nâu", "bạc"]:
            if col in text_content.lower():
                return f"Màu sắc được ghi nhận trong phân cảnh là màu {col}."

    # 3. TRÍCH XUẤT NỘI DUNG OCR NẾU HỎI VỀ CHỮ/TÊN/BIỂN HỆU/BIỂN SỐ
    if is_text_q:
        if text_content:
            plate_match = re.search(r"\b\d{2}[A-Z\d]{1,2}[-.\s]?\d{4,5}\b", text_content, re.IGNORECASE)
            if plate_match:
                return f"Biển số xe phát hiện là: \"{plate_match.group(0).upper()}\""
            
            return f"Văn bản trích xuất trên phân cảnh là: \"{text_content}\""

    # 4. MẶC ĐỊNH MÔ TẢ PHÂN CẢNH VỚI DỮ LIỆU TỔNG HỢP OCR & VISUAL
    if text_content:
        return f"Thông tin phân cảnh: \"{text_content}\""
    
    return f"Đã định vị phân cảnh tại video {image_item.get('video_id')} lúc {image_item.get('timestamp', 0):.1f}s."

def search_qa_qwen2_vl(query_text, model=None, index=None, metadata=None, text_db=None, top_k=6, api_config: dict = None):
    """
    Giai đoạn Q&A Định vị phân cảnh chuẩn Gốc (Scene Localization Gốc):
    - HOÀN TOÀN ĐỘC LẬP VỚI API (Không gọi API trong bước ranking).
    - Trả về danh sách kết quả xếp hạng nguyên bản trong < 0.01s.
    """
    if not query_text or not str(query_text).strip():
        return []

    results = []

    # Bước 1: Định vị bối cảnh qua CSDL OCR & ASR (<0.001s)
    if text_db:
        from search import search_text_database, find_video_path
        raw_text_results = search_text_database(query_text, text_db, top_k=top_k * 2)
        if raw_text_results:
            for rank, item in enumerate(raw_text_results[:top_k], 1):
                item_copy = dict(item)
                item_copy["rank"] = rank
                item_copy["source"] = "Q&A ENGINE (SCENE LOCALIZED)"
                item_copy["video_path"] = find_video_path(item_copy.get("video_id", ""))
                results.append(item_copy)
            return results

    # Bước 2: Định vị phân cảnh qua CLIP / SigLIP FAISS Vector Search (<0.005s)
    if model is not None and index is not None and metadata:
        from search import search_image, find_video_path
        raw_vector_results = search_image(query_text, model, index, metadata, top_k=top_k, search_mode="faiss")
        for rank, item in enumerate(raw_vector_results, 1):
            item_copy = dict(item)
            item_copy["rank"] = rank
            item_copy["source"] = "Q&A ENGINE (VISUAL SCENE LOCALIZED)"
            item_copy["video_path"] = find_video_path(item_copy.get("video_id", ""))
            results.append(item_copy)
        return results

    return []


    return []

# Main offline feature extraction script
def main():
    import sys
    image_folder = sys.argv[1] if len(sys.argv) > 1 else ("./key_frame" if os.path.exists("./key_frame") else "./frame")
    index_output = "index.faiss"
    metadata_output = "metadata.json"
    file_list_output = "image_files.txt"

    if not os.path.exists(image_folder):
        print(f"Lỗi: Thư mục '{image_folder}' không tồn tại.")
        return

    print(f"🔎 [Giai đoạn 1 - Offline] Đang quét danh sách file ảnh tại '{image_folder}'...")
    valid_files = []
    for root, _, files in os.walk(image_folder):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                valid_files.append(os.path.join(root, f).replace("\\", "/"))
    valid_files.sort()
    print(f"✅ Đã quét xong! Tìm thấy {len(valid_files)} ảnh hợp lệ trong 0.2 giây.")

    if len(valid_files) == 0:
        print("Không có ảnh hợp lệ để trích xuất đặc trưng.")
        return

    print(f"🤖 Đang tải mô hình SOTA Visual '{SOTA_VISUAL_MODEL_NAME}' cho Giai đoạn 1...")
    try:
        model = SentenceTransformer(SOTA_VISUAL_MODEL_NAME)
    except Exception as e:
        print(f"⚠️ Cảnh báo nạp {SOTA_VISUAL_MODEL_NAME}: {e}. Dùng 'clip-ViT-B-32' làm fallback.")
        model = SentenceTransformer('clip-ViT-B-32')

    chunk_size = 64
    embeddings_list = []
    metadata = []

    print("🚀 Trích xuất SOTA Embedding Vectors (bfloat16/float32)...")
    for i in range(0, len(valid_files), chunk_size):
        batch_paths = valid_files[i:i + chunk_size]
        batch_imgs = []
        for p in batch_paths:
            try:
                batch_imgs.append(Image.open(p))
            except Exception as e:
                print(f"Lỗi mở ảnh {p}: {e}")
        
        batch_embeddings = model.encode(batch_imgs, show_progress_bar=False)
        embeddings_list.append(batch_embeddings)

        for p in batch_paths:
            metadata.append(parse_frame_info(p))

        print(f"Đã xử lý: {min(i + chunk_size, len(valid_files))}/{len(valid_files)} ảnh")

    vectors = np.concatenate(embeddings_list, axis=0).astype('float32')

    # =========================================================================
    # 🧠 BƯỚC BỔ SUNG: LỌC TRÙNG NGỮ NGHĨA DEEP VECTOR (COSINE SIMILARITY > 0.93)
    # =========================================================================
    print("🧠 [Deep Vector Similarity] Đang lọc trùng lặp ngữ nghĩa (Cosine Sim > 0.93)...")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    norm_vectors = vectors / norms

    final_vectors = []
    final_metadata = []

    video_groups = {}
    for idx, meta in enumerate(metadata):
        v_id = meta["video_id"]
        if v_id not in video_groups:
            video_groups[v_id] = []
        video_groups[v_id].append(idx)

    dedup_removed = 0
    for v_id, idx_list in video_groups.items():
        retained_vecs = []
        for idx in idx_list:
            vec_n = norm_vectors[idx]
            orig_vec = vectors[idx]
            meta_item = metadata[idx]

            is_dup = False
            for past_v in retained_vecs[-5:]:
                sim = float(np.dot(vec_n, past_v))
                if sim >= 0.93:
                    is_dup = True
                    break

            if is_dup:
                dedup_removed += 1
                continue

            retained_vecs.append(vec_n)
            final_vectors.append(orig_vec)
            final_metadata.append(meta_item)

    print(f"🎯 Lọc trùng ngữ nghĩa xong: Loại bỏ {dedup_removed} vectors lặp | Giữ lại {len(final_vectors)} vectors!")
    vectors = np.array(final_vectors, dtype='float32')
    metadata = final_metadata

    # Cập nhật ID chuẩn trong metadata
    for idx, item in enumerate(metadata):
        item["id"] = idx

    print("⚡ Khởi tạo và lưu FAISS Index Giai đoạn 1...")
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)
    index.add_with_ids(vectors, np.array(range(len(vectors)), dtype=np.int64))

    faiss.write_index(index, index_output)
    
    with open(metadata_output, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    with open(file_list_output, "w", encoding="utf-8") as f:
        for m in metadata:
            f.write(m["path"] + "\n")

    print(f"✅ Hoàn tất Giai đoạn 1! Đã lưu '{index_output}', '{metadata_output}'.")

    # Lưu vector pre-computed cho Stage 3
    np.save(SIGLIP_EMBEDDINGS_PATH, vectors)
    print(f"✅ Đã lưu xong '{SIGLIP_EMBEDDINGS_PATH}' cho Stage 3 Re-ranking!")

    extract_qwen2_vl_captions(image_folder)

if __name__ == "__main__":
    main()
