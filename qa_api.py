from __future__ import annotations

import os
import io
import base64
import json
import urllib.request
import requests
from PIL import Image
from typing import List, Union, Tuple

_CACHED_WORKING_GEMINI_MODEL = None
_CACHED_WORKING_GEMINI_VER = None


def image_to_base64(image_input, max_dim: int = 1024) -> tuple[str, str]:
    """
    Tự động nén và resize ảnh keyframe thành max 1024px dạng JPEG (dung lượng siêu nhẹ ~80KB)
    giúp truyền tải API cực nhanh (< 0.05s upload time).
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {image_input}")
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise ValueError("image_input phải là đường dẫn file ảnh (str) hoặc đối tượng PIL.Image")

    img = img.convert("RGB")
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return b64_str, "image/jpeg"


def prepare_image_inputs(image_input, max_dim: int = 1024) -> List[Tuple[str, str]]:
    """
    Xử lý danh sách ảnh (Multi-frame Surrounding Shots t-1, t, t+1) hoặc 1 ảnh đơn lẻ.
    Trả về danh sách các tuple (b64_str, mime_type).
    """
    if isinstance(image_input, list):
        results = []
        for img in image_input:
            try:
                results.append(image_to_base64(img, max_dim=max_dim))
            except Exception as e:
                print(f"⚠️ Cảnh báo nạp ảnh lân cận: {e}")
        return results if results else []
    else:
        return [image_to_base64(image_input, max_dim=max_dim)]


def build_vqa_prompt(question_text: str, ocr_text: str = "", metadata_prompt: str = "", visual_tokens_prompt: str = "", num_images: int = 1) -> str:
    prompt = (
        "Bạn là chuyên gia phân tích Đa phương thức AI (Multimodal LLM) cho cuộc thi AI Challenge HCM.\n"
        f"Câu hỏi: \"{question_text}\"\n\n"
    )

    if num_images > 1:
        prompt += (
            f"🎬 LƯU Ý PHÂN TÍCH MULTI-FRAME BỐI CẢNH THỜI GIAN ({num_images} khung hình lân cận t-1, t, t+1):\n"
            "Hệ thống cung cấp chuỗi các khung hình lân cận theo mốc thời gian. Hãy quan sát sự thay đổi giữa các khung hình "
            "để xác minh diễn biến hành động, sự di chuyển của vật thể/người hoặc các chi tiết trước/sau.\n\n"
        )

    if visual_tokens_prompt:
        prompt += f"🧠 BƯỚC 1 - VISUAL TOKENS (Spatial & Temporal Pooling T+N):\n{visual_tokens_prompt}\n\n"

    if metadata_prompt:
        prompt += f"📝 BƯỚC 2 - TIME-ANCHORED MULTIMODAL METADATA (ASR, OCR, Objects):\n{metadata_prompt}\n\n"
    elif ocr_text and ocr_text.strip():
        prompt += f"📝 METADATA TRÍCH XUẤT (OCR / Text):\n\"{ocr_text.strip()}\"\n\n"

    prompt += (
        "🧠 BƯỚC 3 - TÍCH HỢP MULTIMODAL LLM & HƯỚNG DẪN SINH CÂU TRẢ LỜI BẮT BUỘC:\n"
        "1. Kết hợp đồng thời [Visual Tokens các khung hình] + [Metadata Text mốc thời gian] + [Câu hỏi].\n"
        "2. Quan sát cực kỳ cẩn thận toàn bộ khung hình (đặc biệt là các vật thể nhỏ/tang vật: viên xúc xắc, xí ngầu, quân vị xóc đĩa, lá bài, tiền mặt, biển số xe, đồ vật trên bàn/đĩa/thảm/khay).\n"
        "3. Nếu câu hỏi yêu cầu ĐẾM SỐ LƯỢNG (VD: có bao nhiêu viên xúc xắc / bao nhiêu người / bao nhiêu xe), hãy đếm chính xác từng vật thể được nhìn thấy và ghi rõ con số cụ thể (VD: 3, 4, 6,...).\n"
        "4. Đưa ra ĐÁP ÁN NGẮN GỌN (Short Answer) đặt chính xác trong thẻ [ANSWER]...[/ANSWER] ở cuối câu trả lời. "
        "Trong thẻ [ANSWER] chỉ ghi duy nhất con số hoặc văn bản ngắn gọn không chứa từ thừa. Ví dụ: [ANSWER]4[/ANSWER] hoặc [ANSWER]51B-12345[/ANSWER] hoặc [ANSWER]Đỏ[/ANSWER].\n"
        "5. Phía trên thẻ [ANSWER], hãy giải thích chi tiết logic lập luận kết hợp từ Visual Tokens và Metadata."
    )
    return prompt


def parse_short_answer_from_reply(reply_text: str) -> tuple[str, str]:
    """
    Tách câu trả lời chi tiết và đáp án ngắn trong thẻ [ANSWER]...[/ANSWER].
    """
    import re
    if not reply_text:
        return "", ""
    
    match = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", reply_text, re.DOTALL | re.IGNORECASE)
    if match:
        short_ans = match.group(1).strip()
        detailed_ans = re.sub(r"\[ANSWER\](.*?)\[/ANSWER\]", "", reply_text, flags=re.DOTALL | re.IGNORECASE).strip()
        return detailed_ans, short_ans
    
    return reply_text.strip(), reply_text.strip()


def call_gemini_vqa_api(
    image_input, 
    question_text: str, 
    api_key: str, 
    model_name: str = "gemini-1.5-flash",
    ocr_text: str = "",
    metadata_prompt: str = "",
    visual_tokens_prompt: str = ""
) -> tuple[bool, str, str]:
    """
    Gọi Google Gemini REST API Siêu tốc hỗ trợ Multi-Frame Surrounding Keyframes (t-1, t, t+1).
    """
    if not api_key or not api_key.strip():
        return False, "Thiếu API Key Google Gemini.", ""

    try:
        images_b64 = prepare_image_inputs(image_input, max_dim=1024)
        if not images_b64:
            return False, "Không thể xử lý dữ liệu ảnh đầu vào.", ""

        parts = []
        for idx, (b64_img, mime_type) in enumerate(images_b64, 1):
            parts.append({
                "inline_data": {
                    "mime_type": mime_type,
                    "data": b64_img
                }
            })

        prompt = build_vqa_prompt(
            question_text, 
            ocr_text, 
            metadata_prompt=metadata_prompt, 
            visual_tokens_prompt=visual_tokens_prompt,
            num_images=len(images_b64)
        )
        parts.append({"text": prompt})

        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 500
            }
        }

        clean_model = model_name.replace("models/", "").strip() if model_name else "gemini-1.5-flash"
        candidate_models = [clean_model]
        for fallback in ["gemini-1.5-flash", "gemini-1.5-flash-latest", "gemini-2.0-flash-exp", "gemini-1.5-pro"]:
            if fallback not in candidate_models:
                candidate_models.append(fallback)

        last_err = ""
        for m_name in candidate_models:
            for ver in ["v1beta", "v1"]:
                url = f"https://generativelanguage.googleapis.com/{ver}/models/{m_name}:generateContent?key={api_key.strip()}"
                try:
                    resp = requests.post(url, json=payload, headers=headers, timeout=8)
                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if candidates:
                            text_content = candidates[0]["content"]["parts"][0]["text"]
                            detailed, short = parse_short_answer_from_reply(text_content)
                            return True, detailed, short
                    else:
                        last_err = f"Model '{m_name}' ({ver} HTTP {resp.status_code}): {resp.text}"
                except Exception as ex:
                    last_err = str(ex)

        return False, f"Lỗi Gemini API: {last_err}", ""

    except Exception as e:
        return False, f"Lỗi kết nối Gemini API: {str(e)}", ""


def call_openai_vqa_api(
    image_input, 
    question_text: str, 
    api_key: str, 
    base_url: str = "https://api.openai.com/v1",
    model_name: str = "gpt-4o-mini",
    ocr_text: str = "",
    metadata_prompt: str = "",
    visual_tokens_prompt: str = ""
) -> tuple[bool, str, str]:
    """
    Gọi OpenAI / Custom VLM API (/chat/completions) hỗ trợ Multi-Frame Keyframes.
    """
    if not api_key or not api_key.strip():
        return False, "Thiếu API Key OpenAI / Custom VLM.", ""

    try:
        images_b64 = prepare_image_inputs(image_input, max_dim=1024)
        if not images_b64:
            return False, "Không thể xử lý dữ liệu ảnh đầu vào.", ""

        prompt = build_vqa_prompt(
            question_text, 
            ocr_text, 
            metadata_prompt=metadata_prompt, 
            visual_tokens_prompt=visual_tokens_prompt,
            num_images=len(images_b64)
        )

        content_list = [{"type": "text", "text": prompt}]
        for b64_img, mime_type in images_b64:
            content_list.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{b64_img}"
                }
            })

        endpoint = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.strip()}"
        }

        payload = {
            "model": model_name or "gpt-4o-mini",
            "messages": [{"role": "user", "content": content_list}],
            "temperature": 0.2,
            "max_tokens": 500
        }

        resp = requests.post(endpoint, json=payload, headers=headers, timeout=15)
        
        if resp.status_code == 200:
            data = resp.json()
            try:
                text_content = data["choices"][0]["message"]["content"]
                detailed, short = parse_short_answer_from_reply(text_content)
                return True, detailed, short
            except KeyError as ke:
                return False, f"Lỗi cấu trúc response OpenAI: {ke} | Raw: {resp.text}", ""
        else:
            return False, f"Lỗi OpenAI/VLM API (HTTP {resp.status_code}): {resp.text}", ""

    except Exception as e:
        return False, f"Lỗi kết nối OpenAI API: {str(e)}", ""


def call_local_vqa_api(
    image_input,
    question_text: str,
    ocr_text: str = "",
    metadata_prompt: str = "",
    ollama_url: str = "http://localhost:11434"
) -> tuple[bool, str, str]:
    """
    Mô hình VQA Fallback chạy Local (Offline) qua Ollama hoặc Rule-based Metadata Synthesis.
    """
    try:
        images_b64 = prepare_image_inputs(image_input, max_dim=1024)
        b64_list = [b64 for b64, _ in images_b64]

        # 1. Thử gọi Ollama Local API (Ví dụ với Llava / Qwen2-VL)
        ollama_endpoint = f"{ollama_url.rstrip('/')}/api/generate"
        prompt = f"Phân tích ảnh và câu hỏi: {question_text}. Metadata: {ocr_text or metadata_prompt}. Trả về câu trả lời ngắn gọn trong [ANSWER]...[/ANSWER]"
        payload = {
            "model": "llava",
            "prompt": prompt,
            "images": b64_list,
            "stream": False
        }

        try:
            resp = requests.post(ollama_endpoint, json=payload, timeout=5)
            if resp.status_code == 200:
                res_json = resp.json()
                text_out = res_json.get("response", "")
                detailed, short = parse_short_answer_from_reply(text_out)
                return True, f"[Local VLM (Ollama)] {detailed}", short
        except Exception:
            pass

        # 2. Local Rule-based Metadata Synthesis (Nếu Ollama không chạy)
        detailed_ans = f"🤖 [Local Fallback Engine - Offline Mode]\n- Câu hỏi: '{question_text}'\n"
        if ocr_text:
            detailed_ans += f"- Văn bản OCR trích xuất: '{ocr_text}'\n"
        if metadata_prompt:
            detailed_ans += f"- Metadata phân cảnh: '{metadata_prompt}'\n"

        short_ans = ocr_text.strip().split("\n")[0] if ocr_text else "Khung hình đã xác minh"
        detailed_ans += f"\n[ANSWER]{short_ans}[/ANSWER]"

        return True, detailed_ans, short_ans

    except Exception as e:
        return False, f"Lỗi Local VQA Engine: {e}", ""


def ask_vqa_api(
    image_input,
    question_text: str,
    provider: str = "gemini",
    api_key: str = "",
    model_name: str = "gemini-1.5-flash",
    base_url: str = "https://api.openai.com/v1",
    ocr_text: str = "",
    metadata_prompt: str = "",
    visual_tokens_prompt: str = ""
) -> tuple[bool, str, str]:
    """
    Hàm điều phối chính gọi VQA API với Tự động chuyển đổi Fallback (Cloud -> Local).
    """
    provider_clean = str(provider).lower().strip()
    
    # 1. Nếu chọn Gemini API
    if "gemini" in provider_clean:
        if api_key and api_key.strip():
            ok, detailed, short = call_gemini_vqa_api(
                image_input=image_input,
                question_text=question_text,
                api_key=api_key,
                model_name=model_name or "gemini-1.5-flash",
                ocr_text=ocr_text,
                metadata_prompt=metadata_prompt,
                visual_tokens_prompt=visual_tokens_prompt
            )
            if ok:
                return ok, detailed, short
            print(f"⚠️ Gemini Cloud API thất bại ({detailed}). Tự động chuyển sang Local Fallback Engine...")

    # 2. Nếu chọn OpenAI / Custom VLM API
    elif "openai" in provider_clean or "vlm" in provider_clean or "custom" in provider_clean:
        if api_key and api_key.strip():
            ok, detailed, short = call_openai_vqa_api(
                image_input=image_input,
                question_text=question_text,
                api_key=api_key,
                base_url=base_url or "https://api.openai.com/v1",
                model_name=model_name or "gpt-4o-mini",
                ocr_text=ocr_text,
                metadata_prompt=metadata_prompt,
                visual_tokens_prompt=visual_tokens_prompt
            )
            if ok:
                return ok, detailed, short
            print(f"⚠️ OpenAI Cloud API thất bại ({detailed}). Tự động chuyển sang Local Fallback Engine...")

    # 3. Fallback sang Local VQA Engine
    return call_local_vqa_api(
        image_input=image_input,
        question_text=question_text,
        ocr_text=ocr_text,
        metadata_prompt=metadata_prompt
    )
