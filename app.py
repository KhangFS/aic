from __future__ import annotations

import os
import sys
import json
import time
import argparse
import traceback
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, File, UploadFile, Form, Query, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import search & submission engines
from search import (
    load_system,
    search_image,
    search_multi_field,
    search_hybrid_image_text,
    find_frame_path,
    find_video_path,
    translate_vi_to_en,
    get_surrounding_shots_window,
    get_frames_in_time_window,
    search_by_objects,
    yolo_clip_duocarry_search,
    fustar_dp_temporal_search,
    rerank_with_user_feedback,
    generate_smart_kis_100_rows,
    generate_smart_trake_100_rows
)
from extract_features import search_qa_qwen2_vl, extract_short_answer, ask_vqa_question
from extract_video_fps import get_video_fps, calculate_frame_id
from submit_api import AICSubmitter, DEFAULT_EVALUATION_ID
import submission_manager as sm

# Global Application State
state = {
    "model": None,
    "index": None,
    "metadata": [],
    "text_db": None,
    "asr_index": None,
    "asr_metadata": [],
    "loaded": False,
    "load_time": 0.0,
    "submitter": AICSubmitter(base_url="http://192.168.28.151:5000", default_eval_id=DEFAULT_EVALUATION_ID),
    "cart": {}
}

IMAGE_FOLDER = "./frame" if os.path.exists("./frame") else "./key_frame"
INDEX_PATH = "index.faiss"
METADATA_PATH = "metadata.json"

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 [ProApp] Nạp mô hình SOTA, FAISS Vector Index & Databases...")
    start_t = time.time()
    try:
        sys_res = load_system(IMAGE_FOLDER, INDEX_PATH, METADATA_PATH)
        state["model"] = sys_res[0]
        state["index"] = sys_res[1]
        state["metadata"] = sys_res[2]
        state["text_db"] = sys_res[3]
        if len(sys_res) > 4:
            state["asr_index"] = sys_res[4]
        if len(sys_res) > 5:
            state["asr_metadata"] = sys_res[5]
        state["loaded"] = True
        state["load_time"] = round(time.time() - start_t, 2)
        print(f"✅ [ProApp] Hệ thống sẵn sàng trong {state['load_time']}s! ({len(state['metadata'])} keyframes)")
    except Exception as e:
        print(f"⚠️ [ProApp] Lỗi nạp hệ thống:\n{traceback.format_exc()}")
    yield
    print("🛑 [ProApp] Dừng server thành công.")

app = FastAPI(
    title="AIC 2026 Pro Multimodal Video Search Suite",
    description="High-performance, ultra-fast SPA (< 30ms latency, HTML5 Streaming at Exact Timestamp)",
    version="4.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Handle favicon gracefully to avoid console 404 errors
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.get("/api/status")
def get_status():
    submitter = state["submitter"]
    return {
        "status": "ready" if state["loaded"] else "loading",
        "total_keyframes": len(state["metadata"]),
        "load_time_seconds": state["load_time"],
        "api_url": submitter.base_url,
        "eval_id": submitter.evaluation_id,
        "is_logged_in": bool(submitter.session_id),
        "cart_size": sum(len(v.get("rows", [])) for v in state["cart"].values())
    }

@app.get("/api/image")
def get_image(path: str):
    """Serve keyframe image safely with HTTP caching header."""
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Không tìm thấy đường dẫn ảnh keyframe")
    return FileResponse(
        path,
        headers={"Cache-Control": "public, max-age=86400"}
    )

@app.get("/api/video")
def get_video(video_id: str):
    """Serve original video stream for HTML5 Video Player."""
    v_path = find_video_path(video_id)
    if not v_path or not os.path.exists(v_path):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file video MP4 gốc cho ID: {video_id}")
    return FileResponse(
        v_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"}
    )

@app.get("/api/fps")
def api_fps(video_id: str):
    fps = get_video_fps(video_id, default_fps=25.0)
    return {"video_id": video_id, "fps": fps}

@app.get("/api/surrounding_shots")
def api_surrounding_shots(video_id: str, frame_idx: int, window: int = 10):
    shots = get_surrounding_shots_window(video_id, frame_idx, window_size=window)
    return {"video_id": video_id, "frame_idx": frame_idx, "shots": shots}

@app.get("/api/surrounding_3s")
def api_surrounding_3s(video_id: str, frame_idx: int, window_seconds: float = 3.0):
    frames = get_frames_in_time_window(video_id, frame_idx, window_seconds=window_seconds)
    fps = get_video_fps(video_id, default_fps=25.0)
    center_ts = round(frame_idx / fps, 2) if fps > 0 else 0.0
    return {
        "video_id": video_id,
        "center_frame": frame_idx,
        "center_ts": center_ts,
        "window_seconds": window_seconds,
        "frames": frames
    }

@app.get("/api/frame_info")
def api_frame_info(video_id: str, frame_idx: int):
    path = find_frame_path(video_id, frame_idx)
    fps = get_video_fps(video_id, default_fps=25.0)
    ts = round(frame_idx / fps, 2) if fps > 0 else 0.0
    return {
        "video_id": video_id,
        "frame_idx": frame_idx,
        "timestamp": ts,
        "fps": fps,
        "path": path or ""
    }


@app.post("/api/search")
async def api_search(
    task: str = Form("KIS"),
    text_query: Optional[str] = Form(None),
    ocr_query: Optional[str] = Form(None),
    asr_query: Optional[str] = Form(None),
    object_query: Optional[str] = Form(None),
    top_k: int = Form(30),
    alpha: float = Form(0.5),
    auto_translate: bool = Form(True),
    filter_video_id: Optional[str] = Form(None),
    min_frame_idx: Optional[int] = Form(0),
    min_timestamp: Optional[float] = Form(0.0),
    max_per_video: int = Form(3),
    image_file: Optional[UploadFile] = File(None)
):
    if not state["loaded"]:
        return JSONResponse(
            status_code=503,
            content={"results": [], "detail": "Mô hình & FAISS Vector Index đang nạp vào VRAM GPU, vui lòng chờ ít giây...", "total": 0}
        )

    start_time = time.time()
    
    # Save temporary image if uploaded
    image_query_obj = None
    temp_img_path = None
    if image_file and image_file.filename:
        temp_dir = PROJECT_ROOT / "Storage" / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_img_path = temp_dir / f"upload_{int(time.time())}_{image_file.filename}"
        with open(temp_img_path, "wb") as f:
            f.write(await image_file.read())
        image_query_obj = str(temp_img_path)

    auto_translate_bool = str(auto_translate).lower() in ["true", "1", "yes", "on"]

    query_raw = (text_query or "").strip()
    ocr_raw = (ocr_query or "").strip()
    asr_raw = (asr_query or "").strip()
    obj_raw = (object_query or "").strip()

    import re
    query_str = re.sub(r'^(E\d+:|Event\s*\d+:|Q\d+:|Question\s*\d+:|\d+[\.\)])\s*', '', query_raw, flags=re.IGNORECASE).strip()
    if not query_str:
        query_str = query_raw

    if not query_str and not ocr_raw and not asr_raw and not obj_raw and not image_query_obj:
        return {"results": [], "execution_time_ms": 0, "total": 0}

    try:
        results = []
        model = state["model"]
        index = state["index"]
        metadata = state["metadata"]
        text_db = state["text_db"]
        asr_index = state["asr_index"]
        asr_metadata = state["asr_metadata"]

        if task == "Q&A":
            results = search_qa_qwen2_vl(query_str or ocr_raw or asr_raw, model=model, index=index, metadata=metadata, text_db=text_db, top_k=top_k)
        elif "E1:" in query_raw and "E2:" in query_raw:
            sub_q, results = fustar_dp_temporal_search(query_raw, model, index, metadata, text_db=text_db, asr_index=asr_index, asr_metadata=asr_metadata, top_k=top_k, auto_translate=auto_translate_bool)
        else:
            results = search_multi_field(
                text_query=query_str,
                ocr_query=ocr_raw,
                asr_query=asr_raw,
                object_query=obj_raw,
                image_query=image_query_obj,
                model=model,
                index=index,
                metadata=metadata,
                text_db=text_db,
                asr_index=asr_index,
                asr_metadata=asr_metadata,
                top_k=top_k,
                auto_translate=auto_translate_bool
            )

        if not results:
            results = []

        # Strict L-Video Only Filter (Bắt buộc chỉ lấy video L*, loại bỏ video K*)
        results = [r for r in results if str(r.get("video_id", "")).strip().upper().startswith("L")]

        # Strict Filters
        if filter_video_id and filter_video_id.strip():
            f_vid = filter_video_id.strip().lower()
            results = [r for r in results if f_vid in str(r.get("video_id", "")).lower()]

        if min_frame_idx and min_frame_idx > 0:
            results = [r for r in results if int(r.get("frame_idx", 0)) > min_frame_idx]

        if min_timestamp and min_timestamp > 0.0:
            results = [r for r in results if float(r.get("pts_time", r.get("timestamp", 0.0))) > min_timestamp]

        if max_per_video > 0:
            video_counts = {}
            filtered_res = []
            for r in results:
                vid = r.get("video_id")
                video_counts[vid] = video_counts.get(vid, 0) + 1
                if video_counts[vid] <= max_per_video:
                    filtered_res.append(r)
            results = filtered_res

        # Format output payload
        formatted_list = []
        for rank, item in enumerate(results[:top_k], 1):
            v_id = item.get("video_id", "")
            f_idx = item.get("frame_idx", 0)
            ts = item.get("pts_time", item.get("timestamp", 0.0))
            img_path = item.get("path")
            if not img_path or not os.path.exists(img_path):
                img_path = find_frame_path(v_id, f_idx)

            fps = get_video_fps(v_id, default_fps=25.0)

            short_ans = item.get("short_answer", "")
            if not short_ans and item.get("text_answer"):
                short_ans = extract_short_answer(item.get("text_answer", ""), question_text=query_str)

            video_file_path = find_video_path(v_id)
            has_video = bool(video_file_path and os.path.exists(video_file_path))

            matched_frames_list = []
            if "matched_frames" in item and isinstance(item["matched_frames"], list) and item["matched_frames"]:
                for mf in item["matched_frames"]:
                    mf_vid = mf.get("video_id", v_id)
                    mf_fidx = mf.get("frame_idx", 0)
                    mf_ts = mf.get("pts_time", mf.get("timestamp", 0.0))
                    mf_path = mf.get("path") or find_frame_path(mf_vid, mf_fidx)
                    matched_frames_list.append({
                        "video_id": mf_vid,
                        "frame_idx": mf_fidx,
                        "timestamp": round(float(mf_ts), 2) if mf_ts is not None else 0.0,
                        "path": mf_path or ""
                    })

            formatted_list.append({
                "rank": rank,
                "video_id": v_id,
                "frame_idx": f_idx,
                "timestamp": round(float(ts), 2) if ts is not None else 0.0,
                "fps": fps,
                "score": round(float(item.get("score", 0.0)), 4),
                "source": item.get("source", "VECTOR"),
                "path": img_path or "",
                "has_video": has_video,
                "ocr_text": item.get("ocr_text", item.get("text", "")),
                "asr_text": item.get("asr_text", ""),
                "objects": item.get("objects", {}),
                "short_answer": short_ans,
                "text_answer": item.get("text_answer", ""),
                "matched_frames": matched_frames_list
            })

        exec_time = round((time.time() - start_time) * 1000, 1)

        # Smart 100-Row Candidate Window Expansion (AIC 2026 Submission Protocol)
        if task.upper() == "TRAKE" or "E1:" in query_raw:
            smart_100_rows = generate_smart_trake_100_rows(results, max_total_rows=100)
            smart_csv = sm.generate_csv_content(smart_100_rows, query_type="trake")
        else:
            smart_100_rows = generate_smart_kis_100_rows(results, max_total_rows=100)
            smart_csv = sm.generate_csv_content(smart_100_rows, query_type="kis" if task.upper() != "Q&A" else "qa")

        return {
            "results": formatted_list,
            "total": len(formatted_list),
            "smart_100_rows": smart_100_rows,
            "smart_csv_content": smart_csv,
            "execution_time_ms": exec_time
        }
    except Exception as e:
        print(f"❌ [API Search Error]: {traceback.format_exc()}")
        return JSONResponse(status_code=500, content={"results": [], "detail": str(e), "total": 0})
    finally:
        if temp_img_path and temp_img_path.exists():
            try:
                temp_img_path.unlink()
            except Exception:
                pass

@app.post("/api/vqa")
def api_vqa(
    video_id: str = Form(...),
    frame_idx: int = Form(...),
    question: str = Form(...),
    provider: str = Form("offline"),
    api_key: Optional[str] = Form(None),
    model_name: Optional[str] = Form("gemini-1.5-flash")
):
    img_path = find_frame_path(video_id, frame_idx)
    item = {"video_id": video_id, "frame_idx": frame_idx, "path": img_path}
    api_config = {"provider": provider, "api_key": api_key or "", "model_name": model_name or "gemini-1.5-flash"}
    
    answer = ask_vqa_question(item, question, api_config=api_config)
    short_ans = extract_short_answer(answer, question_text=question)
    return {"question": question, "answer": answer, "short_answer": short_ans}

@app.post("/api/aic/login")
def api_aic_login(
    server_url: str = Form("http://192.168.28.151:5000"),
    username: str = Form(...),
    password: str = Form(...),
    eval_id: Optional[str] = Form(None)
):
    submitter = state["submitter"]
    submitter.set_base_url(server_url)
    if eval_id:
        submitter.set_evaluation_id(eval_id)

    ok_login, sess_id, msg_login = submitter.login(username, password)
    if not ok_login:
        return JSONResponse(status_code=400, content={"success": False, "message": msg_login})

    ok_eval, active_eval, msg_eval = submitter.get_active_evaluation()
    return {
        "success": True,
        "session_id": sess_id,
        "evaluation_id": active_eval or submitter.evaluation_id,
        "message": f"{msg_login} | {msg_eval}"
    }

@app.post("/api/aic/submit")
def api_aic_submit(
    submission_type: str = Form("kis"),
    answer: Optional[str] = Form(None),
    video_id: Optional[str] = Form(None),
    frame_idx: Optional[int] = Form(0),
    timestamp: Optional[float] = Form(0.0)
):
    submitter = state["submitter"]
    if not submitter.session_id:
        return JSONResponse(
            status_code=401,
            content={"success": False, "message": "Chưa kết nối API BTC Server! Vui lòng chuyển sang tab '🔑 BTC API' để đăng nhập trước khi nộp trực tiếp."}
        )

    if submission_type.lower() == "qa":
        if not answer or not str(answer).strip():
            return JSONResponse(status_code=400, content={"success": False, "message": "Vui lòng nhập đáp án văn bản Q&A trước khi bấm nộp!"})
        ok, msg = submitter.submit_qa_answer(str(answer).strip(), video_id=video_id, frame_idx=frame_idx, timestamp=timestamp)
    else:
        ok, msg = submitter.submit_item(video_id=video_id or "", frame_idx=frame_idx or 0, timestamp=timestamp or 0.0)

    return {"success": ok, "message": msg}

@app.get("/api/cart")
def api_get_cart():
    return state["cart"]

@app.post("/api/cart/add")
def api_add_cart(
    query_id: str = Form(...),
    query_type: str = Form("kis"),
    video_id: str = Form(...),
    frame_idx: int = Form(...),
    timestamp: Optional[float] = Form(0.0),
    answer: Optional[str] = Form(None),
    frame_indices: Optional[str] = Form(None),
    include_3s_window: bool = Form(False)
):
    if query_id not in state["cart"]:
        state["cart"][query_id] = {"type": query_type, "rows": []}

    img_path = find_frame_path(video_id, frame_idx)
    
    parsed_frames = []
    if frame_indices:
        try:
            if "[" in str(frame_indices):
                parsed_frames = json.loads(frame_indices)
            else:
                parsed_frames = [int(x.strip()) for x in str(frame_indices).split(",") if x.strip()]
        except Exception:
            parsed_frames = [frame_idx]

    if not parsed_frames:
        parsed_frames = [frame_idx]

    if include_3s_window:
        win_frames = get_frames_in_time_window(video_id, frame_idx, window_seconds=3.0)
        win_fids = [f.get("frame_idx", 0) for f in win_frames]
        if query_type in ["kis", "qa"]:
            added_count = 0
            for wf in win_frames:
                f_idx = wf.get("frame_idx", 0)
                ts = wf.get("timestamp", timestamp or 0.0)
                p = wf.get("path") or find_frame_path(video_id, f_idx)
                state["cart"][query_id]["rows"].append({
                    "video_id": video_id,
                    "frame_idx": f_idx,
                    "frame_indices": [f_idx],
                    "timestamp": ts,
                    "path": p or "",
                    "answer": answer or ""
                })
                added_count += 1
            return {"success": True, "cart_size": sum(len(v["rows"]) for v in state["cart"].values()), "added_count": added_count}
        elif query_type == "trake":
            # Gộp mở rộng các frame lân cận +-3s cho TRAKE
            combined = set(parsed_frames + win_fids)
            parsed_frames = sorted(list(combined))

    state["cart"][query_id]["rows"].append({
        "video_id": video_id,
        "frame_idx": frame_idx,
        "frame_indices": parsed_frames,
        "timestamp": timestamp or 0.0,
        "path": img_path or "",
        "answer": answer or ""
    })
    return {"success": True, "cart_size": sum(len(v["rows"]) for v in state["cart"].values())}


@app.post("/api/cart/add_batch")
def api_add_batch_cart(
    query_id: str = Form(...),
    query_type: str = Form("kis"),
    batch_json: str = Form(...)
):
    """Thêm hàng loạt (Batch Add All Top Results) vào Giỏ nộp bài với 1 cú click."""
    if query_id not in state["cart"]:
        state["cart"][query_id] = {"type": query_type, "rows": []}

    try:
        items = json.loads(batch_json)
        added_count = 0
        for item in items:
            v_id = item.get("video_id")
            f_idx = int(item.get("frame_idx", 0))
            if not v_id: continue
            
            img_path = item.get("path") or find_frame_path(v_id, f_idx)
            f_indices = item.get("frame_indices") or [f_idx]
            
            state["cart"][query_id]["rows"].append({
                "video_id": v_id,
                "frame_idx": f_idx,
                "frame_indices": f_indices,
                "timestamp": float(item.get("timestamp", 0.0)),
                "path": img_path,
                "answer": item.get("answer", "")
            })
            added_count += 1

        return {
            "success": True, 
            "added_count": added_count,
            "cart_size": sum(len(v["rows"]) for v in state["cart"].values())
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi thêm hàng loạt: {str(e)}")

@app.post("/api/rerank")
def api_rerank(
    video_id: str = Form(...),
    frame_idx: int = Form(...),
    text_query: Optional[str] = Form(None),
    weight: float = Form(0.6),
    top_k: int = Form(30)
):
    """
    Tái xếp hạng Tương tác (User Feedback Anchor Re-ranking):
    Dùng video_id + frame_idx mà người dùng chọn làm Mẫu chuẩn (Positive Anchor),
    tính toán vector fusion và re-rank lại toàn bộ danh sách kết quả siêu tốc (<0.005s).
    """
    if not state["loaded"]:
        raise HTTPException(status_code=503, detail="Hệ thống đang tải...")

    model = state["model"]
    index = state["index"]
    metadata = state["metadata"]
    text_db = state["text_db"]

    fb_item = {
        "video_id": video_id,
        "frame_idx": frame_idx,
        "path": find_frame_path(video_id, frame_idx)
    }

    reranked = rerank_with_user_feedback(
        feedback_item=fb_item,
        original_query=text_query or "",
        model=model,
        index=index,
        metadata=metadata,
        text_db=text_db,
        top_k=top_k,
        feedback_weight=weight
    )

    formatted_list = []
    for rank, item in enumerate(reranked, 1):
        v_id = item.get("video_id", "")
        f_idx = item.get("frame_idx", 0)
        ts = item.get("pts_time", item.get("timestamp", 0.0))
        img_path = item.get("path") or find_frame_path(v_id, f_idx)
        fps = get_video_fps(v_id, default_fps=25.0)

        formatted_list.append({
            "rank": rank,
            "video_id": v_id,
            "frame_idx": f_idx,
            "timestamp": round(float(ts), 2) if ts is not None else 0.0,
            "fps": fps,
            "score": round(float(item.get("score", 0.0)), 4),
            "source": item.get("source", "USER ANCHOR RE-RANKED"),
            "path": img_path or "",
            "has_video": bool(find_video_path(v_id)),
            "ocr_text": item.get("ocr_text", item.get("text", "")),
            "asr_text": item.get("asr_text", ""),
            "objects": item.get("objects", {})
        })

    smart_100_rows = generate_smart_kis_100_rows(reranked, max_total_rows=100)
    smart_csv = sm.generate_csv_content(smart_100_rows, query_type="kis")

    return {
        "results": formatted_list,
        "total": len(formatted_list),
        "smart_100_rows": smart_100_rows,
        "smart_csv_content": smart_csv,
        "anchor_video": video_id,
        "anchor_frame": frame_idx
    }

@app.post("/api/cart/remove")
def api_remove_cart(
    video_id: str = Form(...),
    frame_idx: int = Form(...)
):
    for q_id in list(state["cart"].keys()):
        state["cart"][q_id]["rows"] = [
            r for r in state["cart"][q_id]["rows"]
            if not (r["video_id"] == video_id and r["frame_idx"] == frame_idx)
        ]
        if not state["cart"][q_id]["rows"]:
            del state["cart"][q_id]
    return {"success": True, "cart_size": sum(len(v["rows"]) for v in state["cart"].values())}

@app.post("/api/cart/clear")
def api_clear_cart():
    state["cart"].clear()
    return {"success": True}

@app.get("/api/cart/export_zip")
def api_export_cart_zip():
    """Xuất file submission.zip chứa thư mục submission/ với các file .csv chuẩn thể lệ AIC 2026."""
    if not state["cart"]:
        raise HTTPException(status_code=400, detail="Giỏ nộp bài đang trống! Vui lòng thêm câu truy vấn trước khi xuất ZIP.")

    formatted_cart = {}
    for q_id, q_data in state["cart"].items():
        q_type = q_data.get("type", "kis").lower()
        raw_rows = q_data.get("rows", [])
        
        csv_rows = []
        for r in raw_rows:
            v_id = sm.clean_video_id(r.get("video_id", ""))
            f_idx = int(r.get("frame_idx", 0))
            ans = str(r.get("answer", "")).strip()

            if q_type == "qa":
                csv_rows.append([v_id, f_idx, ans])
            elif q_type == "trake":
                frames = r.get("frame_indices") or [f_idx]
                csv_rows.append([v_id] + [int(x) for x in frames])
            else:
                csv_rows.append([v_id, f_idx])
        
        formatted_cart[q_id] = {"type": q_type, "rows": csv_rows}

    zip_bytes = sm.build_submission_zip(formatted_cart)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=submission_{int(time.time())}.zip"
        }
    )

# Mount static directory for frontend assets
static_dir = PROJECT_ROOT / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.get("/", response_class=HTMLResponse)
def get_index():
    index_html_path = static_dir / "index.html"
    if index_html_path.exists():
        return index_html_path.read_text(encoding="utf-8")
    return "<h1>AIC 2026 Pro App</h1><p>Vui lòng đảm bảo file static/index.html đã được tạo.</p>"

def main():
    parser = argparse.ArgumentParser(description="Run AIC 2026 Pro Web UI")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()

    print(f"🌟 Khởi chạy AIC 2026 Pro Suite tại: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
