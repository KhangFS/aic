from __future__ import annotations

import os
from PIL import Image
import streamlit as st
import submission_manager as sm
from extract_video_fps import get_video_fps, calculate_frame_id
from search import load_system, search_image, translate_vi_to_en, find_video_path, advanced_temporal_search, search_hybrid_image_text
from extract_features import run_stage2_filter, run_stage3_rerank, search_qa_qwen2_vl, extract_short_answer, ask_vqa_question
from submit_api import AICSubmitter, DEFAULT_EVALUATION_ID

st.set_page_config(layout="wide", page_title="Giao diện AI Challenge HCM - Multimodal Video Search & VQA")

IMAGE_FOLDER = "./frame" if os.path.exists("./frame") else "D:/ML/AIC_System/images"
INDEX_PATH = "index.faiss" if os.path.exists("index.faiss") else "D:/ML/AIC_System/index.faiss"
METADATA_PATH = "metadata.json" if os.path.exists("metadata.json") else "D:/ML/AIC_System/metadata.json"

@st.cache_resource
def init_backend():
    res = load_system(IMAGE_FOLDER, INDEX_PATH, METADATA_PATH)
    if res and isinstance(res, (tuple, list)) and len(res) == 6:
        return res
    if res and isinstance(res, (tuple, list)):
        model = res[0] if len(res) > 0 else None
        index = res[1] if len(res) > 1 else None
        metadata = res[2] if len(res) > 2 else []
        text_db = res[3] if len(res) > 3 else {"documents": []}
        asr_index = res[4] if len(res) > 4 else None
        asr_metadata = res[5] if len(res) > 5 else []
        return model, index, metadata, text_db, asr_index, asr_metadata
    return None, None, [], {"documents": []}, None, []

model, index, metadata, text_db, asr_index, asr_metadata = init_backend()

# Khởi tạo session state cho Giỏ nộp bài & Đề thi BTC AIC 2026
if "submitter" not in st.session_state:
    st.session_state.submitter = AICSubmitter(base_url="http://192.168.28.151:5000", default_eval_id=DEFAULT_EVALUATION_ID)

if "batch_queries" not in st.session_state:
    st.session_state.batch_queries = {}  # query_id -> {"id": ..., "type": ..., "text": ..., "events": ...}

if "submission_cart" not in st.session_state:
    st.session_state.submission_cart = {}  # query_id -> {"type": ..., "rows": [...]}

if "active_query_id" not in st.session_state:
    st.session_state.active_query_id = "query-p1-1-kis"

submitter = st.session_state.submitter

# Sidebar - Cấu hình Nộp bài API 3 Bước cho BTC AIC & Cấu hình Q&A API
with st.sidebar:
    st.header("🚀 Nộp Bài API (AIC HCM)")
    st.caption("Quy trình 3 bước: Login ➔ Active Eval ➔ Submit")
    
    server_url = st.text_input("Server API URL", value=submitter.base_url, key="api_server_url")
    username = st.text_input("Username", key="api_username")
    password = st.text_input("Password", type="password", key="api_password")
    
    eval_id_input = st.text_input("Evaluation ID", value=submitter.evaluation_id or DEFAULT_EVALUATION_ID, key="api_eval_id_input")
    submitter.set_evaluation_id(eval_id_input)
    
    if st.button("🔐 Kết nối & Lấy Evaluation ID", use_container_width=True):
        if not username or not password:
            st.error("Vui lòng nhập Username và Password!")
        else:
            submitter.set_base_url(server_url)
            with st.spinner("Đang kết nối API..."):
                ok_login, session_id, msg_login = submitter.login(username, password)
                if not ok_login:
                    st.error(msg_login)
                else:
                    st.success(msg_login)
                    ok_eval, eval_id, msg_eval = submitter.get_active_evaluation()
                    if not ok_eval:
                        st.warning(msg_eval)
                    else:
                        st.success(msg_eval)

    st.markdown("---")
    st.header("🧠 Cấu hình Visual Q&A AI (Online API)")
    qa_provider = st.selectbox(
        "🔮 Q&A Provider Engine:",
        ["Offline Rule-based (Mặc định)", "Google Gemini API (Online SOTA)", "OpenAI / Custom VLM API"],
        index=0,
        help="Chọn Google Gemini API hoặc OpenAI API để có câu trả lời Visual QA siêu chính xác bằng AI trực quan!"
    )
    qa_api_key = st.text_input("API Key (Google/OpenAI):", type="password", key="qa_api_key_input")
    default_model = "gemini-1.5-flash" if "Gemini" in qa_provider else ("gpt-4o-mini" if "OpenAI" in qa_provider else "offline")
    qa_model_name = st.text_input("Model Name:", value=default_model, key="qa_model_input")
    qa_base_url = st.text_input("Custom Base URL (nếu có):", value="https://api.openai.com/v1", key="qa_base_url_input")

    api_config = {
        "provider": "gemini" if "Gemini" in qa_provider else ("openai" if "OpenAI" in qa_provider else "offline"),
        "api_key": qa_api_key,
        "model_name": qa_model_name,
        "base_url": qa_base_url
    }

    st.markdown("---")
    st.header("⚡ Cấu hình Tốc độ & Chế độ Chạy")
    search_engine_mode = st.radio(
        "🎯 Chế độ Bộ máy Tìm kiếm (Search Engine Mode):",
        [
            "⚡ Chỉ FAISS Vector (CLIP-ViT-L-14 SOTA - <0.005s)",
            "🎙️ Chỉ ASR Giọng nói (<0.001s)",
            "📝 Chỉ OCR Chữ màn hình (<0.001s)",
            "🔍 Chỉ Object YOLO-World (Vật thể)",
            "🔥 YOLO x CLIP (Beta)",
            "🧩 Fustar DP Temporal O(n*f)",
            "🌐 Full Multimodal Fusion (Tất cả)"
        ],
        index=0,
        help="Chọn 'Chỉ FAISS Vector' để đạt tốc độ phản hồi tức thì < 0.005s và hoàn toàn bỏ qua ASR & OCR!"
    )
    use_fustar_dp = ("Fustar" in search_engine_mode)
    use_fast_mode = ("FAISS" in search_engine_mode)
    top_k_select = st.slider("Số lượng kết quả", min_value=6, max_value=30, value=6, step=3)
    st.markdown("### 📊 Trạng thái Kết nối API:")
    if submitter.session_id:
        st.success(f"🔑 **Session ID:** `{submitter.session_id[:12]}...`")
    else:
        st.info("🔴 Chưa lấy Session ID (Chưa đăng nhập)")
        
    if submitter.evaluation_id:
        st.success(f"🎯 **Eval ID:** `{submitter.evaluation_id}`")
    else:
        st.info("🔴 Chưa có Evaluation ID")

if model is None and text_db is None:
    st.warning("⚠️ Chưa tìm thấy dữ liệu index FAISS (`index.faiss`) hoặc Database OCR/ASR. Vui lòng kiểm tra lại thư mục dự án!")

main_tab1, main_tab2, main_tab3 = st.tabs([
    "🔍 Tìm kiếm & Tra cứu Multimodal", 
    "📑 Bộ Đề Thi BTC (Batch Query)", 
    "📦 Giỏ Nộp Bài & Check ZIP AIC 2026"
])

with main_tab1:
    if "pending_task_change" in st.session_state:
        st.session_state["main_task"] = st.session_state.pop("pending_task_change")

    col_task, col_adv, col_empty = st.columns([2, 1, 7])

    with col_task:
        task = st.radio("Task", ["KIS", "AVS", "Q&A"], horizontal=True, key="main_task")
        sim_reorder = st.checkbox("Sim Reorder", value=True, key="main_sim_reorder")

    with col_adv:
        is_advanced = st.toggle("ADVANCED OFF/ON", key="main_is_advanced")

    st.markdown("---")

search_query = ""
selected_model = "use all"
btn_search = False
auto_translate = True
image_query_obj = None

if not is_advanced:
    st.markdown(f"<h1 style='text-align: center; color: #1a1a5a;'>VISIONE - AIC HCM ({task} Mode)</h1>", unsafe_allow_html=True)
    if task == "Q&A":
        st.markdown("<p style='text-align: center;'>🧠 <b>Q&A Engine:</b> Visual Scene Localization + VQA AI (Gemini/OpenAI/Offline)</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p style='text-align: center;'>⚡ <b>Multimodal Search Engine:</b> Hỗ trợ Văn bản (Text), Hình ảnh (Image Upload/URL), hoặc Kết hợp Hybrid</p>", unsafe_allow_html=True)
    
    _, center_col, _ = st.columns([0.2, 3.6, 0.2])
    
    with center_col:
        search_query = ""
        combined_queries = []
        image_query_obj = None

        # CHỌN CHẾ ĐỘ TRUY VẤN: TEXT, IMAGE, HOẶC HYBRID
        query_input_mode = st.radio(
            "🎯 Chế độ Truy vấn (Query Type):",
            ["🔤 Văn bản (Text Query)", "🖼️ Hình ảnh (Image Query)", "⚡ Kết hợp Hybrid (Ảnh + Text)"],
            horizontal=True,
            key="main_query_mode"
        )

        c_img1, c_img2 = st.columns([2, 1])
        if "Hình ảnh" in query_input_mode or "Hybrid" in query_input_mode:
            with c_img1:
                import streamlit.components.v1 as components
                
                # HTML5/JS CLIPBOARD PASTE ENGINE (HỖ TRỢ DÁN TRỰC TIẾP SCREENSHOT WIN+SHIFT+S / PRTSCN / SNIPPING TOOL)
                paste_html = """
                <div id="paste_box" style="
                    border: 2px dashed #6c5ce7; 
                    border-radius: 8px; 
                    padding: 10px; 
                    text-align: center; 
                    background-color: #1e1e2e; 
                    color: #ffffff; 
                    font-family: sans-serif;
                    cursor: pointer;
                    margin-bottom: 8px;
                " tabindex="0">
                    <span style="font-size: 14px; font-weight: bold; color: #a29bfe;">📋 CLICK VÀO ĐÂY RỒI BẤM CTRL + V ĐỂ DÁN ÁNH CHỤP MÀN HÌNH</span><br>
                    <span style="font-size: 11px; color: #b2bec3;">(Hỗ trợ Snipping Tool, Win+Shift+S, PrtScn, Copy Ảnh từ Web)</span>
                    <div id="paste_status" style="font-size: 11px; font-weight: bold; color: #00b894; margin-top: 4px;"></div>
                </div>

                <script>
                const pBox = document.getElementById('paste_box');
                const pStatus = document.getElementById('paste_status');

                pBox.addEventListener('focus', () => { pBox.style.borderColor = '#00b894'; });
                pBox.addEventListener('blur', () => { pBox.style.borderColor = '#6c5ce7'; });

                document.addEventListener('paste', function(e) {
                    const items = (e.clipboardData || e.originalEvent.clipboardData).items;
                    for (let i = 0; i < items.length; i++) {
                        if (items[i].type.indexOf('image') !== -1) {
                            const blob = items[i].getAsFile();
                            const reader = new FileReader();
                            reader.onload = function(event) {
                                const b64 = event.target.result;
                                pStatus.innerText = "✅ Đã dán ảnh Screenshot thành công! Vui lòng bấm dán vào ô bên dưới.";
                                try {
                                    const inputs = window.parent.document.querySelectorAll('input[type="text"]');
                                    for (let inp of inputs) {
                                        if (inp.placeholder && inp.placeholder.includes('data:image')) {
                                            let nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
                                            nativeSetter.call(inp, b64);
                                            inp.dispatchEvent(new Event('input', { bubbles: true }));
                                            inp.dispatchEvent(new Event('change', { bubbles: true }));
                                            break;
                                        }
                                    }
                                } catch(err) { console.log(err); }
                            };
                            reader.readAsDataURL(blob);
                            e.preventDefault();
                            return;
                        }
                    }
                });
                </script>
                """
                components.html(paste_html, height=85)

                uploaded_file = st.file_uploader(
                    "🖼️ Tải lên file ảnh:", 
                    type=["jpg", "jpeg", "png", "webp", "bmp"], 
                    key="basic_img_uploader"
                )
                image_url_input = st.text_input(
                    "Hoặc dán URL / Mã Base64 / Đường dẫn ảnh (Ctrl+V):", 
                    placeholder="https://example.com/query.jpg hoặc data:image/png;base64,...", 
                    key="basic_img_url"
                )
                
                if uploaded_file:
                    try:
                        image_query_obj = Image.open(uploaded_file).convert("RGB")
                    except Exception as e:
                        st.error(f"Không mở được ảnh upload: {e}")
                elif image_url_input and image_url_input.strip():
                    url_str = image_url_input.strip()
                    if url_str.startswith("data:image"):
                        try:
                            import base64, io
                            base64_data = url_str.split(",")[1]
                            image_bytes = base64.b64decode(base64_data)
                            image_query_obj = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        except Exception as e:
                            st.error(f"Không giải mã được chuỗi Base64 ảnh: {e}")
                    else:
                        image_query_obj = url_str

            with c_img2:
                if image_query_obj:
                    if isinstance(image_query_obj, Image.Image):
                        st.image(image_query_obj, caption="📷 Ảnh query (Đã nạp chuẩn RGB)", width=180)
                    else:
                        st.caption(f"🔗 URL: {image_query_obj}")
                else:
                    st.info("ℹ️ Hãy tải ảnh / nhấn Ctrl+V / dán URL để tìm bằng hình ảnh.")

            if "Hybrid" in query_input_mode:
                hybrid_alpha = st.slider("⚖️ Trọng số Ảnh vs Text (0.9 = Ưu tiên Ảnh, 0.1 = Ưu tiên Text):", min_value=0.1, max_value=0.9, value=0.5, step=0.1, key="basic_hybrid_alpha")

        if "Văn bản" in query_input_mode or "Hybrid" in query_input_mode or task == "Q&A":
            st.markdown("#### 🔍 **Nhập câu truy vấn văn bản (Mô tả cảnh hoặc Câu hỏi Q&A):**")
            search_query_1 = st.text_input("Query Scene 1", placeholder="🔍 Frame 1 / Câu mô tả 1 / Câu hỏi Q&A...", label_visibility="collapsed", key="basic_sq1")
            
            c_add1, c_add2 = st.columns(2)
            with c_add1:
                search_query_2 = st.text_input("Query Scene 2", placeholder="⏳ Frame 2 / Giai đoạn 2 (Bổ sung)...", label_visibility="collapsed", key="basic_sq2")
            with c_add2:
                search_query_3 = st.text_input("Query Scene 3", placeholder="⏳ Frame 3 / Giai đoạn 3 (Bổ sung)...", label_visibility="collapsed", key="basic_sq3")

            combined_queries = [q.strip() for q in [search_query_1, search_query_2, search_query_3] if q and q.strip()]
            search_query = " sau đó ".join(combined_queries) if combined_queries else ""

        opt_col1, opt_col2 = st.columns([1, 2])
        with opt_col1:
            lang_enable = st.checkbox("🌐 Tự động dịch Tiếng Việt", value=True, key="basic_lang_enable")
            auto_translate = lang_enable
            language = st.selectbox("Ngôn ngữ", ["Vietnamese", "English"], label_visibility="collapsed", key="basic_language")
        with opt_col2:
            selected_model = st.radio("Chọn Model", ["3-Stage Pipeline", "Qwen2-VL Q&A", "Full Fusion"], horizontal=True, label_visibility="collapsed", key="basic_model_choice")
        
        btn_search = st.button(f"🔍 Tìm kiếm ({task})", use_container_width=True, key="basic_btn_search")

        if task == "Q&A":
            if image_query_obj:
                with st.expander("🔮 **Hỏi trực tiếp Visual QA AI API trên ảnh đã Upload**", expanded=True):
                    if st.button("⚡ Gửi ảnh & Hỏi AI API (Gemini/OpenAI)", key="direct_vqa_api_btn", use_container_width=True):
                        if not qa_api_key or not qa_api_key.strip():
                            st.error("⚠️ Bạn chưa nhập API Key ở Sidebar bên trái!")
                        elif not search_query or not search_query.strip():
                            st.error("⚠️ Vui lòng nhập câu hỏi Q&A ở khung trên!")
                        else:
                            with st.spinner(f"Đang gửi ảnh đến {qa_provider}..."):
                                from qa_api import ask_vqa_api
                                ok_v, d_ans, s_ans = ask_vqa_api(
                                    image_input=image_query_obj,
                                    question_text=search_query,
                                    provider=api_config.get("provider", "gemini"),
                                    api_key=api_config.get("api_key", ""),
                                    model_name=api_config.get("model_name", "gemini-1.5-flash"),
                                    base_url=api_config.get("base_url", "https://api.openai.com/v1")
                                )
                                if ok_v:
                                    st.success(f"🎯 **AI Answer:** **`{s_ans}`**\n\n📌 *Chi tiết/Giải thích:* {d_ans}")
                                else:
                                    st.error(f"❌ Lỗi API ({qa_provider}): {d_ans}")

            with st.expander("⚡ **Nộp nhanh Q&A Text Answer trực tiếp cho BTC** (Không cần chọn frame)", expanded=False):
                quick_qa_text = st.text_input("Nhập câu trả lời ngắn (VD: 9):", key="quick_direct_qa_input")
                st.caption("📌 *Định dạng payload:* `[{\"answers\": [{\"text\": \"" + (quick_qa_text or "9") + "\"}]}]`")
                if st.button("🚀 Nộp câu trả lời ngay lập tức", key="quick_direct_qa_btn"):
                    if not quick_qa_text or not quick_qa_text.strip():
                        st.error("Vui lòng nhập đáp án văn bản!")
                    else:
                        with st.spinner("Đang gửi đáp án đến BTC Server..."):
                            ok_q, msg_q = submitter.submit_qa_answer(quick_qa_text)
                            if ok_q:
                                st.success(msg_q)
                            else:
                                st.error(msg_q)

else:
    left_col, mid_col, right_col = st.columns([1.5, 2.5, 2.5])
    
    with left_col:
        st.write("🧰 **Bảng biểu tượng (Icons)**")
        st.markdown("### ⏳ Objects & colors of the scene")
        obj_logic_1 = st.radio("Logic 1", ["AND", "OR"], horizontal=True, label_visibility="collapsed", key="adv_obj_logic_1")
        st.text_area("Obj Scene 1", placeholder="Kéo thả hoặc nhập vào đây...\nMax Obj: e.g.: 2 person 3 car 0 dog...", height=150, label_visibility="collapsed", key="adv_box1")
        
        st.markdown("### ⏳ Objects & color next scene")
        obj_logic_2 = st.radio("Logic 2", ["AND", "OR"], horizontal=True, label_visibility="collapsed", key="adv_obj_logic_2")
        st.text_area("Obj Scene 2", placeholder="Kéo thả hoặc nhập vào đây...\nMax Obj: e.g.: 2 person 3 car 0 dog...", height=150, label_visibility="collapsed", key="adv_box2")
        
        image_url = st.text_input("Paste image URL", key="adv_image_url")
        uploaded_image = st.file_uploader("Upload an image", key="adv_file_uploader")
        if uploaded_image:
            try:
                image_query_obj = Image.open(uploaded_image)
            except Exception:
                pass
        elif image_url and image_url.strip():
            image_query_obj = image_url.strip()

        evaluation_id = st.selectbox("EvaluationID", ["ERROR", "VALID"], key="adv_eval_id")

    with mid_col:
        search_query_1 = st.text_input("Search Scene 1", placeholder="🔍 Describe the scene you are looking for...", label_visibility="collapsed", key="adv_search_query1")
        selected_model = st.radio("Model 1", ["ClipVideo", "ClipLAION", "Aladin", "use all"], horizontal=True, label_visibility="collapsed", key="adv_model_choice1")
        btn_search = st.button("🔍 Search Scene 1", use_container_width=True, key="adv_btn_search1")
        
    with right_col:
        search_query_adv2 = st.text_input("Search Scene 2", placeholder="⏳ Describe the next scene (optional)...", label_visibility="collapsed", key="adv_search_query2")
        model_choice_adv2 = st.radio("Model 2", ["ClipVideo", "ClipLAION", "Aladin", "use all"], horizontal=True, label_visibility="collapsed", key="adv_model_choice2")

    combined_queries = [q.strip() for q in [search_query_1, search_query_adv2] if q and q.strip()]
    search_query = " sau đó ".join(combined_queries) if combined_queries else ""

st.markdown("---")

has_search_action = btn_search or search_query.strip() or (image_query_obj is not None)

if has_search_action:
    with st.spinner(f"Đang thực hiện tìm kiếm cho bài {task}..."):
        translated_query = search_query
        if auto_translate and search_query.strip():
            translated_query = translate_vi_to_en(search_query)
        
        # TỰ ĐỘNG XÁC ĐỊNH CHẾ ĐỘ TÌM KIẾM THEO ĐẦU VÀO THỰC TẾ (ẢNH / HYBRID / TEXT)
        if image_query_obj is not None and not search_query.strip():
            # 🖼️ NẾU CÓ ẢNH VÀ KHÔNG CÓ TEXT -> TÌM KIẾM BẰNG HÌNH ẢNH FAISS SOTA
            results = search_image(
                query=image_query_obj,
                model=model,
                index=index,
                metadata=metadata,
                top_k=top_k_select,
                search_mode="faiss"
            )
            for res in results:
                if not res.get("video_path"):
                    res["video_path"] = find_video_path(res.get("video_id", ""))
        elif image_query_obj is not None and search_query.strip():
            # ⚡ NẾU CÓ CẢ ẢNH VÀ TEXT -> TÌM KIẾM KẾT HỢP HYBRID (VECTOR FUSION)
            alpha_val = st.session_state.get("basic_hybrid_alpha", 0.5)
            results = search_hybrid_image_text(
                image_query=image_query_obj,
                text_query=search_query,
                model=model,
                index=index,
                metadata=metadata,
                text_db=text_db,
                top_k=top_k_select,
                auto_translate=auto_translate,
                alpha=alpha_val
            )
            for res in results:
                if not res.get("video_path"):
                    res["video_path"] = find_video_path(res.get("video_id", ""))
        elif task == "Q&A":
            # 🧠 CHỈ CÓ TEXT VÀ LÀ TASK Q&A -> Q&A SCENE LOCALIZATION
            results = search_qa_qwen2_vl(search_query, model=model, index=index, metadata=metadata, text_db=text_db, top_k=top_k_select, api_config=api_config)
            for res in results:
                if not res.get("video_path"):
                    res["video_path"] = find_video_path(res.get("video_id", ""))
        else:
            # 🔍 TÌM KIẾM VĂN BẢN THUẦN TÚY THEO ENGINE CHỌN (FAISS / ASR / OCR / YOLO x CLIP / FUSTAR / ALL)
            if "FAISS" in search_engine_mode:
                results = search_image(
                    search_query, model, index, metadata, 
                    top_k=top_k_select, auto_translate=auto_translate, search_mode="faiss"
                )
            elif "ASR" in search_engine_mode:
                results = search_image(
                    search_query, model, index, metadata, text_db=text_db, 
                    top_k=top_k_select, auto_translate=auto_translate, search_mode="asr"
                )
            elif "OCR" in search_engine_mode:
                results = search_image(
                    search_query, model, index, metadata, text_db=text_db, 
                    top_k=top_k_select, auto_translate=auto_translate, search_mode="ocr"
                )
            elif "YOLO x CLIP" in search_engine_mode:
                from search import yolo_clip_duocarry_search
                results = yolo_clip_duocarry_search(search_query, model, index, metadata, top_k=top_k_select, auto_translate=auto_translate)
            elif "Object" in search_engine_mode or ("YOLO" in search_engine_mode and "YOLO x CLIP" not in search_engine_mode):
                from search import search_by_objects
                results = search_by_objects(translated_query, metadata, top_k=top_k_select)
                if not results:
                    st.toast("⚠️ YOLO không tìm thấy vật thể! Tự động chuyển sang tìm bằng FAISS (AI Ngữ nghĩa)...", icon="🤖")
                    results = search_image(
                        search_query, model, index, metadata, 
                        top_k=top_k_select, auto_translate=auto_translate, search_mode="faiss"
                    )
            elif "Fustar" in search_engine_mode or (not is_advanced and len(combined_queries) > 1):
                from search import fustar_dp_temporal_search
                sub_queries, results = fustar_dp_temporal_search(
                    search_query, model, index, metadata, 
                    text_db=text_db, asr_index=asr_index, asr_metadata=asr_metadata, 
                    top_k=top_k_select, auto_translate=auto_translate
                )
            else:
                results = search_image(
                    search_query, model, index, metadata, 
                    text_db=text_db, asr_index=asr_index, asr_metadata=asr_metadata, 
                    top_k=top_k_select, auto_translate=auto_translate, search_mode="all"
                )
        
        # Strict L-Video Only Filter (Bắt buộc chỉ lấy video L*, loại bỏ video K*)
        if results:
            results = [r for r in results if str(r.get("video_id", "")).strip().upper().startswith("L")]
        
        if "custom_feedback_results" in st.session_state and st.session_state["custom_feedback_results"]:
            results = st.session_state["custom_feedback_results"]
            st.info("🔄 **Đang hiển thị kết quả Re-Rank theo Phản hồi Tương tác Người dùng (User Feedback Anchor)!**")

        if auto_translate and translated_query != search_query and search_query.strip():
            st.info(f"🌐 **Query gốc (Tiếng Việt):** `{search_query}` ➔ **Đã dịch (Tiếng Anh):** `{translated_query}`")
        
        if not is_advanced and len(combined_queries) > 1:
            st.success(f"🧩 **Đã kết hợp {len(combined_queries)} Khung Query:** " + " ➔ ".join([f"`{q}`" for q in combined_queries]))

        if task == "Q&A":
            st.subheader(f"🧠 Kết quả Q&A trực tiếp (Engine: {qa_provider}):")
            if results:
                top1_item = results[0]
                top1_ans = top1_item.get("short_answer") or extract_short_answer(top1_item.get("text_answer", ""), question_text=search_query)
                with st.expander("⚡ **Nộp nhanh Đáp án Top 1 tốt nhất cho BTC**", expanded=True):
                    quick_c1, quick_c2 = st.columns([3, 1])
                    with quick_c1:
                        st.info(f"💡 **Đáp án Top 1 tốt nhất (Frame `{top1_item.get('video_id')}`):** **`{top1_ans}`**")
                    with quick_c2:
                        if st.button("🚀 Nộp ngay Top 1", key="quick_submit_top1_btn", use_container_width=True):
                            with st.spinner("Đang nộp đáp án Top 1 đến BTC Server..."):
                                ok_top1, msg_top1 = submitter.submit_qa_answer(
                                    top1_ans, 
                                    video_id=top1_item.get("video_id"), 
                                    frame_idx=top1_item.get("frame_idx", 0), 
                                    timestamp=top1_item.get("timestamp", 0.0)
                                )
                                if ok_top1:
                                    st.success(msg_top1)
                                else:
                                    st.error(msg_top1)
        elif image_query_obj and "Hybrid" in str(st.session_state.get("main_query_mode", "")):
            st.markdown(f"### ⚡ Kết quả TÌM KIẾM HYBRID (Ảnh + Text Fusion) (Top {len(results)} Best Matches):")
        elif image_query_obj:
            st.markdown(f"### 🖼️ Kết quả TÌM KIẾM BẰNG HÌNH ẢNH (Image Query) (Top {len(results)} Best Matches):")
        elif "FAISS" in search_engine_mode:
            st.markdown(f"### ⚡ Kết quả CHỈ CHẠY FAISS VECTOR `CLIP-ViT-L-14` (Top {len(results)} Best Matches):")
        elif "ASR" in search_engine_mode:
            st.markdown(f"### 🎙️ Kết quả CHỈ CHẠY BÓC TÁCH GIỌNG NÓI ASR (Top {len(results)} Best Matches):")
        elif "OCR" in search_engine_mode:
            st.markdown(f"### 📝 Kết quả CHỈ CHẠY CHỮ MÀN HÌNH OCR (Top {len(results)} Best Matches):")
        elif "YOLO x CLIP" in search_engine_mode:
            st.markdown(f"### 🔥 Kết quả YOLO x CLIP (Top {len(results)} Best Matches):")
        elif "Object" in search_engine_mode:
            st.markdown(f"### 🔍 Kết quả CHỈ CHẠY OBJECT YOLO (Top {len(results)} Best Matches):")
        elif "Fustar" in search_engine_mode or (not is_advanced and len(combined_queries) > 1):
            st.markdown(f"### 🧩 Kết quả Fustar Dynamic Programming O(n*f) Alignment (Top {len(results)} Best Matches):")
        else:
            st.markdown(f"### 🌐 Kết quả Multimodal Full Fusion (Top {len(results)} Kết quả):")

        if not results:
            st.warning("Không tìm thấy kết quả phù hợp.")
        else:
            for idx, item in enumerate(results):
                with st.container():
                    c1, c2 = st.columns([1, 2])
                    with c1:
                        img_path = item.get("path")
                        if not img_path or not os.path.exists(img_path):
                            from search import find_frame_path, find_closest_keyframe
                            img_path = find_frame_path(item.get("video_id", ""), item.get("frame_idx", 0))
                            if not img_path or not os.path.exists(img_path):
                                kf_info = find_closest_keyframe(item.get("video_id", ""), item.get("timestamp", 0.0))
                                img_path = kf_info.get("path")
                        
                        if img_path and os.path.exists(img_path):
                            st.image(img_path, caption=f"Top {idx+1} | Video: {item.get('video_id')} | Frame: {item.get('frame_idx', 'N/A')}", use_container_width=True)
                        else:
                            st.info(f"🖼️ Keyframe `{item.get('video_id')}` ({item.get('timestamp', 0):.1f}s)")
                    
                    with c2:
                        video_id = item.get("video_id", "N/A")
                        timestamp = item.get("timestamp", 0.0)
                        score = item.get("score", 0.0)
                        source = str(item.get("source", "3-Stage Pipeline")).upper()
                        video_path = item.get("video_path")
                        frame_idx = item.get("frame_idx", 0)
                        
                        badge_color = "🟣" if "QWEN" in source or "Q&A" in source or "GEMINI" in source else ("🎙️" if "ASR" in source else "🟢")
                        st.markdown(f"### {badge_color} Video ID: **`{video_id}`** ({source})")
                        st.markdown(f"- **Mốc thời gian (Timestamp):** `{timestamp:.1f}s` (Frame: `{frame_idx}`)")
                        st.markdown(f"- **Điểm đánh giá (Final Score):** `{score:.4f}`")
                        
                        # HIỂN THỊ ĐÁP ÁN VQA (CHỈ GỌI API KHI NGƯỜI DÙNG BẤM NÚT TRÊN CARD NÀY)
                        if task == "Q&A":
                            vqa_key = f"vqa_ans_{video_id}_{frame_idx}_{idx}"
                            current_detailed_ans = st.session_state.get(vqa_key, item.get("text_answer", ""))
                            current_short_ans = item.get("short_answer", "")
                            
                            if current_detailed_ans:
                                if not current_short_ans:
                                    current_short_ans = extract_short_answer(current_detailed_ans, question_text=search_query)
                                st.success(f"🎯 **AI Answer (Đáp án Q&A Top {idx+1}):** **`{current_short_ans}`**\n\n📌 *Chi tiết/Giải thích:* {current_detailed_ans}")
                            else:
                                if st.button(f"🤖 Hỏi Gemini AI cho Video này (Top {idx+1})", key=f"ask_vqa_btn_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                    with st.spinner(f"🤖 Đang hỏi Visual QA AI cho video {video_id}..."):
                                        ans = ask_vqa_question(item, search_query, api_config=api_config)
                                        st.session_state[vqa_key] = ans
                                        st.rerun()
                        elif "caption" in item:
                            st.success(f"🤖 **Qwen2-VL Generated Caption:** \"{item['caption']}\"")
                        elif "text" in item and item["text"]:
                            st.info(f"📝 **Văn bản khớp ({source}):** \"{item['text']}\"")
                        
                        # 🔄 INTERACTIVE USER FEEDBACK RE-RANKING (TÁI XẾP HẠNG TƯƠNG TÁC NGƯỜI DÙNG)
                        if st.button(f"👍 Tìm các frame tương đồng với Top {idx+1} (User Feedback Re-rank)", key=f"fb_rerank_btn_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                            with st.spinner("🔄 Đang thực thi User Feedback Re-ranking trên FAISS..."):
                                from search import rerank_with_user_feedback
                                fb_results = rerank_with_user_feedback(item, search_query or image_query_obj, model, index, metadata, text_db=text_db, top_k=top_k_select)
                                if fb_results:
                                    st.session_state["custom_feedback_results"] = fb_results
                                    st.success("✅ Đã tái xếp hạng kết quả thành công theo phản hồi tương tác!")
                                    st.rerun()

                        # 🤖 INTERACTIVE VISUAL QA CHATBOT ENGINE (Multi-turn Conversation)
                        with st.expander(f"🤖 Chatbot VQA Tương Tác thời gian thực cho phân cảnh `{video_id}`", expanded=(task == "Q&A" and idx == 0)):
                            chat_history_key = f"chat_history_{video_id}_{frame_idx}_{idx}"
                            if chat_history_key not in st.session_state:
                                st.session_state[chat_history_key] = []

                            # Hiển thị lịch sử trò chuyện
                            for chat in st.session_state[chat_history_key]:
                                with st.chat_message("user"):
                                    st.write(chat["question"])
                                with st.chat_message("assistant"):
                                    st.write(chat["answer"])
                                    if chat.get("short_answer"):
                                        st.success(f"🎯 **Đáp án ngắn:** `{chat['short_answer']}`")

                            vqa_q = st.text_input("Đặt câu hỏi VQA cho phân cảnh này (hỗ trợ hỏi dồn):", placeholder="VD: Trong video có mấy người? Biển số xe là bao nhiêu?", key=f"vqa_q_{video_id}_{frame_idx}_{idx}")
                            if st.button("💬 Trả lời câu hỏi (Visual QA)", key=f"vqa_btn_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                if vqa_q and vqa_q.strip():
                                    with st.spinner("🤖 Đang hỏi Visual QA AI cho khung hình này..."):
                                        from extract_features import ask_vqa_question, extract_short_answer
                                        vqa_reply = ask_vqa_question(item, vqa_q, api_config=api_config)
                                        short_a = extract_short_answer(vqa_reply, question_text=vqa_q)
                                        st.session_state[chat_history_key].append({
                                            "question": vqa_q,
                                            "answer": vqa_reply,
                                            "short_answer": short_a
                                        })
                                        st.session_state[vqa_key] = vqa_reply
                                        st.rerun()

                        # ⏱️ ADVANCED TEMPORAL SEARCH: SURROUNDING SHOTS WINDOW [-10, +10]
                        with st.expander(f"⏱️ **Tìm kiếm Thời gian Nâng cao: Cửa sổ 10 Phân cảnh trước & sau (`{video_id}`)**", expanded=False):
                            from search import get_surrounding_shots_window
                            surrounding_shots = get_surrounding_shots_window(video_id, frame_idx, window_size=10)
                            if surrounding_shots:
                                st.caption("🔍 *Duyệt và chọn phân cảnh lân cận để giải quyết sự mơ hồ về trình tự thời gian (trước/sau):*")
                                shot_cols = st.columns(min(5, len(surrounding_shots)))
                                for s_i, s_shot in enumerate(surrounding_shots[:10]):
                                    col_idx = s_i % 5
                                    s_path = s_shot.get("path")
                                    s_ts = s_shot.get("timestamp", 0.0)
                                    s_off = s_shot.get("relative_offset", 0)
                                    lbl = "🎯 Frame chuẩn" if s_off == 0 else f"{s_off:+d} shot"
                                    with shot_cols[col_idx]:
                                        if s_path and os.path.exists(s_path):
                                            st.image(s_path, caption=f"{lbl} ({s_ts:.1f}s)", use_container_width=True)
                                        else:
                                            st.caption(f"Shot {lbl}: {s_ts:.1f}s")

                        # ⏱️ BỘ ĐIỀU CHỈNH: TIMESTAMP (GIÂY) & FRAME ID (TÍNH TỪ VIDEO_FPS_MAPPING.JSON)
                        exact_video_fps = get_video_fps(video_id, default_fps=25.0)

                        with st.expander(f"⚙️ **Hiệu chỉnh Timestamp & Frame ID (FPS video `{video_id}`: `{exact_video_fps}`)**", expanded=False):
                            c_ts, c_fps, c_fid = st.columns([2, 1, 2])
                            with c_ts:
                                adj_timestamp = st.number_input(
                                    "Timestamp (giây):", 
                                    value=float(timestamp), 
                                    step=0.5, 
                                    format="%.1f", 
                                    key=f"adj_ts_{video_id}_{frame_idx}_{idx}"
                                )
                            with c_fps:
                                current_fps = st.number_input(
                                    "FPS Video:", 
                                    value=float(exact_video_fps), 
                                    step=1.0, 
                                    format="%.1f", 
                                    key=f"fps_val_{video_id}_{frame_idx}_{idx}"
                                )
                            with c_fid:
                                default_fid_val = int(frame_idx) if (frame_idx > 0 and abs(adj_timestamp - timestamp) < 0.01) else calculate_frame_id(video_id, adj_timestamp, default_fps=current_fps)
                                adj_frame_idx = st.number_input(
                                    "Frame ID (int(Timestamp × FPS)):", 
                                    value=int(default_fid_val), 
                                    step=1, 
                                    key=f"adj_fid_{video_id}_{frame_idx}_{idx}"
                                )

                        is_adjusted = abs(adj_timestamp - timestamp) > 0.01 or adj_frame_idx != frame_idx
                        if is_adjusted:
                            st.info(f"⏱️ **Đã hiệu chỉnh mốc nộp:** Timestamp `{adj_timestamp:.1f}s` × FPS `{current_fps:.1f}` $\\rightarrow$ Frame ID: `{adj_frame_idx}`")

                        # GIAO DIỆN NỘP CÂU TRẢ LỜI VĂN BẢN (Q&A TASK)
                        if task == "Q&A":
                            st.markdown("#### 💬 **Đáp án Q&A (Visual Text Answer):**")
                            initial_val = current_short_ans
                            qa_input_val = st.text_input(
                                "Nhập đáp án text chuẩn để nộp BTC (VD: 9 hoặc Tỉnh Khánh Hòa):", 
                                value=initial_val, 
                                key=f"qa_custom_input_{video_id}_{frame_idx}_{idx}"
                            )
                            
                            c_qa1, c_qa2 = st.columns(2)
                            with c_qa1:
                                target_q_id_qa = st.session_state.get("active_query_id", "query-p1-15-qa")
                                if st.button(f"➕ Thêm vào Giỏ Q&A (`{target_q_id_qa}.csv`)", key=f"add_qa_cart_direct_{video_id}_{frame_idx}_{idx}", use_container_width=True, type="primary"):
                                    if target_q_id_qa not in st.session_state.submission_cart:
                                        st.session_state.submission_cart[target_q_id_qa] = {"type": "qa", "rows": []}
                                    formatted_row = sm.format_qa_row(video_id, adj_frame_idx, qa_input_val)
                                    st.session_state.submission_cart[target_q_id_qa]["rows"].append(formatted_row)
                                    st.success(f"✅ Đã thêm Q&A vào `{target_q_id_qa}.csv`: `{formatted_row}`")

                            with c_qa2:
                                sub_btn_label = f"🚀 Nộp Live API DRES (Frame: {adj_frame_idx})"
                                if st.button(sub_btn_label, key=f"qa_sub_btn_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                    with st.spinner("Đang gửi đáp án Q&A đến BTC Server..."):
                                        ok_sub, msg_sub = submitter.submit_qa_answer(
                                            text_answer=qa_input_val,
                                            video_id=video_id,
                                            frame_idx=adj_frame_idx,
                                            timestamp=adj_timestamp
                                        )
                                        if ok_sub:
                                            st.success(msg_sub)
                                        else:
                                            st.error(msg_sub)
                        else:
                            # Nút Nộp Bài API KIS / AVS
                            btn_key = f"submit_btn_{video_id}_{frame_idx}_{idx}"
                            sub_btn_label = f"🚀 Nộp kết quả Top {idx+1} (Mốc chỉnh: {adj_timestamp:.1f}s) cho BTC" if is_adjusted else f"🚀 Nộp kết quả KIS/AVS Top {idx+1} cho BTC"
                            if st.button(sub_btn_label, key=btn_key, use_container_width=True):
                                with st.spinner("Đang gửi kết quả đến BTC Server..."):
                                    ok_sub, msg_sub = submitter.submit_item(
                                        video_id=video_id,
                                        frame_idx=adj_frame_idx,
                                        timestamp=adj_timestamp
                                    )
                                    if ok_sub:
                                        st.success(msg_sub)
                                    else:
                                        st.error(msg_sub)

                        # THÊM VÀO GIỎ NỘP BÀI OFFLINE (SUBMISSION.ZIP CHUẨN AIC 2026)
                        with st.expander(f"📦 **Thêm vào Giỏ Nộp Bài Offline (submission.zip)**", expanded=False):
                            target_q_id = st.text_input("Mã câu hỏi (Target Query ID):", value=st.session_state.get("active_query_id", "query-p1-1-kis"), key=f"target_qid_{video_id}_{frame_idx}_{idx}")
                            q_type_guess = sm.parse_query_filename(target_q_id)[1]
                            
                            if q_type_guess == "qa":
                                qa_ans_input = st.text_input("Đáp án Text Q&A (Max 100 ký tự):", value=current_short_ans or "", key=f"cart_qa_ans_{video_id}_{frame_idx}_{idx}")
                                if st.button("➕ Thêm vào Giỏ Q&A CSV", key=f"add_qa_cart_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                    if target_q_id not in st.session_state.submission_cart:
                                        st.session_state.submission_cart[target_q_id] = {"type": "qa", "rows": []}
                                    formatted_row = sm.format_qa_row(video_id, adj_frame_idx, qa_ans_input)
                                    st.session_state.submission_cart[target_q_id]["rows"].append(formatted_row)
                                    st.success(f"✅ Đã thêm Q&A vào `{target_q_id}.csv`: `{formatted_row}`")
                            elif q_type_guess == "trake":
                                st.markdown("⏱️ **Thiết lập chuỗi Event Frames cho TRAKE:**")
                                c_e1, c_e2, c_e3, c_e4 = st.columns(4)
                                with c_e1:
                                    f1 = st.number_input("Frame E1:", value=max(0, adj_frame_idx - 50), step=1, key=f"f1_{video_id}_{frame_idx}_{idx}")
                                with c_e2:
                                    f2 = st.number_input("Frame E2:", value=max(0, adj_frame_idx - 25), step=1, key=f"f2_{video_id}_{frame_idx}_{idx}")
                                with c_e3:
                                    f3 = st.number_input("Frame E3:", value=adj_frame_idx, step=1, key=f"f3_{video_id}_{frame_idx}_{idx}")
                                with c_e4:
                                    f4 = st.number_input("Frame E4:", value=adj_frame_idx + 25, step=1, key=f"f4_{video_id}_{frame_idx}_{idx}")
                                    
                                if st.button("➕ Thêm chuỗi TRAKE vào Giỏ CSV", key=f"add_trake_cart_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                    if target_q_id not in st.session_state.submission_cart:
                                        st.session_state.submission_cart[target_q_id] = {"type": "trake", "rows": []}
                                    formatted_row = sm.format_trake_row(video_id, [f1, f2, f3, f4])
                                    st.session_state.submission_cart[target_q_id]["rows"].append(formatted_row)
                                    st.success(f"✅ Đã thêm TRAKE vào `{target_q_id}.csv`: `{formatted_row}`")
                            else:
                                if st.button("➕ Thêm KIS Frame vào Giỏ CSV", key=f"add_kis_cart_{video_id}_{frame_idx}_{idx}", use_container_width=True):
                                    if target_q_id not in st.session_state.submission_cart:
                                        st.session_state.submission_cart[target_q_id] = {"type": "kis", "rows": []}
                                    formatted_row = sm.format_kis_row(video_id, adj_frame_idx)
                                    st.session_state.submission_cart[target_q_id]["rows"].append(formatted_row)
                                    st.success(f"✅ Đã thêm KIS vào `{target_q_id}.csv`: `{formatted_row}`")

                        if video_path and os.path.exists(video_path):
                            st.caption(f"🎬 **Video tự động đồng bộ mốc chỉnh:** `{adj_timestamp:.1f}s` (Phát từ `{max(0.0, float(adj_timestamp) - 1.0):.1f}s`)")
                            st.video(
                                video_path, 
                                start_time=max(0, int(adj_timestamp) - 1)
                            )
                        else:
                            st.caption("ℹ️ Video gốc chưa tải về kho lưu trữ cục bộ.")
                    
                    st.divider()

with main_tab2:
    st.header("📑 Nạp & Quản lý Bộ Đề Thi BTC (AIC 2026 Batch Query)")
    st.caption("Tải lên các file đề thi `.txt` hoặc `.csv` từ BTC (Ví dụ: `query-p1-1-kis.txt`, `query-p1-15-qa.txt`, `query-p1-4-trake.txt`,...):")

    c_up1, c_up2 = st.columns([2, 1])
    with c_up1:
        uploaded_txts = st.file_uploader(
            "📁 Tải lên nhiều file đề thi từ BTC:", 
            type=["txt", "csv"], 
            accept_multiple_files=True, 
            key="btc_query_files_uploader"
        )
        if uploaded_txts:
            for f in uploaded_txts:
                q_id, q_type = sm.parse_query_filename(f.name)
                q_text = f.read().decode("utf-8", errors="ignore").strip()
                st.session_state.batch_queries[q_id] = {
                    "id": q_id,
                    "type": q_type,
                    "text": q_text,
                    "events": sm.parse_trake_events(q_text) if q_type == "trake" else []
                }
            st.success(f"✅ Đã nạp thành công {len(uploaded_txts)} câu hỏi từ BTC!")

    with c_up2:
        pasted_raw = st.text_area(
            "Hoặc dán nội dung văn bản đề thi ở đây:", 
            placeholder="Mã: query-p1-1-kis\nNội dung: Đây là phần giới thiệu...", 
            height=130
        )
        if st.button("📥 Phân tích câu hỏi dán", use_container_width=True):
            if pasted_raw and pasted_raw.strip():
                lines = pasted_raw.strip().splitlines()
                first_line = lines[0].strip()
                q_id, q_type = sm.parse_query_filename(first_line)
                q_text = "\n".join(lines[1:]).strip() if len(lines) > 1 else first_line
                st.session_state.batch_queries[q_id] = {
                    "id": q_id,
                    "type": q_type,
                    "text": q_text,
                    "events": sm.parse_trake_events(q_text) if q_type == "trake" else []
                }
                st.success(f"✅ Đã nạp câu hỏi: `{q_id}` ({q_type.upper()})")

    st.markdown("---")
    if st.session_state.batch_queries:
        st.subheader(f"📊 Danh sách Đề Thi BTC đã nạp ({len(st.session_state.batch_queries)} câu hỏi):")
        q_rows = []
        for q_id, q_info in st.session_state.batch_queries.items():
            saved_count = len(st.session_state.submission_cart.get(q_id, {}).get("rows", []))
            q_rows.append({
                "Mã Câu Hỏi": q_id,
                "Loại Truy Vấn": q_info["type"].upper(),
                "Số Dòng Trong Giỏ": f"{saved_count} / 100 dòng",
                "Nội dung": q_info["text"][:100] + "..." if len(q_info["text"]) > 100 else q_info["text"]
            })
        st.dataframe(q_rows, use_container_width=True)

        sel_q = st.selectbox("🎯 Chọn câu hỏi để giải quyết:", list(st.session_state.batch_queries.keys()), key="select_batch_q_sb")
        if st.button("🚀 Nạp câu hỏi này vào Thanh Tìm Kiếm", use_container_width=True, type="primary"):
            q_info = st.session_state.batch_queries[sel_q]
            st.session_state.active_query_id = sel_q
            st.session_state["pending_task_change"] = "Q&A" if q_info["type"] == "qa" else "KIS"
            st.success(f"✅ Đã nạp câu hỏi `{sel_q}`! Hãy chuyển sang Tab **🔍 Tìm kiếm & Tra cứu** để thực hiện tìm kiếm.")
            st.rerun()

with main_tab3:
    st.header("📦 Giỏ Nộp Bài & Tạo File submission.zip")
    st.caption("Tổng hợp và xuất tất cả các kết quả dự đoán của từng câu hỏi thành cấu trúc file ZIP nộp chuẩn BTC AIC 2026")

    if not st.session_state.submission_cart:
        st.info("ℹ️ Giỏ nộp bài đang rỗng. Vui lòng bấm '➕ Thêm vào Giỏ' tại các thẻ kết quả tìm kiếm.")
    else:
        st.subheader(f"📋 Danh sách các file CSV sẽ xuất ({len(st.session_state.submission_cart)} câu hỏi):")
        for q_id, q_data in list(st.session_state.submission_cart.items()):
            q_type = q_data.get("type", "kis")
            rows = q_data.get("rows", [])
            with st.expander(f"📄 File `submission/{q_id}.csv` ({len(rows)} dòng - Loại {q_type.upper()})", expanded=True):
                st.dataframe(rows, use_container_width=True)
                c_btn1, c_btn2 = st.columns([1, 4])
                with c_btn1:
                    if st.button(f"🗑️ Xóa `{q_id}`", key=f"del_cart_{q_id}"):
                        del st.session_state.submission_cart[q_id]
                        st.rerun()

        st.markdown("---")
        if st.button("🚀 TẠO FILE NỘP BÀI CHUẨN BTC (submission.zip)", use_container_width=True, type="primary"):
            zip_bytes = sm.build_submission_zip(st.session_state.submission_cart)
            st.session_state["generated_zip_bytes"] = zip_bytes
            st.success("✅ Đã tạo thành công file `submission.zip` chứa thư mục `submission/`!")

        if "generated_zip_bytes" in st.session_state:
            st.download_button(
                label="⬇️ TẢI FILE submission.zip VỀ MÁY ĐỂ NỘP CHO BTC",
                data=st.session_state["generated_zip_bytes"],
                file_name="submission.zip",
                mime="application/zip",
                use_container_width=True
            )

    st.markdown("---")
    st.header("🛡️ AIC 2026 Submission Validator Checklist")
    st.caption("Tự động kiểm tra file nộp bài theo đúng 10 tiêu chí công bố trong Thể lệ AIC 2026:")
    check_file = st.file_uploader("Tải file .zip nộp bài để kiểm tra:", type=["zip", "csv"], key="check_zip_uploader")
    if check_file:
        res = sm.validate_submission_zip(check_file)
        if res["valid"]:
            st.success("🎉 FILE NỘP ĐẠT CHUẨN 100% BTC AIC 2026!")
        else:
            st.error("🔴 FILE NỘP KHÔNG ĐẠT CHUẨN! VUI LÒNG SỬA CÁC LỖI DƯỚI ĐÂY:")

        for pc in res.get("passed_checks", []):
            st.write(pc)
        for err in res.get("errors", []):
            st.error(err)
        for warn in res.get("warnings", []):
            st.warning(warn)