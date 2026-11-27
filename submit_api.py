from __future__ import annotations

import requests
import logging

logger = logging.getLogger(__name__)

DEFAULT_EVALUATION_ID = "21a595aa-3ec0-4296-bcfb-68bf883bc7e3"

class AICSubmitter:
    """
    Quản lý luồng tự động nộp bài API 3 bước cho AIC HCM / DRES Server:
    1. POST /login -> lấy sessionId
    2. GET /evaluation/list -> lấy active evaluationID
    3. POST /submit/{evaluationID}?session={sessionID} -> gửi kết quả nộp bài
    """
    def __init__(self, base_url="http://192.168.28.151:5000", default_eval_id=DEFAULT_EVALUATION_ID):
        self.base_url = base_url.rstrip('/')
        self.session_id = None
        self.evaluation_id = default_eval_id
        self.evaluation_name = "Default Active Contest"

    def set_base_url(self, base_url: str):
        self.base_url = base_url.rstrip('/')

    def set_evaluation_id(self, eval_id: str):
        if eval_id and eval_id.strip():
            self.evaluation_id = eval_id.strip()

    def login(self, username: str, password: str):
        """Bước 1: Lấy sessionId"""
        urls = [
            f"{self.base_url}/login",
            f"{self.base_url}/api/v2/login"
        ]
        payload = {"username": username, "password": password}
        
        last_err = ""
        for url in urls:
            try:
                res = requests.post(url, json=payload, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    self.session_id = data.get("sessionId") or data.get("session") or data.get("token") or data.get("id")
                    if self.session_id:
                        return True, self.session_id, f"Đăng nhập thành công! SessionID: {self.session_id[:10]}..."
                    else:
                        return False, None, f"Phản hồi không chứa sessionId: {data}"
                else:
                    last_err = f"HTTP {res.status_code}: {res.text}"
            except Exception as e:
                last_err = str(e)
                
        return False, None, f"Không thể đăng nhập API: {last_err}"

    def get_active_evaluation(self):
        """Bước 2: Lấy evaluationID có trạng thái ACTIVE từ Server"""
        urls = [
            f"{self.base_url}/evaluation/list",
            f"{self.base_url}/client/evaluation/list",
            f"{self.base_url}/api/v2/client/evaluation/list"
        ]
        headers = {}
        if self.session_id:
            headers["Authorization"] = f"Bearer {self.session_id}"

        last_err = ""
        for url in urls:
            try:
                res = requests.get(url, headers=headers, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    evals = data if isinstance(data, list) else data.get("evaluations", data.get("list", [data]))
                    
                    for item in evals:
                        if isinstance(item, dict):
                            status = str(item.get("status", item.get("state", ""))).upper()
                            if status in ["ACTIVE", "RUNNING"] or len(evals) == 1:
                                self.evaluation_id = item.get("id") or item.get("evaluationId")
                                self.evaluation_name = item.get("name") or item.get("label", "Active Evaluation")
                                return True, self.evaluation_id, f"Đã chọn đợt thi ACTIVE: '{self.evaluation_name}' (ID: {self.evaluation_id})"
                    
                    if evals and isinstance(evals[0], dict):
                        self.evaluation_id = evals[0].get("id")
                        self.evaluation_name = evals[0].get("name", "Evaluation")
                        return True, self.evaluation_id, f"Chọn mặc định đợt thi: '{self.evaluation_name}' (ID: {self.evaluation_id})"
                else:
                    last_err = f"HTTP {res.status_code}: {res.text}"
            except Exception as e:
                last_err = str(e)

        # Fallback to current evaluation_id if set
        if self.evaluation_id:
            return True, self.evaluation_id, f"Sử dụng Evaluation ID thủ công: '{self.evaluation_id}'"

        return False, None, f"Không lấy được danh sách Evaluation từ Server: {last_err}"

    def submit_qa_answer(self, text_answer: str, video_id: str = None, frame_idx: int = 0, timestamp: float = 0.0):
        """
        Nộp câu trả lời bài thi Q&A dạng văn bản (Text Answer) cho DRES BTC Server theo chuẩn DRES v2 ApiClientSubmission Object:
        {"answerSets": [{"answers": [{"text": "Togo, Bờ Biển Ngà,Burkina Faso", "item": "L21_V001", "frame": 125}]}]}
        """
        if not self.session_id:
            return False, "⚠️ Bạn chưa đăng nhập API (Thiếu Session ID)."
        if not self.evaluation_id:
            return False, "⚠️ Chưa lấy được Evaluation ID đang ACTIVE."

        if not text_answer or not str(text_answer).strip():
            return False, "⚠️ Câu trả lời Text Answer không được để trống!"

        clean_text = str(text_answer).strip()
        clean_vid = str(video_id or "").strip()
        clean_fid = int(frame_idx or 0)
        time_ms = int(timestamp * 1000)

        endpoints = [
            f"{self.base_url}/api/v2/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/api/v2/submit?session={self.session_id}",
            f"{self.base_url}/api/v1/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/api/v1/submit?session={self.session_id}",
            f"{self.base_url}/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/submit?session={self.session_id}"
        ]

        ans_obj = {"text": clean_text}
        if clean_vid:
            ans_obj["item"] = clean_vid
            ans_obj["mediaItemName"] = clean_vid
        if clean_fid > 0:
            ans_obj["frame"] = clean_fid
        if time_ms > 0:
            ans_obj["start"] = time_ms
            ans_obj["end"] = time_ms

        payload_v2_full = {
            "answerSets": [
                {
                    "answers": [ans_obj]
                }
            ]
        }

        payload_v2_text_only = {
            "answerSets": [
                {
                    "answers": [
                        {
                            "text": clean_text
                        }
                    ]
                }
            ]
        }

        payload_v1_legacy = {
            "text": clean_text,
            "item": clean_vid,
            "frame": clean_fid
        }

        payloads = [payload_v2_full, payload_v2_text_only, payload_v1_legacy]

        last_err = ""
        for endpoint in endpoints:
            for payload in payloads:
                try:
                    res = requests.post(endpoint, json=payload, timeout=5)
                    if res.status_code == 200:
                        try:
                            res_json = res.json()
                            status_val = res_json.get("submission", res_json.get("status", "SUCCESS"))
                            msg = res_json.get("description", f"Trạng thái: {status_val}")
                        except Exception:
                            msg = res.text
                        return True, f"✅ Nộp Q&A thành công cho BTC! (Đáp án: '{clean_text}') | Phản hồi BTC: {msg}"
                    else:
                        last_err = f"HTTP {res.status_code}: {res.text}"
                except Exception as e:
                    last_err = str(e)

        return False, f"❌ Lỗi nộp bài Q&A: {last_err}"

    def submit_item(self, video_id: str, frame_idx: int = 0, timestamp: float = 0.0, text_answer: str = None, is_qa: bool = False):
        """
        Gửi kết quả nộp bài POST đến DRES API Server.
        Hỗ trợ chuẩn xác DRES v2 ApiClientSubmission (answerSets Schema).
        """
        if is_qa and text_answer:
            return self.submit_qa_answer(text_answer, video_id=video_id, frame_idx=frame_idx, timestamp=timestamp)

        if not self.session_id:
            return False, "⚠️ Bạn chưa đăng nhập API (Thiếu Session ID)."
        if not self.evaluation_id:
            return False, "⚠️ Chưa lấy được Evaluation ID đang ACTIVE."

        time_ms = int(timestamp * 1000)
        clean_vid = str(video_id or "").strip()
        clean_fid = int(frame_idx or 0)
        clean_text = str(text_answer or "").strip() if text_answer else None

        endpoints = [
            f"{self.base_url}/api/v2/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/api/v2/submit?session={self.session_id}",
            f"{self.base_url}/api/v1/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/api/v1/submit?session={self.session_id}",
            f"{self.base_url}/submit/{self.evaluation_id}?session={self.session_id}",
            f"{self.base_url}/submit?session={self.session_id}"
        ]

        ans_dict = {}
        if clean_vid:
            ans_dict["item"] = clean_vid
            ans_dict["mediaItemName"] = clean_vid
        if clean_fid > 0:
            ans_dict["frame"] = clean_fid
        if time_ms > 0:
            ans_dict["start"] = time_ms
            ans_dict["end"] = time_ms
        if clean_text:
            ans_dict["text"] = clean_text

        payload_v2_standard = {
            "answerSets": [
                {
                    "answers": [ans_dict]
                }
            ]
        }

        payload_v1_flat = {
            "item": clean_vid,
            "mediaItemName": clean_vid,
            "frame": clean_fid,
            "time": time_ms
        }
        if clean_text:
            payload_v1_flat["text"] = clean_text

        payloads = [payload_v2_standard, payload_v1_flat]

        last_err = ""
        for endpoint in endpoints:
            for payload in payloads:
                try:
                    res = requests.post(endpoint, json=payload, timeout=5)
                    if res.status_code == 200:
                        try:
                            res_json = res.json()
                            status_val = res_json.get("submission", res_json.get("status", "SUCCESS"))
                            msg = res_json.get("description", f"Trạng thái: {status_val}")
                        except Exception:
                            msg = res.text
                        return True, f"✅ Nộp bài thành công cho BTC! (Item: {clean_vid}, Frame: {clean_fid}) | Phản hồi BTC: {msg}"
                    else:
                        last_err = f"HTTP {res.status_code}: {res.text}"
                except Exception as e:
                    last_err = str(e)

        return False, f"❌ Lỗi nộp bài: {last_err}"
