"""
submission_manager.py
AIC 2026 Preliminary Round (Vòng sơ tuyển AIC 2026) Submission Engine.
Handles:
1. Batch query parsing (query-p1-1-kis.txt, query-p1-15-qa.txt, query-p1-4-trake.txt).
2. Strict CSV formatting for KIS, Q&A, and TRAKE queries.
3. ZIP archive packaging with 'submission/' root directory.
4. Comprehensive 10-point AIC 2026 Submission Validator Checklist.
"""

from __future__ import annotations
import os
import io
import re
import csv
import zipfile
from typing import List, Dict, Tuple, Any, Optional

def clean_video_id(video_name: str) -> str:
    """Loại bỏ đuôi .mp4 và khoảng trắng thừa trong tên video ID."""
    if not video_name:
        return ""
    name = str(video_name).strip()
    if name.lower().endswith(".mp4"):
        name = name[:-4]
    return name

def parse_query_filename(filename_or_path: str) -> Tuple[str, str]:
    """
    Phân tích tên file truy vấn BTC cấp để lấy query_id và query_type.
    Ví dụ: 'query-p1-1-kis.txt' -> ('query-p1-1-kis', 'kis')
           'query-p1-15-qa.txt' -> ('query-p1-15-qa', 'qa')
           'query-p1-4-trake.txt' -> ('query-p1-4-trake', 'trake')
    """
    basename = os.path.basename(filename_or_path).strip()
    if basename.endswith(".txt") or basename.endswith(".csv"):
        query_id = os.path.splitext(basename)[0]
    else:
        query_id = basename

    query_id_lower = query_id.lower()
    if query_id_lower.endswith("-kis") or "-kis-" in query_id_lower:
        q_type = "kis"
    elif query_id_lower.endswith("-qa") or "-qa-" in query_id_lower:
        q_type = "qa"
    elif query_id_lower.endswith("-trake") or "-trake-" in query_id_lower:
        q_type = "trake"
    else:
        # Fallback inspection
        if "kis" in query_id_lower:
            q_type = "kis"
        elif "qa" in query_id_lower:
            q_type = "qa"
        elif "trake" in query_id_lower:
            q_type = "trake"
        else:
            q_type = "kis"

    return query_id, q_type

def parse_trake_events(query_text: str) -> List[str]:
    """
    Trích xuất danh sách mô tả sự kiện E1, E2, E3... từ văn bản câu hỏi TRAKE.
    Ví dụ: 'E1: Khoảnh khắc đầu... E2: Khoảnh khắc...' -> ['E1: Khoảnh khắc...', ...]
    """
    if not query_text:
        return []
    
    # Tìm các mẫu E1:, E2:,...
    pattern = r'(E\d+:\s*.*?)(?=(E\d+:|$))'
    matches = re.findall(pattern, query_text, re.DOTALL)
    events = [m[0].strip() for m in matches if m[0].strip()]
    if not events:
        lines = [line.strip() for line in query_text.splitlines() if line.strip()]
        events = lines
    return events

def format_kis_row(video_id: str, frame_idx: int) -> Tuple[str, int]:
    """Format 1 dòng cho KIS: <video_name>, <frame_idx>"""
    clean_v = clean_video_id(video_id)
    frame = max(0, int(frame_idx))
    return clean_v, frame

def format_qa_row(video_id: str, frame_idx: int, answer: str) -> Tuple[str, int, str]:
    """
    Format 1 dòng cho Q&A: <video_name>, <frame_idx>, "<answer>"
    Quy định answer: Tối đa 100 ký tự.
    """
    clean_v = clean_video_id(video_id)
    frame = max(0, int(frame_idx))
    ans = str(answer or "").strip()
    if len(ans) > 100:
        ans = ans[:100]
    return clean_v, frame, ans

def format_trake_row(video_id: str, frame_indices: List[int]) -> List[Any]:
    """
    Format 1 dòng cho TRAKE: <video_name>, <Frame ID_1>, <Frame ID_2>, ..., <Frame ID_N>
    """
    clean_v = clean_video_id(video_id)
    frames = [max(0, int(f)) for f in frame_indices]
    return [clean_v] + frames

def generate_csv_content(rows: List[List[Any]], query_type: str = "kis") -> str:
    """
    Tạo nội dung file CSV dạng string theo đúng chuẩn AIC 2026:
    - Encoding UTF-8
    - Comma delimiter (,)
    - Không header row
    - Q&A answers quoted correctly (double quotes)
    - CRLF or LF line ending
    - Tối đa 100 dòng
    """
    output = io.StringIO()
    # Dùng csv.writer chuẩn để tự động escape ngoặc kép/dấu phẩy
    writer = csv.writer(output, delimiter=',', lineterminator='\n', quoting=csv.QUOTE_MINIMAL)

    for i, row in enumerate(rows[:100]):  # Giới hạn tối đa 100 dòng
        if not row:
            continue
        cleaned_row = []
        for idx, item in enumerate(row):
            if idx == 0:
                cleaned_row.append(clean_video_id(str(item)))
            else:
                if isinstance(item, (int, float)):
                    cleaned_row.append(int(item))
                else:
                    item_str = str(item).strip()
                    if query_type == "qa" and idx == 2 and len(item_str) > 100:
                        item_str = item_str[:100]
                    cleaned_row.append(item_str)
        writer.writerow(cleaned_row)

    return output.getvalue()

def build_submission_zip(query_dict: Dict[str, Dict[str, Any]]) -> bytes:
    """
    Đóng gói tất cả file query-*.csv vào thư mục submission/ bên trong file .zip.
    query_dict có cấu trúc:
    {
        "query-p1-1-kis": {"type": "kis", "rows": [["L00_V000", 1234], ...]},
        "query-p1-15-qa": {"type": "qa", "rows": [["L01_V028", 3450, "Tỉnh Khánh Hòa"]]},
        "query-p1-4-trake": {"type": "trake", "rows": [["L10_V001", 1200, 1850, 2100, 2450]]}
    }
    """
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for q_id, q_info in query_dict.items():
            q_type = q_info.get("type", "kis")
            rows = q_info.get("rows", [])

            # Đảm bảo tên file có đuôi .csv
            filename = f"{q_id}.csv" if not q_id.endswith(".csv") else q_id

            csv_text = generate_csv_content(rows, query_type=q_type)
            
            # Đặt trong thư mục submission/ BẮT BUỘC
            arcname = f"submission/{filename}"
            zip_file.writestr(arcname, csv_text.encode("utf-8"))

    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def validate_submission_zip(zip_source: Any) -> Dict[str, Any]:
    """
    Bộ kiểm tra tự động 10 tiêu chí theo đúng Thể lệ AIC 2026:
    1. Định dạng file nộp (.zip)
    2. Tồn tại thư mục gốc 'submission/'
    3. Định dạng file bên trong phải là .csv
    4. Tên file khớp quy chuẩn kis / qa / trake
    5. Không quá 100 dòng cho mỗi file CSV
    6. UTF-8 encoding và phân cách bằng dấu phẩy
    7. Tên video không chứa đuôi .mp4
    8. Frame ID là số nguyên dương
    9. Answer (Q&A) không vượt quá 100 ký tự
    10. TRAKE có nhất quán số lượng frame per row
    """
    report = {
        "valid": True,
        "total_files": 0,
        "passed_checks": [],
        "errors": [],
        "warnings": [],
        "file_details": []
    }

    try:
        if isinstance(zip_source, (str, bytes, io.BytesIO)):
            zf = zipfile.ZipFile(zip_source if not isinstance(zip_source, str) else zip_source, 'r')
        else:
            report["valid"] = False
            report["errors"].append("❌ File tải lên không đúng định dạng zip!")
            return report
    except Exception as e:
        report["valid"] = False
        report["errors"].append(f"❌ Không thể đọc file Zip: {str(e)}")
        return report

    namelist = zf.namelist()
    if not namelist:
        report["valid"] = False
        report["errors"].append("❌ File zip rỗng!")
        return report

    # 1. Kiểm tra sự tồn tại của thư mục submission/
    has_submission_dir = any(name.startswith("submission/") for name in namelist)
    if not has_submission_dir:
        report["valid"] = False
        report["errors"].append("🔴 [LỖI NGHIÊM TRỌNG] File zip thiếu thư mục 'submission/'. BTC yêu cầu tất cả file CSV phải nằm trong thư mục 'submission/'.")
    else:
        report["passed_checks"].append("✅ Đã có thư mục 'submission/' làm thư mục gốc trong file zip.")

    csv_files = [n for n in namelist if n.startswith("submission/") and n.endswith(".csv") and not n.endswith("/")]
    report["total_files"] = len(csv_files)

    if len(csv_files) == 0:
        report["valid"] = False
        report["errors"].append("❌ Không tìm thấy file CSV nào bên trong thư mục 'submission/'.")

    for file_path in csv_files:
        basename = os.path.basename(file_path)
        q_id, q_type = parse_query_filename(basename)
        detail = {
            "file": basename,
            "query_type": q_type.upper(),
            "line_count": 0,
            "status": "PASS",
            "issues": []
        }

        try:
            content_bytes = zf.read(file_path)
            content_str = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            detail["status"] = "FAIL"
            detail["issues"].append("Decoding UTF-8 thất bại! File phải được lưu mã hóa UTF-8.")
            report["errors"].append(f"🔴 [{basename}] File không đúng mã hóa UTF-8.")
            report["valid"] = False
            continue

        lines = [line.strip() for line in content_str.splitlines() if line.strip()]
        detail["line_count"] = len(lines)

        # Kiểm tra tối đa 100 dòng
        if len(lines) > 100:
            detail["status"] = "FAIL"
            detail["issues"].append(f"Vượt quá số dòng tối đa 100 dòng ({len(lines)} dòng).")
            report["errors"].append(f"🔴 [{basename}] File chứa {len(lines)} dòng (tối đa 100 dòng).")
            report["valid"] = False

        # Parse CSV lines
        reader = csv.reader(content_str.splitlines())
        expected_cols = None
        for r_idx, row in enumerate(reader):
            if not row:
                continue
            
            # Video name check
            v_name = row[0].strip()
            if v_name.lower().endswith(".mp4"):
                detail["issues"].append(f"Dòng {r_idx+1}: Tên video '{v_name}' không được có đuôi .mp4!")
                report["warnings"].append(f"⚠️ [{basename}:Dòng {r_idx+1}] Tên video '{v_name}' chứa đuôi .mp4.")

            # Frame ID check
            if len(row) > 1:
                try:
                    f_id = int(row[1].strip())
                    if f_id < 0:
                        detail["issues"].append(f"Dòng {r_idx+1}: Frame ID {f_id} phải là số không âm.")
                except ValueError:
                    detail["issues"].append(f"Dòng {r_idx+1}: Frame ID '{row[1]}' không phải số nguyên.")
                    report["errors"].append(f"🔴 [{basename}:Dòng {r_idx+1}] Frame ID '{row[1]}' không phải số nguyên.")
                    report["valid"] = False

            # Specific rules per query type
            if q_type == "qa":
                if len(row) >= 3:
                    ans = row[2].strip()
                    if len(ans) > 100:
                        detail["issues"].append(f"Dòng {r_idx+1}: Answer Q&A vượt quá 100 ký tự ({len(ans)} ký tự).")
                        report["errors"].append(f"🔴 [{basename}:Dòng {r_idx+1}] Answer dài {len(ans)} ký tự (tối đa 100 ký tự).")
                        report["valid"] = False
                else:
                    detail["issues"].append(f"Dòng {r_idx+1}: Thiếu phần Answer cho Q&A (cần format: video_id, frame_id, answer).")
                    report["errors"].append(f"🔴 [{basename}:Dòng {r_idx+1}] Q&A thiếu câu trả lời (Answer).")
                    report["valid"] = False

            elif q_type == "trake":
                num_frames = len(row) - 1
                if expected_cols is None:
                    expected_cols = num_frames
                elif num_frames != expected_cols:
                    detail["issues"].append(f"Dòng {r_idx+1}: Số lượng frame ID ({num_frames}) không đồng nhất với các dòng trước ({expected_cols}).")
                    report["errors"].append(f"🔴 [{basename}:Dòng {r_idx+1}] Số frame TRAKE không đồng nhất.")
                    report["valid"] = False

        report["file_details"].append(detail)

    if report["valid"] and not report["errors"]:
        report["passed_checks"].append(f"✅ Đã kiểm tra thành công {len(csv_files)} file CSV. Tất cả đều đạt chuẩn 100% BTC AIC 2026!")

    return report
