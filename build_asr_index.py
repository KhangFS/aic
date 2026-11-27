import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def build_asr_index(
    asr_json_path="./Storage/asr_results.json",
    index_output="asr_index.faiss",
    metadata_output="asr_metadata.json",
    model_name="BAAI/bge-m3"
):
    """
    Trích xuất vector embedding từ output ASR JSON bằng mô hình SOTA BGE-M3 (hoặc fallback clip-ViT-B-32)
    và lưu thành FAISS vector index + metadata.
    """
    if not os.path.exists(asr_json_path):
        fallback_path = "./project/VIDEO/storage/metadata/asr_results.json"
        if os.path.exists(fallback_path):
            asr_json_path = fallback_path
        else:
            print(f"❌ Không tìm thấy file ASR JSON tại: {asr_json_path}")
            return False

    print(f"📖 Đang đọc dữ liệu ASR từ '{asr_json_path}'...")
    with open(asr_json_path, "r", encoding="utf-8") as f:
        asr_data = json.load(f)

    # Đọc cấu trúc từ asr_results.json hoặc database.json
    asr_documents = []
    
    if isinstance(asr_data, dict):
        if "documents" in asr_data:
            # Dạng database.json hợp nhất
            for doc in asr_data["documents"]:
                if doc.get("source") == "asr" or "start" in doc:
                    asr_documents.append({
                        "video_id": doc.get("video_id", ""),
                        "start_second": float(doc.get("start", 0.0) or 0.0),
                        "end_second": float(doc.get("end", 0.0) or 0.0),
                        "text": doc.get("text", "").strip(),
                        "confidence": doc.get("confidence", 1.0)
                    })
        else:
            # Dạng asr_results.json: dict[video_id -> list[segment]]
            for video_id, segments in asr_data.items():
                if isinstance(segments, list):
                    for seg in segments:
                        text = seg.get("text", "").strip()
                        if text:
                            asr_documents.append({
                                "video_id": video_id,
                                "start_second": float(seg.get("start_second", seg.get("start", 0.0)) or 0.0),
                                "end_second": float(seg.get("end_second", seg.get("end", 0.0)) or 0.0),
                                "text": text,
                                "confidence": seg.get("confidence", 1.0)
                            })

    if not asr_documents:
        print("⚠️ Không tìm thấy đoạn văn bản ASR nào hợp lệ trong JSON.")
        return False

    print(f"🤖 Đang nạp mô hình Text Encoder '{model_name}'...")
    try:
        model = SentenceTransformer(model_name)
    except Exception as err:
        print(f"⚠️ Cảnh báo nạp {model_name}: {err}. Chuyển sang 'clip-ViT-B-32'.")
        model = SentenceTransformer('clip-ViT-B-32')

    texts = [doc["text"] for doc in asr_documents]
    print(f"🚀 Đang trích xuất Vector Embeddings cho {len(texts)} đoạn ASR...")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True).astype("float32")

    print(f"⚡ Khởi tạo và lưu FAISS Index ASR vào '{index_output}'...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)
    index.add_with_ids(embeddings, np.array(range(len(embeddings)), dtype=np.int64))

    faiss.write_index(index, index_output)

    metadata_list = []
    for idx, doc in enumerate(asr_documents):
        metadata_list.append({
            "id": idx,
            "video_id": doc["video_id"],
            "start_second": doc["start_second"],
            "end_second": doc["end_second"],
            "text": doc["text"],
            "confidence": doc["confidence"],
            "source": "asr_vector"
        })

    with open(metadata_output, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)

    print(f"✅ Hoàn tất! Đã lưu '{index_output}' ({len(embeddings)} vectors) và '{metadata_output}'.")
    return True

if __name__ == "__main__":
    build_asr_index()
