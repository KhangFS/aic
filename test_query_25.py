import sys
import json
from search import load_system, search_image

IMAGE_FOLDER = "./frame"
INDEX_PATH = "index.faiss"
METADATA_PATH = "metadata.json"

print("Loading system...")
model, index, metadata, text_db, asr_index, asr_metadata = load_system(IMAGE_FOLDER, INDEX_PATH, METADATA_PATH)

query = "Cảnh giáo viên nam đeo kính, mặc áo sơ mi kẻ sọc ngắn tay, xuất hiện ở góc dưới bên trái và dùng hai tay làm cử chỉ minh họa khi đang giảng bài. Khung hình chứa một bức ảnh minh họa cô gái trẻ đeo kính, mặc áo sơ mi trắng, ngồi khoanh chân trên ghế sofa màu xám vừa cầm cốc nước vừa nhìn vào laptop mở trên đùi."

print(f"Searching for: {query}")
results = search_image(query, model, index, metadata, top_k=20)

for i, res in enumerate(results):
    print(f"Rank {i+1}: Video ID: {res['video_id']}, Frame: {res['frame_idx']}, Score: {res.get('score', 0)}")
    
