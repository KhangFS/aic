import json
import shutil
from pathlib import Path
from collections import defaultdict
import time

def merge_yolo_to_metadata(metadata_path="metadata.json", yolo_dir="Storage"):
    print("Loading metadata...")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
        
    yolo_data = {}
    import glob
    yolo_files = glob.glob(f"{yolo_dir}/obj_results*.json")
    print(f"Found {len(yolo_files)} YOLO result files. Merging them...")
    
    for yolo_file in yolo_files:
        print(f"Loading {yolo_file}...")
        with open(yolo_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            yolo_data.update(data)
        
    print("Merging YOLO data into metadata...")
    merged_count = 0
    empty_count = 0
    start_time = time.time()
    
    for item in metadata:
        video_id = item.get("video_id")
        frame_name = Path(item.get("path")).name
        
        # Lấy danh sách objects cho frame này
        frame_data = yolo_data.get(video_id, {}).get(frame_name, {})
        raw_objects = frame_data.get("objects", [])
        
        # Chuyển đổi thành dạng từ điển đếm số lượng: {"person": 2, "car": 1}
        obj_counts = defaultdict(int)
        for obj in raw_objects:
            name = obj.get("label", "").lower()
            if name:
                obj_counts[name] += 1
                
        if obj_counts:
            item["objects"] = dict(obj_counts)
            merged_count += 1
        else:
            item["objects"] = {}
            empty_count += 1
            
    print(f"Merged objects for {merged_count} frames. ({empty_count} frames have 0 objects)")
    
    backup_path = metadata_path + ".bak"
    print(f"Backing up original metadata to {backup_path}...")
    shutil.copy2(metadata_path, backup_path)
    
    print("Saving updated metadata...")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        
    print(f"Done in {time.time() - start_time:.2f} seconds!")

if __name__ == "__main__":
    merge_yolo_to_metadata()
