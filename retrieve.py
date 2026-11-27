"""Production-ready script for interactive video retrieval.

This script serves as the main command-line interface for querying the video
retrieval system. It orchestrates the entire retrieval pipeline:
1.  Loads all pre-built video databases from the `storage/metadata` directory.
2.  Accepts a query from the user via command-line arguments.
3.  Uses the `RetrievalEngine` to perform a parallel search across multiple
    modalities (ASR, OCR, etc.).
4.  Uses the `fusion` module to normalize scores and combine results into a
    single ranked list.
5.  Displays the top-K results in a detailed, formatted table.
6.  Optionally saves the results to a JSON file.
7.  Optionally evaluates the results against a ground truth file if provided.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import os

# --- Rich terminal output ---
try:
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text
except ImportError:
    # rich is essential for the display part of this script.
    # If it's not installed, print an error and exit.
    # We use a more robust pip command in the error message.
    py_executable = sys.executable or "python"
    print(f"Lỗi: Thư viện 'rich' chưa được cài đặt. Vui lòng chạy:\n{py_executable} -m pip install rich")
    sys.exit(1)

# --- Project Root Setup for Module Imports ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.fusion.fusion import weighted_fusion
from modules.retrieval.retrieval_engine import (
    ASRSearcher,
    OCRSearcher,
    RetrievalEngine,
    VectorSearcher,
)
from modules.text_database.build_database import load_json_data

# --- Logger Setup ---
logging.basicConfig(
    level=logging.WARNING,  # Set to WARNING to keep the output clean
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


@dataclass
class RetrievalSystem:
    """Manages the state and components of the retrieval system."""

    video_databases: Dict[str, Dict[str, Any]]
    fusion_weights: Dict[str, float]
    video_path_map: Dict[str, str]

    @classmethod
    def load(
        cls, metadata_dir: Path, videos_dir: Path, weights_path: Path | None
    ) -> "RetrievalSystem":
        """Load all necessary components for the retrieval system."""
        # 1. Tìm và lập bản đồ các đường dẫn video
        video_path_map = cls._map_video_paths(videos_dir)

        print("Loading unified database...")
        unified_db_path = metadata_dir / "database.json"
        if not unified_db_path.exists():
            logger.critical(
                "Unified database file not found at %s. Please run 'scripts/build_db.py' first.",
                unified_db_path,
            )
            sys.exit(1)
        
        global_db = load_json_data(unified_db_path)
        print(f"Loaded database with {len(global_db.get('documents', []))} documents.")

        # 2. Load fusion weights
        print("Loading fusion weights...")
        weights = cls._load_fusion_weights(weights_path)
        print(f"Using fusion weights: {weights}")

        # The video_databases dict is now just the single global_db
        return cls(
            video_databases={"global": global_db},
            fusion_weights=weights,
            video_path_map=video_path_map,
        )

    @staticmethod
    def _load_fusion_weights(weights_path: Path | None) -> Dict[str, float]:
        """Load fusion weights from a file or use defaults."""
        path = weights_path or PROJECT_ROOT / "best_weights.json"
        if not path.exists():
            logger.warning(
                "Fusion weights file not found at %s. Using default weights.", path
            )
            return {"asr": 0.5, "ocr": 0.3, "vector": 0.2}
        return load_json_data(path)

    @staticmethod
    def _map_video_paths(videos_dir: Path) -> Dict[str, str]:
        """Scan the videos directory and create a map from video_id to full path."""
        path_map = {}
        if videos_dir.is_dir():
            for file_path in videos_dir.iterdir():
                if file_path.is_file():
                    path_map[file_path.stem] = str(file_path.resolve())
        return path_map

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Run the full search and fusion pipeline."""
        # 1. Get the pre-loaded global database
        global_db = self.video_databases["global"]
        print("Initializing global searchers...")
        searchers = {
            "vector": VectorSearcher(database=global_db),
            "ocr": OCRSearcher(database=global_db),
            "asr": ASRSearcher(database=global_db),
        }

        # 2. Run parallel search and fuse results
        with RetrievalEngine(searchers) as engine:
            all_results_by_source = engine.search(query, top_k=top_k)

        fused_results = weighted_fusion(
            dict(all_results_by_source), self.fusion_weights, top_k=top_k
        )

        # 4. (Optional but good) Enrich final results with individual scores
        # Create a lookup table for raw scores
        raw_scores_lookup: Dict[str, Dict[str, float]] = defaultdict(dict)
        for source, results in all_results_by_source.items():
            for doc in results:
                if "doc_id" in doc and "score" in doc:
                    raw_scores_lookup[doc["doc_id"]][source] = doc["score"]

        for final_doc in fused_results:
            doc_id = final_doc.get("doc_id")
            if doc_id:
                final_doc["source_scores"] = raw_scores_lookup.get(doc_id, {})

            # Thêm đường dẫn video vào kết quả
            video_id = final_doc.get("video_id")
            if video_id:
                final_doc["video_path"] = self.video_path_map.get(video_id, "Not Found")

        return fused_results


def display_results(results: List[Dict[str, Any]]) -> None:
    """Print the retrieval results in a formatted table."""
    console = Console()
    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title="Video Retrieval Results", show_header=True, header_style="bold magenta")
    table.add_column("Rank", style="dim", width=4, justify="center")
    table.add_column("Video", style="cyan", no_wrap=True)
    table.add_column("Time", style="green", justify="right")
    table.add_column("Text", style="white", width=60)
    table.add_column("Score", style="yellow", justify="right")
    table.add_column("Link", style="blue", no_wrap=True)

    for i, doc in enumerate(results):
        rank = str(i + 1)
        video = doc.get("video_id", "N/A")
        time_str = f"{(doc.get('start') or 0.0):.1f}s"
        fusion_score = doc.get('fusion_score', 0.0)
        text = doc.get("text", "")

        # Chuyển về dạng text đơn giản để tương thích với các phiên bản 'rich' cũ hơn
        score_text = f"{fusion_score:.4f}"

        # Tạo hyperlink
        video_path = doc.get("video_path", "N/A")
        link_text = "Not Found"
        if video_path != "N/A" and video_path != "Not Found":
            file_uri = Path(video_path).as_uri()
            link_text = Text("Open", style=f"link {file_uri}")

        table.add_row(
            rank,
            video,
            time_str,
            text,
            score_text,
            link_text
        )

    console.print(table)


def save_results(results: List[Dict[str, Any]], output_path: Path) -> None:
    """Save the retrieval results to a JSON file."""
    print(f"\nSaving results to {output_path}...")
    try:
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("Results saved successfully.")
    except IOError as e:
        logger.error("Failed to save results: %s", e)


def main() -> None:
    """Main function to parse arguments and run the retrieval process."""
    parser = argparse.ArgumentParser(
        description="Perform a search on the video database."
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="?",
        default=None,
        help="The search query. If not provided, will prompt interactively.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=PROJECT_ROOT / "storage" / "metadata",
        help="Directory containing the pre-built database files.",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("/mlcv1/Datasets/HCMAI25/full/"),
        help="Directory containing the original video files to generate links.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to custom fusion weights JSON file.",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        default=10,
        help="Number of top results to return.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the retrieval results to 'retrieval_result.json'.",
    )
    # Note: Evaluation against ground truth is complex for an interactive script
    # and is better suited for a dedicated validation script like 'run_validation.py'.
    # Therefore, it is omitted here to keep the script focused.
    # Parse arguments only if the script is run directly
    # When imported, we'll use the default values.
    args = parser.parse_args(args=None if __name__ == "__main__" else [])

    # --- System Initialization ---
    start_time = time.time()
    system = RetrievalSystem.load(args.metadata_dir, args.videos_dir, args.weights)
    load_time = time.time() - start_time
    print(f"System loaded in {load_time:.2f} seconds.")

    # --- Get Query ---
    query = args.query
    if not query:
        try:
            query = input("Enter your search query: ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

    if not query.strip():
        print("Query is empty. Exiting.")
        sys.exit(0)

    # --- Perform Search ---
    print(f"\nSearching for: '{query}'...")
    search_start_time = time.time()
    final_results = system.search(query, args.topk)
    search_time = time.time() - search_start_time

    # --- Display and Save Results ---
    display_results(final_results)
    print(f"\nSearch completed in {search_time:.2f} seconds.")

    if args.save:
        save_results(final_results, PROJECT_ROOT / "retrieval_result.json")


if __name__ == "__main__":
    main()