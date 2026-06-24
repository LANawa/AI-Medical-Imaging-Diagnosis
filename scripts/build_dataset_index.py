"""
从 data/数据集 扫描图片，生成 data/image_train_index.json（训练唯一数据源）。

用法:
    venv\\Scripts\\python.exe scripts/build_dataset_index.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.data_paths import DATASET_DIR, DATASET_SKIP_DIRS, MERGED_INDEX
from scripts.multicare_common import build_class_list, class_id_for

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def build_index() -> list[dict]:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"未找到训练图片目录: {DATASET_DIR}")

    class_list = build_class_list()
    valid = {(c["exam_type"], c["label"]) for c in class_list}
    samples: list[dict] = []

    for exam_dir in sorted(DATASET_DIR.iterdir()):
        if not exam_dir.is_dir() or exam_dir.name in DATASET_SKIP_DIRS or exam_dir.name.startswith("_"):
            continue
        exam_type = exam_dir.name
        for label_dir in sorted(exam_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name
            if (exam_type, label) not in valid:
                continue
            cid = class_id_for(exam_type, label, class_list)
            if cid is None:
                continue
            for img in sorted(label_dir.iterdir()):
                if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
                    continue
                if img.stat().st_size < 500:
                    continue
                rel = f"data/数据集/{exam_type}/{label}/{img.name}".replace("\\", "/")
                samples.append({
                    "file": img.name,
                    "exam_type": exam_type,
                    "label": label,
                    "class_id": cid,
                    "caption": "",
                    "local_path": rel,
                })

    meta = {
        "classes": class_list,
        "total": len(samples),
        "root": "data/数据集",
    }
    MERGED_INDEX.write_text(
        json.dumps({"meta": meta, "samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return samples


def main() -> int:
    print("=" * 50)
    print("生成训练索引 <- data/数据集")
    print("=" * 50)
    samples = build_index()
    by_key: dict[str, int] = defaultdict(int)
    for s in samples:
        by_key[f"{s['exam_type']}/{s['label']}"] += 1
    print(f"样本总数: {len(samples)}")
    for k in sorted(by_key):
        print(f"  {k}: {by_key[k]}")
    print(f"索引文件: {MERGED_INDEX}")
    return 0 if samples else 2


if __name__ == "__main__":
    sys.exit(main())
