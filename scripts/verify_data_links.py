"""
检查并同步全项目数据关联：
  训练图片(数据集) <-> 训练索引 <-> 知识库 <-> 典型案例库 <-> 文档数据集

用法:
    venv\\Scripts\\python.exe scripts/verify_data_links.py
    venv\\Scripts\\python.exe scripts/verify_data_links.py --sync
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.exam_config import EXAM_TYPES, get_disease_classes
from scripts.data_paths import (
    ARCHIVE_DIR,
    CASES_DATASET,
    CASES_DOWNLOADED,
    CASE_LIBRARY_DIR,
    DATASET_DIR,
    DATASET_SKIP_DIRS,
    DOC_DATASET_DIR,
    DOWNLOAD_RAW,
    KB_DOWNLOADED,
    KB_LEARNED,
    LEGACY_ARCHIVE,
    LEGACY_DOWNLOADS,
    MEDICAL_KB_DIR,
    MERGED_INDEX,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _count_training_images() -> tuple[int, dict[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    total = 0
    if not DATASET_DIR.exists():
        return 0, {}
    for exam_dir in DATASET_DIR.iterdir():
        if not exam_dir.is_dir() or exam_dir.name in DATASET_SKIP_DIRS or exam_dir.name.startswith("_"):
            continue
        if exam_dir.name not in EXAM_TYPES:
            continue
        for label_dir in exam_dir.iterdir():
            if not label_dir.is_dir():
                continue
            n = sum(
                1 for f in label_dir.rglob("*")
                if f.is_file() and f.suffix.lower() in IMG_EXTS and f.stat().st_size >= 500
            )
            if n:
                key = f"{exam_dir.name}/{label_dir.name}"
                counts[key] = n
                total += n
    return total, dict(counts)


def _load_index_count() -> int:
    if not MERGED_INDEX.exists():
        return 0
    with open(MERGED_INDEX, encoding="utf-8") as f:
        return len(json.load(f).get("samples") or [])


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in open(path, encoding="utf-8") if line.strip())


def _knowledge_diseases() -> set[str]:
    diseases: set[str] = set()
    if KB_LEARNED.exists():
        with open(KB_LEARNED, encoding="utf-8") as f:
            diseases.update((json.load(f).get("diseases") or {}).keys())
    if KB_DOWNLOADED.exists():
        with open(KB_DOWNLOADED, encoding="utf-8") as f:
            diseases.update((json.load(f).get("diseases") or {}).keys())
    return diseases


def _all_config_diseases() -> set[str]:
    s: set[str] = set()
    for et in EXAM_TYPES:
        s.update(get_disease_classes(et))
    return s


def _db_case_count() -> int:
    try:
        from database.db import get_connection, init_database
        init_database()
        conn = get_connection()
        n = conn.execute("SELECT COUNT(*) FROM clinical_cases").fetchone()[0]
        conn.close()
        return int(n)
    except Exception:
        return 0


def verify() -> dict:
    folder_total, by_class = _count_training_images()
    index_total = _load_index_count()
    kb_diseases = _knowledge_diseases()
    config_diseases = _all_config_diseases()
    cases_jsonl = _count_jsonl(CASES_DOWNLOADED)
    cases_db = _db_case_count()

    dataset_cases = 0
    if CASES_DATASET.exists():
        with open(CASES_DATASET, encoding="utf-8") as f:
            dataset_cases = len(json.load(f).get("cases") or [])

    report = {
        "training_images_in_folders": folder_total,
        "training_images_in_index": index_total,
        "index_gap": folder_total - index_total,
        "knowledge_diseases": len(kb_diseases),
        "config_diseases": len(config_diseases),
        "knowledge_missing": sorted(config_diseases - kb_diseases),
        "cases_jsonl": cases_jsonl,
        "cases_dataset_refs": dataset_cases,
        "cases_in_database": cases_db,
        "multicare_csv": (DOC_DATASET_DIR / "multicare_captions" / "captions_and_labels.csv").exists(),
        "archive_dir": str(ARCHIVE_DIR if ARCHIVE_DIR.exists() else LEGACY_ARCHIVE),
        "download_dir": str(DOWNLOAD_RAW if DOWNLOAD_RAW.exists() else LEGACY_DOWNLOADS),
        "legacy_archive_left": LEGACY_ARCHIVE.exists(),
        "legacy_downloads_left": LEGACY_DOWNLOADS.exists(),
        "by_class_sample": dict(sorted(by_class.items())[:5]),
    }
    return report


def sync_links() -> None:
    import sys

    from scripts.build_dataset_index import build_index
    from scripts.download_medical_resources import (
        _cap_cases_to_total,
        download_from_multicare,
        merge_knowledge,
        save_outputs,
        scan_local_dataset,
    )
    from scripts.learn_cases import learn_cases
    from scripts.learn_knowledge import learn_knowledge
    from scripts.migrate_data_dirs import migrate

    print("\n[1/5] 迁移辅助目录为中文路径...")
    migrate(dry_run=False)
    print("\n[2/5] 重建训练索引...")
    build_index()
    print("\n[3/5] 同步知识库/案例库与训练集...")
    mc_k, mc_c = download_from_multicare()
    ds_k, ds_c = scan_local_dataset()
    knowledge = merge_knowledge(mc_k, ds_k)
    all_cases = _cap_cases_to_total(mc_c, 200)
    save_outputs(knowledge, all_cases)
    print("\n[4/5] 学习医学知识...")
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        learn_knowledge()
    finally:
        sys.argv = argv
    print("\n[5/5] 学习典型案例...")
    sys.argv = [argv[0]]
    try:
        learn_cases()
    finally:
        sys.argv = argv


def main() -> int:
    parser = argparse.ArgumentParser(description="检查/同步数据关联")
    parser.add_argument("--sync", action="store_true", help="自动迁移+重建索引+重新学习")
    args = parser.parse_args()

    print("=" * 56)
    print("数据关联检查")
    print("=" * 56)

    if args.sync:
        sync_links()

    r = verify()
    print(f"\n训练图片（文件夹）: {r['training_images_in_folders']}")
    print(f"训练索引样本数:     {r['training_images_in_index']}")
    if r["index_gap"]:
        print(f"  [!] 索引与文件夹差 {r['index_gap']} 张，建议 train.bat index 或 --sync")
    else:
        print("  [OK] 训练图片与索引一致")

    print(f"\n知识库病种: {r['knowledge_diseases']} / 配置病种 {r['config_diseases']}")
    if r["knowledge_missing"]:
        print(f"  [!] 知识库未覆盖: {', '.join(r['knowledge_missing'])}")
    else:
        print("  [OK] 知识库覆盖全部检查类型病种")

    print(f"\n典型案例 JSONL: {r['cases_jsonl']}")
    print(f"数据集参考案例:   {r['cases_dataset_refs']}")
    print(f"数据库案例库:     {r['cases_in_database']}")
    print(f"MultiCaRe 标注:   {'有' if r['multicare_csv'] else '无'}")

    print(f"\n归档目录: {r['archive_dir']}（不参与训练，可删以省空间）")
    print(f"下载暂存: {r['download_dir']}（补齐数据用，训练完成后可删）")
    if r["legacy_archive_left"] or r["legacy_downloads_left"]:
        print("  [!] 仍存在旧目录 _archive/_downloads，请运行 scripts/migrate_data_dirs.py")

    print("\n数据流:")
    print("  文档数据集(multicare) -> 医学知识库/典型案例库 -> AI分析")
    print("  数据集(训练图)        -> 训练索引 -> ResNet模型 -> AI分析")
    print("  数据集(训练图)        -> dataset_reference_cases -> 案例库 -> AI分析")
    print("  医生纠正              -> feedback/user_cases -> 迭代学习")
    return 0


if __name__ == "__main__":
    sys.exit(main())
