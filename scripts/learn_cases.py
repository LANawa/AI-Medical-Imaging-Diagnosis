"""
学习典型案例：将 data/典型案例库 导入 SQLite clinical_cases，供检索与分析配合。

支持去重（external_key / description+diagnosis 哈希）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.case_builder import is_low_quality_case, normalize_case
from database.db import add_clinical_case, get_connection, init_database
from scripts.data_paths import (
    CASES_DATASET,
    CASES_DOWNLOADED,
    CASES_LEARNED_META,
    CASE_LIBRARY_DIR,
)


def _hash_key(case: dict) -> str:
    ext = (case.get("external_key") or "").strip()
    if ext:
        return ext
    raw = f"{case.get('exam_type','')}|{case.get('diagnosis','')}|{case.get('description','')[:200]}"
    return "hash_" + hashlib.md5(raw.encode("utf-8")).hexdigest()


def purge_imported_cases() -> int:
    """删除所有无病历来源的导入案例，便于全量重建。"""
    init_database()
    conn = get_connection()
    cur = conn.execute("DELETE FROM clinical_cases WHERE source_record_id IS NULL")
    conn.commit()
    n = cur.rowcount
    conn.close()
    return int(n or 0)


def purge_low_quality_cases() -> int:
    """删除文件名占位等低质量导入案例（保留有 source_record_id 的 workflow 案例）。"""
    init_database()
    conn = get_connection()
    rows = conn.execute(
        """SELECT id, exam_type, diagnosis, description, keywords, source_record_id
           FROM clinical_cases"""
    ).fetchall()
    to_delete: list[int] = []
    for rid, exam, diag, desc, kw, src in rows:
        if src:
            continue
        case = {
            "exam_type": exam or "",
            "diagnosis": diag or "",
            "description": desc or "",
            "keywords": kw or "",
        }
        if is_low_quality_case(case):
            to_delete.append(int(rid))
    if to_delete:
        placeholders = ",".join("?" * len(to_delete))
        conn.execute(f"DELETE FROM clinical_cases WHERE id IN ({placeholders})", to_delete)
        conn.commit()
    conn.close()
    return len(to_delete)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _existing_keys() -> set[str]:
    conn = get_connection()
    rows = conn.execute("SELECT description, diagnosis, exam_type, keywords FROM clinical_cases").fetchall()
    conn.close()
    keys: set[str] = set()
    for desc, diag, exam, kw in rows:
        keys.add(_hash_key({"description": desc or "", "diagnosis": diag or "", "exam_type": exam or ""}))
        if kw and "external_key:" in kw:
            try:
                data = json.loads(kw)
                if isinstance(data, list):
                    for item in data:
                        if str(item).startswith("external_key:"):
                            keys.add(str(item).split(":", 1)[1])
            except Exception:
                pass
    return keys


def _import_case(case: dict, seen: set[str]) -> bool:
    key = _hash_key(case)
    if key in seen:
        return False
    seen.add(key)

    normalized = normalize_case(case)
    if not normalized:
        return False
    case = normalized

    keywords = list(case.get("keywords") or [])
    if case.get("external_key"):
        keywords.append(f"external_key:{case['external_key']}")
    if case.get("source"):
        keywords.append(f"source:{case['source']}")

    lesion = dict(case.get("lesion_info") or {})
    if case.get("image_path"):
        lesion["image_ref"] = case["image_path"]

    add_clinical_case(
        {
            "exam_type": case.get("exam_type", ""),
            "exam_body_part": case.get("exam_body_part", ""),
            "description": case.get("description", ""),
            "diagnosis": case.get("diagnosis", ""),
            "keywords": keywords,
            "lesion_info": lesion,
            "source_record_id": None,
        }
    )
    return True


def learn_cases(limit: int = 0, purge: bool = True, rebuild: bool = False) -> dict:
    init_database()
    if rebuild:
        removed = purge_imported_cases()
        print(f"已清空导入案例: {removed} 条，准备重建")
    elif purge:
        removed = purge_low_quality_cases()
        if removed:
            print(f"已清理低质量案例: {removed} 条")
    seen = _existing_keys()
    imported = 0
    skipped = 0

    sources: list[tuple[str, list[dict]]] = [
        ("downloaded_cases.jsonl", _load_jsonl(CASES_DOWNLOADED)),
    ]
    user_path = CASE_LIBRARY_DIR / "user_cases.jsonl"
    if user_path.exists():
        sources.append(("user_cases.jsonl", _load_jsonl(user_path)))

    for name, rows in sources:
        print(f"导入 {name}: {len(rows)} 条")
        for case in rows:
            if limit and imported >= limit:
                break
            if _import_case(case, seen):
                imported += 1
            else:
                skipped += 1

    meta = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "imported": imported,
        "skipped_duplicates": skipped,
        "total_in_db": _count_cases(),
    }
    CASE_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    with open(CASES_LEARNED_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _count_cases() -> int:
    conn = get_connection()
    n = conn.execute("SELECT COUNT(*) FROM clinical_cases").fetchone()[0]
    conn.close()
    return int(n)


def main() -> int:
    parser = argparse.ArgumentParser(description="学习典型案例库")
    parser.add_argument("--limit", type=int, default=0, help="最多导入条数，0=全部")
    parser.add_argument("--rebuild", action="store_true", help="清空导入案例后全量重建")
    args = parser.parse_args()
    print("=" * 56)
    print("学习典型案例库")
    print("=" * 56)
    if not CASES_DOWNLOADED.exists() and not CASES_DATASET.exists():
        print("[提示] 未找到下载文件，请先运行 scripts/download_medical_resources.py")
    meta = learn_cases(args.limit, rebuild=args.rebuild)
    print(f"\n本次导入: {meta['imported']} 条，跳过重复: {meta['skipped_duplicates']} 条")
    print(f"案例库合计: {meta['total_in_db']} 条")
    print(f"  元数据: {CASES_LEARNED_META}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
