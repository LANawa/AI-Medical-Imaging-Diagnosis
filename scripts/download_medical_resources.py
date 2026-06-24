"""
下载医学知识库与典型案例库资源。

来源：
  1. MultiCaRe 公开影像描述（data/文档数据集/multicare_captions/）
  2. 本地训练数据集 data/数据集/（含新增图片，不遗漏）

输出：
  data/医学知识库/downloaded_knowledge.json
  data/医学知识库/by_exam/{检查类型}/{病种}.json
  data/典型案例库/downloaded_cases.jsonl
  data/典型案例库/dataset_reference_cases.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.case_builder import normalize_case
from knowledge.text_localize import get_chinese_features, resolve_features_cn
from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM, EXAM_TYPES, get_disease_classes
from knowledge.knowledge_base import get_disease_info
from scripts.data_paths import (
    CASE_LIBRARY_DIR,
    CASES_DATASET,
    CASES_DOWNLOADED,
    DATASET_DIR,
    DATASET_SKIP_DIRS,
    DOC_DATASET_DIR,
    KB_DOWNLOADED,
    MEDICAL_KB_DIR,
    MERGED_INDEX,
)
from scripts.multicare_common import EXAM_FILTERS, infer_label

MULTICARE_CSV = DOC_DATASET_DIR / "multicare_captions" / "captions_and_labels.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}


def _row_exam_type(row: dict) -> str | None:
    subtype = (row.get("image_subtype") or "").strip().lower()
    region = (row.get("radiology_region") or "").strip().lower()
    if (row.get("image_type") or "").strip().lower() != "radiology":
        return None
    for exam, fn in EXAM_FILTERS.items():
        try:
            if fn(subtype, region):
                return exam
        except Exception:
            continue
    return None


def _aggregate_features(captions: list[str], max_len: int = 240) -> str:
    if not captions:
        return ""
    # 取最具代表性的描述：优先较长且含影像术语的句子
    ranked = sorted(captions, key=lambda t: (len(t), "opacity" in t.lower() or "密度" in t), reverse=True)
    parts: list[str] = []
    used = 0
    for text in ranked[:8]:
        t = text.strip().rstrip(".")
        if len(t) < 12:
            continue
        if t in parts:
            continue
        parts.append(t)
        used += len(t)
        if used >= max_len:
            break
    if not parts:
        return ranked[0][:max_len] if ranked else ""
    return "；".join(parts[:4])


def download_from_multicare(
    max_per_disease: int = 80,
    max_cases_per_disease: int = 40,
) -> tuple[dict, list[dict]]:
    if not MULTICARE_CSV.exists():
        print(f"[跳过] 未找到 MultiCaRe 标注: {MULTICARE_CSV}")
        return {}, []

    caption_buckets: dict[str, list[str]] = defaultdict(list)
    case_buckets: dict[str, list[dict]] = defaultdict(list)
    seen_case: set[str] = set()

    print(f"读取 MultiCaRe 标注: {MULTICARE_CSV.name}")
    with open(MULTICARE_CSV, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i and i % 20000 == 0:
                print(f"  已扫描 {i} 行...")
            exam = _row_exam_type(row)
            if not exam:
                continue
            caption = (row.get("caption") or "").strip()
            if len(caption) < 15:
                continue
            label = infer_label(exam, caption)
            if not label or label not in DISEASE_CLASSES_BY_EXAM[exam]:
                continue
            key = f"{exam}::{label}"
            if len(caption_buckets[key]) < max_per_disease * 3:
                caption_buckets[key].append(caption)
            case_key = f"{key}::{caption[:120]}"
            if case_key in seen_case:
                continue
            if len(case_buckets[key]) >= max_cases_per_disease:
                continue
            seen_case.add(case_key)
            raw_case = {
                "source": "MultiCaRe",
                "exam_type": exam,
                "exam_body_part": (row.get("radiology_region_granular") or row.get("radiology_region") or "").strip(),
                "description": caption,
                "diagnosis": label,
                "keywords": [label, exam],
                "image_subtype": row.get("image_subtype", ""),
                "file_id": row.get("file_id", ""),
                "external_key": f"multicare_{row.get('file_id', case_key)}",
            }
            normalized = normalize_case(raw_case)
            if normalized:
                case_buckets[key].append(normalized)

    knowledge: dict[str, dict] = {}
    cases: list[dict] = []
    for exam in EXAM_TYPES:
        for disease in get_disease_classes(exam):
            key = f"{exam}::{disease}"
            caps = caption_buckets.get(key, [])
            if not caps:
                continue
            base = get_disease_info(disease)
            # features 保留中文知识库，英文描述仅作 example_descriptions
            knowledge[disease] = {
                "exam_types": sorted({exam}),
                "features": get_chinese_features(disease) or resolve_features_cn(disease, base.get("features", "")),
                "differential": base.get("differential", []),
                "treatment": base.get("treatment", "请结合临床进一步评估"),
                "diagnostic_criteria": f"结合{exam}影像所见，参考典型征象",
                "example_descriptions": caps[:5],
                "sources": ["MultiCaRe"],
                "caption_count": len(caps),
            }
            cases.extend(case_buckets.get(key, []))

    print(f"  MultiCaRe 提取: {len(knowledge)} 病种知识, {len(cases)} 典型案例")
    return knowledge, cases


def scan_local_dataset(samples_per_class: int = 12) -> tuple[dict, list[dict]]:
    """扫描 data/数据集 统计各病种图片数量（仅用于知识库补充，不生成文件名占位案例）。"""
    knowledge_extra: dict[str, dict] = defaultdict(lambda: {"paths": [], "exam_types": set()})
    total_images = 0

    if not DATASET_DIR.exists():
        print("[跳过] 未找到 data/数据集")
        return {}, []

    print(f"扫描本地数据集: {DATASET_DIR}")
    for exam_dir in sorted(DATASET_DIR.iterdir()):
        if not exam_dir.is_dir() or exam_dir.name in DATASET_SKIP_DIRS or exam_dir.name.startswith("_"):
            continue
        exam = exam_dir.name
        if exam not in EXAM_TYPES:
            continue
        for disease_dir in sorted(exam_dir.iterdir()):
            if not disease_dir.is_dir():
                continue
            disease = disease_dir.name
            if disease not in get_disease_classes(exam):
                continue
            images = [
                p for p in disease_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
            ]
            if not images:
                continue
            total_images += len(images)
            rel_paths = [
                str(p.relative_to(ROOT)).replace("\\", "/")
                for p in images[:samples_per_class]
            ]
            knowledge_extra[disease]["paths"].extend(rel_paths)
            knowledge_extra[disease]["exam_types"].add(exam)
            knowledge_extra[disease]["image_count"] = knowledge_extra[disease].get("image_count", 0) + len(images)

    knowledge: dict[str, dict] = {}
    for disease, info in knowledge_extra.items():
        base = get_disease_info(disease, localized=False)
        knowledge[disease] = {
            "exam_types": sorted(info["exam_types"]),
            "features": get_chinese_features(disease) or resolve_features_cn(disease, base.get("features", "")),
            "differential": base.get("differential", []),
            "treatment": base.get("treatment", ""),
            "diagnostic_criteria": f"训练集 {info.get('image_count', 0)} 张影像用于 ResNet 学习",
            "local_image_count": info.get("image_count", 0),
            "sources": ["本地数据集"],
        }

    print(f"  本地数据集: {total_images} 张图片（仅统计，不写入占位案例）")
    return knowledge, []


def merge_knowledge(*dicts: dict) -> dict:
    merged: dict[str, dict] = {}
    for d in dicts:
        for disease, info in d.items():
            if disease not in merged:
                merged[disease] = dict(info)
                merged[disease]["exam_types"] = list(info.get("exam_types", []))
                merged[disease]["sources"] = list(info.get("sources", []))
                continue
            cur = merged[disease]
            cur["exam_types"] = sorted(set(cur.get("exam_types", [])) | set(info.get("exam_types", [])))
            cur["sources"] = sorted(set(cur.get("sources", [])) | set(info.get("sources", [])))
            cur["features"] = resolve_features_cn(
                disease,
                cur.get("features") or info.get("features") or "",
            )
            if info.get("example_descriptions"):
                cur.setdefault("example_descriptions", [])
                cur["example_descriptions"].extend(info["example_descriptions"])
                cur["example_descriptions"] = cur["example_descriptions"][:8]
            if info.get("local_image_samples"):
                cur["local_image_samples"] = info["local_image_samples"]
                cur["local_image_count"] = info.get("local_image_count", 0)
    return merged


def _cap_cases_to_total(cases: list[dict], total: int) -> list[dict]:
    if len(cases) <= total:
        return cases
    random.shuffle(cases)
    return cases[:total]


def save_outputs(knowledge: dict, cases: list[dict]) -> None:
    MEDICAL_KB_DIR.mkdir(parents=True, exist_ok=True)
    CASE_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    with open(KB_DOWNLOADED, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "disease_count": len(knowledge),
                "diseases": knowledge,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    by_exam_dir = MEDICAL_KB_DIR / "by_exam"
    by_exam_dir.mkdir(parents=True, exist_ok=True)
    for exam in EXAM_TYPES:
        exam_dir = by_exam_dir / exam
        exam_dir.mkdir(parents=True, exist_ok=True)
        for disease in get_disease_classes(exam):
            if disease not in knowledge:
                continue
            with open(exam_dir / f"{disease}.json", "w", encoding="utf-8") as f:
                json.dump(knowledge[disease], f, ensure_ascii=False, indent=2)

    with open(CASES_DOWNLOADED, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 不再写入文件名占位案例
    with open(CASES_DATASET, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "case_count": 0,
                "cases": [],
                "note": "训练图由 ResNet 学习；典型案例仅使用真实影像描述",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n已保存:")
    print(f"  医学知识库: {KB_DOWNLOADED}")
    print(f"  典型案例: {CASES_DOWNLOADED} ({len(cases)} 条，含完整病变识别)")


def main() -> int:
    parser = argparse.ArgumentParser(description="下载医学知识与典型案例")
    parser.add_argument("--max-per-disease", type=int, default=80)
    parser.add_argument("--max-cases", type=int, default=12, help="每病种最多案例数")
    parser.add_argument("--total-cases", type=int, default=200, help="典型案例总数上限")
    parser.add_argument("--dataset-samples", type=int, default=12, help="知识库统计用采样数")
    args = parser.parse_args()

    print("=" * 56)
    print("下载医学知识库 & 典型案例库")
    print("=" * 56)

    mc_knowledge, mc_cases = download_from_multicare(args.max_per_disease, args.max_cases)
    ds_knowledge, _ = scan_local_dataset(args.dataset_samples)
    knowledge = merge_knowledge(mc_knowledge, ds_knowledge)
    all_cases = _cap_cases_to_total(mc_cases, args.total_cases)

    save_outputs(knowledge, all_cases)
    print(f"\n合计: {len(knowledge)} 病种知识, {len(all_cases)} 条典型案例（目标 {args.total_cases}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
