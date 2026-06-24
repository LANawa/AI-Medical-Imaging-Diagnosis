"""
学习医学知识：将 data/医学知识库 下载内容合并进系统知识库。

输出：
  data/医学知识库/knowledge_learned.json
  knowledge/medical_knowledge.json（运行时加载）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.exam_config import EXAM_TYPES, get_disease_classes
from knowledge.knowledge_base import get_disease_info, reload_knowledge
from knowledge.text_localize import format_reference_text, resolve_features_cn
from scripts.data_paths import KB_DOWNLOADED, KB_LEARNED, MEDICAL_KB_DIR

RUNTIME_KB = ROOT / "knowledge" / "medical_knowledge.json"


def _load_downloaded() -> dict:
    if not KB_DOWNLOADED.exists():
        return {}
    with open(KB_DOWNLOADED, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("diseases") or data


def _load_user_corrections() -> dict:
    path = MEDICAL_KB_DIR / "user_corrections.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("diseases") or data


def _merge_entry(base: dict, learned: dict, disease: str) -> dict:
    out = dict(base)
    sources = learned.get("sources") or out.get("sources") or []
    exam_types = learned.get("exam_types") or out.get("exam_types") or []
    exam_type = exam_types[0] if exam_types else ""

    # 影像特征固定为中文，不写入英文污染内容
    out["features"] = resolve_features_cn(
        disease,
        learned.get("features") or out.get("features") or "",
    )
    if learned.get("differential"):
        out["differential"] = learned["differential"]
    if learned.get("treatment"):
        out["treatment"] = learned["treatment"]
    if learned.get("diagnostic_criteria"):
        crit = str(learned["diagnostic_criteria"])
        out["diagnostic_criteria"] = format_reference_text(crit, disease, exam_type, sources)
    if learned.get("example_descriptions"):
        localized: list[str] = []
        seen: set[str] = set()
        for item in learned["example_descriptions"][:8]:
            line = format_reference_text(str(item), disease, exam_type, sources)
            if line and line not in seen:
                seen.add(line)
                localized.append(line)
        out["example_descriptions"] = localized
    if learned.get("sources"):
        out["sources"] = learned["sources"]
    return out


def learn_knowledge() -> dict:
    downloaded = _load_downloaded()
    corrections = _load_user_corrections()
    merged: dict[str, dict] = {}

    all_diseases = set(downloaded) | set(corrections)
    for exam in EXAM_TYPES:
        all_diseases.update(get_disease_classes(exam))

    for disease in sorted(all_diseases):
        from knowledge.knowledge_base import _EXTENDED, _load_json
        raw = {**_load_json(), **_EXTENDED}
        base = raw.get(disease, get_disease_info(disease))
        entry = dict(base)
        if disease in downloaded:
            entry = _merge_entry(entry, downloaded[disease], disease)
        if disease in corrections:
            entry = _merge_entry(entry, corrections[disease], disease)
        entry["features"] = resolve_features_cn(disease, entry.get("features") or "")
        merged[disease] = entry

    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disease_count": len(merged),
        "diseases": merged,
    }

    MEDICAL_KB_DIR.mkdir(parents=True, exist_ok=True)
    with open(KB_LEARNED, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 运行时精简版（仅 features/differential/treatment + 诊断标准）
    runtime = {
        k: {
            key: v[key]
            for key in ("features", "differential", "treatment", "diagnostic_criteria")
            if v.get(key)
        }
        for k, v in merged.items()
    }
    with open(RUNTIME_KB, "w", encoding="utf-8") as f:
        json.dump(runtime, f, ensure_ascii=False, indent=2)

    reload_knowledge()
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="学习医学知识库")
    args = parser.parse_args()
    print("=" * 56)
    print("学习医学知识库")
    print("=" * 56)
    if not KB_DOWNLOADED.exists():
        print(f"[提示] 未找到下载文件，请先运行 scripts/download_medical_resources.py")
        print("       或双击 data\\下载医学资源.bat")
    merged = learn_knowledge()
    print(f"\n已学习 {len(merged)} 个病种")
    print(f"  产物: {KB_LEARNED}")
    print(f"  运行时: {RUNTIME_KB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
