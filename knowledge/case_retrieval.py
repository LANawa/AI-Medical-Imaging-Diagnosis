"""典型案例检索：配合 ResNet 分析结果做相似案例匹配"""
from __future__ import annotations

import json
import re
from pathlib import Path

from database.db import search_clinical_cases
from scripts.data_paths import CASES_DATASET, CASES_DOWNLOADED

ROOT = Path(__file__).resolve().parent.parent
CASE_JSONL = CASES_DOWNLOADED


def _tokenize(text: str) -> set[str]:
    text = (text or "").lower()
    parts = re.split(r"[\s,，。；;、/]+", text)
    return {p for p in parts if len(p) >= 2}


def _score_case(
    case: dict,
    exam_type: str,
    disease: str,
    description: str,
    keywords: list[str],
) -> float:
    score = 0.0
    if exam_type and case.get("exam_type") == exam_type:
        score += 3.0
    diag = (case.get("diagnosis") or "").strip()
    if disease and disease in diag:
        score += 5.0
    desc = (case.get("description") or "").lower()
    if disease and disease.lower() in desc:
        score += 2.0
    if description:
        q_tokens = _tokenize(description)
        d_tokens = _tokenize(desc)
        overlap = len(q_tokens & d_tokens)
        score += min(overlap * 0.5, 4.0)
    kw_raw = case.get("keywords")
    case_kw: list[str] = []
    if isinstance(kw_raw, str):
        try:
            case_kw = json.loads(kw_raw)
        except Exception:
            case_kw = [kw_raw]
    elif isinstance(kw_raw, list):
        case_kw = kw_raw
    for k in keywords[:5]:
        if any(k in str(c) for c in case_kw):
            score += 0.8
    if case.get("lesion_info"):
        try:
            lesion = json.loads(case["lesion_info"]) if isinstance(case["lesion_info"], str) else case["lesion_info"]
            if lesion.get("image_ref"):
                score += 0.5
        except Exception:
            pass
    return score


def _load_jsonl_cases(limit: int = 500) -> list[dict]:
    rows: list[dict] = []
    for path in (CASE_JSONL,):
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    return rows
    if CASES_DATASET.exists() and len(rows) < limit:
        with open(CASES_DATASET, encoding="utf-8") as f:
            data = json.load(f)
        for c in data.get("cases") or []:
            rows.append(c)
            if len(rows) >= limit:
                break
    return rows


def find_similar_cases(
    exam_type: str = "",
    disease: str = "",
    description: str = "",
    keywords: list[str] | None = None,
    limit: int = 3,
) -> list[dict]:
    """返回相似典型案例（数据库 + 本地 JSONL）。"""
    keywords = keywords or []
    candidates: list[dict] = []

    db_cases = search_clinical_cases(
        keyword=description[:40] if description else disease,
        exam_type=exam_type,
        diagnosis=disease,
        limit=80,
    )
    candidates.extend(db_cases)
    candidates.extend(_load_jsonl_cases(400))

    seen: set[str] = set()
    scored: list[tuple[float, dict]] = []
    for case in candidates:
        key = f"{case.get('id','')}_{case.get('description','')[:80]}"
        if key in seen:
            continue
        seen.add(key)
        s = _score_case(case, exam_type, disease, description, keywords)
        if s <= 0.5:
            continue
        scored.append((s, case))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for s, case in scored[:limit]:
        lesion = case.get("lesion_info")
        if isinstance(lesion, str):
            try:
                lesion = json.loads(lesion)
            except Exception:
                lesion = {}
        results.append(
            {
                "score": round(s, 2),
                "exam_type": case.get("exam_type", ""),
                "diagnosis": case.get("diagnosis", ""),
                "description": (case.get("description") or "")[:300],
                "keywords": case.get("keywords"),
                "image_ref": (lesion or {}).get("image_ref", ""),
                "source": _case_source(case),
            }
        )
    return results


def _case_source(case: dict) -> str:
    kw = case.get("keywords")
    if isinstance(kw, str):
        try:
            kw = json.loads(kw)
        except Exception:
            kw = []
    if isinstance(kw, list):
        for item in kw:
            if str(item).startswith("source:"):
                return str(item).split(":", 1)[1]
    return "系统案例库"
