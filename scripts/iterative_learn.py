"""
模型迭代学习：根据医生审核纠正，更新知识库、案例库与 TextCNN 训练样本。

医生审核不一致时自动记录；也可手动运行本脚本批量处理。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from database.db import get_connection, get_record, init_database
from scripts.data_paths import CASE_LIBRARY_DIR, FEEDBACK_CORRECTIONS, MEDICAL_KB_DIR
from scripts.learn_cases import learn_cases
from scripts.learn_knowledge import learn_knowledge

TRAINING_SAMPLES = ROOT / "data" / "training_samples.json"
USER_CASES = CASE_LIBRARY_DIR / "user_cases.jsonl"
USER_KB = MEDICAL_KB_DIR / "user_corrections.json"


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_training_samples() -> dict:
    if not TRAINING_SAMPLES.exists():
        return {}
    with open(TRAINING_SAMPLES, encoding="utf-8") as f:
        return json.load(f)


def _save_training_samples(data: dict) -> None:
    TRAINING_SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_SAMPLES, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_user_kb() -> dict:
    if not USER_KB.exists():
        return {"diseases": {}}
    with open(USER_KB, encoding="utf-8") as f:
        return json.load(f)


def _save_user_kb(data: dict) -> None:
    MEDICAL_KB_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(USER_KB, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def apply_doctor_correction(record_id: int) -> dict:
    """单条病历：医生纠正后写入反馈、案例与训练样本。"""
    init_database()
    record = get_record(record_id)
    if not record or not record.get("doctor_reviewed"):
        return {"ok": False, "reason": "未完成审核"}

    ai_raw = record.get("ai_diagnosis") or "{}"
    try:
        ai = json.loads(ai_raw) if isinstance(ai_raw, str) else ai_raw
    except Exception:
        ai = {}
    ai_pred = (ai.get("top_prediction") or "").strip()
    doctor_verified = (record.get("doctor_verified") or "").strip()
    agreed = ai_pred == doctor_verified
    exam_type = record.get("exam_type", "")
    description = (record.get("description") or "").strip()
    notes = (record.get("doctor_notes") or "").strip()

    row = {
        "record_id": record_id,
        "exam_type": exam_type,
        "ai_prediction": ai_pred,
        "doctor_verified": doctor_verified,
        "agreed": agreed,
        "description": description,
        "doctor_notes": notes,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _append_jsonl(FEEDBACK_CORRECTIONS, row)

    if agreed:
        return {"ok": True, "agreed": True, "record_id": record_id}

    # 纠正样本 → TextCNN 训练数据
    if description and doctor_verified and exam_type:
        samples = _load_training_samples()
        bucket = samples.setdefault(exam_type, [])
        exists = any(s.get("text") == description and s.get("label") == doctor_verified for s in bucket)
        if not exists:
            bucket.append({"text": description, "label": doctor_verified, "source": f"doctor_feedback_{record_id}"})
            _save_training_samples(samples)

    # 纠正案例
    case = {
        "source": "医生纠正",
        "exam_type": exam_type,
        "exam_body_part": record.get("exam_body_part", ""),
        "description": description or f"AI误判为{ai_pred}，医生纠正为{doctor_verified}。{notes}",
        "diagnosis": doctor_verified,
        "keywords": [doctor_verified, exam_type, "医生纠正", ai_pred],
        "external_key": f"feedback_{record_id}",
        "lesion_info": {"ai_wrong": ai_pred, "doctor_right": doctor_verified},
    }
    _append_jsonl(USER_CASES, case)

    # 知识库补充
    if doctor_verified:
        kb = _load_user_kb()
        diseases = kb.setdefault("diseases", {})
        entry = diseases.setdefault(doctor_verified, {"sources": ["医生纠正"]})
        if description:
            entry.setdefault("example_descriptions", [])
            if description not in entry["example_descriptions"]:
                entry["example_descriptions"].append(description)
                entry["example_descriptions"] = entry["example_descriptions"][-10:]
        if notes and notes != "暂无":
            entry["diagnostic_criteria"] = notes
        _save_user_kb(kb)

    return {"ok": True, "agreed": False, "record_id": record_id, "corrected_to": doctor_verified}


def process_all_feedback(relearn: bool = True) -> dict:
    conn = get_connection()
    rows = conn.execute(
        """SELECT record_id FROM doctor_feedback WHERE agreed = 0 ORDER BY id DESC"""
    ).fetchall()
    conn.close()

    applied = 0
    for (rid,) in rows:
        r = apply_doctor_correction(int(rid))
        if r.get("ok") and not r.get("agreed"):
            applied += 1

    result = {"feedback_rows": len(rows), "corrections_applied": applied}
    if relearn and applied:
        learn_knowledge()
        meta = learn_cases()
        result["cases_imported"] = meta.get("imported", 0)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="医生纠正迭代学习")
    parser.add_argument("--record-id", type=int, default=0, help="处理单条病历 ID")
    parser.add_argument("--all", action="store_true", help="处理全部不一致反馈")
    parser.add_argument("--no-relearn", action="store_true", help="只记录不重新学习")
    args = parser.parse_args()

    print("=" * 56)
    print("模型迭代学习（医生纠正）")
    print("=" * 56)

    if args.record_id:
        r = apply_doctor_correction(args.record_id)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        if r.get("ok") and not r.get("agreed") and not args.no_relearn:
            learn_knowledge()
            learn_cases()
    elif args.all:
        r = process_all_feedback(relearn=not args.no_relearn)
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print("用法: --record-id N  或  --all")
        return 1
    print("\n纠正记录:", FEEDBACK_CORRECTIONS)
    print("可运行 train.bat 的 TextCNN 步骤或 scripts/train_textcnn.py 更新文本模型")
    return 0


if __name__ == "__main__":
    sys.exit(main())
