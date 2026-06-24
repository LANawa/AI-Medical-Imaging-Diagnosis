"""患者与检查报告数据库操作"""

__all__ = [
    "init_database",
    "create_patient_record",
    "update_record",
    "get_record",
    "list_records",
    "list_completed_records",
    "list_archive_records",
    "search_records",
    "list_patient_accounts",
    "is_record_complete",
    "get_record_step_status",
    "list_records_by_account",
    "list_pending_reviews",
    "list_patient_profiles",
    "load_patient_into_workflow",
    "save_report",
    "delete_record",
    "parse_ai_diagnosis",
    "generate_exam_no",
    "persist_workflow_step",
    "infer_workflow_step",
    "get_progress_label",
    "WORKFLOW_STEPS",
    "add_clinical_case",
    "resolve_lesion_info",
    "search_clinical_cases",
    "list_clinical_cases",
    "save_doctor_feedback",
    "update_patient_profile",
    "get_diagnosis_statistics",
    "UPLOAD_DIR",
    "DB_PATH",
]

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent / "medical.db"
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_database():
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """CREATE TABLE IF NOT EXISTS medical_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            gender TEXT,
            patient_age INTEGER,
            symptoms TEXT,
            preliminary_diagnosis TEXT,
            exam_no TEXT,
            exam_type TEXT,
            exam_body_part TEXT,
            exam_time TEXT,
            image_path TEXT,
            description TEXT,
            description_lang TEXT DEFAULT 'zh',
            keywords TEXT,
            lesion_info TEXT,
            ai_diagnosis TEXT,
            analysis_result TEXT,
            analysis_duration_sec REAL,
            diagnosis_suggestion TEXT,
            doctor_reviewed INTEGER DEFAULT 0,
            doctor_verified TEXT,
            doctor_notes TEXT,
            report_content TEXT,
            workflow_step TEXT DEFAULT 'patient_entry',
            patient_account TEXT,
            created_at TEXT,
            updated_at TEXT
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS clinical_cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            exam_type TEXT,
            exam_body_part TEXT,
            description TEXT,
            diagnosis TEXT,
            keywords TEXT,
            lesion_info TEXT,
            source_record_id INTEGER,
            created_at TEXT
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS doctor_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id INTEGER,
            exam_type TEXT,
            ai_prediction TEXT,
            doctor_verified TEXT,
            agreed INTEGER,
            analysis_duration_sec REAL,
            created_at TEXT
        )"""
    )
    _ensure_columns(conn)
    conn.commit()
    conn.close()


def _ensure_columns(conn: sqlite3.Connection):
    cols = {row[1] for row in conn.execute("PRAGMA table_info(medical_records)")}
    migrations = {
        "patient_account": "TEXT",
        "exam_no": "TEXT",
        "exam_body_part": "TEXT",
        "exam_time": "TEXT",
        "description_lang": "TEXT DEFAULT 'zh'",
        "keywords": "TEXT",
        "lesion_info": "TEXT",
        "analysis_duration_sec": "REAL",
    }
    for col, typedef in migrations.items():
        if col not in cols:
            conn.execute(f"ALTER TABLE medical_records ADD COLUMN {col} {typedef}")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def generate_exam_no() -> str:
    return f"EX{datetime.now().strftime('%Y%m%d%H%M%S')}"


def create_patient_record(data: dict[str, Any]) -> int:
    conn = get_connection()
    c = conn.cursor()
    now = _now()
    c.execute(
        """INSERT INTO medical_records
           (patient_name, gender, patient_age, symptoms, preliminary_diagnosis,
            patient_account, workflow_step, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, 'patient_entry', ?, ?)""",
        (
            data["patient_name"],
            data.get("gender", ""),
            data.get("patient_age"),
            data.get("symptoms", ""),
            data.get("preliminary_diagnosis", ""),
            data.get("patient_account", ""),
            now,
            now,
        ),
    )
    record_id = c.lastrowid
    conn.commit()
    conn.close()
    return record_id


def update_record(record_id: int, fields: dict[str, Any]) -> None:
    if not fields:
        return
    fields["updated_at"] = _now()
    columns = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [record_id]
    conn = get_connection()
    conn.execute(f"UPDATE medical_records SET {columns} WHERE id = ?", values)
    conn.commit()
    conn.close()


def get_record(record_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM medical_records WHERE id = ?", (record_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_records(limit: int = 100) -> list[dict[str, Any]]:
    return list_archive_records(limit)


def list_archive_records(limit: int = 200) -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM medical_records ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def search_records(
    patient_name: str = "",
    exam_no: str = "",
    completed_only: bool = False,
    limit: int = 200,
) -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM medical_records WHERE 1=1"
    params: list[Any] = []
    if patient_name.strip():
        sql += " AND patient_name LIKE ?"
        params.append(f"%{patient_name.strip()}%")
    if exam_no.strip():
        sql += " AND exam_no LIKE ?"
        params.append(f"%{exam_no.strip()}%")
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    records = [dict(r) for r in rows]
    if completed_only:
        records = [r for r in records if is_record_complete(r)]
    return records


def list_completed_records(limit: int = 100) -> list[dict[str, Any]]:
    return [r for r in list_archive_records(limit) if is_record_complete(r)]


DEFAULT_PATIENT_ACCOUNTS = ["patient"]


def list_patient_accounts() -> list[str]:
    accounts = set(DEFAULT_PATIENT_ACCOUNTS)
    conn = get_connection()
    rows = conn.execute(
        "SELECT DISTINCT patient_account FROM medical_records WHERE patient_account IS NOT NULL AND patient_account != ''"
    ).fetchall()
    conn.close()
    accounts.update(r[0] for r in rows)
    return sorted(accounts)


def is_record_complete(record: dict[str, Any]) -> bool:
    status = get_record_step_status(record)
    return all(status.values())


WORKFLOW_STEPS = [
    ("patient_entry", "患者信息录入"),
    ("image_upload", "影像描述上传"),
    ("ai_analysis", "AI分析"),
    ("diagnosis_suggestion", "诊断建议生成"),
    ("doctor_review", "医生审核"),
    ("report_generation", "报告生成"),
]

STEP_NAME_BY_ID = {step_id: name for step_id, name in WORKFLOW_STEPS}


def get_record_step_status(record: dict[str, Any]) -> dict[str, bool]:
    return {
        "患者信息录入": bool(record.get("patient_name")),
        "影像描述上传": bool(record.get("description")),
        "AI分析": bool(record.get("analysis_result")),
        "诊断建议生成": bool(record.get("diagnosis_suggestion")),
        "医生审核": bool(record.get("doctor_reviewed")),
        "报告生成": bool(record.get("report_content")),
    }


def infer_workflow_step(record: dict[str, Any]) -> str:
    status = get_record_step_status(record)
    for step_id, step_name in WORKFLOW_STEPS:
        if not status.get(step_name):
            return step_id
    return "completed"


def get_progress_label(record: dict[str, Any]) -> str:
    if is_record_complete(record):
        return "已全部完成"
    step_id = infer_workflow_step(record)
    return f"进行中：{STEP_NAME_BY_ID.get(step_id, step_id)}"


def persist_workflow_step(record_id: int) -> None:
    record = get_record(record_id)
    if record:
        update_record(record_id, {"workflow_step": infer_workflow_step(record)})


def list_pending_reviews() -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT * FROM medical_records
           WHERE diagnosis_suggestion IS NOT NULL AND diagnosis_suggestion != ''
           AND (doctor_reviewed = 0 OR doctor_reviewed IS NULL)
           ORDER BY created_at DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_records_by_account(account: str, reviewed: bool | None = None) -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM medical_records WHERE patient_account = ?"
    params: list[Any] = [account]
    if reviewed is True:
        sql += " AND doctor_reviewed = 1"
    elif reviewed is False:
        sql += " AND (doctor_reviewed = 0 OR doctor_reviewed IS NULL)"
    sql += " ORDER BY created_at DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_patient_profiles(limit: int = 200) -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT * FROM medical_records
           WHERE id IN (
               SELECT MAX(id) FROM medical_records GROUP BY patient_name
           )
           ORDER BY created_at DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_patient_into_workflow(record: dict) -> dict:
    lesion = parse_json_field(record.get("lesion_info"))
    keywords = parse_json_field(record.get("keywords"))
    return {
        "record_id": record.get("id"),
        "patient_name": record.get("patient_name", ""),
        "gender": record.get("gender", "男"),
        "patient_age": record.get("patient_age", 0),
        "symptoms": record.get("symptoms", ""),
        "preliminary_diagnosis": record.get("preliminary_diagnosis", ""),
        "patient_account": record.get("patient_account", ""),
        "exam_no": record.get("exam_no", ""),
        "exam_type": record.get("exam_type") or "胸部CT",
        "exam_body_part": record.get("exam_body_part", ""),
        "exam_time": record.get("exam_time", ""),
        "image_path": record.get("image_path", ""),
        "image_name": "",
        "description": record.get("description", ""),
        "description_lang": record.get("description_lang", "zh"),
        "keywords": keywords if isinstance(keywords, list) else [],
        "lesion_info": lesion if isinstance(lesion, dict) else {},
        "ai_result": parse_ai_diagnosis(record.get("ai_diagnosis")),
        "analysis_result": record.get("analysis_result", ""),
        "diagnosis_suggestion": record.get("diagnosis_suggestion", ""),
        "doctor_reviewed": bool(record.get("doctor_reviewed")),
        "doctor_verified": record.get("doctor_verified", ""),
        "doctor_notes": record.get("doctor_notes", ""),
        "analysis_running": False,
    }


def save_report(record_id: int, report_content: str) -> None:
    update_record(
        record_id,
        {"report_content": report_content, "workflow_step": "completed"},
    )
    record = get_record(record_id)
    if record and is_record_complete(record):
        add_clinical_case_from_record(record)


def _delete_record_files(record: dict[str, Any]) -> None:
    image_path = record.get("image_path")
    if not image_path:
        return
    img = Path(image_path)
    if not img.is_absolute():
        img = Path(__file__).parent.parent / image_path
    if img.exists():
        try:
            img.unlink()
        except OSError:
            pass


def _record_ids_for_delete(record_id: int, cascade_account: bool = True) -> list[int]:
    record = get_record(record_id)
    if not record:
        return []
    ids = [record_id]
    account = (record.get("patient_account") or "").strip()
    if cascade_account and account:
        for row in list_records_by_account(account):
            rid = row.get("id")
            if rid and rid not in ids:
                ids.append(rid)
    return ids


def delete_record(record_id: int, cascade_account: bool = True) -> bool:
    """删除病历；默认连同同一患者账户下的全部档案一并删除。"""
    ids = _record_ids_for_delete(record_id, cascade_account=cascade_account)
    if not ids:
        return False

    for rid in ids:
        rec = get_record(rid)
        if rec:
            _delete_record_files(rec)

    conn = get_connection()
    placeholders = ",".join("?" * len(ids))
    conn.execute(f"DELETE FROM doctor_feedback WHERE record_id IN ({placeholders})", ids)
    conn.execute(f"DELETE FROM clinical_cases WHERE source_record_id IN ({placeholders})", ids)
    conn.execute(f"DELETE FROM medical_records WHERE id IN ({placeholders})", ids)
    conn.commit()
    conn.close()
    return True


def parse_ai_diagnosis(raw: str | None) -> dict:
    return parse_json_field(raw) or {}


def parse_json_field(raw: Any) -> Any:
    if not raw:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None


# ---------- 典型案例库 ----------


def resolve_lesion_info(record: dict) -> dict:
    """与结果存储报告一致：优先 AI 分析病变信息，不用描述文本重新抽取。"""
    from nlp.text_preprocess import merge_lesion_info

    ai = parse_ai_diagnosis(record.get("ai_diagnosis"))
    ai_lesion = (ai or {}).get("lesion_info") or {}
    column_lesion = parse_json_field(record.get("lesion_info")) or {}
    return merge_lesion_info(column_lesion, ai_lesion)


def get_clinical_case_by_source(source_record_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM clinical_cases WHERE source_record_id = ?",
        (source_record_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def add_clinical_case(data: dict[str, Any]) -> int:
    conn = get_connection()
    c = conn.cursor()
    now = _now()
    c.execute(
        """INSERT INTO clinical_cases
           (exam_type, exam_body_part, description, diagnosis, keywords, lesion_info, source_record_id, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            data.get("exam_type", ""),
            data.get("exam_body_part", ""),
            data.get("description", ""),
            data.get("diagnosis", ""),
            json.dumps(data.get("keywords", []), ensure_ascii=False),
            json.dumps(data.get("lesion_info", {}), ensure_ascii=False),
            data.get("source_record_id"),
            now,
        ),
    )
    case_id = c.lastrowid
    conn.commit()
    conn.close()
    return case_id


def add_clinical_case_from_record(record: dict) -> int:
    """报告完成时写入/更新典型案例，病变信息与结果存储保持一致。"""
    from nlp.text_preprocess import extract_keywords

    ai = parse_ai_diagnosis(record.get("ai_diagnosis"))
    diagnosis = record.get("doctor_verified") or ai.get("top_prediction", "")
    description = (record.get("description") or "").strip()
    lesion_info = resolve_lesion_info(record)
    keywords = parse_json_field(record.get("keywords")) or ai.get("keywords") or []
    if description and not keywords:
        keywords = extract_keywords(description)

    payload = {
        "exam_type": record.get("exam_type", ""),
        "exam_body_part": record.get("exam_body_part", ""),
        "description": description,
        "diagnosis": diagnosis,
        "keywords": keywords if isinstance(keywords, list) else [],
        "lesion_info": lesion_info,
        "source_record_id": record.get("id"),
    }

    source_id = record.get("id")
    existing = get_clinical_case_by_source(source_id) if source_id else None
    if existing:
        conn = get_connection()
        conn.execute(
            """UPDATE clinical_cases
               SET exam_type=?, exam_body_part=?, description=?, diagnosis=?,
                   keywords=?, lesion_info=?
               WHERE source_record_id=?""",
            (
                payload["exam_type"],
                payload["exam_body_part"],
                payload["description"],
                payload["diagnosis"],
                json.dumps(payload["keywords"], ensure_ascii=False),
                json.dumps(payload["lesion_info"], ensure_ascii=False),
                source_id,
            ),
        )
        conn.commit()
        conn.close()
        return int(existing["id"])

    return add_clinical_case(payload)


def search_clinical_cases(
    keyword: str = "",
    exam_type: str = "",
    diagnosis: str = "",
    limit: int = 50,
) -> list[dict[str, Any]]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM clinical_cases WHERE 1=1"
    params: list[Any] = []
    if keyword.strip():
        sql += " AND (description LIKE ? OR diagnosis LIKE ? OR keywords LIKE ?)"
        kw = f"%{keyword.strip()}%"
        params.extend([kw, kw, kw])
    if exam_type.strip():
        sql += " AND exam_type = ?"
        params.append(exam_type.strip())
    if diagnosis.strip():
        sql += " AND diagnosis LIKE ?"
        params.append(f"%{diagnosis.strip()}%")
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_clinical_cases(limit: int = 100) -> list[dict[str, Any]]:
    return search_clinical_cases(limit=limit)


# ---------- 医生反馈与统计 ----------


def save_doctor_feedback(
    record_id: int,
    ai_prediction: str,
    doctor_verified: str,
    agreed: bool,
    exam_type: str = "",
    analysis_duration_sec: float | None = None,
) -> None:
    conn = get_connection()
    conn.execute(
        """INSERT INTO doctor_feedback
           (record_id, exam_type, ai_prediction, doctor_verified, agreed, analysis_duration_sec, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            record_id,
            exam_type,
            ai_prediction,
            doctor_verified,
            1 if agreed else 0,
            analysis_duration_sec,
            _now(),
        ),
    )
    conn.commit()
    conn.close()


def upsert_doctor_feedback(
    record_id: int,
    ai_prediction: str,
    doctor_verified: str,
    agreed: bool,
    exam_type: str = "",
    analysis_duration_sec: float | None = None,
) -> None:
    """更新已有反馈；无记录时新建（保证统计与审核信息一致）。"""
    conn = get_connection()
    cur = conn.execute(
        """UPDATE doctor_feedback
           SET exam_type=?, ai_prediction=?, doctor_verified=?, agreed=?, analysis_duration_sec=?
           WHERE record_id=?""",
        (
            exam_type,
            ai_prediction,
            doctor_verified,
            1 if agreed else 0,
            analysis_duration_sec,
            record_id,
        ),
    )
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        save_doctor_feedback(
            record_id,
            ai_prediction,
            doctor_verified,
            agreed,
            exam_type,
            analysis_duration_sec,
        )


def update_patient_profile(
    record_id: int,
    *,
    patient_name: str,
    gender: str,
    patient_age: int,
    symptoms: str,
    preliminary_diagnosis: str,
    doctor_verified: str | None = None,
    ai_agreed: bool | None = None,
) -> bool:
    """
    修改患者基本信息与医生确诊，并同步报告、典型案例库、统计分析。
    """
    record = get_record(record_id)
    if not record:
        return False

    from agent.diagnosis_agent import generate_treatment_plan

    fields: dict[str, Any] = {
        "patient_name": patient_name.strip(),
        "gender": gender.strip(),
        "patient_age": patient_age,
        "symptoms": symptoms.strip(),
        "preliminary_diagnosis": preliminary_diagnosis.strip(),
    }

    ai = parse_ai_diagnosis(record.get("ai_diagnosis"))
    ai_pred = (ai.get("top_prediction") or "").strip()

    if record.get("doctor_reviewed"):
        dv = (doctor_verified if doctor_verified is not None else record.get("doctor_verified") or "").strip()
        agreed = ai_agreed if ai_agreed is not None else (dv == ai_pred)
        fields["doctor_verified"] = dv
        fields["diagnosis_suggestion"] = generate_treatment_plan(dv or ai_pred or "正常")
        upsert_doctor_feedback(
            record_id,
            ai_prediction=ai_pred,
            doctor_verified=dv,
            agreed=agreed,
            exam_type=record.get("exam_type", ""),
            analysis_duration_sec=record.get("analysis_duration_sec"),
        )

    update_record(record_id, fields)

    record = get_record(record_id)
    if not record:
        return False

    if record.get("report_content") or is_record_complete(record):
        from frontend.components.report_doc import build_report_plaintext

        update_record(record_id, {"report_content": build_report_plaintext(record)})
        record = get_record(record_id)
        if record and is_record_complete(record):
            add_clinical_case_from_record(record)

    return True


def get_diagnosis_statistics() -> dict[str, Any]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row

    total_records = conn.execute("SELECT COUNT(*) FROM medical_records").fetchone()[0]
    completed = len(list_completed_records(500))
    pending_review = conn.execute(
        """SELECT COUNT(*) FROM medical_records
           WHERE diagnosis_suggestion IS NOT NULL AND diagnosis_suggestion != ''
           AND (doctor_reviewed = 0 OR doctor_reviewed IS NULL)"""
    ).fetchone()[0]

    fb_rows = conn.execute("SELECT * FROM doctor_feedback").fetchall()
    conn.close()

    feedbacks = [dict(r) for r in fb_rows]
    total_fb = len(feedbacks)
    agreed = sum(1 for f in feedbacks if f.get("agreed"))
    accuracy = (agreed / total_fb * 100) if total_fb else 0.0

    durations = [f["analysis_duration_sec"] for f in feedbacks if f.get("analysis_duration_sec")]
    avg_duration = sum(durations) / len(durations) if durations else 0.0

    by_exam: dict[str, dict] = {}
    for f in feedbacks:
        et = f.get("exam_type") or "未知"
        by_exam.setdefault(et, {"total": 0, "agreed": 0})
        by_exam[et]["total"] += 1
        if f.get("agreed"):
            by_exam[et]["agreed"] += 1

    by_disease: dict[str, int] = {}
    for f in feedbacks:
        d = f.get("doctor_verified") or "未知"
        by_disease[d] = by_disease.get(d, 0) + 1

    case_count = len(list_clinical_cases(500))

    return {
        "total_records": total_records,
        "completed_records": completed,
        "pending_review": pending_review,
        "feedback_count": total_fb,
        "ai_accuracy_pct": round(accuracy, 1),
        "avg_analysis_sec": round(avg_duration, 2),
        "by_exam_type": by_exam,
        "by_disease": by_disease,
        "case_count": case_count,
    }
