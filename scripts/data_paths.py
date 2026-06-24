"""数据目录统一路径"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 训练图片：data/数据集/{检查类型}/{病种}/  （仅放可训练图片）
DATASET_DIR = ROOT / "data" / "数据集"

# 辅助目录（已迁出 数据集，中文命名）
ARCHIVE_DIR = ROOT / "data" / "归档备份"
DOWNLOAD_RAW = ROOT / "data" / "下载暂存" / "raw"
STAGING_DIR = DOWNLOAD_RAW / "暂存区"

# 旧路径（迁移后若仍存在则脚本会自动兼容）
LEGACY_ARCHIVE = DATASET_DIR / "_archive"
LEGACY_DOWNLOADS = DATASET_DIR / "_downloads"

# 文档类元数据（清单、日志、标注 CSV 等）
DOC_DATASET_DIR = ROOT / "data" / "文档数据集"
DOC_MANIFEST_PATH = DOC_DATASET_DIR / "external_manifest" / "datasets.json"
DOC_DOWNLOAD_LOG = DOC_DATASET_DIR / "download_log" / "download_log.json"

DOWNLOAD_LOG = DOC_DOWNLOAD_LOG
MANIFEST_PATH = DOC_MANIFEST_PATH
EXTERNAL_RAW = DOWNLOAD_RAW

# 训练索引
MERGED_INDEX = ROOT / "data" / "image_train_index.json"
DATA_OVERVIEW = ROOT / "data" / "数据集总览.json"

# 新增 X 光骨伤病种
BONE_INJURY_LABELS = (
    "手臂骨折",
    "手掌骨折",
    "脊椎骨折",
    "腿部骨折",
    "脚部骨折",
    "关节脱位",
)

# 医学知识库 / 典型案例库
MEDICAL_KB_DIR = ROOT / "data" / "医学知识库"
CASE_LIBRARY_DIR = ROOT / "data" / "典型案例库"
KB_DOWNLOADED = MEDICAL_KB_DIR / "downloaded_knowledge.json"
KB_LEARNED = MEDICAL_KB_DIR / "knowledge_learned.json"
CASES_DOWNLOADED = CASE_LIBRARY_DIR / "downloaded_cases.jsonl"
CASES_DATASET = CASE_LIBRARY_DIR / "dataset_reference_cases.json"
CASES_LEARNED_META = CASE_LIBRARY_DIR / "learn_meta.json"
FEEDBACK_CORRECTIONS = ROOT / "data" / "feedback_corrections.jsonl"

# 扫描训练集时跳过的目录名（辅助目录勿放入 数据集）
DATASET_SKIP_DIRS = {
    "_archive",
    "_downloads",
    "归档备份",
    "下载暂存",
}


def resolve_archive_dir() -> Path:
    if ARCHIVE_DIR.exists():
        return ARCHIVE_DIR
    return LEGACY_ARCHIVE


def resolve_download_raw() -> Path:
    if DOWNLOAD_RAW.exists():
        return DOWNLOAD_RAW
    legacy = LEGACY_DOWNLOADS / "raw"
    return legacy if legacy.exists() else DOWNLOAD_RAW
