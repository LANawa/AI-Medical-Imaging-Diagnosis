"""
将 data/数据集/_archive、_downloads 迁移为中文目录（data/归档备份、data/下载暂存）。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.data_paths import (
    ARCHIVE_DIR,
    DATASET_DIR,
    DOWNLOAD_RAW,
    LEGACY_ARCHIVE,
    LEGACY_DOWNLOADS,
    STAGING_DIR,
)


def migrate(dry_run: bool = False) -> list[str]:
    actions: list[str] = []

    if LEGACY_ARCHIVE.exists() and any(LEGACY_ARCHIVE.iterdir()):
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        for item in LEGACY_ARCHIVE.iterdir():
            dst = ARCHIVE_DIR / item.name
            if dst.exists():
                actions.append(f"[跳过] 归档已存在: {item.name}")
                continue
            actions.append(f"移动 数据集/_archive/{item.name} -> 归档备份/{item.name}")
            if not dry_run:
                shutil.move(str(item), str(dst))
        if not dry_run and LEGACY_ARCHIVE.exists() and not any(LEGACY_ARCHIVE.iterdir()):
            LEGACY_ARCHIVE.rmdir()
            actions.append("删除空目录 数据集/_archive")

    if LEGACY_DOWNLOADS.exists():
        DOWNLOAD_RAW.parent.mkdir(parents=True, exist_ok=True)
        legacy_raw = LEGACY_DOWNLOADS / "raw"
        src_root = legacy_raw if legacy_raw.exists() else LEGACY_DOWNLOADS
        for item in src_root.iterdir():
            if item.name == "_staging":
                dst = STAGING_DIR
            else:
                dst = DOWNLOAD_RAW / item.name
            if dst.exists():
                actions.append(f"[跳过] 下载暂存已存在: {item.name}")
                continue
            actions.append(f"移动 数据集/_downloads/.../{item.name} -> 下载暂存/.../{item.name}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(dst))
        if not dry_run and LEGACY_DOWNLOADS.exists():
            try:
                shutil.rmtree(LEGACY_DOWNLOADS, ignore_errors=True)
                actions.append("删除旧目录 数据集/_downloads")
            except Exception as e:
                actions.append(f"[警告] 未能删除 _downloads: {e}")

    return actions


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="迁移数据集辅助目录为中文路径")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print("=" * 56)
    print("数据目录迁移（_archive/_downloads -> 中文目录）")
    print("=" * 56)
    actions = migrate(dry_run=args.dry_run)
    if not actions:
        print("无需迁移（已是新结构或目录为空）")
    else:
        for a in actions:
            print(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
