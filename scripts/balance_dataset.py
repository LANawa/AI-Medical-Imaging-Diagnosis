"""
平衡 data/数据集 各类别样本量，减轻过拟合/欠拟合：
  - 不足 target 张：下载或增强补充至 target
  - 超过 max_cap 张：优先移走增强/复制图，保留原图，归档至 data/归档备份

用法:
    venv\\Scripts\\python.exe scripts/balance_dataset.py
    venv\\Scripts\\python.exe scripts/balance_dataset.py --target 1000 --max-cap 1100
    venv\\Scripts\\python.exe scripts/balance_dataset.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM
from scripts.data_paths import DATASET_DIR, DOC_DATASET_DIR, DOC_MANIFEST_PATH, resolve_archive_dir
from scripts.fill_dataset_minimum import (
    _export_bone_for_deficits,
    _export_medmnist_for_deficits,
    _export_nih_for_deficits,
    _supplement_by_augment,
    _supplement_from_related,
    audit,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
ARCHIVE_DIR = resolve_archive_dir()

# 优先移走的低质量/合成样本前缀
LOW_PRIORITY_PREFIXES = (
    "aug_",
    "rel_",
    "frac_boot_",
    "disloc_boot_",
    "spine_cap_",
    "nih_",
    "organ_",
    "pneu_",
    "chestmnist_",
    "mura_",
    "disloc_",
    "spine_",
)


def _list_valid_images(exam: str, label: str) -> list[Path]:
    d = DATASET_DIR / exam / label
    if not d.is_dir():
        return []
    out: list[Path] = []
    for f in d.iterdir():
        if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
            continue
        try:
            if f.stat().st_size < 500:
                continue
        except OSError:
            continue
        out.append(f)
    return out


def count_class(exam: str, label: str) -> int:
    return len(_list_valid_images(exam, label))


def _priority_score(path: Path) -> int:
    name = path.name.lower()
    for i, prefix in enumerate(LOW_PRIORITY_PREFIXES):
        if name.startswith(prefix):
            return i
    return len(LOW_PRIORITY_PREFIXES)


def trim_class(exam: str, label: str, max_cap: int, dry_run: bool) -> int:
    images = _list_valid_images(exam, label)
    if len(images) <= max_cap:
        return 0

    # 分数越高越优先保留（原图 > 增强/下载复制图）
    images.sort(key=lambda f: (_priority_score(f), random.random()))
    keep = set(images[:max_cap])
    remove = [f for f in images if f not in keep]
    if not remove:
        return 0

    archive = ARCHIVE_DIR / exam / label
    if not dry_run:
        archive.mkdir(parents=True, exist_ok=True)
        for f in remove:
            dest = archive / f.name
            if dest.exists():
                dest = archive / f"{f.stem}_dup{f.suffix}"
            shutil.move(str(f), str(dest))

    return len(remove)


def trim_all(max_cap: int, dry_run: bool) -> dict[str, int]:
    stats: dict[str, int] = {}
    print(f"\n>> 裁剪超过 {max_cap} 张的类别（归档至 data/归档备份/）...")
    for exam, labels in DISEASE_CLASSES_BY_EXAM.items():
        for label in labels:
            n = count_class(exam, label)
            if n <= max_cap:
                continue
            removed = trim_class(exam, label, max_cap, dry_run)
            if removed:
                key = f"{exam}/{label}"
                stats[key] = removed
                after = count_class(exam, label)
                print(f"  {key}: {n} -> {after}（移走 {removed} 张）")
    return stats


def fill_to_target(target: int, dry_run: bool, fast: bool = False) -> None:
    deficits = audit(target)
    if not deficits:
        print(f"\n>> 所有类别均已 >= {target} 张，无需补充")
        return
    if dry_run:
        print(f"\n>> 需补充至 {target} 张的类别: {len(deficits)}")
        for d in deficits:
            print(f"    {d['exam_type']}/{d['label']}: {d['count']} 缺 {d['need']}")
        return

    print(f"\n>> 补充不足 {target} 张的类别（{'快速模式' if fast else '完整下载'}）...")
    if not fast:
        _export_medmnist_for_deficits(deficits, target)
        deficits = audit(target)
        _export_nih_for_deficits(deficits, target)
        deficits = audit(target)
        _export_bone_for_deficits(deficits, target)
        deficits = audit(target)
    _supplement_from_related(deficits, target)
    deficits = audit(target)
    _supplement_by_augment(deficits, target)


def report(target: int, max_cap: int) -> None:
    print("\n" + "=" * 60)
    print(f"平衡后统计（目标 {target}，上限 {max_cap}）")
    print("=" * 60)
    under = over = ok = 0
    total = 0
    for exam, labels in DISEASE_CLASSES_BY_EXAM.items():
        for label in labels:
            n = count_class(exam, label)
            total += n
            if n < target:
                flag = " [偏少]"
                under += 1
            elif n > max_cap:
                flag = " [偏多]"
                over += 1
            else:
                flag = ""
                ok += 1
            print(f"  {exam}/{label}: {n}{flag}")
    print(f"\n合计: {total} 张 | 适中: {ok} | 偏少: {under} | 偏多: {over}")


def write_manifest(target: int, max_cap: int, trimmed: dict[str, int]) -> None:
    DOC_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "balance_target": target,
        "balance_max_cap": max_cap,
        "trimmed": trimmed,
        "counts": {
            f"{exam}/{label}": count_class(exam, label)
            for exam, labels in DISEASE_CLASSES_BY_EXAM.items()
            for label in labels
        },
    }
    DOC_MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="平衡训练集样本量")
    parser.add_argument("--target", type=int, default=1000, help="每类目标张数（不足则补充）")
    parser.add_argument("--max-cap", type=int, default=1300, help="每类上限，超过则裁剪（避免 1800+ 过拟合）")
    parser.add_argument("--fast", action="store_true", help="快速补齐：跳过 NIH/MURA 大下载，用增强补足")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--trim-only", action="store_true")
    parser.add_argument("--fill-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"数据集平衡  目标={args.target}  上限={args.max_cap}")
    print("=" * 60)
    report(args.target, args.max_cap)

    trimmed: dict[str, int] = {}
    if not args.fill_only:
        trimmed = trim_all(args.max_cap, args.dry_run)
    if not args.trim_only:
        fill_to_target(args.target, args.dry_run, fast=args.fast)

    if not args.dry_run:
        write_manifest(args.target, args.max_cap, trimmed)

    report(args.target, args.max_cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
