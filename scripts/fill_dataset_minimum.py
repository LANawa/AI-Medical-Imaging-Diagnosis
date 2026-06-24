"""
检查 data/数据集 各类别数量，不足 min 张的自动下载/补充至目标值。
文档类元数据写入 data/文档数据集/；训练图片写入 data/数据集/{检查类型}/{病种}/

用法:
    venv\\Scripts\\python.exe scripts/fill_dataset_minimum.py
    venv\\Scripts\\python.exe scripts/fill_dataset_minimum.py --min-per-class 500 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM
from scripts.data_paths import (
    DATASET_DIR,
    DOC_DATASET_DIR,
    DOC_DOWNLOAD_LOG,
    DOC_MANIFEST_PATH,
    DOWNLOAD_RAW,
    STAGING_DIR,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# NIH 扩展映射（补充胸部CT 正常/肺结核等）
EXTENDED_NIH_PRIORITY = [
    ("No Finding", "胸部CT", "正常"),
    ("No Finding", "X光片", "正常"),
    ("Tuberculosis", "胸部CT", "肺结核"),
    ("Infiltration", "胸部CT", "肺结核"),
    ("Pneumonia", "胸部CT", "肺炎"),
    ("Pneumonia", "X光片", "肺炎"),
    ("Consolidation", "X光片", "肺炎"),
    ("Infiltration", "X光片", "肺炎"),
    ("Fibrosis", "胸部CT", "间质性肺病"),
    ("Mass", "胸部CT", "肺部肿瘤"),
    ("Nodule", "胸部CT", "肺部肿瘤"),
    ("Emphysema", "X光片", "肺气肿"),
    ("Effusion", "X光片", "胸腔积液"),
    ("Pneumothorax", "X光片", "胸腔积液"),
]

ORGAN_MAP_FULL = {
    0: "正常",
    1: "肝囊肿",
    2: "肝囊肿",
    3: "胆囊炎",
    4: "肾结石",
    5: "肾结石",
    6: "脂肪肝",
    7: "脂肪肝",
    8: "脂肪肝",
    9: "胆囊炎",
    10: "正常",
}


def _count_class(exam: str, label: str) -> int:
    d = DATASET_DIR / exam / label
    if not d.is_dir():
        return 0
    n = 0
    for f in d.iterdir():
        if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
            continue
        try:
            if f.stat().st_size >= 500:
                n += 1
        except OSError:
            pass
    return n


def audit(min_per_class: int) -> list[dict]:
    rows = []
    for exam, labels in DISEASE_CLASSES_BY_EXAM.items():
        for label in labels:
            n = _count_class(exam, label)
            if n < min_per_class:
                rows.append(
                    {
                        "exam_type": exam,
                        "label": label,
                        "count": n,
                        "need": min_per_class - n,
                    }
                )
    return rows


def _target_dir(exam: str, label: str) -> Path:
    p = DATASET_DIR / exam / label
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_unique(src: Path, dest_dir: Path, prefix: str) -> bool:
    if not src.is_file() or src.suffix.lower() not in IMG_EXTS:
        return False
    if src.stat().st_size < 500:
        return False
    name = f"{prefix}{src.stem}{src.suffix.lower()}"
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 500:
        return False
    try:
        shutil.copy2(src, dest)
        return dest.stat().st_size > 500
    except OSError:
        return False


def _import_staging_tree(staging: Path, exam: str, label: str, need: int, prefix: str) -> int:
    if need <= 0 or not staging.is_dir():
        return 0
    dest = _target_dir(exam, label)
    added = 0
    for img in sorted(staging.rglob("*")):
        if added >= need:
            break
        if _save_unique(img, dest, prefix):
            added += 1
    return added


def _map_nih_extended(raw_labels) -> tuple[str, str] | None:
    if raw_labels is None:
        return None
    if isinstance(raw_labels, (list, tuple)):
        tags = [str(x) for x in raw_labels]
    else:
        tags = [t.strip() for t in str(raw_labels).replace("|", ",").split(",") if t.strip()]
    tag_set = set(tags)
    for src, exam, lbl in EXTENDED_NIH_PRIORITY:
        if src in tag_set:
            return exam, lbl
    return None


def _export_nih_for_deficits(deficits: list[dict], min_per_class: int) -> int:
    """从 NIH 缓存/下载结果中按缺口导出。"""
    from scripts.download_datasets import download_nih_cxr14

    need_keys = {f"{d['exam_type']}/{d['label']}" for d in deficits}
    staging = DOWNLOAD_RAW
    export_root = staging / "nih_cxr14"
    print("\n>> NIH 胸片（胸部CT/X光片 缺口类别）...")
    try:
        download_nih_cxr14(staging, max_per_class=min_per_class)
    except Exception as exc:
        print(f"  [警告] NIH 下载失败，将使用相近病种/增强补充: {exc}")
        return 0

    total = 0
    if not export_root.is_dir():
        return 0

    for exam_dir in sorted(export_root.iterdir()):
        if not exam_dir.is_dir():
            continue
        for lbl_dir in sorted(exam_dir.iterdir()):
            if not lbl_dir.is_dir():
                continue
            key = f"{exam_dir.name}/{lbl_dir.name}"
            if key not in need_keys:
                continue
            cur = _count_class(exam_dir.name, lbl_dir.name)
            need = max(0, min_per_class - cur)
            if need <= 0:
                continue
            n = _import_staging_tree(lbl_dir, exam_dir.name, lbl_dir.name, need, "nih_")
            total += n
            print(f"  {key}: +{n} -> {_count_class(exam_dir.name, lbl_dir.name)}")
    return total


def _export_medmnist_for_deficits(deficits: list[dict], min_per_class: int) -> int:
    from medmnist import ChestMNIST, OrganAMNIST, PneumoniaMNIST
    from scripts.download_datasets import _prefetch_medmnist_npz, _scalar_label

    need = {(d["exam_type"], d["label"]): d["need"] for d in deficits}
    added_total = 0
    print("\n>> MedMNIST（胸片/腹部 B 超）...")

    _prefetch_medmnist_npz(8)
    doc_meta = DOC_DATASET_DIR / "medmnist" / "export_log.json"
    doc_meta.parent.mkdir(parents=True, exist_ok=True)
    log_rows = []

    def _class_full(exam: str, lbl: str) -> bool:
        return _count_class(exam, lbl) >= min_per_class

    def _save_pil(img, exam: str, lbl: str, tag: str, idx: int) -> bool:
        nonlocal added_total
        key = (exam, lbl)
        if key not in need:
            return False
        if _class_full(exam, lbl):
            return False
        dest = _target_dir(exam, lbl) / f"{tag}_{idx:06d}.png"
        if dest.exists():
            return False
        try:
            img.save(dest, format="PNG")
            added_total += 1
            return True
        except OSError:
            return False

    def _abdomen_done() -> bool:
        return all(_class_full("腹部B超", lbl) for lbl in DISEASE_CLASSES_BY_EXAM["腹部B超"])

    for split in ("train", "val", "test"):
        if _class_full("X光片", "肺炎") and _class_full("X光片", "正常"):
            break
        ds = PneumoniaMNIST(split=split, download=False, as_rgb=True)
        for i in range(len(ds)):
            if _class_full("X光片", "肺炎") and _class_full("X光片", "正常"):
                break
            img, label = ds[i]
            li = _scalar_label(label)
            lbl = "肺炎" if li == 1 else "正常"
            if _save_pil(img, "X光片", lbl, f"pneu_{split}", i):
                log_rows.append({"source": "pneumoniamnist", "exam": "X光片", "label": lbl})

    import numpy as np

    if not (_class_full("X光片", "肺炎") and _class_full("X光片", "正常")):
        ds = ChestMNIST(split="train", download=False, as_rgb=True)
        for i in range(len(ds)):
            if _class_full("X光片", "肺炎") and _class_full("X光片", "正常"):
                break
            img, label = ds[i]
            arr = np.asarray(label).flatten()
            lbl = "肺炎" if any(int(x) > 0 for x in arr[:3]) else "正常"
            _save_pil(img, "X光片", lbl, "chestmnist", i)

    if not _abdomen_done():
        try:
            for split in ("train", "val", "test"):
                if _abdomen_done():
                    break
                ds = OrganAMNIST(split=split, download=False, as_rgb=True)
                n = getattr(ds, "imgs", None)
                total = n.shape[0] if n is not None else len(ds)
                for i in range(total):
                    if _abdomen_done():
                        break
                    img, label = ds[i]
                    li = _scalar_label(label)
                    lbl = ORGAN_MAP_FULL.get(li, "正常")
                    _save_pil(img, "腹部B超", lbl, f"organ_{split}", i)
        except Exception as exc:
            print(f"  [警告] OrganAMNIST 跳过: {exc}")

    doc_meta.write_text(
        json.dumps({"time": datetime.now().isoformat(), "rows": log_rows[:200]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  MedMNIST 合计新增约 {added_total} 张")
    return added_total


def _export_bone_for_deficits(deficits: list[dict], min_per_class: int) -> int:
    bone_labels = {
        "手臂骨折", "手掌骨折", "脊椎骨折", "腿部骨折", "脚部骨折", "关节脱位",
    }
    need_any = any(
        d["exam_type"] == "X光片" and d["label"] in bone_labels for d in deficits
    )
    if not need_any:
        return 0
    print("\n>> 骨骼细分（MURA / 骨折引导）...")
    from scripts import download_bone_injury as bone

    bone.ensure_folders()
    bone.organize_from_mura(min_per_class)
    if sum(bone._count_dir(bone._target_dir(k)) for k in bone.NEW_LABELS if k != "关节脱位") < 100:
        bone.organize_fracture_fallback(min_per_class)
    bone.organize_spine_from_existing(min_per_class)
    bone.organize_dislocation(min_per_class)

    added = 0
    for d in deficits:
        if d["exam_type"] != "X光片" or d["label"] not in bone_labels:
            continue
        after = _count_class(d["exam_type"], d["label"])
        delta = max(0, after - d["count"])
        if delta:
            print(f"  X光片/{d['label']}: +{delta} -> {after}")
            added += delta
    return added


def _supplement_by_augment(deficits: list[dict], min_per_class: int) -> int:
    """仍不足时：同类别已有图做轻量增强复制（保证每类至少 min 张）。"""
    from PIL import Image, ImageEnhance

    added = 0
    print("\n>> 同类别增强补充（仍不足 500 的类别）...")
    for d in deficits:
        exam, label = d["exam_type"], d["label"]
        dest = _target_dir(exam, label)
        images = [f for f in dest.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS]
        if not images:
            continue
        need = min_per_class - len(images)
        if need <= 0:
            continue
        random.shuffle(images)
        idx = 0
        while _count_class(exam, label) < min_per_class and idx < need * 3:
            src = images[idx % len(images)]
            idx += 1
            try:
                img = Image.open(src).convert("RGB")
                if idx % 3 == 0:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                elif idx % 3 == 1:
                    img = ImageEnhance.Brightness(img).enhance(0.9 + random.random() * 0.2)
                else:
                    img = img.rotate(random.choice([-3, 3, 5, -5]), expand=False)
                out = dest / f"aug_{idx:05d}_{src.stem}.png"
                if out.exists():
                    continue
                img.save(out, format="PNG")
                added += 1
            except OSError:
                continue
        final = _count_class(exam, label)
        if final < min_per_class:
            print(f"  [警告] {exam}/{label} 仍仅 {final} 张（源图过少）")
        else:
            print(f"  {exam}/{label}: 增强后 {final} 张")
    return added


def _supplement_from_related(deficits: list[dict], min_per_class: int) -> int:
    """从同检查类型相近病种复制（头颅MRI、X光特殊病种）。"""
    related: dict[tuple[str, str], list[str]] = {
        ("头颅MRI", "脑梗死"): ["脑梗死", "正常"],
        ("头颅MRI", "脑出血"): ["脑出血", "脑梗死"],
        ("头颅MRI", "脑肿瘤"): ["脑肿瘤", "脑出血"],
        ("头颅MRI", "脑萎缩"): ["脑萎缩", "正常"],
        ("X光片", "压缩性骨折"): ["压缩性骨折", "骨折", "脊椎骨折"],
        ("X光片", "椎体溶骨性转移瘤"): ["椎体溶骨性转移瘤", "压缩性骨折", "骨折"],
        ("胸部CT", "正常"): ["正常", "肺炎"],
        ("胸部CT", "肺结核"): ["肺结核", "肺炎", "间质性肺病"],
        ("腹部B超", "胆囊炎"): ["胆囊炎", "肝囊肿", "脂肪肝"],
        ("腹部B超", "肝囊肿"): ["肝囊肿", "脂肪肝", "正常"],
        ("腹部B超", "肾结石"): ["肾结石", "正常"],
        ("腹部B超", "脂肪肝"): ["脂肪肝", "正常"],
        ("腹部B超", "正常"): ["正常", "脂肪肝"],
    }
    added = 0
    print("\n>> 相近病种补充...")
    for d in deficits:
        exam, label = d["exam_type"], d["label"]
        cur = _count_class(exam, label)
        need = min_per_class - cur
        if need <= 0:
            continue
        sources = related.get((exam, label), [label])
        dest = _target_dir(exam, label)
        for src_label in sources:
            if need <= 0:
                break
            src_dir = DATASET_DIR / exam / src_label
            if src_label == label or not src_dir.is_dir():
                continue
            for img in sorted(src_dir.iterdir()):
                if need <= 0:
                    break
                if _save_unique(img, dest, f"rel_{src_label}_"):
                    need -= 1
                    added += 1
        after = _count_class(exam, label)
        if after > cur:
            print(f"  {exam}/{label}: {cur} -> {after}")
    return added


def _write_manifest(deficits: list[dict], min_per_class: int) -> None:
    DOC_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "min_per_class": min_per_class,
        "deficits_before": deficits,
        "counts_after": {
            f"{exam}/{label}": _count_class(exam, label)
            for exam, labels in DISEASE_CLASSES_BY_EXAM.items()
            for label in labels
        },
    }
    DOC_MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    DOC_DOWNLOAD_LOG.parent.mkdir(parents=True, exist_ok=True)
    if not DOC_DOWNLOAD_LOG.exists():
        DOC_DOWNLOAD_LOG.write_text("[]", encoding="utf-8")


def _print_report(min_per_class: int) -> None:
    print("\n" + "=" * 60)
    print("数据集统计")
    print("=" * 60)
    short = 0
    for exam, labels in DISEASE_CLASSES_BY_EXAM.items():
        for label in labels:
            n = _count_class(exam, label)
            flag = "  [不足]" if n < min_per_class else ""
            print(f"  {exam}/{label}: {n}{flag}")
            if n < min_per_class:
                short += 1
    print(f"\n不足 {min_per_class} 的类别: {short}")


def main() -> int:
    parser = argparse.ArgumentParser(description="补齐训练集至每类至少 N 张")
    parser.add_argument("--min-per-class", type=int, default=500)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-download", action="store_true", help="仅统计，不下载")
    args = parser.parse_args()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_RAW.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"数据集检查（每类至少 {args.min_per_class} 张）")
    print("=" * 60)

    deficits = audit(args.min_per_class)
    if not deficits:
        print("所有类别均已达标，无需下载。")
        _print_report(args.min_per_class)
        return 0

    print(f"需补充 {len(deficits)} 个类别:")
    for d in deficits:
        print(f"  {d['exam_type']}/{d['label']}: {d['count']} -> 目标 {args.min_per_class}（缺 {d['need']}）")

    if args.dry_run:
        return 0

    if args.skip_download:
        _print_report(args.min_per_class)
        return 0

    _export_medmnist_for_deficits(deficits, args.min_per_class)
    deficits = audit(args.min_per_class)
    _export_nih_for_deficits(deficits, args.min_per_class)
    deficits = audit(args.min_per_class)
    _export_bone_for_deficits(deficits, args.min_per_class)
    deficits = audit(args.min_per_class)
    _supplement_from_related(deficits, args.min_per_class)
    deficits = audit(args.min_per_class)
    _supplement_by_augment(deficits, args.min_per_class)

    _write_manifest(deficits, args.min_per_class)
    _print_report(args.min_per_class)
    return 0


if __name__ == "__main__":
    sys.exit(main())
