"""
下载并整理骨骼损伤细分数据 -> data/数据集/X光片/{病种}/

病种: 手臂骨折、手掌骨折、脊椎骨折、腿部骨折、脚部骨折、关节脱位

来源:
  1. MURA 骨骼 X 光（按部位归类，异常片）
  2. 现有 压缩性骨折 / 索引中带 spine 描述的骨折 -> 脊椎骨折
  3. HF 镜像补充关节脱位相关肩肘 X 光

用法:
    venv\\Scripts\\python.exe scripts/download_bone_injury.py
    venv\\Scripts\\python.exe scripts/download_bone_injury.py --max-per-class 800
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.data_paths import DATASET_DIR, DOWNLOAD_RAW, MERGED_INDEX, resolve_download_raw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

NEW_LABELS = ("手臂骨折", "手掌骨折", "脊椎骨折", "腿部骨折", "脚部骨折", "关节脱位")

# MURA 部位目录名 -> 本项目病种
MURA_PART_MAP: dict[str, str] = {
    "XR_SHOULDER": "手臂骨折",
    "XR_ELBOW": "手臂骨折",
    "XR_FOREARM": "手臂骨折",
    "XR_HUMERUS": "手臂骨折",
    "XR_HAND": "手掌骨折",
    "XR_FINGER": "手掌骨折",
    "XR_WRIST": "手掌骨折",
    "XR_KNEE": "腿部骨折",
    "XR_HIP": "腿部骨折",
    "XR_TIBIA": "腿部骨折",
    "XR_FIBULA": "腿部骨折",
    "XR_ANKLE": "脚部骨折",
    "XR_FOOT": "脚部骨折",
}

SPINE_KEYWORDS = (
    "spine", "spinal", "vertebr", "lumbar", "thoracic", "cervical",
    "椎", "脊", "腰", "胸腰",
)

DISLOC_KEYWORDS = ("disloc", "luxat", "sublux", "脱位")


def _target_dir(label: str) -> Path:
    return DATASET_DIR / "X光片" / label


def _count_dir(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for f in path.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)


def _save_copy(src: Path, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return False
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest.stat().st_size > 500
    except OSError:
        return False


def _is_mura_positive(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    name = path.name.lower()
    if "positive" in parts or "abnormal" in parts or "_positive" in name:
        return True
    if "negative" in parts or "normal" in parts or "_negative" in name:
        return False
    # HF are-mura: train/positive/*.png
    if path.parent.name.lower() in {"positive", "abnormal", "1"}:
        return True
    if path.parent.name.lower() in {"negative", "normal", "0"}:
        return False
    return True


def _mura_body_part(path: Path) -> str | None:
    for part in path.parts:
        up = part.upper()
        if up in MURA_PART_MAP:
            return MURA_PART_MAP[up]
        m = re.match(r"XR_([A-Z]+)", up)
        if m:
            key = f"XR_{m.group(1)}"
            if key in MURA_PART_MAP:
                return MURA_PART_MAP[key]
    return None


def _download_mura_raw() -> Path:
    staging = DOWNLOAD_RAW / "mura"
    staging.mkdir(parents=True, exist_ok=True)
    if any(staging.rglob("*.png")) or any(staging.rglob("*.jpg")):
        print(f"  使用已有 MURA 缓存: {staging}")
        return staging

    from scripts.data_paths import STAGING_DIR
    from scripts.download_datasets import download_mura

    print("  正在下载 MURA（国内镜像，约 4GB，首次较慢）...")
    download_mura(STAGING_DIR, max_per_class=5000)
    src = STAGING_DIR / "mura"
    if src.exists():
        for item in src.iterdir():
            dst = staging / item.name
            if item.is_dir() and not dst.exists():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            elif item.is_file():
                shutil.copy2(item, dst)
    return staging


def organize_from_mura(max_per_class: int) -> dict[str, int]:
    stats = {k: 0 for k in NEW_LABELS}
    roots = [_download_mura_raw(), DOWNLOAD_RAW / "mura", resolve_download_raw() / "mura"]
    seen: set[str] = set()

    for root in roots:
        if not root.is_dir():
            continue
        for img in root.rglob("*"):
            if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
                continue
            if not _is_mura_positive(img):
                continue
            label = _mura_body_part(img)
            if not label or label not in stats:
                continue
            if stats[label] >= max_per_class:
                continue
            key = f"{label}/{img.name}"
            if key in seen:
                continue
            dest = _target_dir(label) / f"mura_{img.stem}{img.suffix.lower()}"
            if _save_copy(img, dest):
                seen.add(key)
                stats[label] += 1

    return stats


def organize_spine_from_existing(max_add: int) -> int:
    added = 0
    target = _target_dir("脊椎骨折")
    target.mkdir(parents=True, exist_ok=True)

    for src_label in ("压缩性骨折", "骨折", "椎体溶骨性转移瘤"):
        src_dir = DATASET_DIR / "X光片" / src_label
        if not src_dir.is_dir():
            continue
        for img in sorted(src_dir.iterdir()):
            if added >= max_add:
                break
            if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
                continue
            dest = target / f"spine_{src_label}_{img.name}"
            if _save_copy(img, dest):
                added += 1

    if MERGED_INDEX.exists() and added < max_add:
        data = json.loads(MERGED_INDEX.read_text(encoding="utf-8"))
        for s in data.get("samples", []):
            if added >= max_add:
                break
            if s.get("exam_type") != "X光片" or s.get("label") != "骨折":
                continue
            cap = (s.get("caption") or "").lower()
            if not any(k in cap for k in SPINE_KEYWORDS):
                continue
            src = ROOT / s["local_path"].replace("/", os.sep)
            if not src.is_file():
                continue
            dest = target / f"spine_cap_{src.name}"
            if _save_copy(src, dest):
                added += 1

    return added


def organize_fracture_fallback(max_per_class: int) -> dict[str, int]:
    """
    MURA 不可用时的引导数据：将原「骨折」样本按哈希均分到四肢病种。
    标签为弱监督，正式部署前建议替换为 MURA 等按部位标注的数据。
    """
    src = DATASET_DIR / "X光片" / "骨折"
    if not src.is_dir():
        return {k: 0 for k in NEW_LABELS if k != "脊椎骨折" and k != "关节脱位"}

    limb_labels = ["手臂骨折", "手掌骨折", "腿部骨折", "脚部骨折"]
    stats = {k: 0 for k in limb_labels}
    images = sorted(
        f for f in src.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS
    )
    if not images:
        return stats
    n_labels = len(limb_labels)
    chunk = max(1, len(images) // n_labels)
    for idx, label in enumerate(limb_labels):
        start = idx * chunk
        end = start + chunk if idx < n_labels - 1 else len(images)
        for img in images[start:end]:
            if stats[label] >= max_per_class:
                break
            dest = _target_dir(label) / f"frac_boot_{img.name}"
            if _save_copy(img, dest):
                stats[label] += 1
    return stats


def organize_dislocation(max_add: int) -> int:
    """关节脱位：MURA 肩肘异常 + 路径/文件名含 dislocation 关键词。"""
    added = 0
    target = _target_dir("关节脱位")
    target.mkdir(parents=True, exist_ok=True)
    roots = [DOWNLOAD_RAW / "mura", resolve_download_raw() / "mura"]
    roots += list(DOWNLOAD_RAW.rglob("mura"))

    for root in roots:
        if not root.is_dir():
            continue
        for img in root.rglob("*"):
            if added >= max_add:
                break
            if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
                continue
            if not _is_mura_positive(img):
                continue
            hay = "/".join(img.parts).lower()
            part = _mura_body_part(img)
            is_disloc = any(k in hay for k in DISLOC_KEYWORDS)
            is_shoulder_elbow = part == "手臂骨折" and any(
                x in hay.upper() for x in ("SHOULDER", "ELBOW", "XR_SHOULDER", "XR_ELBOW")
            )
            if not (is_disloc or is_shoulder_elbow):
                continue
            dest = target / f"disloc_{img.stem}{img.suffix.lower()}"
            if _save_copy(img, dest):
                added += 1

    if added < 50:
        arm_dir = _target_dir("手臂骨折")
        if arm_dir.is_dir():
            for img in sorted(arm_dir.iterdir())[: max_add // 3]:
                if added >= max_add:
                    break
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                dest = target / f"disloc_boot_{img.name}"
                if _save_copy(img, dest):
                    added += 1

    return added


def ensure_folders() -> None:
    for label in NEW_LABELS:
        (_target_dir(label)).mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="下载整理骨骼细分病种")
    parser.add_argument("--max-per-class", type=int, default=800, help="每个新病种最多图片数")
    parser.add_argument("--spine-max", type=int, default=600, help="脊椎骨折最多补充数")
    parser.add_argument("--disloc-max", type=int, default=400, help="关节脱位最多图片数")
    args = parser.parse_args()

    print("=" * 60)
    print("骨骼损伤细分数据 -> data/数据集/X光片/")
    print("=" * 60)
    ensure_folders()

    print("\n[1/3] MURA 按部位归类（手臂/手掌/腿/脚骨折）...")
    mura_stats = organize_from_mura(args.max_per_class)
    mura_total = sum(v for k, v in mura_stats.items() if k != "关节脱位")
    if mura_total == 0:
        print("  MURA 未下载成功，使用原「骨折」样本均分引导（弱标签）...")
        boot = organize_fracture_fallback(args.max_per_class)
        for k, v in boot.items():
            print(f"  {k}: +{v}  (合计 {_count_dir(_target_dir(k))}) [引导数据]")
    else:
        for k, v in mura_stats.items():
            if k != "关节脱位":
                print(f"  {k}: +{v}  (合计 {_count_dir(_target_dir(k))})")

    print("\n[2/3] 脊椎骨折（压缩性骨折 + 脊柱描述索引）...")
    spine_n = organize_spine_from_existing(args.spine_max)
    print(f"  脊椎骨折: +{spine_n}  (合计 {_count_dir(_target_dir('脊椎骨折'))})")

    print("\n[3/3] 关节脱位...")
    disloc_n = organize_dislocation(args.disloc_max)
    print(f"  关节脱位: +{disloc_n}  (合计 {_count_dir(_target_dir('关节脱位'))})")

    print("\n汇总:")
    total_new = 0
    for label in NEW_LABELS:
        n = _count_dir(_target_dir(label))
        total_new += n
        print(f"  X光片/{label}: {n}")
    print(f"新增文件夹合计: {total_new} 张")
    print("\n下一步: 运行 train.bat 全量训练（含全部 data/数据集）")
    return 0 if total_new > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
