"""
下载医学影像数据集 -> data/下载暂存/raw/
支持 HuggingFace 国内镜像 (hf-mirror.com)、MedMNIST、MURA 等。

用法:
    venv\\Scripts\\python.exe scripts/download_datasets.py --mega
    venv\\Scripts\\python.exe scripts/download_datasets.py --all
    venv\\Scripts\\python.exe scripts/download_datasets.py --quick
    venv\\Scripts\\python.exe scripts/download_datasets.py --list
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.data_paths import DOWNLOAD_LOG, EXTERNAL_RAW, MANIFEST_PATH, STAGING_DIR

# 国内镜像 + 多线程下载（在 _setup_download_speed 中进一步启用 hf_transfer）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

LOG_PATH = DOWNLOAD_LOG
DEFAULT_HF_WORKERS = 32
DEFAULT_EXPORT_WORKERS = 8
DEFAULT_URL_CONNECTIONS = 16
# MedMNIST 官方走 Zenodo（国内常只有十几 KB/s）；改用 HF 国内镜像 + 多线程分片
MEDMNIST_HF_REPO = "albertvillanova/medmnist-v2"
MEDMNIST_HF_FILES = {
    "pneumoniamnist": "data/pneumoniamnist.npz",
    "chestmnist": "data/chestmnist.npz",
    "organamnist": "data/organamnist.npz",
}

# NIH 14病种 -> 本项目标签（取最高优先级匹配）
NIH_PRIORITY = [
    ("Pneumonia", "X光片", "肺炎"),
    ("Consolidation", "X光片", "肺炎"),
    ("Infiltration", "X光片", "肺炎"),
    ("Atelectasis", "X光片", "肺炎"),
    ("Emphysema", "X光片", "肺气肿"),
    ("Effusion", "X光片", "胸腔积液"),
    ("Pneumothorax", "X光片", "胸腔积液"),
    ("Fibrosis", "胸部CT", "间质性肺病"),
    ("Mass", "胸部CT", "肺部肿瘤"),
    ("Nodule", "胸部CT", "肺部肿瘤"),
    ("No Finding", "X光片", "正常"),
]

AUTO_DATASETS = {
    "medmnist": {"name": "MedMNIST 胸片+腹部器官", "size": "~200MB", "exam_types": ["X光片", "腹部B超"]},
    "chest_xray": {"name": "Chest X-Ray Pneumonia 5863张", "size": "~1.2GB", "exam_types": ["X光片"]},
    "nih_cxr14": {"name": "NIH ChestX-ray14 11万张", "size": "~4GB起", "exam_types": ["X光片", "胸部CT"]},
    "mura": {"name": "MURA 骨骼X光 4万张", "size": "~4GB", "exam_types": ["X光片"]},
    "rsna_pneumonia": {"name": "RSNA 肺炎检测", "size": "~2GB", "exam_types": ["X光片"]},
    "covid_chest": {"name": "COVID-19 胸片合集", "size": "~500MB", "exam_types": ["X光片"]},
}

MANUAL_DATASETS = {
    "multicare": {
        "name": "MultiCaRe（已内置 Zenodo）",
        "exam_types": ["胸部CT", "腹部B超", "头颅MRI", "X光片"],
        "url": "https://zenodo.org/records/10404371",
    },
    "vinbigdata": {
        "name": "VinBigData / VinDr-CXR 1.5万张",
        "exam_types": ["X光片"],
        "size": "~5GB",
        "url": "https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection",
        "url_cn": "https://tianchi.aliyun.com/dataset",
    },
    "luna16": {
        "name": "LUNA16 肺部CT结节",
        "exam_types": ["胸部CT"],
        "size": "~60GB",
        "url": "https://luna16.grand-challenge.org/Data/",
        "url_cn": "https://tianchi.aliyun.com 搜索 LUNA",
    },
    "padchest": {
        "name": "PadChest 西班牙16万胸片",
        "exam_types": ["X光片"],
        "size": "~20GB",
        "url": "https://bimcv.cipf.es/bimcv-projects/padchest/",
    },
    "cq500": {
        "name": "CQ500 头颅CT",
        "exam_types": ["头颅MRI"],
        "url": "https://www.cq500.org/",
    },
    "tianchi": {
        "name": "天池 医学影像",
        "exam_types": ["X光片", "胸部CT"],
        "url": "https://tianchi.aliyun.com/dataset",
    },
    "openi": {
        "name": "OpenI 中英文影像",
        "exam_types": ["X光片", "胸部CT"],
        "url": "https://openi.nlm.nih.gov/",
    },
    "custom": {
        "name": "自定义（脊柱转移瘤等）",
        "exam_types": ["X光片", "胸部CT", "腹部B超", "头颅MRI"],
    },
}


def _log(task: str, ok: bool, detail: str = "") -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if LOG_PATH.exists():
        records = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    records.append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "task": task,
        "ok": ok,
        "detail": detail,
    })
    LOG_PATH.write_text(json.dumps(records[-50:], ensure_ascii=False, indent=2), encoding="utf-8")
    mark = "OK" if ok else "FAIL"
    print(f"  [{mark}] {task}" + (f" - {detail}" if detail else ""))


def _scalar_label(label) -> int:
    try:
        return int(label)
    except (TypeError, ValueError):
        import numpy as np
        arr = np.asarray(label).flatten()
        return int(arr[0]) if arr.size else 0


def _setup_download_speed(hf_workers: int = DEFAULT_HF_WORKERS) -> int:
    """启用 HuggingFace 国内镜像 + 高并发；返回实际并发数。"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # 新版 huggingface_hub 已弃用 HF_HUB_ENABLE_HF_TRANSFER，改用 Xet 高性能通道
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    pkgs = ["huggingface_hub>=0.20.0", "datasets>=2.14.0", "tqdm", "requests"]
    subprocess.call(
        [sys.executable, "-m", "pip", "install", *pkgs, "-q"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    workers = max(8, min(hf_workers, 64))
    aria2 = "有" if _aria2_available() else "无(可选 winget install aria2.aria2)"
    print(f"  [加速] HF镜像={os.environ.get('HF_ENDPOINT')}  并发={workers}  分片={DEFAULT_URL_CONNECTIONS}  aria2={aria2}")
    return workers


def _format_speed(bytes_done: int, elapsed: float) -> str:
    if elapsed <= 0:
        return "?"
    mbps = bytes_done / elapsed / (1024 * 1024)
    if mbps >= 1:
        return f"{mbps:.1f} MB/s"
    return f"{bytes_done / elapsed / 1024:.0f} KB/s"


def _parallel_range_download(
    url: str,
    dest: Path,
    connections: int = DEFAULT_URL_CONNECTIONS,
) -> bool:
    """HTTP Range 多线程分片下载（Zenodo/HF 直链均可到 MB/s 级）。"""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return True

    try:
        head = requests.head(url, timeout=30, allow_redirects=True)
        head.raise_for_status()
    except Exception as exc:
        _log("range_head", False, str(exc)[:80])
        return False

    total = int(head.headers.get("content-length") or 0)
    if total <= 0 or head.headers.get("accept-ranges", "").lower() != "bytes":
        return _download_single_thread(url, dest)

    connections = max(4, min(connections, 32))
    part_size = max(total // connections, 2 * 1024 * 1024)
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < total:
        end = min(start + part_size - 1, total - 1)
        ranges.append((start, end))
        start = end + 1

    parts = [dest.with_suffix(f"{dest.suffix}.part{i}") for i in range(len(ranges))]
    done_bytes = 0
    lock = threading.Lock()
    t0 = datetime.now()

    def _fetch_part(idx: int, byte_range: tuple[int, int]) -> None:
        nonlocal done_bytes
        s, e = byte_range
        part = parts[idx]
        if part.exists() and part.stat().st_size >= (e - s + 1):
            with lock:
                done_bytes += part.stat().st_size
            return
        headers = {"Range": f"bytes={s}-{e}"}
        with requests.get(url, headers=headers, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(part, "wb") as f:
                for chunk in resp.iter_content(chunk_size=512 * 1024):
                    if chunk:
                        f.write(chunk)
                        with lock:
                            done_bytes += len(chunk)

    print(f"    分片下载 {dest.name} ({total / (1024 * 1024):.1f} MB, {len(ranges)} 线程)...")
    try:
        from tqdm import tqdm
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=f"    {dest.name}", mininterval=1)
    except ImportError:
        bar = None

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futs = [pool.submit(_fetch_part, i, r) for i, r in enumerate(ranges)]
        last_print = 0
        while True:
            with lock:
                cur = done_bytes
            if bar:
                bar.n = min(cur, total)
                bar.refresh()
            else:
                elapsed = (datetime.now() - t0).total_seconds()
                if cur - last_print >= 5 * 1024 * 1024 or cur >= total:
                    print(f"    {dest.name}: {_format_speed(cur, elapsed)} ({cur * 100 // max(total, 1)}%)")
                    last_print = cur
            if all(f.done() for f in futs):
                break
            threading.Event().wait(0.3)

        for f in futs:
            f.result()

    if bar:
        bar.close()

    with open(dest, "wb") as out:
        for part in parts:
            if not part.exists():
                raise RuntimeError(f"分片缺失: {part.name}")
            out.write(part.read_bytes())
            part.unlink(missing_ok=True)

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"    完成 {dest.name}  平均 {_format_speed(total, elapsed)}")
    return dest.exists() and dest.stat().st_size >= total * 0.99


def _hf_mirror_url(repo_id: str, filename: str) -> str:
    base = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    return f"{base}/datasets/{repo_id}/resolve/main/{filename}"


def _download_hf_dataset_file(filename: str, dest: Path, hf_workers: int) -> bool:
    """从 HF 国内镜像拉单个数据文件，失败则分片直链。"""
    _ensure_hf()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return True

    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=MEDMNIST_HF_REPO,
            repo_type="dataset",
            filename=filename,
            resume_download=True,
        )
        cached_path = Path(cached)
        if cached_path.resolve() != dest.resolve():
            shutil.copy2(cached_path, dest)
        return dest.exists() and dest.stat().st_size > 1024
    except Exception:
        pass

    url = _hf_mirror_url(MEDMNIST_HF_REPO, filename)
    if _parallel_range_download(url, dest):
        return True
    return _download_url_fast(url, dest)


def _valid_medmnist_npz(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        import numpy as np
        with np.load(path, allow_pickle=True) as z:
            keys = set(z.files)
            return bool(keys & {"train_images", "test_images", "val_images"})
    except Exception:
        return False


def _prefetch_medmnist_npz(hf_workers: int = DEFAULT_HF_WORKERS) -> Path:
    """预下载 MedMNIST npz 到缓存，绕过 Zenodo 慢速源。"""
    from medmnist.info import DEFAULT_ROOT, INFO

    root = Path(DEFAULT_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    print("  [MedMNIST] 国内镜像多线程预下载（跳过 Zenodo）...")
    for flag, hf_file in MEDMNIST_HF_FILES.items():
        target = root / f"{flag}.npz"
        if _valid_medmnist_npz(target):
            print(f"    已有 {flag}.npz")
            continue
        if target.exists():
            print(f"    {flag}.npz 损坏，重新下载...")
            target.unlink(missing_ok=True)
        ok = _download_hf_dataset_file(hf_file, target, hf_workers)
        if not ok:
            zenodo = INFO[flag]["url"]
            print(f"    镜像失败，尝试 Zenodo 分片: {flag}")
            ok = _parallel_range_download(zenodo, target)
        if not ok:
            raise RuntimeError(f"MedMNIST {flag} 下载失败，请检查网络或安装 aria2")
    return root


def _ensure_hf() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        _setup_download_speed()


def _aria2_available() -> str | None:
    for name in ("aria2c", "aria2"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _download_single_thread(url: str, dest: Path) -> bool:
    try:
        import requests

        with requests.get(url, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return dest.exists() and dest.stat().st_size > 0
    except Exception as exc:
        _log("url_download", False, str(exc)[:80])
        return False


def _download_url_fast(url: str, dest: Path, connections: int = DEFAULT_URL_CONNECTIONS) -> bool:
    """大文件直链：aria2 > Range 分片 > 单线程。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    aria2 = _aria2_available()
    if aria2:
        try:
            subprocess.check_call(
                [
                    aria2,
                    "-x", str(connections),
                    "-s", str(connections),
                    "-k", "1M",
                    "--file-allocation=none",
                    "--continue=true",
                    "-d", str(dest.parent),
                    "-o", dest.name,
                    url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=7200,
            )
            return dest.exists() and dest.stat().st_size > 0
        except Exception:
            pass
    if _parallel_range_download(url, dest, connections):
        return True
    return _download_single_thread(url, dest)


def _hf_snapshot(
    repo_id: str,
    target: Path,
    repo_type: str = "dataset",
    max_workers: int = DEFAULT_HF_WORKERS,
    allow_patterns: list[str] | None = None,
) -> bool:
    _ensure_hf()
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    try:
        kwargs: dict = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "local_dir": str(target),
            "max_workers": max_workers,
            "resume_download": True,
        }
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        snapshot_download(**kwargs)
        return True
    except Exception as exc:
        _log(repo_id, False, str(exc)[:120])
        return False


def _map_nih_labels(raw_labels) -> tuple[str, str] | None:
    if raw_labels is None:
        return None
    if isinstance(raw_labels, (list, tuple)):
        tags = [str(x) for x in raw_labels]
    else:
        tags = [t.strip() for t in str(raw_labels).replace("|", ",").split(",") if t.strip()]
    tag_set = set(tags)
    for src, exam, lbl in NIH_PRIORITY:
        if src in tag_set:
            return exam, lbl
    return None


def download_medmnist(staging: Path, max_per_class: int, hf_workers: int = DEFAULT_HF_WORKERS) -> int:
    from medmnist import ChestMNIST, OrganAMNIST, PneumoniaMNIST

    _prefetch_medmnist_npz(hf_workers)

    export = staging / "medmnist"
    export.mkdir(parents=True, exist_ok=True)
    total = 0

    for cls, name, label_map in [
        (PneumoniaMNIST, "pneumoniamnist", {"0": ("X光片", "正常"), "1": ("X光片", "肺炎")}),
    ]:
        counts: dict[str, int] = {}
        for split in ("train", "val", "test"):
            ds = cls(split=split, download=False, as_rgb=True)
            for i in range(len(ds)):
                img, label = ds[i]
                exam, lbl = label_map[str(_scalar_label(label))]
                ck = f"{exam}/{lbl}"
                if counts.get(ck, 0) >= max_per_class:
                    continue
                out = export / exam / lbl / name
                out.mkdir(parents=True, exist_ok=True)
                img.save(out / f"{name}_{split}_{i:05d}.png")
                counts[ck] = counts.get(ck, 0) + 1
                total += 1
        print(f"    {name}: {sum(counts.values())}")

    counts = {"X光片/正常": 0, "X光片/肺炎": 0}
    ds = ChestMNIST(split="train", download=False, as_rgb=True)
    import numpy as np
    for i in range(len(ds)):
        img, label = ds[i]
        arr = np.asarray(label).flatten()
        exam, lbl = ("X光片", "肺炎") if any(int(x) > 0 for x in arr[:3]) else ("X光片", "正常")
        ck = f"{exam}/{lbl}"
        if counts[ck] >= max_per_class:
            continue
        out = export / exam / lbl / "chestmnist"
        out.mkdir(parents=True, exist_ok=True)
        img.save(out / f"chestmnist_{i:05d}.png")
        counts[ck] += 1
        total += 1
    print(f"    chestmnist: 正常{counts['X光片/正常']} 肺炎{counts['X光片/肺炎']}")

    # 腹部器官 CT 切片 -> 腹部B超 代理样本（扩充腹部类）
    organ_map = {
        0: ("腹部B超", "正常"),
        5: ("腹部B超", "肾结石"),
        6: ("腹部B超", "脂肪肝"),
    }
    ocounts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        ds = OrganAMNIST(split=split, download=False, as_rgb=True)
        for i in range(len(ds)):
            img, label = ds[i]
            li = _scalar_label(label)
            exam, lbl = organ_map.get(li, ("腹部B超", "正常"))
            ck = f"{exam}/{lbl}"
            if ocounts.get(ck, 0) >= max_per_class // 2:
                continue
            out = export / exam / lbl / "organamnist"
            out.mkdir(parents=True, exist_ok=True)
            img.save(out / f"organ_{split}_{i:05d}.png")
            ocounts[ck] = ocounts.get(ck, 0) + 1
            total += 1
    print(f"    organamnist: {sum(ocounts.values())}")
    return total


def download_chest_xray(staging: Path, hf_workers: int = DEFAULT_HF_WORKERS) -> bool:
    ok = _hf_snapshot(
        "ahulikal/chest-xray-pneumonia-mirror",
        staging / "chest_xray_pneumonia",
        max_workers=hf_workers,
    )
    _log("chest_xray_pneumonia", ok)
    return ok


def _nih_priority_keys() -> list[str]:
    return [f"{exam}/{lbl}" for _, exam, lbl in NIH_PRIORITY[:6]]


def _nih_quotas_filled(counts: dict[str, int], max_per_class: int) -> bool:
    return all(counts.get(k, 0) >= max_per_class for k in _nih_priority_keys())


def _nih_row_to_image(img_field):
    if img_field is None:
        return None
    if hasattr(img_field, "convert"):
        return img_field.convert("RGB")
    if isinstance(img_field, dict):
        raw = img_field.get("bytes") or img_field.get("path")
        if raw is None:
            return None
        if isinstance(raw, (bytes, bytearray)):
            from PIL import Image
            import io
            return Image.open(io.BytesIO(raw)).convert("RGB")
        from PIL import Image
        return Image.open(raw).convert("RGB")
    return None


def _nih_save_row(
    row: dict,
    export: Path,
    counts: dict[str, int],
    max_per_class: int,
    lock: threading.Lock,
) -> bool:
    labels = (
        row.get("labels")
        or row.get("label")
        or row.get("Finding Labels")
        or row.get("finding_labels")
    )
    mapped = _map_nih_labels(labels)
    if not mapped:
        return False
    exam, lbl = mapped
    ck = f"{exam}/{lbl}"
    with lock:
        if counts.get(ck, 0) >= max_per_class:
            return False
        seq = counts.get(ck, 0)
        counts[ck] = seq + 1
    img = _nih_row_to_image(row.get("image") or row.get("img"))
    if img is None:
        with lock:
            counts[ck] = max(0, counts[ck] - 1)
        return False
    try:
        out = export / exam / lbl
        out.mkdir(parents=True, exist_ok=True)
        img.save(out / f"nih_{seq:06d}.png")
        return True
    except Exception:
        with lock:
            counts[ck] = max(0, counts[ck] - 1)
        return False


def _export_nih_dataset(
    ds,
    export: Path,
    max_per_class: int,
    workers: int = DEFAULT_EXPORT_WORKERS,
) -> tuple[int, dict[str, int]]:
    """从已下载到本地的 dataset 并行导出图片（避免流式逐张下载）。"""
    counts: dict[str, int] = {}
    lock = threading.Lock()
    total = 0
    size = len(ds)
    print(f"    本地数据集 {size} 条，{workers} 线程导出...")

    try:
        from tqdm import tqdm
        progress = tqdm(total=size, desc="    NIH导出", unit="条", mininterval=2)
    except ImportError:
        progress = None

    stop = threading.Event()

    def _task(idx: int) -> bool:
        if stop.is_set() or _nih_quotas_filled(counts, max_per_class):
            return False
        row = ds[idx]
        return _nih_save_row(row, export, counts, max_per_class, lock)

    batch = max(workers * 4, 32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, size, batch):
            if stop.is_set():
                break
            futures = [pool.submit(_task, i) for i in range(start, min(start + batch, size))]
            for fut in as_completed(futures):
                if _nih_quotas_filled(counts, max_per_class):
                    stop.set()
                try:
                    if fut.result():
                        total += 1
                except Exception:
                    pass
                if progress:
                    progress.update(1)
                elif total and total % 500 == 0:
                    print(f"    已导出 {total} 张...")
            if stop.is_set():
                break

    if progress:
        progress.close()
    return total, counts


def _load_nih_parquet_dataset(repo_id: str, snap_dir: Path | None = None):
    """用 parquet 直接加载（绕过 datasets 旧版 CastError / loading script）。"""
    from datasets import concatenate_datasets, load_dataset

    local_files: list[str] = []
    if snap_dir and snap_dir.exists():
        local_files = [str(p) for p in sorted(snap_dir.rglob("*.parquet"))]
    if local_files:
        print(f"    读取本地 parquet x{len(local_files)} ...")
        return load_dataset("parquet", data_files=local_files, split="train")

    patterns = [
        f"hf://datasets/{repo_id}/data/train-*.parquet",
        f"hf://datasets/{repo_id}/data/validation-*.parquet",
        f"hf://datasets/{repo_id}/data/test-*.parquet",
    ]
    parts = []
    for pat in patterns:
        try:
            parts.append(load_dataset("parquet", data_files=pat, split="train"))
        except Exception:
            continue
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def _export_nih_from_zip_csv(
    snap_dir: Path,
    export: Path,
    max_per_class: int,
) -> tuple[int, dict[str, int]]:
    """alkzar90 等 zip+csv 格式 NIH（不依赖已废弃的 loading script）。"""
    import pandas as pd

    csv_candidates = list(snap_dir.rglob("Data_Entry*.csv"))
    if not csv_candidates:
        return 0, {}
    df = pd.read_csv(csv_candidates[0])
    col_img = "Image Index" if "Image Index" in df.columns else df.columns[0]
    col_lbl = "Finding Labels" if "Finding Labels" in df.columns else df.columns[-1]
    label_map = dict(zip(df[col_img].astype(str), df[col_lbl].astype(str)))

    counts: dict[str, int] = {}
    total = 0
    zip_files = sorted(snap_dir.rglob("images_*.zip"))
    print(f"    解压 NIH zip x{len(zip_files)} + 标签 {len(label_map)} 条...")
    for zpath in zip_files:
        if _nih_quotas_filled(counts, max_per_class):
            break
        try:
            with zipfile.ZipFile(zpath) as zf:
                for name in zf.namelist():
                    if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    fname = Path(name).name
                    mapped = _map_nih_labels(label_map.get(fname, ""))
                    if not mapped:
                        continue
                    exam, lbl = mapped
                    ck = f"{exam}/{lbl}"
                    if counts.get(ck, 0) >= max_per_class:
                        continue
                    seq = counts.get(ck, 0)
                    out = export / exam / lbl
                    out.mkdir(parents=True, exist_ok=True)
                    target = out / f"nih_{seq:06d}_{fname}"
                    if not target.exists():
                        target.write_bytes(zf.read(name))
                    counts[ck] = seq + 1
                    total += 1
                    if total % 500 == 0:
                        print(f"    已导出 {total} 张...")
                    if _nih_quotas_filled(counts, max_per_class):
                        break
        except Exception as exc:
            _log(zpath.name, False, str(exc)[:80])
    return total, counts


def _scan_nih_counts(export: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not export.exists():
        return out
    for exam_dir in export.iterdir():
        if not exam_dir.is_dir():
            continue
        for lbl_dir in exam_dir.iterdir():
            if not lbl_dir.is_dir():
                continue
            n = sum(1 for f in lbl_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if n:
                out[f"{exam_dir.name}/{lbl_dir.name}"] = n
    return out


def download_nih_cxr14(
    staging: Path,
    max_per_class: int,
    hf_workers: int = DEFAULT_HF_WORKERS,
    export_workers: int = DEFAULT_EXPORT_WORKERS,
) -> int:
    """NIH 胸片：parquet 直读 或 zip+csv，兼容新版 datasets（不用 trust_remote_code）。"""
    _ensure_hf()

    export = staging / "nih_cxr14"
    export.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    total = 0

    # 方案A: arudaev parquet（推荐，国内镜像多线程）
    arudaev_repo = "arudaev/chest-xray-14"
    snap_a = staging / "nih_snap" / arudaev_repo.replace("/", "_")
    print(f"    尝试 {arudaev_repo}（parquet 多线程）...")
    _hf_snapshot(
        arudaev_repo,
        snap_a,
        max_workers=hf_workers,
        allow_patterns=["*.parquet"],
    )
    try:
        ds = _load_nih_parquet_dataset(arudaev_repo, snap_a)
        if ds is not None:
            total, counts = _export_nih_dataset(ds, export, max_per_class, export_workers)
    except Exception as exc:
        _log(f"{arudaev_repo}_parquet", False, str(exc)[:100])

    # 方案B: alkzar90 zip + csv（旧 loading script 已废弃，改用手动解压）
    if total == 0:
        alkzar_repo = "alkzar90/NIH-Chest-X-ray-dataset"
        snap_b = staging / "nih_snap" / alkzar_repo.replace("/", "_")
        print(f"    尝试 {alkzar_repo}（zip+csv，无 loading script）...")
        if _hf_snapshot(
            alkzar_repo,
            snap_b,
            max_workers=hf_workers,
            allow_patterns=["*.csv", "images/*.zip"],
        ):
            try:
                total, counts = _export_nih_from_zip_csv(snap_b, export, max_per_class)
            except Exception as exc:
                _log(f"{alkzar_repo}_zip", False, str(exc)[:100])

    if not counts:
        counts = _scan_nih_counts(export)
    for k, v in sorted(counts.items()):
        print(f"    {k}: {v}")
    _log("nih_cxr14", total > 0, f"{total} 张")
    return total


def download_mura(staging: Path, max_per_class: int, hf_workers: int = DEFAULT_HF_WORKERS) -> int:
    export = staging / "mura"
    export.mkdir(parents=True, exist_ok=True)
    total = 0

    # 方案A: OpenDataLab（国内）
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "openxlab", "-q"],
            stdout=subprocess.DEVNULL,
        )
        import openxlab

        print("    OpenDataLab 下载 MURA...")
        openxlab.dataset.get(dataset_repo="OpenDataLab/MURA").download(target_path=str(export))
        total = sum(1 for _ in export.rglob("*.png"))
        if total == 0:
            total = sum(1 for _ in export.rglob("*.jpg"))
        _log("mura_opendatalab", total > 0, f"{total} 张")
        if total > 0:
            return total
    except Exception as exc:
        _log("mura_opendatalab", False, str(exc)[:80])

    # 方案B: HuggingFace 镜像整包
    if _hf_snapshot("eliaskhl/are-mura", export / "hf_mura", max_workers=hf_workers):
        for sub in ("train", "valid"):
            for label_name, mapped in (("positive", ("X光片", "骨折")), ("negative", ("X光片", "正常"))):
                pass
        total = sum(1 for _ in export.rglob("*") if _.suffix.lower() in {".png", ".jpg"})
        _log("mura_hf", total > 0, f"{total} 张")
    return total


def download_rsna(staging: Path, hf_workers: int = DEFAULT_HF_WORKERS) -> bool:
    repos = [
        "kmader/rsna-pneumonia-detection",
        "General-Medical-AI/Project-Imaging-X",
    ]
    for repo in repos:
        if _hf_snapshot(repo, staging / "rsna_pneumonia" / repo.replace("/", "_"), max_workers=hf_workers):
            _log("rsna_pneumonia", True, repo)
            return True
    return False


def download_covid_chest(staging: Path, hf_workers: int = DEFAULT_HF_WORKERS) -> bool:
    repos = [
        "paultimothymooney/chest-xray-pneumonia",
        "keremberke/covid19-image-dataset",
        "nicpotter/covid19-xray-dataset",
    ]
    ok_any = False
    for repo in repos:
        name = repo.split("/")[-1]
        if _hf_snapshot(repo, staging / "covid_chest" / name, max_workers=hf_workers):
            _log(f"covid_{name}", True)
            ok_any = True
    return ok_any


def download_kaggle_optional(staging: Path) -> bool:
    """若已配置 ~/.kaggle/kaggle.json 则下载 Kaggle 数据集。"""
    kaggle_cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_cfg.exists():
        _log("kaggle", False, "未配置 kaggle.json，跳过 VinBigData/RSNA")
        return False
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])
    except Exception:
        return False

    sets = [
        ("paultimothymooney/chest-xray-pneumonia", "chest_xray_kaggle"),
        ("nih-chest-xrays/data", "nih_kaggle"),
        ("vinbigdata-medical-imaging/vinbigdata-chest-xray-abnormalities-detection", "vinbigdata"),
    ]
    ok = False
    for slug, folder in sets:
        target = staging / folder
        target.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.check_call(
                ["kaggle", "datasets", "download", "-d", slug, "-p", str(target), "--unzip"],
                timeout=7200,
            )
            _log(f"kaggle_{folder}", True)
            ok = True
        except Exception as exc:
            _log(f"kaggle_{folder}", False, str(exc)[:80])
    return ok


def _move_staging_to_external() -> None:
    if not STAGING_DIR.exists():
        return
    EXTERNAL_RAW.mkdir(parents=True, exist_ok=True)
    for item in STAGING_DIR.iterdir():
        dest = EXTERNAL_RAW / item.name
        if dest.exists():
            for f in item.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(item)
                    out = dest / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if not out.exists():
                        shutil.move(str(f), str(out))
            shutil.rmtree(item, ignore_errors=True)
        else:
            shutil.move(str(item), str(dest))
        print(f"  归档 -> data/下载暂存/raw/{item.name}")
    shutil.rmtree(STAGING_DIR, ignore_errors=True)


def _setup_manual_dirs() -> None:
    for key in MANUAL_DATASETS:
        if key == "multicare":
            continue
        d = EXTERNAL_RAW / key
        d.mkdir(parents=True, exist_ok=True)


def _save_manifest() -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps({"auto": AUTO_DATASETS, "manual": MANUAL_DATASETS}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def list_datasets() -> None:
    _save_manifest()
    print("\n=== 自动下载 ===")
    for k, v in AUTO_DATASETS.items():
        print(f"  [{k}] {v['name']} | {v.get('exam_types')} | {v.get('size', '')}")
    print("\n=== 手动/内置 ===")
    for k, v in MANUAL_DATASETS.items():
        print(f"  [{k}] {v['name']} | {v.get('exam_types', [])}")
    print(f"\n镜像: HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")


def run_downloads(
    mode: str,
    max_per_class: int,
    hf_workers: int = DEFAULT_HF_WORKERS,
    export_workers: int = DEFAULT_EXPORT_WORKERS,
) -> None:
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, callable]] = []

    if mode in {"quick", "all", "mega"}:
        tasks.append(("medmnist", lambda: download_medmnist(STAGING_DIR, max_per_class, hf_workers)))

    if mode in {"all", "mega"}:
        tasks.append(("chest_xray", lambda: download_chest_xray(STAGING_DIR, hf_workers)))

    if mode == "mega":
        nih_max = max(max_per_class, 800)
        tasks.extend([
            ("nih_cxr14", lambda: download_nih_cxr14(STAGING_DIR, nih_max, hf_workers, export_workers)),
            ("mura", lambda: download_mura(STAGING_DIR, max_per_class, hf_workers)),
            ("rsna", lambda: download_rsna(STAGING_DIR, hf_workers)),
            ("covid_chest", lambda: download_covid_chest(STAGING_DIR, hf_workers)),
            ("kaggle", lambda: download_kaggle_optional(STAGING_DIR)),
        ])

    for name, fn in tasks:
        print(f"\n>> {name}")
        try:
            fn()
        except Exception as exc:
            _log(name, False, str(exc)[:120])

    print("\n>> 归档...")
    _move_staging_to_external()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--mega", action="store_true", help="全部自动源含NIH/MURA等")
    parser.add_argument("--max-per-class", type=int, default=800)
    parser.add_argument("--workers", type=int, default=DEFAULT_HF_WORKERS, help="HF 下载并发数")
    parser.add_argument("--export-workers", type=int, default=DEFAULT_EXPORT_WORKERS, help="图片导出线程数")
    args = parser.parse_args()

    _save_manifest()
    _setup_manual_dirs()

    if args.list:
        list_datasets()
        return 0

    mode = "quick"
    if args.mega:
        mode = "mega"
        args.max_per_class = max(args.max_per_class, 1000)
    elif args.all:
        mode = "all"
    elif not args.quick:
        list_datasets()
        print("\n示例: --mega  或  --all  或  --quick")
        return 0

    hf_workers = _setup_download_speed(args.workers)
    export_workers = max(2, min(args.export_workers, 16))
    aria2 = _aria2_available()

    print("=" * 55)
    print(f"医学影像数据集下载  模式={mode}  每类上限={args.max_per_class}")
    print(f"镜像: {os.environ.get('HF_ENDPOINT')}")
    print(f"并发: HF={hf_workers}  导出={export_workers}  aria2={'已安装' if aria2 else '未安装(可选加速)'}")
    print("=" * 55)

    run_downloads(mode, args.max_per_class, hf_workers, export_workers)

    print("\n下一步:")
    print("  将下载图片整理到 data\\数据集\\{检查类型}\\{病种}\\")
    print("  venv\\Scripts\\python.exe scripts\\build_dataset_index.py")
    print("  train.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
