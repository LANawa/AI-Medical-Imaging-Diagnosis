"""
医学影像 ResNet 训练（迁移学习，支持续训）

用法:
    venv\\Scripts\\python.exe scripts/train_image_model.py
    venv\\Scripts\\python.exe scripts/train_image_model.py --epochs 15 --resume-from models/image_resnet.pth
    train.bat
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.image_resnet import build_resnet18

INDEX_PATH = ROOT / "data" / "image_train_index.json"
MODEL_PATH = ROOT / "models" / "image_resnet.pth"
LABEL_MAP_PATH = ROOT / "models" / "image_label_map.json"


def _resolve_path(path: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _path_rel_to_root(path: Path) -> str:
    return str(_resolve_path(path).relative_to(ROOT.resolve())).replace("\\", "/")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageIndexDataset(Dataset):
    def __init__(self, samples: list[dict], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        path = ROOT / item["local_path"]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        y = int(item["class_id"])
        return x, y


def load_index(index_path: Path | None = None) -> tuple[list[dict], list[dict], dict]:
    path = _resolve_path(index_path or INDEX_PATH)
    if not path.exists():
        raise FileNotFoundError(f"未找到训练索引: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    samples = [s for s in data["samples"] if (ROOT / s["local_path"]).is_file()]
    classes = data["meta"]["classes"]
    return samples, classes, data.get("meta", {})


def train_model(
    epochs: int,
    batch_size: int,
    lr: float,
    val_ratio: float,
    seed: int,
    index_path: Path | None = None,
    model_out: Path | None = None,
    label_out: Path | None = None,
    resume_from: Path | None = None,
    set_name: str = "",
) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    samples, class_list, meta = load_index(index_path)
    if len(samples) < 20:
        raise RuntimeError(f"训练样本过少（{len(samples)}）")

    train_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    indices = list(range(len(samples)))
    random.shuffle(indices)
    val_size = max(int(len(samples) * val_ratio), 1)
    val_idx = set(indices[:val_size])
    train_samples = [samples[i] for i in indices[val_size:]]
    val_samples = [samples[i] for i in indices[:val_size]]

    train_loader = DataLoader(
        ImageIndexDataset(train_samples, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ImageIndexDataset(val_samples, val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    train_size, val_size = len(train_samples), len(val_samples)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(class_list)
    model = build_resnet18(num_classes, pretrained=resume_from is None).to(device)

    out_model = model_out or MODEL_PATH
    out_label = label_out or LABEL_MAP_PATH

    if resume_from and resume_from.exists():
        state = torch.load(resume_from, map_location=device, weights_only=True)
        model_state = model.state_dict()
        matched = {
            k: v for k, v in state.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        model_state.update(matched)
        model.load_state_dict(model_state)
        if len(matched) == len(model_state):
            print(f"  续训: 已完整加载 {resume_from.name}")
        else:
            print(
                f"  续训: 已加载 {resume_from.name} 中 {len(matched)}/{len(model_state)} 层"
                f"（新增病种时分类层自动重新初始化）"
            )

    counts = [0] * num_classes
    for s in samples:
        counts[int(s["class_id"])] += 1
    weights = torch.tensor([1.0 / max(c, 1) for c in counts], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_acc = 0.0
    out_model.parent.mkdir(parents=True, exist_ok=True)

    title = set_name or meta.get("name") or "全量训练"
    print(f"数据集: {title}")
    resolved_index = _resolve_path(index_path or INDEX_PATH)
    print(f"索引: {resolved_index}")
    print(f"设备: {device}  样本: {len(samples)}  类别: {num_classes}")
    print(f"训练/验证: {train_size}/{val_size}  轮数: {epochs}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        train_acc = correct / total if total else 0
        scheduler.step()

        model.eval()
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                v_correct += (out.argmax(1) == y).sum().item()
                v_total += y.size(0)
        val_acc = v_correct / v_total if v_total else 0

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), out_model)
            with open(out_label, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "classes": class_list,
                        "num_classes": num_classes,
                        "best_val_acc": best_acc,
                        "image_size": 224,
                        "mean": IMAGENET_MEAN,
                        "std": IMAGENET_STD,
                        "train_set": title,
                        "index": _path_rel_to_root(index_path or INDEX_PATH),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"  epoch {epoch}/{epochs} "
                f"loss={total_loss:.2f} train_acc={train_acc:.1%} "
                f"val_acc={val_acc:.1%} best={best_acc:.1%} ({elapsed:.0f}s)"
            )

    print(f"\n已保存: {out_model}")
    print(f"标签映射: {out_label}")
    print(f"最佳验证准确率: {best_acc:.1%}")


def main() -> int:
    parser = argparse.ArgumentParser(description="训练医学影像 ResNet 分类器")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--index", type=str, default="", help="训练索引 JSON 路径")
    parser.add_argument("--model-out", type=str, default="", help="模型输出路径")
    parser.add_argument("--label-out", type=str, default="", help="标签映射输出路径")
    parser.add_argument("--resume-from", type=str, default="", help="从已有模型权重续训")
    parser.add_argument("--set-name", type=str, default="", help="训练集名称（日志用）")
    args = parser.parse_args()

    print("=" * 50)
    print("医学影像 ResNet 训练（迁移学习）")
    print("=" * 50)

    train_model(
        args.epochs,
        args.batch_size,
        args.lr,
        args.val_ratio,
        args.seed,
        index_path=_resolve_path(Path(args.index)) if args.index else None,
        model_out=_resolve_path(Path(args.model_out)) if args.model_out else None,
        label_out=_resolve_path(Path(args.label_out)) if args.label_out else None,
        resume_from=_resolve_path(Path(args.resume_from)) if args.resume_from else None,
        set_name=args.set_name,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
