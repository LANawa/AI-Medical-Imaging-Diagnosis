"""
TextCNN 训练脚本（课程设计用）

用法：
    venv\\Scripts\\python.exe scripts/train_textcnn.py

训练完成后生成：
    models/vocab.pkl
    models/textcnn_weights.pth          # 默认（胸部CT）
    models/textcnn_胸部CT.pth 等        # 各检查类型独立权重（可选）

说明：本系统分析的是「影像描述文本」，不是 CT 像素图。
      训练数据为「描述文本 + 疾病标签」对，无需下载上万张 DICOM。
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import sys
import time
from pathlib import Path

import jieba
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM, EXAM_TYPES
from models.textcnn import TextCNN
from nlp.text_preprocess import remove_stopwords, tokenize

MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "training_samples.json"
PROGRESS_PATH = MODELS_DIR / "train_progress.json"

# 内置训练样本（可扩展：在 data/training_samples.json 追加）
BUILTIN_SAMPLES: dict[str, list[dict]] = {
    "胸部CT": [
        {"text": "双肺纹理增多，右下肺斑片状高密度影，边缘模糊", "label": "肺炎"},
        {"text": "右肺上叶类圆形结节，直径约2cm，分叶毛刺", "label": "肺部肿瘤"},
        {"text": "左上肺尖后段斑片结节影，伴空洞形成", "label": "肺结核"},
        {"text": "双肺基底段网格状改变，蜂窝肺", "label": "间质性肺病"},
        {"text": "双肺野清晰，未见明显异常密度影", "label": "正常"},
        {"text": "右肺中叶片状实变影，支气管充气征", "label": "肺炎"},
        {"text": "弥漫性间质改变，胸膜下线", "label": "间质性肺病"},
    ],
    "腹部B超": [
        {"text": "肝脏回声增强，远场衰减，肝内管道结构不清", "label": "脂肪肝"},
        {"text": "胆囊壁增厚粗糙，腔内强回声伴声影", "label": "胆囊炎"},
        {"text": "左肾盂强回声团伴声影，肾盂扩张", "label": "肾结石"},
        {"text": "肝内无回声区，边界清晰，后方回声增强", "label": "肝囊肿"},
        {"text": "肝胆胰脾未见明显异常", "label": "正常"},
    ],
    "头颅MRI": [
        {"text": "左侧基底节区T2高信号，DWI弥散受限", "label": "脑梗死"},
        {"text": "右侧基底节区血肿，占位效应明显", "label": "脑出血"},
        {"text": "左侧额叶占位，不均匀强化，周围水肿", "label": "脑肿瘤"},
        {"text": "脑沟增宽，脑室扩大，皮层变薄", "label": "脑萎缩"},
        {"text": "脑实质未见异常信号", "label": "正常"},
    ],
    "X光片": [
        {"text": "右下肺斑片状阴影，肋膈角变钝", "label": "肺炎"},
        {"text": "股骨中段皮质中断，成角移位", "label": "骨折"},
        {"text": "肺野透亮度增高，肋间隙变宽", "label": "肺气肿"},
        {"text": "左侧肋膈角消失，弧形液面", "label": "胸腔积液"},
        {"text": "胸片未见明显异常", "label": "正常"},
    ],
}


class TextDataset(Dataset):
    def __init__(self, samples: list[dict], vocab: dict[str, int], label2id: dict[str, int], max_len: int = 128):
        self.samples = samples
        self.vocab = vocab
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        tokens = remove_stopwords(tokenize(item["text"]))
        seq = [self.vocab.get(t, 0) for t in tokens[: self.max_len]]
        seq += [0] * (self.max_len - len(seq))
        label = self.label2id[item["label"]]
        return torch.tensor(seq), torch.tensor(label)


def build_vocab(all_texts: list[str], min_freq: int = 1) -> dict[str, int]:
    freq: dict[str, int] = {}
    for text in all_texts:
        for t in remove_stopwords(tokenize(text)):
            freq[t] = freq.get(t, 0) + 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, count in sorted(freq.items(), key=lambda x: -x[1]):
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def load_samples(exam_type: str) -> list[dict]:
    samples: list[dict] = list(BUILTIN_SAMPLES.get(exam_type, []))
    if DATA_PATH.exists():
        with open(DATA_PATH, encoding="utf-8") as f:
            extra = json.load(f)
        samples.extend(extra.get(exam_type, []))
    # 样本过少时重复采样至至少 20 条
    while len(samples) < 20 and samples:
        samples.append(random.choice(samples))
    return samples


def weight_path_for(exam_type: str) -> Path:
    return MODELS_DIR / f"textcnn_{exam_type}.pth"


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "vocabs": {}}


def save_progress(completed: list[str], vocabs: dict[str, dict[str, int]], epochs: int) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    payload = {
        "completed": completed,
        "epochs": epochs,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vocabs": {k: len(v) for k, v in vocabs.items()},
    }
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_vocab_bundle(vocabs: dict[str, dict[str, int]]) -> None:
    if not vocabs:
        return
    MODELS_DIR.mkdir(exist_ok=True)
    default = vocabs.get("胸部CT") or next(iter(vocabs.values()))
    with open(MODELS_DIR / "vocab.pkl", "wb") as f:
        pickle.dump({"token2id": default, "by_exam": vocabs}, f)
    src = weight_path_for("胸部CT")
    if src.exists():
        shutil.copy(src, MODELS_DIR / "textcnn_weights.pth")
    elif vocabs:
        first_exam = next(iter(vocabs))
        first_weight = weight_path_for(first_exam)
        if first_weight.exists():
            shutil.copy(first_weight, MODELS_DIR / "textcnn_weights.pth")


def train_one_exam(
    exam_type: str,
    epochs: int = 30,
    batch_size: int = 8,
    sample_count: int = 0,
    deadline: float | None = None,
) -> dict[str, int] | None:
    classes = DISEASE_CLASSES_BY_EXAM[exam_type]
    label2id = {c: i for i, c in enumerate(classes)}
    samples = load_samples(exam_type)
    if not samples:
        print(f"[跳过] {exam_type} 无训练样本")
        return

    if sample_count >= 200 and epochs <= 30:
        epochs = 50
        batch_size = min(batch_size * 2, 32)

    texts = [s["text"] for s in samples]
    vocab = build_vocab(texts)
    dataset = TextDataset(samples, vocab, label2id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TextCNN(vocab_size=max(len(vocab), 5000), num_classes=len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    weight_path = weight_path_for(exam_type)
    model.train()
    stopped_early = False
    for epoch in range(epochs):
        if deadline and time.time() >= deadline:
            stopped_early = True
            print(f"  [时限] 到达时间上限，保存进度后退出")
            break
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        acc = correct / total if total else 0
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  [{exam_type}] epoch {epoch+1}/{epochs} loss={total_loss:.3f} acc={acc:.1%}")

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), weight_path)
    status = "检查点" if stopped_early else "完成"
    print(f"  已保存权重({status}): {weight_path}")

    return vocab


def main():
    parser = argparse.ArgumentParser(description="TextCNN 训练（支持断点续训）")
    parser.add_argument("--resume", action="store_true", help="跳过已训练完成的检查类型")
    parser.add_argument("--epochs", type=int, default=0, help="训练轮数，0=自动")
    parser.add_argument("--max-minutes", type=float, default=0, help="最长训练分钟数，到点保存并退出")
    parser.add_argument("--only", type=str, default="", help="只训练指定类型，逗号分隔")
    args = parser.parse_args()

    exam_list = EXAM_TYPES
    if args.only.strip():
        exam_list = [x.strip() for x in args.only.split(",") if x.strip()]

    deadline = time.time() + args.max_minutes * 60 if args.max_minutes > 0 else None

    print("=" * 50)
    print("TextCNN 文本描述训练（非图像 CNN）")
    print("=" * 50)
    if DATA_PATH.exists():
        print(f"训练数据: 内置样本 + {DATA_PATH.name}")
    else:
        print("训练数据: 内置样本（可在 data/training_samples.json 追加）")
    if args.resume:
        print("模式: 断点续训（跳过已完成）")
    if deadline:
        print(f"时限: {args.max_minutes} 分钟")

    progress = load_progress()
    completed: list[str] = list(progress.get("completed", []))
    all_vocabs: dict[str, dict[str, int]] = {}

    if MODELS_DIR.joinpath("vocab.pkl").exists():
        try:
            with open(MODELS_DIR / "vocab.pkl", "rb") as f:
                old = pickle.load(f)
            all_vocabs.update(old.get("by_exam", {}))
        except Exception:
            pass

    for exam_type in exam_list:
        if deadline and time.time() >= deadline:
            print("\n[时限] 已到训练时间上限，下次加 --resume 继续")
            break

        n = len(load_samples(exam_type))
        wp = weight_path_for(exam_type)
        if args.resume and wp.exists():
            print(f"\n[跳过] {exam_type} 已完成（{wp.name}）")
            if exam_type not in completed:
                completed.append(exam_type)
            continue

        epochs = args.epochs or 30
        if args.epochs == 0 and n >= 200:
            epochs = 50

        print(f"\n训练检查类型: {exam_type}（{n} 条，{epochs} 轮）")
        vocab = train_one_exam(exam_type, epochs=epochs, sample_count=n, deadline=deadline)
        if vocab:
            all_vocabs[exam_type] = vocab
            if exam_type not in completed:
                completed.append(exam_type)
            save_vocab_bundle(all_vocabs)
            save_progress(completed, all_vocabs, epochs)

        if deadline and time.time() >= deadline:
            print("\n[时限] 已到训练时间上限，下次加 --resume 继续")
            break

    done = [e for e in exam_list if e in completed and weight_path_for(e).exists()]
    print(f"\n进度: {len(done)}/{len(exam_list)} 个检查类型已有权重")
    if done:
        print("  已保存: models/vocab.pkl, models/train_progress.json")
        for e in done:
            print(f"  - {weight_path_for(e).name}")
    if len(done) == len(exam_list):
        print("\n全部训练完成。请运行 start.bat 重启服务以加载新权重。")
    else:
        print("\n未完成时可运行: train.bat resume")


if __name__ == "__main__":
    main()
