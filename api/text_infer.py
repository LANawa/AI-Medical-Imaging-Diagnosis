"""TextCNN 文本推理（供影像分析辅助融合）"""
from __future__ import annotations

import pickle
from pathlib import Path

import torch
import torch.nn.functional as F

from knowledge.exam_config import get_disease_classes
from models.textcnn import TextCNN
from nlp.text_preprocess import detect_language, extract_keywords, extract_lesion_info, remove_stopwords, tokenize

ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = ROOT / "models" / "vocab.pkl"
WEIGHTS_PATH = ROOT / "models" / "textcnn_weights.pth"

_models: dict[str, TextCNN] = {}
_vocabs: dict[str, dict] = {}
_global_vocab: dict[str, int] = {}


def _load_vocab(exam_type: str) -> dict[str, int]:
    if exam_type in _vocabs:
        return _vocabs[exam_type]
    if VOCAB_PATH.exists():
        with open(VOCAB_PATH, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and exam_type in data:
            _vocabs[exam_type] = data[exam_type]
            return _vocabs[exam_type]
        if isinstance(data, dict) and "token2id" in data:
            _global_vocab.update(data["token2id"])
            return _global_vocab
    return _global_vocab


def _get_model(exam_type: str) -> TextCNN | None:
    if exam_type in _models:
        return _models[exam_type]
    classes = get_disease_classes(exam_type)
    model = TextCNN(num_classes=len(classes))
    weight_file = ROOT / "models" / f"textcnn_{exam_type}.pth"
    path = weight_file if weight_file.exists() else WEIGHTS_PATH
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception:
        return None
    model.eval()
    _models[exam_type] = model
    return model


def _text_to_sequence(text: str, vocab: dict[str, int], max_len: int = 200) -> torch.Tensor:
    lang = detect_language(text)
    tokens = remove_stopwords(tokenize(text, lang))
    if not vocab:
        vocab = {w: i + 1 for i, w in enumerate(set(tokens))}
    seq = [vocab.get(w, 0) for w in tokens[:max_len]]
    seq += [0] * (max_len - len(seq))
    return torch.tensor(seq[:max_len]).unsqueeze(0)


def predict_text(description: str, exam_type: str) -> dict | None:
    """根据影像描述文本推理病种概率（辅助影像，不单独作为最终诊断）。"""
    text = (description or "").strip()
    if len(text) < 4:
        return None

    exam_type = exam_type or "胸部CT"
    per_exam = ROOT / "models" / f"textcnn_{exam_type}.pth"
    if not per_exam.exists() and not WEIGHTS_PATH.exists():
        return None
    classes = get_disease_classes(exam_type)
    model = _get_model(exam_type)
    if model is None:
        return None

    vocab = _load_vocab(exam_type)
    input_ids = _text_to_sequence(text, vocab)
    with torch.no_grad():
        outputs = model(input_ids)
        probs = F.softmax(outputs, dim=1).squeeze().numpy()

    n = min(len(classes), len(probs))
    prob_dict = {classes[i]: float(probs[i]) for i in range(n)}
    top_idx = int(probs[:n].argmax())
    return {
        "disease_probs": prob_dict,
        "top_prediction": classes[top_idx],
        "confidence": float(probs[top_idx]),
        "keywords": extract_keywords(text),
        "lesion_info": extract_lesion_info(text),
        "language": detect_language(text),
    }
