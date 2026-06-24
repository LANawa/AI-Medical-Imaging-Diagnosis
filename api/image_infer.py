"""医学影像 ResNet 推理（多视图 + 五尺度 + 翻转/裁剪/旋转 TTA + 临床推理）"""
from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from knowledge.clinical_reasoning import apply_clinical_reasoning
from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM, get_disease_classes
from knowledge.knowledge_base import get_disease_info
from knowledge.knowledge_enrichment import enrich_analysis
from knowledge.prob_fusion import fuse_image_text
from models.image_resnet import build_resnet18
from nlp.text_preprocess import merge_lesion_info

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "image_resnet.pth"
LABEL_MAP_PATH = ROOT / "models" / "image_label_map.json"

ANALYSIS_FAILED = "图片未正常分析"
INFER_SIZES = (224, 256, 288, 320, 352)

# 统一深度分析：每种尺度均做原图 / 翻转 / 中心裁剪 / 微旋转
TTA_VARIANTS: tuple[tuple[str, dict], ...] = (
    ("原图", {}),
    ("水平翻转", {"hflip": True}),
    ("中心裁剪", {"center_crop": 0.88}),
    ("旋转+5°", {"rotate": 5}),
    ("旋转-5°", {"rotate": -5}),
)

DISEASE_COUNT_HINT: dict[str, str] = {
    "正常": "无异常病灶",
    "骨折": "单发",
    "肺炎": "局灶或多发",
    "肺结核": "多发",
    "肺部肿瘤": "单发",
    "间质性肺病": "弥漫性",
    "脂肪肝": "弥漫性",
    "胆囊炎": "单发",
    "肾结石": "单发",
    "肝囊肿": "单发",
    "脑梗死": "单发",
    "脑出血": "单发",
    "脑肿瘤": "单发",
    "脑萎缩": "弥漫性",
    "肺气肿": "弥漫性",
    "胸腔积液": "单侧或双侧",
    "压缩性骨折": "单发",
    "椎体溶骨性转移瘤": "单发",
    "手臂骨折": "单发",
    "手掌骨折": "单发",
    "脊椎骨折": "单发",
    "腿部骨折": "单发",
    "脚部骨折": "单发",
    "关节脱位": "单发",
}

DISEASE_SIZE_HINT: dict[str, str] = {
    "正常": "未见异常密度/回声区",
    "骨折": "骨折线可见，具体长度需临床测量",
    "肺炎": "浸润范围依影像层面评估",
    "肺结核": "病灶范围依影像层面评估",
    "肺部肿瘤": "占位大小需进一步测量",
    "间质性肺病": "弥漫性改变，无单一病灶径线",
    "脂肪肝": "肝脏整体回声改变",
    "胆囊炎": "胆囊壁厚度需测量",
    "肾结石": "结石径线需测量",
    "肝囊肿": "囊肿径线需测量",
    "脑梗死": "梗死灶范围需测量",
    "脑出血": "血肿体积需测量",
    "脑肿瘤": "占位大小需测量",
    "脑萎缩": "脑室系统整体改变",
    "肺气肿": "双肺透亮度整体增高",
    "胸腔积液": "液面高度需测量",
    "压缩性骨折": "椎体楔形变，高度减低",
    "椎体溶骨性转移瘤": "溶骨破坏范围待进一步测量",
    "手臂骨折": "骨折线及移位范围需测量",
    "手掌骨折": "骨折线及关节对位需评估",
    "脊椎骨折": "椎体高度及成角需测量",
    "腿部骨折": "骨折线长度及对线需测量",
    "脚部骨折": "骨折线及关节面需评估",
    "关节脱位": "脱位方向及复位情况需评估",
}

_model: torch.nn.Module | None = None
_label_map: dict | None = None
_device = torch.device("cpu")


def _load() -> bool:
    global _model, _label_map, _device
    if _model is not None:
        return True
    if not MODEL_PATH.exists() or not LABEL_MAP_PATH.exists():
        return False
    with open(LABEL_MAP_PATH, encoding="utf-8") as f:
        _label_map = json.load(f)
    classes = _label_map["classes"]
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model = build_resnet18(len(classes), pretrained=False)
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    _model.to(_device)
    _model.eval()
    return True


def _apply_variant(img: Image.Image, opts: dict) -> Image.Image:
    out = img
    if opts.get("hflip"):
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    if "rotate" in opts:
        out = out.rotate(
            opts["rotate"],
            resample=Image.BILINEAR,
            fillcolor=(128, 128, 128),
        )
    ratio = opts.get("center_crop")
    if ratio:
        w, h = out.size
        cw, ch = max(1, int(w * ratio)), max(1, int(h * ratio))
        left, top = (w - cw) // 2, (h - ch) // 2
        out = out.crop((left, top, left + cw, top + ch))
    return out


def _to_tensor(img: Image.Image, size: int, mean: tuple, std: tuple) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return tf(img)


def _split_views(img: Image.Image) -> list[tuple[str, Image.Image]]:
    """宽图按左右视图拆分（如脊柱正侧位同屏）。"""
    w, h = img.size
    views: list[tuple[str, Image.Image]] = [("全图", img)]
    if w > h * 1.25:
        mid = w // 2
        views.append(("左视图", img.crop((0, 0, mid, h))))
        views.append(("右视图", img.crop((mid, 0, w, h))))
    elif h > w * 1.25:
        mid = h // 2
        views.append(("上视图", img.crop((0, 0, w, mid))))
        views.append(("下视图", img.crop((0, mid, w, h))))
    return views


def _mask_logits(logits: torch.Tensor, exam_type: str | None, classes: list[dict]) -> torch.Tensor:
    if not exam_type:
        return logits
    allowed = set(get_disease_classes(exam_type))
    mask = torch.full_like(logits, -1e9)
    for i, c in enumerate(classes):
        if c["exam_type"] == exam_type and c["label"] in allowed:
            mask[0, i] = 0
    return logits + mask


def _deep_forward(
    img: Image.Image,
    exam_type: str | None,
    classes: list[dict],
    mean: tuple,
    std: tuple,
) -> tuple[torch.Tensor, list[dict], int]:
    """多视图 × 多尺度 × TTA 集成推理。"""
    assert _model is not None
    views = _split_views(img)
    logits_sum: torch.Tensor | None = None
    steps: list[dict] = []
    n_pass = 0

    view_names = ", ".join(v[0] for v in views)
    steps.append({"step": f"视图拆分：{len(views)} 个区域（{view_names}）"})

    for _view_name, view_img in views:
        for size in INFER_SIZES:
            for _variant_name, variant_opts in TTA_VARIANTS:
                aug = _apply_variant(view_img, variant_opts)
                x = _to_tensor(aug, size, mean, std).unsqueeze(0).to(_device)
                with torch.no_grad():
                    logits = _model(x)
                    logits = _mask_logits(logits, exam_type, classes)
                logits_sum = logits if logits_sum is None else logits_sum + logits
                n_pass += 1

    assert logits_sum is not None
    avg_logits = logits_sum / n_pass
    steps.append({
        "step": (
            f"多尺度集成推理：{len(views)} 视图 × {len(INFER_SIZES)} 尺度 "
            f"× {len(TTA_VARIANTS)} 增强 = {n_pass} 次"
        ),
    })
    steps.append({"step": f"概率集成：{n_pass} 次推理结果加权融合"})
    return avg_logits, steps, n_pass


def build_lesion_info(
    disease: str,
    exam_body_part: str,
    exam_type: str,
    analysis_ok: bool = True,
) -> dict:
    if not analysis_ok or disease == ANALYSIS_FAILED:
        return {
            "locations": [ANALYSIS_FAILED],
            "natures": [ANALYSIS_FAILED],
            "sizes": [ANALYSIS_FAILED],
            "count": ANALYSIS_FAILED,
        }

    location = exam_body_part.strip() or exam_type
    info = get_disease_info(disease)
    features = info.get("features", disease)
    nature = features.split("，")[0].split("、")[0] if features else disease

    if disease == "正常":
        return {
            "locations": [location],
            "natures": ["未见明确异常"],
            "sizes": [DISEASE_SIZE_HINT.get("正常", "未见异常密度/回声区")],
            "count": DISEASE_COUNT_HINT.get("正常", "无异常病灶"),
        }

    return {
        "locations": [location],
        "natures": [nature if nature else disease],
        "sizes": [DISEASE_SIZE_HINT.get(disease, "需结合临床进一步测量")],
        "count": DISEASE_COUNT_HINT.get(disease, "待评估"),
    }


def build_image_keywords(disease_probs: dict[str, float], top_prediction: str) -> list[str]:
    ranked = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    keywords = [top_prediction]
    for name, prob in ranked[1:4]:
        if prob >= 0.05 and name not in keywords:
            keywords.append(name)
    return keywords[:5]


def predict_image(
    image_bytes: bytes,
    exam_type: str | None = None,
    exam_body_part: str = "",
    description: str = "",
) -> dict | None:
    if not _load():
        return None

    assert _model is not None and _label_map is not None
    classes = _label_map["classes"]
    mean = tuple(_label_map["mean"])
    std = tuple(_label_map["std"])
    t0 = time.time()

    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"无法解析影像文件，请上传 PNG/JPG/BMP/WEBP 格式：{exc}") from exc

    avg_logits, analysis_steps, n_passes = _deep_forward(img, exam_type, classes, mean, std)
    probs = F.softmax(avg_logits, dim=1).squeeze(0).tolist()

    best_i = max(range(len(probs)), key=lambda i: probs[i])
    best = classes[best_i]
    resolved_exam = exam_type or best["exam_type"]
    disease_classes = DISEASE_CLASSES_BY_EXAM.get(resolved_exam, get_disease_classes(resolved_exam))

    prob_dict = {label: 0.0 for label in disease_classes}
    for i, c in enumerate(classes):
        if c["exam_type"] == resolved_exam and c["label"] in prob_dict:
            prob_dict[c["label"]] = float(probs[i])

    if exam_type:
        exam_indices = [i for i, c in enumerate(classes) if c["exam_type"] == exam_type]
        if exam_indices:
            best_i = max(exam_indices, key=lambda i: probs[i])
            best = classes[best_i]

    coarse_label = best["label"]
    coarse_conf = float(probs[best_i])
    image_coarse_label = coarse_label
    image_coarse_conf = coarse_conf

    text_support: dict | None = None
    text_result = None
    if (description or "").strip():
        try:
            from api.text_infer import predict_text

            text_result = predict_text(description, resolved_exam)
        except Exception:
            text_result = None

    if text_result:
        display_probs, final_label, fusion_meta = fuse_image_text(
            prob_dict,
            coarse_label,
            coarse_conf,
            text_result.get("disease_probs"),
            text_result.get("top_prediction", ""),
            text_result.get("confidence", 0.0),
        )
        text_support = {
            **fusion_meta,
            "text_keywords": text_result.get("keywords") or [],
        }
        analysis_steps.append({
            "step": (
                f"描述文本辅助：TextCNN 提示「{text_result.get('top_prediction', '')}」"
                f"（{text_result.get('confidence', 0):.1%}）；{fusion_meta.get('decision_note', '')}"
            ),
        })
        coarse_label = final_label
        coarse_conf = float(display_probs.get(final_label, coarse_conf))
    else:
        display_probs = prob_dict
        if (description or "").strip():
            analysis_steps.append({"step": "描述文本：已录入，文本模型未加载，仅作案例检索参考"})
        else:
            analysis_steps.append({"step": "描述文本：未填写，诊断完全依据影像模型"})

    lesion_info = build_lesion_info(coarse_label, exam_body_part, resolved_exam, analysis_ok=True)
    if text_result and text_result.get("lesion_info"):
        lesion_info = merge_lesion_info(lesion_info, text_result["lesion_info"])

    reasoning = apply_clinical_reasoning(
        resolved_exam,
        exam_body_part,
        coarse_label,
        display_probs,
        coarse_conf,
        lesion_info,
    )

    if text_support and text_support.get("text_top") and text_support["text_top"] != coarse_label:
        extra = text_support.get("decision_note", "")
        if extra:
            reasoning["clinical_reasoning"] = (
                reasoning.get("clinical_reasoning", "") + f" {extra}"
            ).strip()

    if resolved_exam == "X光片":
        for label in get_disease_classes("X光片"):
            display_probs.setdefault(label, prob_dict.get(label, 0.0))

    final_probs = reasoning.get("refined_probs") or display_probs

    elapsed = round(time.time() - t0, 2)
    analysis_steps.append({"step": "临床推理：结合检查部位与病种概率细化诊断"})
    analysis_steps.append({"step": "病变分析：提取位置、性质、范围与数量"})
    analysis_steps.append({"step": f"分析完成，总耗时 {elapsed:.1f} 秒"})

    keywords = list(reasoning.get("keywords") or build_image_keywords(prob_dict, coarse_label))
    if text_support and text_support.get("text_keywords"):
        for kw in text_support["text_keywords"]:
            if kw and kw not in keywords:
                keywords.append(kw)

    return enrich_analysis(
        {
            "top_prediction": reasoning["display_diagnosis"],
            "refined_diagnosis": reasoning["refined_diagnosis"],
            "coarse_prediction": image_coarse_label,
            "coarse_confidence": image_coarse_conf,
            "confidence": reasoning["confidence"],
            "exam_type": resolved_exam,
            "disease_probs": final_probs,
            "coarse_probs": prob_dict,
            "lesion_info": reasoning["lesion_info"],
            "imaging_findings": reasoning["imaging_findings"],
            "clinical_reasoning": reasoning["clinical_reasoning"],
            "keywords": keywords[:8],
            "differential": reasoning.get("differential", []),
            "analysis_ok": True,
            "mode": "image",
            "analysis_steps": analysis_steps,
            "analysis_passes": n_passes,
            "analysis_duration_sec": elapsed,
            "text_support": text_support or {},
        },
        description=description,
    )


def failed_result(exam_type: str, exam_body_part: str = "") -> dict:
    classes = get_disease_classes(exam_type or "胸部CT")
    lesion = build_lesion_info(ANALYSIS_FAILED, exam_body_part, exam_type or "胸部CT", analysis_ok=False)
    return {
        "top_prediction": ANALYSIS_FAILED,
        "confidence": 0.0,
        "exam_type": exam_type or "胸部CT",
        "disease_probs": {c: 0.0 for c in classes},
        "lesion_info": lesion,
        "keywords": [ANALYSIS_FAILED],
        "analysis_ok": False,
        "mode": "image_failed",
        "analysis_steps": [],
        "analysis_duration_sec": 0.0,
    }
