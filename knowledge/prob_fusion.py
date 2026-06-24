"""影像概率与描述文本概率融合：以影像分析为主，文本为辅。"""
from __future__ import annotations

IMAGE_WEIGHT = 0.78
TEXT_WEIGHT = 0.22
IMAGE_LOCK_CONF = 0.45
TEXT_OVERRIDE_GAP = 0.18


def fuse_image_text(
    image_probs: dict[str, float],
    image_top: str,
    image_conf: float,
    text_probs: dict[str, float] | None,
    text_top: str = "",
    text_conf: float = 0.0,
) -> tuple[dict[str, float], str, dict]:
    """
    融合影像与文本概率。

    原则：
    - 默认以影像模型为主（约 78% 权重）
    - 描述文本参与概率微调与病变补充（约 22%）
    - 影像置信度较高时，不因文本单独改写主诊断
    """
    meta: dict = {
        "image_weight": IMAGE_WEIGHT,
        "text_weight": TEXT_WEIGHT,
        "image_top": image_top,
        "image_confidence": round(image_conf, 4),
        "text_used": bool(text_probs),
    }

    if not text_probs:
        meta["decision_source"] = "image_only"
        meta["decision_note"] = "仅依据影像模型分析"
        return dict(image_probs), image_top, meta

    meta["text_top"] = text_top
    meta["text_confidence"] = round(text_conf, 4)

    labels = set(image_probs) | set(text_probs)
    fused: dict[str, float] = {}
    for label in labels:
        fused[label] = IMAGE_WEIGHT * image_probs.get(label, 0.0) + TEXT_WEIGHT * text_probs.get(label, 0.0)
    total = sum(fused.values()) or 1.0
    fused = {k: v / total for k, v in fused.items()}

    fused_top = max(fused, key=lambda k: fused[k])

    if image_top == text_top:
        meta["decision_source"] = "image_text_agree"
        meta["decision_note"] = "影像分析与描述文本结论一致"
        final_top = image_top
    elif image_conf >= IMAGE_LOCK_CONF:
        meta["decision_source"] = "image_primary"
        meta["decision_note"] = (
            f"以影像分析为主（{image_top}，{image_conf:.1%}）；"
            f"描述文本提示「{text_top}」，作为辅助参考，不覆盖影像结论"
        )
        final_top = image_top
        fused[image_top] = max(fused.get(image_top, 0.0), image_conf * 0.92)
        total = sum(fused.values()) or 1.0
        fused = {k: v / total for k, v in fused.items()}
    elif (
        text_top
        and text_top != image_top
        and text_conf >= image_conf + TEXT_OVERRIDE_GAP
        and fused_top == text_top
        and fused[fused_top] - fused.get(image_top, 0.0) >= 0.06
    ):
        meta["decision_source"] = "image_led_fusion"
        meta["decision_note"] = (
            f"影像置信偏低，综合描述文本后倾向「{fused_top}」；"
            f"仍以影像模型结论（{image_top}）为主导参考"
        )
        final_top = image_top
    else:
        meta["decision_source"] = "image_led_fusion"
        meta["decision_note"] = (
            f"影像分析为主、描述文本为辅；"
            f"融合参考倾向「{fused_top}」，主诊断采用影像结果「{image_top}」"
        )
        final_top = image_top

    meta["fused_top"] = fused_top
    meta["final_top"] = final_top
    return fused, final_top, meta
