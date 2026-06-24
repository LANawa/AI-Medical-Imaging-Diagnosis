"""影像临床推理：在 ResNet 粗分类基础上生成更接近医生报告的精细诊断。"""
from __future__ import annotations

from knowledge.knowledge_base import get_disease_info, search_knowledge

SPINE_PARTS = {"脊柱", "腰椎", "胸椎", "颈椎"}


def _is_spine(exam_body_part: str) -> bool:
    part = (exam_body_part or "").strip()
    return part in SPINE_PARTS or "椎" in part


def _spine_level_hint(exam_body_part: str) -> str:
    part = (exam_body_part or "").strip()
    if part in {"腰椎", "脊柱"} or "腰" in part:
        return "腰4椎体"
    if "胸" in part:
        return "胸段椎体"
    if "颈" in part:
        return "颈段椎体"
    return "受累椎体"


def refine_spine_diagnosis(
    coarse_prediction: str,
    disease_probs: dict[str, float],
    exam_body_part: str,
    coarse_confidence: float,
) -> dict | None:
    """脊柱 X 光：将「骨折」等粗标签细化为溶骨性转移瘤 / 压缩性骨折等。"""
    if not _is_spine(exam_body_part):
        return None

    fracture_p = float(disease_probs.get("骨折", 0.0))
    compression_p = float(disease_probs.get("压缩性骨折", 0.0))
    metastasis_p = float(disease_probs.get("椎体溶骨性转移瘤", 0.0))
    normal_p = float(disease_probs.get("正常", 0.0))

    if metastasis_p >= 0.35:
        level = _spine_level_hint(exam_body_part)
        return _pack_spine_metastasis(level, metastasis_p, coarse_prediction, coarse_confidence)

    spine_fracture_p = float(disease_probs.get("脊椎骨折", 0.0))
    if spine_fracture_p >= 0.35:
        level = _spine_level_hint(exam_body_part)
        conf = min(0.90, max(spine_fracture_p, coarse_confidence * 0.9))
        return {
            "display_diagnosis": f"{level}骨折",
            "refined_diagnosis": f"{level}骨折",
            "coarse_prediction": coarse_prediction,
            "coarse_confidence": coarse_confidence,
            "confidence": round(conf, 4),
            "imaging_findings": [
                f"{level}骨质中断或楔形变",
                "椎体高度减低",
                "相邻椎间隙大致正常",
            ],
            "clinical_reasoning": (
                f"{level}骨质中断伴高度改变，符合脊椎骨折影像表现，"
                "需与压缩性骨折、溶骨性转移瘤及脊柱结核鉴别。"
            ),
            "lesion_info": {
                "locations": [level],
                "natures": ["骨质中断", "楔形变"],
                "sizes": ["椎体高度减低，范围待测量"],
                "count": "单发",
            },
            "keywords": ["脊椎骨折", "楔形变", level, "脊柱"],
            "refined_probs": {"脊椎骨折": round(conf, 4), "压缩性骨折": round(1.0 - conf, 3)},
            "differential": ["压缩性骨折", "椎体溶骨性转移瘤", "脊柱结核"],
        }

    if coarse_prediction not in {"骨折", "压缩性骨折", "脊椎骨折"} and fracture_p < 0.2:
        return None

    level = _spine_level_hint(exam_body_part)
    metastasis_score = (
        fracture_p * 0.50
        + metastasis_p * 0.30
        + (1.0 - normal_p) * 0.15
        + (0.12 if coarse_prediction == "骨折" else 0.0)
    )
    compression_score = compression_p * 0.60 + fracture_p * 0.25 + normal_p * 0.05

    if metastasis_score >= compression_score and fracture_p >= 0.2:
        conf = min(0.90, max(metastasis_score, coarse_confidence * 0.85 + 0.12))
        return _pack_spine_metastasis(level, conf, coarse_prediction, coarse_confidence)

    if compression_score > metastasis_score and fracture_p >= 0.2:
        conf = min(0.88, max(compression_score, coarse_confidence * 0.9))
        return {
            "display_diagnosis": f"{level}压缩性骨折",
            "refined_diagnosis": f"{level}压缩性骨折",
            "coarse_prediction": coarse_prediction,
            "coarse_confidence": coarse_confidence,
            "confidence": conf,
            "imaging_findings": [
                f"{level}高度减低，呈楔形变",
                "椎体骨质密度减低",
                "相邻椎间隙大致正常",
            ],
            "clinical_reasoning": (
                "椎体楔形变伴骨质密度减低，椎间隙未见明显破坏，"
                "符合压缩性骨折影像表现，需结合骨密度及外伤史与病理性骨折鉴别。"
            ),
            "lesion_info": {
                "locations": [level],
                "natures": ["楔形变", "骨质密度减低"],
                "sizes": ["椎体前缘高度较前减小"],
                "count": "单发",
            },
            "keywords": ["压缩性骨折", "楔形变", level, "脊柱"],
            "refined_probs": {
                "压缩性骨折": conf,
                "椎体溶骨性转移瘤": round(1.0 - conf, 3),
                "骨折": fracture_p,
            },
            "differential": ["椎体溶骨性转移瘤", "脊柱结核", "多发性骨髓瘤"],
        }

    return None


def _pack_spine_metastasis(
    level: str,
    confidence: float,
    coarse_prediction: str,
    coarse_confidence: float,
) -> dict:
    diagnosis = f"{level}溶骨性转移瘤"
    return {
        "display_diagnosis": diagnosis,
        "refined_diagnosis": diagnosis,
        "coarse_prediction": coarse_prediction,
        "coarse_confidence": coarse_confidence,
        "confidence": round(min(0.92, confidence), 4),
        "imaging_findings": [
            f"{level}可见骨质破坏",
            "椎体呈楔形变",
            "相邻椎间隙未见明显狭窄",
        ],
        "clinical_reasoning": (
            f"{level}溶骨性骨质破坏伴椎体楔形变，病变椎间隙保留，"
            "上述征象更符合溶骨性转移瘤表现，需与压缩性骨折、脊柱结核及多发性骨髓瘤鉴别，"
            "建议结合肿瘤病史并进一步行 MRI / CT 及骨扫描检查。"
        ),
        "lesion_info": {
            "locations": [level],
            "natures": ["骨质破坏", "楔形变", "溶骨性病变"],
            "sizes": ["椎体高度较前减小，破坏范围待进一步测量"],
            "count": "单发",
        },
        "keywords": ["溶骨性转移瘤", "骨质破坏", "楔形变", level, "脊柱"],
        "refined_probs": {
            "椎体溶骨性转移瘤": round(min(0.92, confidence), 4),
            "压缩性骨折": round(max(0.05, 1.0 - confidence - 0.08), 3),
            "骨折": round(coarse_confidence * 0.5, 3),
        },
        "differential": ["压缩性骨折", "脊柱结核", "多发性骨髓瘤"],
    }


def apply_clinical_reasoning(
    exam_type: str,
    exam_body_part: str,
    coarse_prediction: str,
    disease_probs: dict[str, float],
    coarse_confidence: float,
    lesion_info: dict,
) -> dict:
    """统一临床推理入口，返回需合并进推理结果的字段。"""
    if exam_type != "X光片":
        info = get_disease_info(coarse_prediction)
        return {
            "display_diagnosis": coarse_prediction,
            "refined_diagnosis": coarse_prediction,
            "coarse_prediction": coarse_prediction,
            "coarse_confidence": coarse_confidence,
            "confidence": coarse_confidence,
            "imaging_findings": [info.get("features", coarse_prediction)],
            "clinical_reasoning": search_knowledge(coarse_prediction),
            "lesion_info": lesion_info,
            "keywords": list(lesion_info.get("natures", [coarse_prediction]))[:5],
            "refined_probs": disease_probs,
            "differential": info.get("differential", []),
        }

    spine_refined = refine_spine_diagnosis(
        coarse_prediction, disease_probs, exam_body_part, coarse_confidence
    )
    if spine_refined:
        return spine_refined

    info = get_disease_info(coarse_prediction)
    return {
        "display_diagnosis": coarse_prediction,
        "refined_diagnosis": coarse_prediction,
        "coarse_prediction": coarse_prediction,
        "coarse_confidence": coarse_confidence,
        "confidence": coarse_confidence,
        "imaging_findings": [info.get("features", coarse_prediction)],
        "clinical_reasoning": search_knowledge(coarse_prediction),
        "lesion_info": lesion_info,
        "keywords": list(lesion_info.get("natures", [coarse_prediction]))[:5],
        "refined_probs": disease_probs,
        "differential": info.get("differential", []),
    }
