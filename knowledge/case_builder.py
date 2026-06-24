"""典型案例构建：病变识别补全、低质量案例过滤"""
from __future__ import annotations

import re

from api.image_infer import DISEASE_COUNT_HINT, DISEASE_SIZE_HINT, build_lesion_info
from knowledge.exam_config import get_body_parts
from knowledge.knowledge_base import get_disease_info
from knowledge.text_localize import get_chinese_features, localize_case_description

_BUILTIN_FEATURES: dict[str, str] = {
    "肺炎": "斑片状、片状高密度影，边缘模糊",
    "肺结核": "多发斑片、结节，好发于上叶尖后段",
    "肺部肿瘤": "类圆形结节或肿块，可有分叶、毛刺",
    "间质性肺病": "网格状、蜂窝状改变",
    "脂肪肝": "肝脏回声增强、远场衰减，肝内管道结构显示不清",
    "胆囊炎": "胆囊壁增厚、粗糙，可伴结石强回声及声影",
    "肾结石": "肾盂肾盏内强回声伴声影，可伴肾积水",
    "肝囊肿": "肝内无回声区，边界清晰，后方回声增强",
    "脑梗死": "T2/FLAIR 高信号，DWI 弥散受限",
    "脑出血": "T1 高信号、T2 低-高信号，伴占位效应",
    "脑肿瘤": "占位性病变，可伴水肿、强化不均",
    "脑萎缩": "脑沟增宽、脑室扩大，皮层变薄",
    "骨折": "骨皮质连续性中断，可伴移位、成角",
    "肺气肿": "肺野透亮度增高，肋间隙变宽，膈肌低平",
    "胸腔积液": "肋膈角变钝或消失，弧形液平面",
    "正常": "未见明确异常影像表现",
}
from nlp.text_preprocess import extract_lesion_info, merge_lesion_info

# 病种默认检查部位（病变部位）
_DISEASE_LOCATION: dict[str, str] = {
    "肺炎": "双肺",
    "肺结核": "双肺上叶",
    "肺部肿瘤": "肺实质",
    "间质性肺病": "双肺弥漫",
    "脂肪肝": "肝脏",
    "胆囊炎": "胆囊",
    "肾结石": "肾盂肾盏",
    "肝囊肿": "肝脏",
    "脑梗死": "脑实质",
    "脑出血": "基底节区",
    "脑肿瘤": "脑实质",
    "脑萎缩": "脑实质/脑室",
    "骨折": "骨骼",
    "手臂骨折": "上肢骨",
    "手掌骨折": "腕掌骨",
    "脊椎骨折": "椎体",
    "腿部骨折": "下肢骨",
    "脚部骨折": "踝足部",
    "关节脱位": "关节",
    "压缩性骨折": "椎体",
    "椎体溶骨性转移瘤": "椎体",
    "肺气肿": "双肺",
    "胸腔积液": "胸腔/肋膈角",
    "正常": "检查部位",
}

_LOW_QUALITY_PATTERNS = (
    re.compile(r"本地.+典型.+影像样本"),
    re.compile(r"影像样本[（(].+\.(png|jpg|jpeg|webp|bmp)", re.I),
    re.compile(r"^本地数据集"),
)


def is_low_quality_case(case: dict) -> bool:
    desc = (case.get("description") or "").strip()
    if not desc:
        return True
    for pat in _LOW_QUALITY_PATTERNS:
        if pat.search(desc):
            return True
    kw = case.get("keywords") or []
    if isinstance(kw, str):
        kw = [kw]
    for item in kw:
        s = str(item)
        if s.startswith("external_key:dataset_") or s == "source:本地数据集":
            return True
    return False


def _default_body_part(exam_type: str, disease: str, exam_body_part: str) -> str:
    part = (exam_body_part or "").strip()
    if part and part not in {"thorax", "abdomen", "head", "upper_limb", "spine"}:
        return part
    region_map = {
        "thorax": "胸部",
        "abdomen": "腹部",
        "head": "头颅",
        "upper_limb": "上肢",
        "lower_limb": "下肢",
        "spine": "脊柱",
        "forearm": "前臂",
        "pelvis": "骨盆",
    }
    if part in region_map:
        return region_map[part]
    return _DISEASE_LOCATION.get(disease) or (get_body_parts(exam_type) or ["检查部位"])[0]


def build_case_lesion_info(
    exam_type: str,
    disease: str,
    description: str = "",
    exam_body_part: str = "",
) -> dict:
    """为典型案例补全真实病变识别四要素。"""
    location = _default_body_part(exam_type, disease, exam_body_part)
    info = get_disease_info(disease, localized=False)
    features = get_chinese_features(disease) or (info.get("features") or disease).strip()
    if features and sum(1 for c in features if "\u4e00" <= c <= "\u9fff") < 4:
        features = get_chinese_features(disease) or disease
    nature = features.split("，")[0].split("、")[0] if features else disease

    if disease == "正常":
        base = {
            "locations": [location],
            "natures": ["未见明确异常"],
            "sizes": [DISEASE_SIZE_HINT.get("正常", "未见异常密度/回声区")],
            "count": DISEASE_COUNT_HINT.get("正常", "无异常病灶"),
        }
    else:
        base = build_lesion_info(disease, location, exam_type, analysis_ok=True)

    from_text = extract_lesion_info(description)
    merged = merge_lesion_info(base, from_text)

    # 病变性质以知识库为准，避免英文描述被误抽成性质
    merged["natures"] = [nature]
    if merged.get("locations") == ["未明确"] or not merged.get("locations"):
        merged["locations"] = [location]
    if not merged.get("sizes") or merged.get("sizes") == ["未见具体测量"]:
        merged["sizes"] = [DISEASE_SIZE_HINT.get(disease, "需结合影像进一步测量")]
    if merged.get("count") == "未明确":
        merged["count"] = DISEASE_COUNT_HINT.get(disease, "待评估")

    return merged


def normalize_case(case: dict) -> dict | None:
    """补全病变信息，过滤低质量案例。"""
    if is_low_quality_case(case):
        return None
    out = dict(case)
    desc = (out.get("description") or "").strip()
    if len(desc) < 12:
        return None
    out["description"] = localize_case_description(
        desc,
        out.get("diagnosis", ""),
        out.get("exam_type", ""),
        out.get("source", ""),
    )
    out["lesion_info"] = build_case_lesion_info(
        out.get("exam_type", ""),
        out.get("diagnosis", ""),
        out["description"],
        out.get("exam_body_part", ""),
    )
    kw = [k for k in (out.get("keywords") or []) if not str(k).startswith(("external_key:", "source:"))]
    if not kw:
        kw = [out.get("diagnosis", ""), out.get("exam_type", "")]
    out["keywords"] = [k for k in kw if k]
    return out


def display_keywords(case: dict) -> list[str]:
    raw = case.get("keywords")
    if isinstance(raw, str):
        try:
            import json
            raw = json.loads(raw)
        except Exception:
            raw = [raw]
    if not isinstance(raw, list):
        return []
    return [str(k) for k in raw if k and not str(k).startswith(("external_key:", "source:"))]
