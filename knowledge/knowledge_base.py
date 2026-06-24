"""医学知识库：加载 JSON + 按检查类型扩展"""
from __future__ import annotations

import json
from pathlib import Path

from knowledge.exam_config import EXAM_TYPES, get_disease_classes

_KB_PATH = Path(__file__).parent / "medical_knowledge.json"
_LEARNED_PATH = Path(__file__).parent.parent / "data" / "医学知识库" / "knowledge_learned.json"

# 各检查类型扩展知识（features / differential / treatment）
_EXTENDED: dict[str, dict] = {
    "脂肪肝": {
        "features": "肝脏回声增强、远场衰减，肝内管道结构显示不清",
        "differential": ["肝炎", "肝纤维化"],
        "treatment": "控制饮食、减重，必要时保肝治疗",
    },
    "胆囊炎": {
        "features": "胆囊壁增厚、粗糙，可伴结石强回声及声影",
        "differential": ["胆总管结石", "胰腺炎"],
        "treatment": "抗感染治疗，必要时胆囊切除",
    },
    "肾结石": {
        "features": "肾盂肾盏内强回声伴声影，可伴肾积水",
        "differential": ["输尿管结石", "肾肿瘤"],
        "treatment": "多饮水，必要时碎石或手术取石",
    },
    "肝囊肿": {
        "features": "肝内无回声区，边界清晰，后方回声增强",
        "differential": ["肝脓肿", "肝肿瘤囊变"],
        "treatment": "小囊肿随访，较大或有症状者外科处理",
    },
    "脑梗死": {
        "features": "T2/FLAIR 高信号，DWI 弥散受限，可伴脑萎缩",
        "differential": ["脑出血", "脑肿瘤"],
        "treatment": "溶栓/抗血小板，康复训练，控制危险因素",
    },
    "脑出血": {
        "features": "T1 高信号、T2 低-高信号，伴占位效应",
        "differential": ["脑梗死", "脑肿瘤出血"],
        "treatment": "控制血压，必要时外科血肿清除",
    },
    "脑肿瘤": {
        "features": "占位性病变，可伴水肿、强化不均",
        "differential": ["脑脓肿", "转移瘤"],
        "treatment": "神经外科评估，手术/放疗/化疗",
    },
    "脑萎缩": {
        "features": "脑沟增宽、脑室扩大，皮层变薄",
        "differential": ["正常老化", "痴呆"],
        "treatment": "认知评估，对症支持治疗",
    },
    "骨折": {
        "features": "骨皮质连续性中断，可伴移位、成角",
        "differential": ["骨肿瘤", "应力性改变"],
        "treatment": "复位固定，必要时手术内固定",
    },
    "手臂骨折": {
        "features": "上肢骨皮质中断，可累及肱骨、尺桡骨或肘肩关节",
        "differential": ["关节脱位", "骨肿瘤", "病理性骨折"],
        "treatment": "制动复位，必要时石膏或手术内固定",
    },
    "手掌骨折": {
        "features": "手/腕部骨皮质中断，可累及掌骨、指骨或腕骨",
        "differential": ["关节脱位", "软组织挫伤"],
        "treatment": "手法复位固定，必要时手术内固定",
    },
    "脊椎骨折": {
        "features": "椎体高度减低或骨皮质中断，可呈楔形变",
        "differential": ["压缩性骨折", "椎体溶骨性转移瘤", "脊柱结核"],
        "treatment": "制动止痛，评估稳定性，必要时椎体成形或内固定",
    },
    "腿部骨折": {
        "features": "下肢骨皮质中断，可累及股骨、胫腓骨或髋膝关节",
        "differential": ["关节脱位", "骨肿瘤"],
        "treatment": "牵引复位或手术内固定，早期康复锻炼",
    },
    "脚部骨折": {
        "features": "踝足部骨皮质中断，可累及踝、跟骨、跖骨等",
        "differential": ["关节脱位", "韧带损伤"],
        "treatment": "制动固定，必要时手术复位内固定",
    },
    "关节脱位": {
        "features": "关节面对位失常，骨端分离或半脱位",
        "differential": ["骨折合并脱位", "韧带撕裂"],
        "treatment": "尽早复位制动，评估韧带损伤，必要时手术",
    },
    "压缩性骨折": {
        "features": "椎体高度减低呈楔形变，骨质密度减低，椎间隙多保留",
        "differential": ["椎体溶骨性转移瘤", "脊柱结核"],
        "treatment": "制动止痛，抗骨质疏松治疗，必要时椎体成形术",
    },
    "椎体溶骨性转移瘤": {
        "features": "椎体骨质破坏伴楔形变，溶骨性病变，椎间隙常无明显狭窄",
        "differential": ["压缩性骨折", "脊柱结核", "多发性骨髓瘤"],
        "treatment": "肿瘤专科评估，原发病治疗，必要时放疗/手术及椎体强化",
    },
    "肺气肿": {
        "features": "肺野透亮度增高，肋间隙变宽，膈肌低平",
        "differential": ["慢性支气管炎", "哮喘"],
        "treatment": "戒烟，支气管扩张剂，呼吸康复",
    },
    "胸腔积液": {
        "features": "肋膈角变钝或消失，弧形液平面",
        "differential": ["胸膜增厚", "肺炎"],
        "treatment": "查明病因，必要时胸腔穿刺引流",
    },
}


def _load_json() -> dict:
    if _KB_PATH.exists():
        with open(_KB_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _load_learned() -> dict:
    if not _LEARNED_PATH.exists():
        return {}
    with open(_LEARNED_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("diseases") or data


def _build_knowledge() -> dict:
    base = {**_load_json(), **_EXTENDED}
    learned = _load_learned()
    for disease, info in learned.items():
        if disease not in base:
            base[disease] = dict(info)
            continue
        for key in ("features", "differential", "treatment", "diagnostic_criteria", "example_descriptions", "sources"):
            if info.get(key):
                base[disease][key] = info[key]
    return base


_KNOWLEDGE: dict = _build_knowledge()


def reload_knowledge() -> None:
    global _KNOWLEDGE
    _KNOWLEDGE = _build_knowledge()


def get_disease_info(disease: str, *, localized: bool = True) -> dict:
    from knowledge.text_localize import localize_disease_info

    raw = _KNOWLEDGE.get(disease, {
        "features": "暂无相关知识",
        "differential": [],
        "treatment": "请结合临床进一步评估",
    })
    if localized:
        return localize_disease_info(disease, raw)
    return raw


def search_knowledge(disease: str) -> str:
    info = get_disease_info(disease)
    features = info.get("features", "")
    diff = info.get("differential", [])
    diff_text = "、".join(diff) if diff else "无"
    return f"影像特征：{features}。鉴别诊断：{diff_text}。"


def get_differential_list(disease: str) -> list[str]:
    return get_disease_info(disease).get("differential", [])


def get_treatment_principle(disease: str) -> str:
    return get_disease_info(disease).get("treatment", "请遵医嘱")


def list_all_diseases(exam_type: str | None = None) -> list[str]:
    if exam_type:
        return get_disease_classes(exam_type)
    diseases = set()
    for et in EXAM_TYPES:
        diseases.update(get_disease_classes(et))
    diseases.update(_KNOWLEDGE.keys())
    return sorted(diseases)
