"""MultiCaRe 数据集共用：检查类型筛选、病种标注、图像路径解析"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from knowledge.exam_config import DISEASE_CLASSES_BY_EXAM, EXAM_TYPES

EXAM_FILTERS: dict[str, Callable[[str, str], bool]] = {
    "胸部CT": lambda s, r: s == "ct" and r == "thorax",
    "腹部B超": lambda s, r: s == "ultrasound" and r == "abdomen",
    "头颅MRI": lambda s, r: s == "mri" and r == "head",
    "X光片": lambda s, r: s == "x_ray" and r in {"thorax", "upper_limb", "lower_limb", "spine", "vertebra", "pelvis"},
}

LABEL_RULES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "胸部CT": [
        ("肺结核", ("tubercul", "mycobacter")),
        ("肺炎", ("pneumonia", "consolidation", "infiltrate", "airspace opacity")),
        ("肺部肿瘤", ("carcinoma", "malignant", "neoplasm", "adenocarcinoma", "metastasis", "lung cancer")),
        ("间质性肺病", ("interstitial", "fibrosis", "ground-glass", "ground glass", "honeycomb")),
        ("正常", ("no abnormal", "unremarkable", "without acute", "clear lung", "no focal")),
    ],
    "腹部B超": [
        ("肾结石", ("kidney stone", "renal stone", "nephrolith", "urolith")),
        ("胆囊炎", ("cholecystitis", "gallbladder wall thick", "gallstone", "cholelith")),
        ("脂肪肝", ("fatty liver", "steatosis", "hepatic steatosis")),
        ("肝囊肿", ("hepatic cyst", "liver cyst", "simple cyst")),
        ("正常", ("no abnormal", "unremarkable", "normal", "without focal")),
    ],
    "头颅MRI": [
        ("脑出血", ("hemorrhage", "haemorrhage", "hematoma", "haematoma", "intracerebral bleed")),
        ("脑梗死", ("infarct", "ischemic", "ischaemic", "ischemia", "stroke", "dwi restriction")),
        ("脑肿瘤", ("glioma", "meningioma", "brain tumor", "brain tumour", "intracranial mass")),
        ("脑萎缩", ("atrophy", "ventricular enlargement", "brain atrophy")),
        ("正常", ("no abnormal", "unremarkable", "normal", "without acute")),
    ],
    "X光片": [
        ("椎体溶骨性转移瘤", (
            "vertebral metastas", "spine metastas", "spinal metastas", "bone metastasis",
            "osteolytic", "lytic lesion", "marrow signal abnormality", "vertebral body metastas",
            "metastatic lesion", "metastasis in the spine", "metastasis in vertebral",
        )),
        ("压缩性骨折", (
            "compression fracture", "osteoporotic vertebral fracture", "vertebral fracture",
            "wedge compression", "wedge deformity", "kyphosis", "osteoporotic fracture",
        )),
        ("关节脱位", ("dislocation", "dislocated", "subluxation", "luxation", "脱位")),
        ("脊椎骨折", (
            "spine fracture", "spinal fracture", "vertebral fracture", "compression fracture",
            "lumbar fracture", "thoracic fracture", "cervical fracture",
        )),
        ("脚部骨折", ("foot fracture", "ankle fracture", "tarsal", "metatarsal", "calcaneus")),
        ("腿部骨折", ("leg fracture", "femur fracture", "tibia fracture", "fibula", "knee fracture", "hip fracture")),
        ("手掌骨折", ("hand fracture", "finger fracture", "wrist fracture", "metacarpal", "phalangeal")),
        ("手臂骨折", ("arm fracture", "humerus fracture", "forearm fracture", "elbow fracture", "shoulder fracture", "radius fracture", "ulna fracture")),
        ("骨折", ("fracture", "broken bone", "cortical disruption")),
        ("胸腔积液", ("pleural effusion", "effusion", "blunted costophrenic")),
        ("肺气肿", ("emphysema", "hyperinflation", "hyperlucent")),
        ("肺炎", ("pneumonia", "consolidation", "infiltrate")),
        ("正常", ("no abnormal", "unremarkable", "normal", "no acute")),
    ],
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def infer_label(exam_type: str, text: str) -> str | None:
    hay = _norm(text)
    if len(hay) < 8:
        return None
    allowed = set(DISEASE_CLASSES_BY_EXAM[exam_type])
    for label, keywords in LABEL_RULES[exam_type]:
        if label not in allowed:
            continue
        if any(k in hay for k in keywords):
            return label
    return None


def image_member_path(file_name: str) -> str:
    """ZIP 内相对路径，如 PMC1/PMC10/PMC10000323_xxx.webp"""
    return f"{file_name[:4]}/{file_name[:5]}/{file_name}"


def zip_name_for_file(file_name: str) -> str:
    return f"{file_name[:4]}.zip"


def build_class_list() -> list[dict]:
    """统一类别列表，供图像模型训练/推理。"""
    classes: list[dict] = []
    for exam in EXAM_TYPES:
        for label in DISEASE_CLASSES_BY_EXAM[exam]:
            classes.append(
                {
                    "id": len(classes),
                    "exam_type": exam,
                    "label": label,
                    "name": f"{exam}_{label}",
                }
            )
    return classes


def class_id_for(exam_type: str, label: str, class_list: list[dict]) -> int | None:
    for item in class_list:
        if item["exam_type"] == exam_type and item["label"] == label:
            return item["id"]
    return None
