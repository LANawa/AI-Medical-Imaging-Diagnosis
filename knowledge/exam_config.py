"""各检查类型：部位、病种分类、报告标题"""

EXAM_TYPES = ["胸部CT", "腹部B超", "头颅MRI", "X光片"]

EXAM_BODY_PARTS: dict[str, list[str]] = {
    "胸部CT": ["胸部", "双肺", "纵隔", "胸膜"],
    "腹部B超": ["肝脏", "胆囊", "胰腺", "脾脏", "肾脏", "腹腔"],
    "头颅MRI": ["脑实质", "脑室", "脑干", "小脑", "颅底"],
    "X光片": ["胸部", "四肢", "脊柱", "骨盆", "腹部"],
}

DISEASE_CLASSES_BY_EXAM: dict[str, list[str]] = {
    "胸部CT": ["正常", "肺炎", "肺结核", "肺部肿瘤", "间质性肺病"],
    "腹部B超": ["正常", "脂肪肝", "胆囊炎", "肾结石", "肝囊肿"],
    "头颅MRI": ["正常", "脑梗死", "脑出血", "脑肿瘤", "脑萎缩"],
    "X光片": [
        "正常",
        "肺炎",
        "骨折",
        "手臂骨折",
        "手掌骨折",
        "脊椎骨折",
        "腿部骨折",
        "脚部骨折",
        "关节脱位",
        "压缩性骨折",
        "椎体溶骨性转移瘤",
        "肺气肿",
        "胸腔积液",
    ],
}

REPORT_TITLES: dict[str, str] = {
    "胸部CT": "胸部 CT 影像诊断报告",
    "腹部B超": "腹部 B 超影像诊断报告",
    "头颅MRI": "头颅 MRI 影像诊断报告",
    "X光片": "X 光片影像诊断报告",
}

DEFAULT_EXAM_TYPE = "胸部CT"


def get_disease_classes(exam_type: str) -> list[str]:
    return DISEASE_CLASSES_BY_EXAM.get(exam_type, DISEASE_CLASSES_BY_EXAM[DEFAULT_EXAM_TYPE])


def get_body_parts(exam_type: str) -> list[str]:
    return EXAM_BODY_PARTS.get(exam_type, EXAM_BODY_PARTS[DEFAULT_EXAM_TYPE])
