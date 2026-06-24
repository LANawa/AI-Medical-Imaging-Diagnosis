"""影像描述文本预处理：分词、去停用词、关键词、病变识别、语言检测"""
from __future__ import annotations

import re
from collections import Counter

import jieba

STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "与", "及", "等", "被", "为", "以", "对", "中", "可见", "显示",
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "with", "and", "or",
}

BODY_PART_PATTERNS = [
    "左肺上叶", "右肺上叶", "左肺下叶", "右肺下叶", "左肺", "右肺", "双肺",
    "上叶", "下叶", "中叶", "纵隔", "胸膜", "胸腔", "腹腔",
    "肝脏", "肝右叶", "肝左叶", "胆囊", "胰腺", "脾脏", "左肾", "右肾", "肾脏",
    "脑实质", "脑室", "小脑", "脑干", "颅底", "颅骨", "基底节", "丘脑",
    "颈椎", "胸椎", "腰椎", "骶椎", "脊椎骨", "椎体", "椎间盘", "脊柱", "脊髓",
    "松质骨", "密质骨", "骨质", "跟骨", "距骨", "跗骨", "跖骨", "指骨", "掌骨",
    "肱骨", "桡骨", "尺骨", "股骨", "胫骨", "腓骨", "髌骨", "髋骨", "股骨头",
    "骨盆", "盆骨", "肋骨", "胸骨", "锁骨", "肩胛骨", "腕骨", "踝骨",
]

NATURE_PATTERNS = [
    "高密度影", "低密度影", "毛玻璃影", "结节影", "肿块影", "斑片影", "透亮影",
    "结节", "肿块", "斑片", "实变", "积液", "钙化", "增厚", "扩张", "萎缩",
    "水肿", "出血", "梗死", "骨折", "压缩性骨折", "压缩", "变形", "塌陷",
    "楔形变", "溶骨", "破坏", "转移", "转移瘤", "占位", "浸润", "渗出",
    "气胸", "肺气肿", "纤维化", "空洞", "狭窄", "扩张",
]

LOCATION_KEYWORDS = {
    "骨质", "松质骨", "密质骨", "脊椎骨", "椎体", "脊柱", "跟骨", "股骨", "胫骨",
    "腓骨", "肱骨", "桡骨", "尺骨", "颅骨", "肋骨", "肝脏", "肾脏", "胆囊",
    "胰腺", "脾脏", "脑实质", "小脑", "脑干", "左肺", "右肺", "双肺", "胸腔",
}

NATURE_KEYWORDS = {
    "压缩", "变形", "骨折", "溶骨", "破坏", "转移", "结节", "肿块", "实变",
    "积液", "钙化", "水肿", "出血", "梗死", "增厚", "萎缩", "渗出", "浸润",
    "塌陷", "楔形变", "透亮", "高密度", "低密度", "毛玻璃",
}

SIZE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(cm|mm|厘米|毫米|公分)",
    re.IGNORECASE,
)
COUNT_PATTERNS = [
    ("多发", "多发"),
    ("单发", "单发"),
    ("数个", "数个"),
    ("多发结节", "多发"),
    ("孤立", "单发"),
]


def detect_language(text: str) -> str:
    if not text.strip():
        return "zh"
    ascii_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    total_alpha = sum(1 for c in text if c.isalpha())
    if total_alpha and ascii_chars / total_alpha > 0.6:
        return "en"
    return "zh"


def tokenize(text: str, lang: str | None = None) -> list[str]:
    lang = lang or detect_language(text)
    if lang == "en":
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    else:
        tokens = [w.strip() for w in jieba.cut(text) if w.strip()]
    return tokens


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.lower() not in STOPWORDS and len(t) > 1]


def extract_keywords(text: str, top_k: int = 8) -> list[str]:
    tokens = remove_stopwords(tokenize(text))
    if not tokens:
        return []
    freq = Counter(tokens)
    medical_boost = {p: 3 for p in BODY_PART_PATTERNS + NATURE_PATTERNS}
    scored: list[tuple[str, float]] = []
    for word, count in freq.items():
        boost = 1
        for pat in medical_boost:
            if pat in word or word in pat:
                boost = 3
                break
        scored.append((word, count * boost))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in scored[:top_k]]


def _pick_terms_in_text(text: str, patterns: list[str]) -> list[str]:
    """按词长优先匹配，避免「脊柱」与「脊椎骨」重复。"""
    hits = [p for p in patterns if p in text]
    hits.sort(key=len, reverse=True)
    picked: list[str] = []
    for term in hits:
        if any(term in kept or kept in term for kept in picked):
            continue
        picked.append(term)
    return picked


def _lesion_values_empty(values: list[str] | str | None, unknown: str = "未明确") -> bool:
    if isinstance(values, str):
        return not values.strip() or values.strip() == unknown
    if not values:
        return True
    return all(v == unknown for v in values)


def merge_lesion_info(*sources: dict | None) -> dict:
    """合并多来源病变信息，优先保留非「未明确」字段。"""
    merged = {
        "locations": ["未明确"],
        "natures": ["未明确"],
        "sizes": ["未明确"],
        "count": "未明确",
    }
    for src in sources:
        if not src:
            continue
        for key in ("locations", "natures", "sizes"):
            vals = src.get(key) or []
            if not _lesion_values_empty(vals):
                merged[key] = vals
        count = src.get("count", "")
        if count and count != "未明确":
            merged["count"] = count
    return merged


def extract_lesion_info(text: str) -> dict:
    """从描述文本识别病变部位、性质、大小、数量"""
    text = (text or "").strip()
    if not text:
        return {
            "locations": ["未明确"],
            "natures": ["未明确"],
            "sizes": ["未明确"],
            "count": "未明确",
        }

    locations = _pick_terms_in_text(text, BODY_PART_PATTERNS)
    natures = _pick_terms_in_text(text, NATURE_PATTERNS)
    sizes = [m.group(0) for m in SIZE_PATTERN.finditer(text)]

    if not locations:
        tokens = remove_stopwords(tokenize(text))
        locations = _pick_terms_in_text("".join(tokens), list(LOCATION_KEYWORDS))
        if not locations:
            locations = [t for t in tokens if t in LOCATION_KEYWORDS]

    if not natures:
        tokens = remove_stopwords(tokenize(text))
        natures = _pick_terms_in_text(text, list(NATURE_KEYWORDS))
        if not natures:
            natures = [t for t in tokens if t in NATURE_KEYWORDS]

    count = "未明确"
    for pattern, label in COUNT_PATTERNS:
        if pattern in text:
            count = label
            break

    return {
        "locations": locations or ["未明确"],
        "natures": natures or ["未明确"],
        "sizes": sizes or ["未见具体测量"],
        "count": count,
    }


def format_lesion_text(lesion: dict) -> str:
    loc = "、".join(lesion.get("locations", []))
    nat = "、".join(lesion.get("natures", []))
    sizes = "、".join(lesion.get("sizes", []))
    count = lesion.get("count", "未明确")
    return (
        f"病变部位：{loc}\n"
        f"病变性质：{nat}\n"
        f"病变大小：{sizes}\n"
        f"病变数量：{count}"
    )


def preprocess_description(text: str) -> dict:
    lang = detect_language(text)
    tokens = tokenize(text, lang)
    filtered = remove_stopwords(tokens)
    keywords = extract_keywords(text)
    lesions = extract_lesion_info(text)
    return {
        "language": lang,
        "tokens": tokens,
        "filtered_tokens": filtered,
        "keywords": keywords,
        "lesion_info": lesions,
        "lesion_text": format_lesion_text(lesions),
    }
