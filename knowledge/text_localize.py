"""医学文本中文化：影像特征、描述与参考条目"""
from __future__ import annotations

import re

# 常见影像英文术语 → 中文（长词优先匹配）
_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("ground-glass appearance", "磨玻璃样改变"),
    ("ground glass appearance", "磨玻璃样改变"),
    ("tree-in-bud", "树芽征"),
    ("air bronchogram", "空气支气管征"),
    ("pleural effusion", "胸腔积液"),
    ("pleural thickening", "胸膜增厚"),
    ("pleural calcification", "胸膜钙化"),
    ("consolidation", "实变影"),
    ("atelectasis", "肺不张"),
    ("cardiomegaly", "心脏增大"),
    ("emphysema", "肺气肿"),
    ("osteolytic lesion", "溶骨性病变"),
    ("osteolytic lesions", "溶骨性病变"),
    ("pathologic fracture", "病理性骨折"),
    ("cortical destruction", "皮质破坏"),
    ("periosteal reaction", "骨膜反应"),
    ("soft tissue extension", "软组织延伸"),
    ("contrast-enhanced", "增强后"),
    ("T1-weighted", "T1 加权"),
    ("T2-weighted", "T2 加权"),
    ("T2/FLAIR", "T2/FLAIR"),
    ("DWI", "DWI"),
    ("diffusion restriction", "弥散受限"),
    ("mass effect", "占位效应"),
    ("homogeneous enhancement", "均匀强化"),
    ("heterogeneous enhancement", "不均匀强化"),
    ("anechoic", "无回声"),
    ("hyperechoic", "高回声"),
    ("hypoechoic", "低回声"),
    ("acoustic shadow", "声影"),
    ("gallbladder wall thickness", "胆囊壁增厚"),
    ("kidney stone", "肾结石"),
    ("liver cyst", "肝囊肿"),
    ("mediastinal lymphadenopathy", "纵隔淋巴结肿大"),
    ("lymphadenopathies", "淋巴结肿大"),
    ("micronodules", "微结节"),
    ("nodule", "结节"),
    ("mass", "肿块"),
    ("fracture", "骨折"),
    ("dislocation", "脱位"),
    ("ankylosis", "关节强直"),
    ("erosion", "骨质侵蚀"),
    ("joint space loss", "关节间隙变窄"),
    ("anteroposterior", "正位"),
    ("lateral view", "侧位"),
    ("plain radiograph", "X 线片"),
    ("chest CT", "胸部 CT"),
    ("laparoscopic cholecystectomy", "腹腔镜胆囊切除术后"),
    ("gallbladder wall thickening", "胆囊壁增厚"),
    ("diffusion-weighted", "弥散加权"),
    ("brain atrophy", "脑萎缩"),
    ("cerebellar atrophy", "小脑萎缩"),
    ("magnetic resonance imaging", "磁共振成像"),
    ("brain MRI", "头颅磁共振"),
    ("T1-weighted sequence", "T1加权序列"),
    ("T2-weighted sequence", "T2加权序列"),
    ("T1-weighted", "T1加权"),
    ("T2-weighted", "T2加权"),
    ("FLAIR sequences", "FLAIR序列"),
    ("FLAIR", "液体衰减反转恢复"),
    ("atrophy", "萎缩"),
    ("cholelithiasis", "胆结石"),
    ("cholecystitis", "胆囊炎"),
    ("ultrasonography", "超声检查"),
    ("ultrasound", "超声"),
    ("MRI", "MRI"),
    ("CT scan", "CT 扫描"),
    ("normal appearance", "形态正常"),
    ("no abnormal", "未见异常"),
    ("ill-defined", "边界不清"),
    ("well-defined", "边界清楚"),
    ("enhancement", "强化"),
    ("edema", "水肿"),
    ("calcification", "钙化"),
    ("calcifications", "钙化灶"),
    ("infiltrate", "浸润影"),
    ("opacity", "密度增高影"),
    ("lucent", "透亮度增高"),
    ("interstitial", "间质性"),
    ("rib", "肋骨"),
    ("vertebral", "椎体"),
    ("femur", "股骨"),
    ("humeral", "肱骨"),
    ("forearm", "前臂"),
    ("patellar", "髌骨"),
    ("meningioma", "脑膜瘤"),
    ("tumor", "肿瘤"),
    ("metastatic", "转移性"),
    ("obstruction", "梗阻"),
    ("stenosis", "狭窄"),
    ("dilation", "扩张"),
    ("hydronephrosis", "肾积水"),
    ("cholecystitis", "胆囊炎"),
    ("pneumonia", "肺炎"),
    ("meningioma", "脑膜瘤"),
    ("clear-cell", "透明细胞型"),
    ("sagittal", "矢状位"),
    ("axial", "轴位"),
    ("coronal", "冠状位"),
    ("longitudinal", "纵切面"),
    ("transverse", "横断面"),
    ("Doppler", "多普勒"),
    ("spectral", "频谱"),
    ("systolic", "收缩期"),
    ("velocity", "流速"),
    ("renal", "肾脏"),
    ("artery", "动脉"),
    ("vein", "静脉"),
    ("bladder", "膀胱"),
    ("fixation", "固定术"),
    ("repair", "修复术"),
    ("avulsion", "撕脱"),
    ("fracture", "骨折"),
    ("lateral", "侧位"),
    ("view", "视图"),
    ("image", "图像"),
    ("shows", "显示"),
    ("showing", "显示"),
    ("revealed", "显示"),
    ("reveals", "显示"),
    ("demonstrates", "可见"),
    ("patient", "患者"),
    ("child", "患儿"),
    ("girl", "女童"),
    ("boy", "男童"),
    ("male", "男性"),
    ("female", "女性"),
    ("3-year-old", "3岁"),
    ("year-old", "岁"),
    ("years", "年"),
    ("month", "月"),
    ("initial", "初次"),
    ("follow-up", "随访"),
    ("postoperative", "术后"),
    ("preoperative", "术前"),
    ("admission", "入院"),
    ("bilateral", "双侧"),
    ("left", "左侧"),
    ("right", "右侧"),
    ("kidney", "肾"),
    ("liver", "肝"),
    ("lung", "肺"),
    ("brain", "脑"),
    ("spine", "脊柱"),
    ("hip", "髋"),
    ("knee", "膝"),
    ("wrist", "腕"),
    ("ankle", "踝"),
    ("clavicle", "锁骨"),
    ("femur", "股骨"),
    ("tibia", "胫骨"),
    ("fibula", "腓骨"),
    ("humerus", "肱骨"),
    ("radius", "桡骨"),
    ("ulna", "尺骨"),
    ("patella", "髌骨"),
    ("sternum", "胸骨"),
    ("acetabulum", "髋臼"),
    ("metaphysis", "干骺端"),
    ("epiphysis", "骨骺"),
    ("cortex", "骨皮质"),
    ("cortical", "皮质"),
    ("bone", "骨"),
    ("joint", "关节"),
    ("soft tissue", "软组织"),
    ("enhanced", "增强"),
    ("strong", "明显"),
    ("homogeneous", "均匀"),
    ("heterogeneous", "不均匀"),
    ("simple", "单纯"),
    ("empty", "空虚"),
    ("normal", "正常"),
    ("abnormal", "异常"),
    ("lesion", "病变"),
    ("lesions", "病变"),
    ("finding", "所见"),
    ("findings", "所见"),
    ("tuberculosis", "结核"),
)

_LOCAL_DATASET_RE = re.compile(r"（本地数据集[^）]*）")
_NOISE_RE = re.compile(r"（本地数据集共\s*\d+\s*张[^）]*）")
_ENGLISH_RUN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\s,\.\-\(\)\'\"/:;]{12,}")

_CHINESE_FEATURES: dict[str, str] = {
    "肺炎": "斑片状、片状高密度影，边缘模糊",
    "肺结核": "多发斑片、结节，好发于上叶尖后段",
    "肺部肿瘤": "类圆形结节或肿块，可有分叶、毛刺",
    "间质性肺病": "网格状、蜂窝状改变",
    "脂肪肝": "肝脏回声增强、远场衰减，肝内管道结构显示不清",
    "胆囊炎": "胆囊壁增厚、粗糙，可伴结石强回声及声影",
    "肾结石": "肾盂肾盏内强回声伴声影，可伴肾积水",
    "肝囊肿": "肝内无回声区，边界清晰，后方回声增强",
    "脑梗死": "T2/FLAIR 高信号，DWI 弥散受限，可伴脑萎缩",
    "脑出血": "T1 高信号、T2 低-高信号，伴占位效应",
    "脑肿瘤": "占位性病变，可伴水肿、强化不均",
    "脑萎缩": "脑沟增宽、脑室扩大，皮层变薄",
    "骨折": "骨皮质连续性中断，可伴移位、成角",
    "手臂骨折": "上肢骨皮质中断，可累及肱骨、尺桡骨或肘肩关节",
    "手掌骨折": "手/腕部骨皮质中断，可累及掌骨、指骨或腕骨",
    "脊椎骨折": "椎体高度减低或骨皮质中断，可呈楔形变",
    "腿部骨折": "下肢骨皮质中断，可累及股骨、胫腓骨或髋膝关节",
    "脚部骨折": "踝足部骨皮质中断，可累及踝、跟骨、跖骨等",
    "关节脱位": "关节面对位失常，骨端分离或半脱位",
    "压缩性骨折": "椎体高度减低呈楔形变，骨质密度减低，椎间隙多保留",
    "椎体溶骨性转移瘤": "椎体骨质破坏伴楔形变，溶骨性病变，椎间隙常无明显狭窄",
    "肺气肿": "肺野透亮度增高，肋间隙变宽，膈肌低平",
    "胸腔积液": "肋膈角变钝或消失，弧形液平面",
    "正常": "未见明确异常影像表现",
}

_FOREIGN_SOURCES = frozenset(
    {"multicare", "pubmed", "external", "radiopaedia", "openi", "huggingface"}
)


def chinese_char_count(text: str) -> int:
    return sum(1 for c in text if "\u4e00" <= c <= "\u9fff")


def is_primarily_chinese(text: str, min_chars: int = 6) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    cn = chinese_char_count(text)
    if cn < min_chars:
        return False
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    return cn >= max(latin // 3, min_chars)


def is_foreign_source(sources: list | str | None) -> bool:
    if not sources:
        return False
    if isinstance(sources, str):
        sources = [sources]
    for s in sources:
        low = str(s).strip().lower()
        if any(tag in low for tag in _FOREIGN_SOURCES):
            return True
    return False


def strip_dataset_noise(text: str) -> str:
    if not text:
        return ""
    out = _LOCAL_DATASET_RE.sub("", text)
    out = _NOISE_RE.sub("", out)
    out = re.sub(r"[；;]{2,}", "；", out)
    return out.strip(" ；;")


def extract_chinese_clauses(text: str, max_parts: int = 3) -> str:
    text = strip_dataset_noise(text)
    parts = re.split(r"[；;]", text)
    seen: set[str] = set()
    picked: list[str] = []
    for part in parts:
        part = part.strip()
        if chinese_char_count(part) < 4:
            continue
        part = _ENGLISH_RUN_RE.sub("", part).strip(" ，,、.")
        if len(part) < 4 or part in seen:
            continue
        seen.add(part)
        picked.append(part)
        if len(picked) >= max_parts:
            break
    return "；".join(picked)


def get_chinese_features(disease: str) -> str:
    return _CHINESE_FEATURES.get(disease, "").strip()


def resolve_features_cn(disease: str, raw: str = "") -> str:
    builtin = get_chinese_features(disease)
    if builtin:
        return builtin
    cn = extract_chinese_clauses(raw)
    if cn:
        return cn
    if is_primarily_chinese(raw):
        return strip_dataset_noise(raw)
    return "暂无中文影像特征描述"


def _dedupe_english_segment(text: str, max_len: int = 280) -> str:
    text = strip_dataset_noise(text)
    parts = re.split(r"[；;]", text)
    for part in parts:
        part = part.strip()
        if not part or is_primarily_chinese(part):
            continue
        if sum(1 for c in part if c.isascii() and c.isalpha()) >= 12:
            return part[:max_len]
    return text[:max_len]


def glossary_translate(text: str) -> str:
    if not text:
        return ""
    out = text
    for en, zh in _GLOSSARY:
        out = re.sub(re.escape(en), zh, out, flags=re.IGNORECASE)
    out = _ENGLISH_RUN_RE.sub("", out)
    out = re.sub(r"\s+", " ", out).strip(" .，,；;")
    return out


def summarize_description_cn(text: str, disease: str, exam_type: str = "") -> str:
    """将英文影像描述归纳为中文摘要。"""
    text = strip_dataset_noise((text or "").strip())
    if not text:
        builtin = get_chinese_features(disease)
        return builtin or "影像所见待补充"

    if is_primarily_chinese(text):
        cn = extract_chinese_clauses(text)
        return cn or text

    translated = glossary_translate(text)
    builtin = get_chinese_features(disease)
    if chinese_char_count(translated) >= 8:
        if builtin and builtin not in translated:
            return f"{builtin}。{translated}"
        return translated

    if builtin:
        exam_hint = f"{exam_type}检查" if exam_type else "影像检查"
        return f"{exam_hint}可见与{disease}相符的表现：{builtin}"

    return translated or f"影像所见与{disease}相关，建议结合临床进一步评估"


def format_reference_text(
    text: str,
    disease: str,
    exam_type: str = "",
    sources: list | str | None = None,
) -> str:
    """
    知识库典型描述/参考：
    - 中文来源：仅中文
    - 国外来源：中文（英文原文）
    """
    text = (text or "").strip()
    if not text:
        return ""

    if is_primarily_chinese(text) and not is_foreign_source(sources):
        return extract_chinese_clauses(text) or strip_dataset_noise(text)

    if is_primarily_chinese(text):
        cn = extract_chinese_clauses(text) or strip_dataset_noise(text)
        en = _dedupe_english_segment(text)
        if en and not is_primarily_chinese(en) and cn != en:
            return f"{cn}（{en}）"
        return cn

    cn = summarize_description_cn(text, disease, exam_type)
    en = _dedupe_english_segment(text)
    if en and cn:
        return f"{cn}（{en}）"
    return cn or en


def _purge_english_residual(text: str) -> str:
    """典型案例描述最终清理：去除残留英文与符号。"""
    if not text:
        return text
    out = text
    out = re.sub(r"\bMRI\b", "磁共振", out, flags=re.IGNORECASE)
    out = re.sub(r"\bCT\b", "CT", out, flags=re.IGNORECASE)
    out = re.sub(r"\bX-ray\b", "X线", out, flags=re.IGNORECASE)
    out = re.sub(r"\bRI\b", "阻力指数", out)
    out = re.sub(r"[A-Za-z]+", "", out)
    out = re.sub(r"[\>\<\=\#\@\(\)\[\]]+", "", out)
    out = re.sub(r"\d+\s*/\s*\d+", "", out)
    out = re.sub(r"\s+", "", out)
    out = re.sub(r"[，,；;：:]+", "，", out)
    out = re.sub(r"，{2,}", "，", out).strip("，。 ")
    if out and out[-1] not in "。！？":
        out += "。"
    return out


def localize_case_description(
    description: str,
    diagnosis: str,
    exam_type: str = "",
    source: str = "",
) -> str:
    """典型案例库描述：统一为中文，不保留英文。"""
    text = (description or "").strip()
    if not text:
        return get_chinese_features(diagnosis) or "影像描述待补充"

    if is_primarily_chinese(text):
        cn = extract_chinese_clauses(text, max_parts=5)
        return _purge_english_residual(cn or strip_dataset_noise(text))

    return _purge_english_residual(summarize_description_cn(text, diagnosis, exam_type))


def localize_disease_info(disease: str, info: dict) -> dict:
    """返回展示/推理用的中文化知识条目。"""
    out = dict(info)
    sources = info.get("sources") or []
    exam_types = info.get("exam_types") or []
    exam_type = exam_types[0] if exam_types else ""

    out["features"] = resolve_features_cn(disease, info.get("features") or "")

    criteria = info.get("diagnostic_criteria")
    if criteria:
        if is_primarily_chinese(str(criteria)):
            out["diagnostic_criteria"] = strip_dataset_noise(str(criteria))
        else:
            out["diagnostic_criteria"] = format_reference_text(
                str(criteria), disease, exam_type, sources
            )

    examples = info.get("example_descriptions") or []
    if examples:
        localized: list[str] = []
        seen: set[str] = set()
        for item in examples:
            line = format_reference_text(str(item), disease, exam_type, sources)
            if line and line not in seen:
                seen.add(line)
                localized.append(line)
        out["example_descriptions"] = localized[:8]

    return out
