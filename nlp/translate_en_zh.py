"""英文医学文本翻译为中文（离线词典 + 缓存，无需联网）"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from nlp.medical_en_zh_dict import LABEL_CLINICAL_ZH, PHRASE_MAP

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "multicare_translate_cache.json"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[a-zA-Z]{3,}")


def is_mostly_chinese(text: str) -> bool:
    if not text.strip():
        return False
    cjk = len(_CJK_RE.findall(text))
    alpha = sum(1 for c in text if c.isalpha())
    return cjk > 0 and cjk >= alpha * 0.35


class TranslateCache:
    def __init__(self, cache_path: Path = CACHE_PATH) -> None:
        self.path = cache_path
        self._data: dict[str, str] = {}
        if cache_path.exists():
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def _key(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> str | None:
        return self._data.get(self._key(text))

    def set(self, text: str, translated: str) -> None:
        self._data[self._key(text)] = translated

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False)


def _strip_leftover_english(text: str) -> str:
    text = _LATIN_RE.sub("", text)
    text = re.sub(r"[()[\]{}]", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。；]{2,}", "，", text)
    return text.strip("，。 ")


def _rule_translate(text: str) -> str:
    s = text.strip()
    s = re.sub(r"\s+", " ", s)

    for en, zh in sorted(PHRASE_MAP, key=lambda x: -len(x[0])):
        s = re.sub(re.escape(en), zh, s, flags=re.IGNORECASE)

    extra = (
        ("presented with", "出现"),
        ("chest pain", "胸痛"),
        ("abdominal pain", "腹痛"),
        ("approximately", "约"),
        ("months", "月"),
        ("years", "年"),
        ("patient", "患者"),
        ("admission", "入院"),
        ("hospital", "医院"),
        ("diagnosed with", "诊断为"),
        ("revealed", "显示"),
        ("demonstrates", "可见"),
        ("shows", "显示"),
        ("planes", "层面"),
        ("view", "视图"),
    )
    for en, zh in extra:
        s = re.sub(re.escape(en), zh, s, flags=re.IGNORECASE)

    s = s.replace(" .", "。").replace(". ", "。").replace(";", "；")
    s = s.replace(" ,", "，").replace(", ", "，")
    s = _strip_leftover_english(s)
    return s


def _latin_ratio(text: str) -> float:
    latin = len(_LATIN_RE.findall(text))
    cjk = len(_CJK_RE.findall(text))
    return latin / max(latin + cjk, 1)


def translate_en_to_zh(
    text: str,
    cache: TranslateCache | None = None,
    exam_type: str | None = None,
    label: str | None = None,
) -> str:
    text = str(text).strip()
    if not text:
        return text
    if is_mostly_chinese(text):
        return text

    cache = cache or TranslateCache()
    cache_key = f"{exam_type or ''}|{label or ''}|{text}"
    hit = cache.get(cache_key)
    if hit:
        return hit

    parts = re.split(r"\[Case\]\s*|病例描述：", text, maxsplit=1, flags=re.I)
    cap_zh = _rule_translate(parts[0])
    case_zh = _rule_translate(parts[1][:280]) if len(parts) > 1 else ""

    template = ""
    if exam_type and label:
        template = LABEL_CLINICAL_ZH.get(exam_type, {}).get(label, "")

    chunks = [c for c in [template, cap_zh, case_zh] if c]
    zh = "。".join(dict.fromkeys(chunks))
    if not zh.endswith(("。", "！", "？")):
        zh += "。"

    cache.set(cache_key, zh)
    return zh


def translate_batch(
    items: list[dict],
    show_progress: bool = True,
) -> list[str]:
    """
    items: [{"text_en": ..., "exam_type": ..., "label": ...}, ...]
    """
    cache = TranslateCache()
    total = len(items)
    if show_progress:
        print(f"  离线翻译 {total} 条（缓存 {len(cache._data)} 条）")

    out: list[str] = []
    for i, item in enumerate(items, 1):
        zh = translate_en_to_zh(
            item["text_en"],
            cache=cache,
            exam_type=item.get("exam_type"),
            label=item.get("label"),
        )
        out.append(zh)
        if show_progress and (i % 500 == 0 or i == total):
            print(f"  翻译进度 {i}/{total}")

    cache.save()
    return out
