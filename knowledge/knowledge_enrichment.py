"""分析结果增强：融合医学知识库 + 典型案例库"""
from __future__ import annotations

from knowledge.case_retrieval import find_similar_cases
from knowledge.knowledge_base import get_disease_info, get_treatment_principle, search_knowledge
from knowledge.text_localize import localize_case_description


def enrich_analysis(
    ai_result: dict,
    description: str = "",
) -> dict:
    """在 ResNet + 临床推理结果上叠加知识库与相似案例。"""
    if not ai_result.get("analysis_ok", True):
        return ai_result

    disease = ai_result.get("refined_diagnosis") or ai_result.get("top_prediction", "")
    exam_type = ai_result.get("exam_type", "")
    keywords = ai_result.get("keywords") or []

    info = get_disease_info(disease)
    knowledge_text = search_knowledge(disease)
    similar = find_similar_cases(
        exam_type=exam_type,
        disease=disease,
        description=description,
        keywords=keywords,
        limit=3,
    )

    findings = list(ai_result.get("imaging_findings") or [])
    criteria = info.get("diagnostic_criteria")
    if criteria and criteria not in findings:
        findings.append(f"诊断标准参考：{criteria}")

    examples = info.get("example_descriptions") or []
    if examples and not any("典型描述" in f for f in findings):
        findings.append(f"典型描述参考：{examples[0][:120]}")

    reasoning = ai_result.get("clinical_reasoning") or ""
    if similar:
        refs = "；".join(
            f"{c['diagnosis']}（{localize_case_description(c.get('description', ''), c.get('diagnosis', ''), c.get('exam_type', ''))[:60]}…）"
            for c in similar[:2]
        )
        reasoning = (reasoning + f" 参考相似案例：{refs}").strip()

    out = dict(ai_result)
    out["knowledge_support"] = {
        "disease": disease,
        "features": info.get("features", ""),
        "differential": info.get("differential", []),
        "treatment": get_treatment_principle(disease),
        "diagnostic_criteria": criteria or "",
        "summary": knowledge_text,
        "sources": info.get("sources", ["医学知识库"]),
    }
    out["similar_cases"] = similar
    out["imaging_findings"] = findings
    out["clinical_reasoning"] = reasoning
    return out
