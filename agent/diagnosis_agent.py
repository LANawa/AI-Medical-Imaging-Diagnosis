import mimetypes
from pathlib import Path
from typing import Any

import requests

from knowledge.exam_config import get_disease_classes
from knowledge.knowledge_base import get_differential_list, get_treatment_principle, search_knowledge

API_BASE = "http://127.0.0.1:8000"
IMAGE_API = f"{API_BASE}/diagnose_image"
ANALYSIS_FAILED = "图片未正常分析"

TREATMENT_PLANS: dict[str, list[str]] = {
    "肺炎": [
        "建议：注意休息与保暖，多饮水，避免劳累；建议呼吸内科门诊就诊，由医生制定治疗方案。",
        "进一步建议：治疗后 1～2 周复查胸片或胸部 CT，评估吸收情况。",
    ],
    "肺结核": [
        "建议：尽快至感染科或呼吸内科就诊，完善痰检及传染学评估，规范隔离与全程治疗管理。",
        "进一步建议：治疗期间定期复查胸部影像及实验室指标，监测疗效与不良反应。",
    ],
    "肺部肿瘤": [
        "建议：尽快住院或肿瘤专科就诊，完善增强 CT、支气管镜或穿刺活检以明确病理及分期。",
        "进一步建议：根据病理与分期由多学科团队制定综合治疗方案，定期影像随访。",
    ],
    "间质性肺病": [
        "建议：呼吸内科专科随诊或住院评估，必要时氧疗与肺功能检查。",
        "进一步建议：定期复查胸部 HRCT 及肺功能，评估病情进展。",
    ],
    "脂肪肝": [
        "建议：控制饮食、减重、规律运动，戒酒，3～6 个月后复查腹部 B 超及肝功能。",
        "进一步建议：合并代谢异常者建议内分泌或消化内科联合管理。",
    ],
    "胆囊炎": [
        "建议：低脂饮食，急性腹痛加重时及时急诊或普外科就诊。",
        "进一步建议：复查腹部超声，评估胆囊结石、壁厚及周围渗出情况。",
    ],
    "肾结石": [
        "建议：每日足量饮水，适量运动，避免高草酸、高嘌呤饮食。",
        "进一步建议：泌尿外科随诊，根据结石大小及位置评估体外碎石或手术方案。",
    ],
    "肝囊肿": [
        "建议：单纯小囊肿一般定期超声随访即可。",
        "进一步建议：囊肿增大、有压迫症状或性质不明确时，肝胆外科进一步评估。",
    ],
    "脑梗死": [
        "建议：立即神经内科或急诊就诊，早期康复训练，控制血压、血糖、血脂等危险因素。",
        "进一步建议：急性期后定期复查头颅 MRI/CT 及血管评估，规范二级预防随访。",
    ],
    "脑出血": [
        "建议：立即急诊住院治疗，重症监护，严密监测血压与意识变化。",
        "进一步建议：病情稳定后神经康复评估，定期复查头颅影像。",
    ],
    "脑肿瘤": [
        "建议：神经外科住院评估，完善增强 MRI 及病理检查。",
        "进一步建议：术后或放疗后按专科方案定期影像与神经功能随访。",
    ],
    "脑萎缩": [
        "建议：神经内科随诊，完善认知功能评估与康复训练。",
        "进一步建议：定期复查头颅 MRI，关注认知与日常生活能力变化。",
    ],
    "骨折": [
        "建议：骨科就诊，复位固定与患肢制动，避免负重。",
        "进一步建议：按医嘱定期复查 X 线，评估骨折愈合与对位对线。",
    ],
    "压缩性骨折": [
        "建议：卧床休息及支具制动，骨科评估骨密度与脊柱稳定性。",
        "进一步建议：必要时评估椎体成形术（PVP/PKP）及骨质疏松专科随访。",
    ],
    "椎体溶骨性转移瘤": [
        "建议：肿瘤专科会诊，完善 MRI/CT、骨扫描及病理检查，评估原发灶与脊柱稳定性。",
        "进一步建议：多学科讨论制定综合治疗方案，定期影像随访评估转移灶变化。",
    ],
    "肺气肿": [
        "建议：戒烟，呼吸康复训练，预防呼吸道感染，呼吸内科定期随访。",
        "进一步建议：定期复查胸部影像及肺功能，评估气流受限程度。",
    ],
    "胸腔积液": [
        "建议：查明病因，中等量以上积液建议住院评估，必要时胸腔穿刺引流。",
        "进一步建议：引流后复查胸片或 CT，结合积液性质明确病因并专科随诊。",
    ],
    "正常": [
        "建议：未见明确异常征象，保持良好作息与锻炼，按体检周期随访。",
    ],
    ANALYSIS_FAILED: [
        f"建议：{ANALYSIS_FAILED}，请检查影像是否上传成功、图像模型是否已训练（train.bat），并重新分析。",
    ],
}


def _failed_result(exam_type: str, error: str) -> dict[str, Any]:
    classes = get_disease_classes(exam_type)
    return {
        "analysis_ok": False,
        "error": error,
        "top_prediction": ANALYSIS_FAILED,
        "confidence": 0.0,
        "disease_probs": {c: 0.0 for c in classes},
        "exam_type": exam_type,
        "mode": "image_failed",
        "keywords": [ANALYSIS_FAILED],
        "lesion_info": {
            "locations": [ANALYSIS_FAILED],
            "natures": [ANALYSIS_FAILED],
            "sizes": [ANALYSIS_FAILED],
            "count": ANALYSIS_FAILED,
        },
    }


def call_image_model(
    image_path: str,
    exam_type: str,
    exam_body_part: str = "",
) -> dict[str, Any]:
    path = Path(image_path)
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "application/octet-stream"
    with open(path, "rb") as img_f:
        response = requests.post(
            IMAGE_API,
            files={"file": (path.name, img_f, mime)},
            data={"exam_type": exam_type, "exam_body_part": exam_body_part},
            timeout=120,
        )
    if response.status_code == 503:
        return _failed_result(exam_type, "图像模型未训练，请先运行 train.bat")
    response.raise_for_status()
    data = response.json()
    data.setdefault("mode", "image")
    data.setdefault("analysis_ok", data.get("top_prediction") != ANALYSIS_FAILED)
    return data


def call_diagnosis(
    exam_type: str,
    image_path: str,
    exam_body_part: str = "",
) -> dict[str, Any]:
    """统一诊断入口：仅图像 ResNet 模型分析。"""
    exam_type = exam_type or "胸部CT"
    if not image_path or not Path(image_path).is_file():
        return _failed_result(exam_type, "请上传影像图片后再进行分析")
    try:
        return call_image_model(image_path, exam_type, exam_body_part)
    except Exception as e:
        return _failed_result(exam_type, str(e))


def generate_treatment_plan(disease: str, doctor_verified: str = "") -> str:
    confirmed = (doctor_verified or disease or ANALYSIS_FAILED).strip()
    lines = TREATMENT_PLANS.get(confirmed)
    if not lines:
        principle = get_treatment_principle(confirmed)
        lines = [f"建议：{principle}"]
    return "\n".join(lines)


def generate_diagnosis_suggestion(ai_result: dict, description: str = "") -> str:
    if not ai_result.get("analysis_ok", True):
        return generate_treatment_plan(ANALYSIS_FAILED)
    disease = ai_result.get("top_prediction", ANALYSIS_FAILED)
    for key in TREATMENT_PLANS:
        if key in disease:
            return generate_treatment_plan(key)
    return generate_treatment_plan(disease)


def format_differential_diagnosis(disease: str) -> str:
    diff = get_differential_list(disease)
    if not diff:
        return "无需特殊鉴别"
    lines = [f"需与 {d} 鉴别" for d in diff]
    return "\n".join(lines)


def run_diagnosis(patient_name: str, exam_type: str, image_path: str, exam_body_part: str = "") -> dict:
    ai_result = call_diagnosis(exam_type, image_path, exam_body_part)
    suggestion = generate_diagnosis_suggestion(ai_result)
    return {
        "patient_name": patient_name,
        "exam_type": exam_type,
        "ai_result": ai_result,
        "diagnosis_suggestion": suggestion,
        "report_ready": ai_result.get("analysis_ok", False),
    }
