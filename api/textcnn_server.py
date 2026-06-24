import json
import pickle
from pathlib import Path

import jieba
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.image_infer import predict_image

from knowledge.exam_config import get_disease_classes
from models.textcnn import TextCNN
from nlp.text_preprocess import detect_language, extract_keywords, extract_lesion_info, remove_stopwords, tokenize

ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = ROOT / "models" / "vocab.pkl"
WEIGHTS_PATH = ROOT / "models" / "textcnn_weights.pth"

app = FastAPI(title="医学影像辅助诊断API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_models: dict[str, TextCNN] = {}
_vocabs: dict[str, dict] = {}
_global_vocab: dict[str, int] = {}


def _load_vocab(exam_type: str) -> dict[str, int]:
    if exam_type in _vocabs:
        return _vocabs[exam_type]
    if VOCAB_PATH.exists():
        with open(VOCAB_PATH, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and exam_type in data:
            _vocabs[exam_type] = data[exam_type]
            return _vocabs[exam_type]
        if isinstance(data, dict) and "token2id" in data:
            _global_vocab.update(data["token2id"])
            return _global_vocab
    return _global_vocab


def _get_model(exam_type: str) -> TextCNN:
    if exam_type not in _models:
        classes = get_disease_classes(exam_type)
        model = TextCNN(num_classes=len(classes))
        weight_file = ROOT / "models" / f"textcnn_{exam_type}.pth"
        path = weight_file if weight_file.exists() else WEIGHTS_PATH
        if path.exists():
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
            except Exception:
                pass
        model.eval()
        _models[exam_type] = model
    return _models[exam_type]


def text_to_sequence(text: str, vocab: dict[str, int], max_len: int = 200) -> torch.Tensor:
    lang = detect_language(text)
    tokens = remove_stopwords(tokenize(text, lang))
    if not vocab:
        vocab = {w: i + 1 for i, w in enumerate(set(tokens))}
    seq = [vocab.get(w, 0) for w in tokens[:max_len]]
    seq += [0] * (max_len - len(seq))
    return torch.tensor(seq[:max_len]).unsqueeze(0)


class DiagnosisRequest(BaseModel):
    description: str
    exam_type: str = "胸部CT"


class DiagnosisResponse(BaseModel):
    disease_probs: dict
    top_prediction: str
    confidence: float
    exam_type: str
    language: str
    keywords: list[str]
    lesion_info: dict
    differential: list[str]
    preprocess_tokens: list[str]
    mode: str = "text"
    analysis_ok: bool = True
    refined_diagnosis: str = ""
    coarse_prediction: str = ""
    coarse_confidence: float = 0.0
    imaging_findings: list[str] = []
    clinical_reasoning: str = ""
    coarse_probs: dict = {}
    analysis_steps: list = []
    analysis_passes: int = 0
    analysis_duration_sec: float = 0.0
    knowledge_support: dict = {}
    similar_cases: list = []


@app.post("/diagnose", response_model=DiagnosisResponse)
async def diagnose(request: DiagnosisRequest):
    try:
        exam_type = request.exam_type or "胸部CT"
        classes = get_disease_classes(exam_type)
        prep = {
            "language": detect_language(request.description),
            "keywords": extract_keywords(request.description),
            "lesion_info": extract_lesion_info(request.description),
        }
        tokens = remove_stopwords(tokenize(request.description, prep["language"]))

        vocab = _load_vocab(exam_type)
        model = _get_model(exam_type)
        input_ids = text_to_sequence(request.description, vocab)

        with torch.no_grad():
            outputs = model(input_ids)
            probs = F.softmax(outputs, dim=1).squeeze().numpy()

        n = min(len(classes), len(probs))
        prob_dict = {classes[i]: float(probs[i]) for i in range(n)}
        top_idx = int(probs[:n].argmax())

        from knowledge.knowledge_base import get_differential_list

        return DiagnosisResponse(
            disease_probs=prob_dict,
            top_prediction=classes[top_idx],
            confidence=float(probs[top_idx]),
            exam_type=exam_type,
            language=prep["language"],
            keywords=prep["keywords"],
            lesion_info=prep["lesion_info"],
            differential=get_differential_list(classes[top_idx]),
            preprocess_tokens=tokens[:30],
            mode="text",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/diagnose_image", response_model=DiagnosisResponse)
async def diagnose_image(
    file: UploadFile = File(...),
    exam_type: str = Form("胸部CT"),
    exam_body_part: str = Form(""),
    description: str = Form(""),
):
    try:
        from api.image_infer import ANALYSIS_FAILED, failed_result
        from knowledge.knowledge_base import get_differential_list

        raw = await file.read()
        if not raw:
            result = failed_result(exam_type, exam_body_part)
        else:
            result = predict_image(
                raw,
                exam_type=exam_type or None,
                exam_body_part=exam_body_part or "",
                description=description or "",
            )
            if not result:
                raise HTTPException(status_code=503, detail="图像模型未训练，请先运行 train.bat")

        top = result["top_prediction"]
        analysis_ok = result.get("analysis_ok", top != ANALYSIS_FAILED)

        differential = result.get("differential") or (
            get_differential_list(top) if analysis_ok else []
        )
        return DiagnosisResponse(
            disease_probs=result["disease_probs"],
            top_prediction=top,
            confidence=result["confidence"],
            exam_type=result["exam_type"],
            language="zh",
            keywords=result.get("keywords", []),
            lesion_info=result.get("lesion_info", {}),
            differential=differential,
            preprocess_tokens=[],
            mode=result.get("mode", "image"),
            analysis_ok=analysis_ok,
            refined_diagnosis=result.get("refined_diagnosis", top),
            coarse_prediction=result.get("coarse_prediction", top),
            coarse_confidence=result.get("coarse_confidence", result["confidence"]),
            imaging_findings=result.get("imaging_findings", []),
            clinical_reasoning=result.get("clinical_reasoning", ""),
            coarse_probs=result.get("coarse_probs", {}),
            analysis_steps=result.get("analysis_steps", []),
            analysis_passes=result.get("analysis_passes", 0),
            analysis_duration_sec=result.get("analysis_duration_sec", 0.0),
            knowledge_support=result.get("knowledge_support", {}),
            similar_cases=result.get("similar_cases", []),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/health")
async def health_check():
    from api.image_infer import MODEL_PATH as IMG_MODEL

    return {
        "status": "healthy",
        "text_model": WEIGHTS_PATH.exists(),
        "image_model": IMG_MODEL.exists(),
        "vocab_loaded": VOCAB_PATH.exists(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
