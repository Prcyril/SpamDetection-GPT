from flask import Blueprint, request, jsonify
from flask_cors import CORS

from models import predict, UnknownModel              # 모델 레이어
from reports import create_summary, LLMError          # LLM 보고서 레이어

bp = Blueprint("ml_api", __name__)

# ------------------------------------------------------------------ #

@bp.post("/ping")
def check_connection():
    return jsonify("hello world")


@bp.post("/predict/<string:model_name>")
def predict_route(model_name: str):

    data = request.get_json(silent=True) or {}
    text = data.get("content") or data.get("text")

    if not text:
        return {"error": "content field required"}, 400

    # ① 모델 추론 --------------------------------------------------- #
    # debug
    print(model_name)

    try:
        pred = predict(model_name, text, explain=True)
    except UnknownModel:
        return {"error": f"unknown model '{model_name}'"}, 404
    except Exception as exc:
        return {"error": str(exc)}, 500

    # ② LLM 보고서 -------------------------------------------------- #
    try:
        summary = create_summary(text, pred, model_name)
    except LLMError as exc:
        summary = None
        pred["llm_error"] = str(exc)

    # ③ 응답 -------------------------------------------------------- #
    result = {**pred, "report": summary}

    print(result)

    return jsonify(result)
