import base64
import io
import json
import os
import sys
from functools import lru_cache

from PIL import Image
from transformers import pipeline


MODEL_ID = os.environ.get("HF_MODEL_ID", "dima806/deepfake_vs_real_image_detection")
MAX_FRAMES = max(1, min(16, int(os.environ.get("MODEL_VIDEO_FRAME_COUNT", "12"))))
AI_LABEL_HINTS = (
    "fake",
    "deepfake",
    "ai",
    "generated",
    "synthetic",
    "manipulated",
    "computer-generated"
)
REAL_LABEL_HINTS = (
    "real",
    "authentic",
    "natural",
    "human",
    "genuine",
    "original"
)


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        emit_error("No input payload provided")
        return

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        emit_error("Invalid JSON input")
        return

    sample_frames = normalize_samples(payload)
    if not sample_frames:
        emit_error("Payload must include sample or sampleFrames as data:image/* URLs")
        return

    model_id = payload.get("modelId") or MODEL_ID

    try:
        classifier = get_classifier(model_id)

        frame_scores: list[float] = []
        top_label = ""
        top_score = 0.0

        for frame in sample_frames:
            image = decode_data_url(frame)
            predictions = classifier(image, top_k=5)
            ai_score, label, score = compute_ai_score(predictions)
            frame_scores.append(ai_score)

            if score >= top_score:
                top_score = score
                top_label = label

        ai_score = aggregate_frame_scores(frame_scores)

        print(
            json.dumps(
                {
                    "ok": True,
                    "model_id": model_id,
                    "ai_score": ai_score,
                    "top_label": top_label,
                    "top_score": top_score,
                    "frame_scores": frame_scores,
                    "frame_count": len(frame_scores),
                }
            )
        )
    except Exception as exc:
        emit_error(str(exc))


def decode_data_url(data_url: str) -> Image.Image:
    comma_index = data_url.find(",")
    if comma_index == -1:
        raise ValueError("Malformed data URL")

    encoded = data_url[comma_index + 1 :]
    binary = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(binary)).convert("RGB")
    return image


def normalize_samples(payload: dict) -> list[str]:
    frames: list[str] = []

    sample = payload.get("sample")
    if isinstance(sample, str) and sample.startswith("data:image/"):
        frames.append(sample)

    sample_frames = payload.get("sampleFrames")
    if isinstance(sample_frames, list):
        for item in sample_frames:
            if not isinstance(item, str) or not item.startswith("data:image/"):
                continue

            if item not in frames:
                frames.append(item)

            if len(frames) >= MAX_FRAMES:
                break

    return frames[:MAX_FRAMES]


@lru_cache(maxsize=4)
def get_classifier(model_id: str):
    return pipeline("image-classification", model=model_id)


def compute_ai_score(predictions: list[dict]) -> tuple[float, str, float]:
    if not predictions:
        return 0.0, "", 0.0

    ai_confidence = 0.0
    real_confidence = 0.0

    top = predictions[0]
    top_label = str(top.get("label", ""))
    top_score = float(top.get("score", 0.0))

    for entry in predictions:
        label = str(entry.get("label", "")).lower()
        score = float(entry.get("score", 0.0))

        if any(token in label for token in AI_LABEL_HINTS):
            ai_confidence = max(ai_confidence, score)

        if any(token in label for token in REAL_LABEL_HINTS):
            real_confidence = max(real_confidence, score)

    if ai_confidence > 0 and real_confidence > 0:
        ai_score = ai_confidence / (ai_confidence + real_confidence)
    elif ai_confidence > 0:
        ai_score = ai_confidence
    elif real_confidence > 0:
        ai_score = 1.0 - real_confidence
    else:
        top_label_lower = top_label.lower()
        if any(token in top_label_lower for token in REAL_LABEL_HINTS):
            ai_score = 1.0 - top_score
        else:
            ai_score = top_score

    return clamp01(ai_score), top_label, clamp01(top_score)


def aggregate_frame_scores(scores: list[float]) -> float:
    if not scores:
        return 0.0

    avg_score = sum(scores) / len(scores)
    peak_score = max(scores)
    # Blend average confidence with peak signal to catch short manipulated segments.
    blended = 0.65 * avg_score + 0.35 * peak_score
    return clamp01(blended)


def clamp01(value: float) -> float:
    if value < 0:
        return 0.0
    if value > 1:
        return 1.0
    return float(value)


def emit_error(message: str) -> None:
    print(json.dumps({"ok": False, "error": message}))


if __name__ == "__main__":
    main()
