import os
import sys

from transformers import pipeline


DEFAULT_MODEL = "dima806/deepfake_vs_real_image_detection"


def main() -> int:
    model_id = os.environ.get("HF_MODEL_ID", DEFAULT_MODEL)
    print(f"[model-preload] loading model: {model_id}")

    try:
        _ = pipeline("image-classification", model=model_id)
    except Exception as exc:
        print(f"[model-preload] failed: {exc}", file=sys.stderr)
        return 1

    print("[model-preload] model is cached and ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
