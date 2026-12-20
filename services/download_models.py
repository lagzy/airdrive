"""Download local speech-to-text weights for AirDrive's loopback services.

Run with the services venv:
    python download_models.py --model parakeet --models-dir ~/airdrive-services/models

Engines (default: parakeet):
    parakeet  NVIDIA Parakeet TDT 0.6B v2 int8, ~631 MB (fast, light)
    cohere    Cohere Transcribe 2.0 full int8, ~2.1 GB (most accurate)
    gigaam    GigaAM-v4 RNN-T e2e int8, ~244 MB (Russian + English)
    mimo      Cloud model via OpenCode Go — no local weights
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODELS = {
    "cohere": {
        "repo": "sakurasui/cohere-transcribe-2.0-sherpa-onnx-int8",
        "target": "cohere-transcribe-2.0-int8",
        "marker": "encoder.onnx.data",
        "allow_patterns": None,
        "size": "~2.1 GB",
    },
    "parakeet": {
        "repo": "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "target": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "marker": "encoder.int8.onnx",
        "allow_patterns": ["*.int8.onnx", "tokens.txt", "README.md"],
        "size": "~631 MB",
    },
    "gigaam": {
        "repo": "ai-babai/gigaam-v4-onnx",
        "target": "gigaam-v4-rnnt-int8",
        "marker": "rnnt/manifest.json",
        "allow_patterns": ["rnnt/*"],
        "size": "~244 MB",
    },
}


def is_present(model: str, models_dir: Path) -> bool:
    spec = MODELS[model]
    return (models_dir / spec["target"] / spec["marker"]).is_file()


def download(model: str, models_dir: Path) -> int:
    if model == "mimo":
        print("MiMo STT is cloud-backed through the loopback proxy; no local weights needed.")
        return 0
    if model not in MODELS:
        print(f"Unknown model {model!r}", file=sys.stderr)
        return 2
    spec = MODELS[model]
    target = models_dir / spec["target"]
    if is_present(model, models_dir):
        print(f"{model}: already present at {target}")
        return 0
    print(f"{model}: downloading {spec['repo']} ({spec['size']}) -> {target}")
    from huggingface_hub import snapshot_download

    kwargs = {
        "repo_id": spec["repo"],
        "local_dir": str(target),
    }
    if spec["allow_patterns"]:
        kwargs["allow_patterns"] = spec["allow_patterns"]
    snapshot_download(**kwargs)
    if not is_present(model, models_dir):
        print(
            f"{model}: download finished but {spec['marker']} is missing under {target}",
            file=sys.stderr,
        )
        return 1
    print(f"{model}: ready at {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="parakeet", choices=[*MODELS, "mimo"])
    parser.add_argument(
        "--models-dir",
        default=str(Path.home() / "airdrive-services" / "models"),
        help="destination models directory (default: ~/airdrive-services/models)",
    )
    args = parser.parse_args(argv)
    models_dir = Path(args.models_dir).expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    return download(args.model, models_dir)


if __name__ == "__main__":
    raise SystemExit(main())
