"""Download local speech-to-text weights for AirDrive's loopback services.

Run with the services venv:
    python download_models.py --model parakeet --models-dir ~/airdrive-services/models

Engines (default: parakeet):
    parakeet  NVIDIA Parakeet TDT 0.6B v2 int8, ~631 MB (fast, light)
    cohere    Cohere Transcribe 2.0 full int8, ~2.1 GB (most accurate)
    gigaam    GigaAM-v4 RNN-T e2e int8, ~244 MB (Russian + English)
    mimo      Cloud model via OpenCode Go — no local weights

Downloads land in a staging directory first, are checked against the Hugging
Face file sizes and LFS SHA-256 digests when the Hub metadata is available,
get a completion manifest, and are then promoted into place atomically.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import uuid
from pathlib import Path

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
HASH_CHUNK = 1 << 20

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


def _allowed(rel: str, patterns) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(rel, pattern) for pattern in patterns)


def _ignored(rel: str) -> bool:
    if rel == MANIFEST_NAME:
        return True
    parts = rel.split("/")
    return any(part.startswith(".") for part in parts if part)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _clean_sha(value) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    if len(text) == 64 and all(ch in "0123456789abcdef" for ch in text):
        return text
    return ""


def _manifest_valid(target: Path, spec: dict, model: str) -> bool:
    path = target / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("marker") != spec["marker"]:
        return False
    if data.get("model") not in (None, model):
        return False
    if data.get("target") not in (None, spec["target"]):
        return False
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        return False
    root = target.resolve()
    for rel, meta in files.items():
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            return False
        candidate = target / rel
        try:
            resolved = candidate.resolve()
        except OSError:
            return False
        if root != resolved and root not in resolved.parents:
            return False
        if not candidate.is_file():
            return False
        if isinstance(meta, dict):
            size = meta.get("size")
            if isinstance(size, int) and size >= 0 and candidate.stat().st_size != size:
                return False
    return True


def is_present(model: str, models_dir: Path) -> bool:
    spec = MODELS.get(model)
    if spec is None:
        return False
    target = Path(models_dir) / spec["target"]
    if not (target / spec["marker"]).is_file():
        return False
    manifest = target / MANIFEST_NAME
    if manifest.exists():
        return _manifest_valid(target, spec, model)
    return True  # legacy install from before completion manifests


def _remote_files(repo: str) -> dict[str, dict] | None:
    """Hugging Face file metadata (size + LFS SHA-256) when reachable."""
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "airdrive-download-models/1.0"})
        with urllib.request.urlopen(request, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    siblings = data.get("siblings") if isinstance(data, dict) else None
    if not isinstance(siblings, list):
        return None
    out: dict[str, dict] = {}
    for entry in siblings:
        if not isinstance(entry, dict):
            continue
        name = entry.get("rfilename")
        if not isinstance(name, str) or not name:
            continue
        lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
        size = entry.get("size", lfs.get("size"))
        sha = _clean_sha(
            lfs.get("sha256") or entry.get("sha256")
            or lfs.get("oid") or entry.get("blobId"))
        out[name] = {
            "size": size if isinstance(size, int) and size >= 0 else None,
            "sha256": sha,
        }
    return out


def _download_snapshot(spec: dict, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    kwargs = {"repo_id": spec["repo"], "local_dir": str(dest)}
    if spec["allow_patterns"]:
        kwargs["allow_patterns"] = spec["allow_patterns"]
    snapshot_download(**kwargs)


def _verify_and_manifest(model: str, spec: dict, staging: Path,
                         remote: dict[str, dict] | None) -> dict:
    marker = staging / spec["marker"]
    if not marker.is_file():
        raise RuntimeError(f"{spec['marker']} is missing from the download")
    patterns = spec.get("allow_patterns")
    local_files: dict[str, Path] = {}
    for path in staging.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(staging).as_posix()
        if _ignored(rel) or not _allowed(rel, patterns):
            continue
        local_files[rel] = path

    files_meta: dict[str, dict] = {}
    if remote:
        expected = {
            rel: meta for rel, meta in remote.items()
            if not _ignored(rel) and _allowed(rel, patterns)
        }
        for rel, meta in expected.items():
            path = local_files.get(rel)
            if path is None or not path.is_file():
                raise RuntimeError(f"downloaded file missing: {rel}")
            size = path.stat().st_size
            want_size = meta.get("size")
            if isinstance(want_size, int) and size != want_size:
                raise RuntimeError(
                    f"size mismatch for {rel}: expected {want_size}, got {size}")
            want_sha = meta.get("sha256") or ""
            got_sha = _sha256_file(path)
            if want_sha and got_sha != want_sha:
                raise RuntimeError(f"sha256 mismatch for {rel}")
            files_meta[rel] = {"size": size, "sha256": got_sha}
    for rel in sorted(local_files):
        if rel in files_meta:
            continue
        path = local_files[rel]
        files_meta[rel] = {
            "size": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    marker_rel = Path(spec["marker"]).as_posix()
    if marker_rel not in files_meta:
        files_meta[marker_rel] = {
            "size": marker.stat().st_size,
            "sha256": _sha256_file(marker),
        }
    if not files_meta:
        raise RuntimeError("no model files were downloaded")
    return {
        "version": MANIFEST_VERSION,
        "model": model,
        "repo": spec["repo"],
        "target": spec["target"],
        "marker": spec["marker"],
        "files": files_meta,
    }


def _promote(staging: Path, target: Path) -> None:
    backup = None
    if target.exists():
        backup = target.with_name(f".{target.name}.old-{uuid.uuid4().hex[:8]}")
        os.replace(target, backup)
    try:
        os.replace(staging, target)
    except Exception:
        if backup is not None and not target.exists():
            try:
                os.replace(backup, target)
            except OSError:
                pass
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def download(model: str, models_dir: Path) -> int:
    if model == "mimo":
        print("MiMo STT is cloud-backed through the loopback proxy; no local weights needed.")
        return 0
    if model not in MODELS:
        print(f"Unknown model {model!r}", file=sys.stderr)
        return 2
    spec = MODELS[model]
    models_dir = Path(models_dir)
    target = models_dir / spec["target"]
    if is_present(model, models_dir):
        print(f"{model}: already present at {target}")
        return 0
    staging = models_dir / (
        f".{spec['target']}.staging-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    print(f"{model}: downloading {spec['repo']} ({spec['size']}) -> {target}")
    try:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=False)
        _download_snapshot(spec, staging)
        remote = _remote_files(spec["repo"])
        manifest = _verify_and_manifest(model, spec, staging, remote)
        (staging / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _promote(staging, target)
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"{model}: download failed: {exc}", file=sys.stderr)
        return 1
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
