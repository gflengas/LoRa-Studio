"""Download and verify Qwen4-35B-A3B GGUF, its BF16 n-gram table, and vision weights."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("model.json")
DESTINATION = ROOT / "models" / "captioning" / "qwen4-35b"


def download_model(model, item):
    filename, size, checksum = item["name"], item["size"], item["sha256"]
    destination = DESTINATION / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".gguf.part")
    source = destination if destination.exists() else partial
    if not destination.exists():
        print(f"Downloading {filename}", flush=True)
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "5", "--retry-delay", "3",
            "--continue-at", "-", "--output", str(partial),
            f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{filename}",
        ], check=True)
    if source.stat().st_size != size:
        raise ValueError(f"Size mismatch: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch: {source}. Move it aside before retrying.")
    if source != destination:
        source.replace(destination)
    print(f"Verified {filename}", flush=True)


def main():
    model = json.loads(MANIFEST.read_text())
    label = model.get("name", "Qwen4-35B-A3B")
    size = sum(item["size"] for item in model["files"]) / 1e9
    print(f"{label}: {size:.2f} GB. Interrupted downloads can be resumed.", flush=True)
    for item in model["files"]:
        download_model(model, item)


if __name__ == "__main__":
    main()
