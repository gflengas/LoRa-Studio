import base64
import fcntl
import io
import json
import logging
import os
from pathlib import Path
import tempfile
from threading import Thread
from uuid import uuid4

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError
from src.config import CAPTION_MODEL, CAPTIONING_DIR, LLAMACPP_URL, PROJECT_ROOT
from src.services.caption_prompts import description_prompt
from src.services.gpu_resources import reserve_gpu, finish_gpu, mark_gpu_running

CAPTION_MAX_IMAGE_EDGE = 1024


class CaptioningUnavailable(RuntimeError):
    pass


class CaptioningBusy(RuntimeError):
    pass


def check_captioning_engine():
    try:
        response = httpx.get(f"{LLAMACPP_URL}/health", timeout=5)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise CaptioningUnavailable("The captioning model is loading or unavailable. Wait for llama.cpp to be ready and retry.") from exc
    except httpx.RequestError as exc:
        raise CaptioningUnavailable("Cannot reach llama.cpp. Start the captioning container and retry.") from exc


def dataset_images(dataset_path):
    source = Path(dataset_path).expanduser()
    if not source.is_absolute() or not source.is_dir():
        raise ValueError("Select an existing absolute dataset folder path.")
    source = source.resolve()
    if source == Path(source.anchor) or PROJECT_ROOT.is_relative_to(source):
        raise ValueError("Choose the specific image dataset folder, not the filesystem or project root.")
    images, captions, entries, total_bytes = [], set(), 0, 0
    for directory, folders, filenames in os.walk(source, followlinks=False):
        folders[:] = sorted(name for name in folders if not name.startswith(".") and not (Path(directory) / name).is_symlink())
        entries += len(folders) + len(filenames)
        if entries > 5000:
            raise ValueError("Dataset folder exceeds 5,000 entries.")
        for name in sorted(filenames):
            path = Path(directory) / name
            if name.startswith(".") or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            caption = path.with_suffix(".txt")
            if path.is_symlink() or caption.is_symlink() or not path.is_file():
                raise ValueError("Dataset images and captions must be regular files, not symbolic links.")
            if caption.exists() and not caption.is_file():
                raise ValueError(f"Caption path is not a file: {caption.name}")
            if caption in captions:
                raise ValueError(f"Multiple images share the caption {caption.name}. Give them different filenames.")
            captions.add(caption)
            size = path.stat().st_size
            total_bytes += size
            if size > 50 * 1024**2 or len(images) >= 500 or total_bytes > 2 * 1024**3:
                raise ValueError("Dataset exceeds 500 images, 2 GB total, or 50 MB per image.")
            images.append(path)
    if not images:
        raise ValueError("Dataset folder contains no JPG, PNG or WebP images.")
    return source, images


def encode_image_for_captioning(image_path):
    """Validate, EXIF-orient, and downscale large photos before sending to llama.cpp."""
    try:
        with Image.open(image_path) as image:
            if min(image.size) < 256 or image.width * image.height > 55_000_000:
                raise ValueError("Images must be at least 256px per side and at most 55 megapixels.")
            mime = Image.MIME[image.format]
            image.verify()
        with Image.open(image_path) as image:
            orientation = image.getexif().get(274, 1)
            if orientation == 1 and max(image.size) <= CAPTION_MAX_IMAGE_EDGE:
                return mime, base64.b64encode(image_path.read_bytes()).decode("ascii")
            prepared = ImageOps.exif_transpose(image)
            if max(prepared.size) > CAPTION_MAX_IMAGE_EDGE:
                prepared.thumbnail((CAPTION_MAX_IMAGE_EDGE, CAPTION_MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            if prepared.mode != "RGB":
                prepared = prepared.convert("RGB")
            buffer = io.BytesIO()
            prepared.save(buffer, format="JPEG", quality=90, optimize=True)
            return "image/jpeg", base64.b64encode(buffer.getvalue()).decode("ascii")
    except (UnidentifiedImageError, Image.DecompressionBombError, KeyError) as exc:
        raise ValueError(f"Invalid image: {image_path.name}") from exc


def generate_description(image_path, token, subject_type, infos, client=None):
    mime, encoded = encode_image_for_captioning(image_path)
    post = client.post if client is not None else httpx.post
    response = post(f"{LLAMACPP_URL}/v1/chat/completions", timeout=300, json={
        "model": CAPTION_MODEL,
        # Keep the static instruction prompt in the system prefix so llama.cpp reuses its KV cache.
        "messages": [
            {"role": "system", "content": description_prompt(token, subject_type, infos)},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": "high"}},
                {"type": "text", "text": "Describe this image."},
            ]},
        ],
        "temperature": 0.01, "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    response.raise_for_status()
    choice = response.json()["choices"][0]
    caption = " ".join((choice["message"].get("content") or "").split())
    if choice.get("finish_reason") != "stop" or not caption or len(caption.encode("utf-8")) > 16000:
        raise ValueError(f"The model returned an empty, incomplete or oversized caption for {image_path.name}. Retry this image.")
    return caption


def write_job(job):
    path = CAPTIONING_DIR / f"{job['captioningId']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_job(job_id):
    return json.loads((CAPTIONING_DIR / f"{job_id}.json").read_text())


def save_caption(path, caption, overwrite):
    # Publish only a complete caption; a failed request never damages an existing one.
    if path.is_symlink():
        raise ValueError("Caption files must not be symbolic links.")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".caption-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(caption + "\n")
    try:
        if overwrite:
            temporary.replace(path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def run_captioning(job, images, lock, gpu):
    cancelled = CAPTIONING_DIR / f"{job['captioningId']}.cancel"
    try:
        job["status"] = "running"
        write_job(job)
        with httpx.Client(timeout=300) as client:
            for path in images:
                if cancelled.exists():
                    job["status"] = "cancelled"
                    break
                job["currentFile"] = str(path.relative_to(job["datasetPath"]))
                write_job(job)
                sidecar = path.with_suffix(".txt")
                if sidecar.is_symlink():
                    raise ValueError("Caption files must not be symbolic links.")
                if sidecar.exists() and not job["overwrite"]:
                    job["skipped"] += 1
                else:
                    info = job["modelInfo"]
                    caption = generate_description(path, info["name"], info["type"], info["characteristics"], client=client)
                    if cancelled.exists():
                        job["status"] = "cancelled"
                        break
                    saved = save_caption(sidecar, caption, job["overwrite"])
                    job["generated" if saved else "skipped"] += 1
                job["processed"] += 1
                write_job(job)
            else:
                job["status"] = "completed"
    except httpx.RequestError:
        job.update(status="failed", message="llama.cpp disconnected or timed out. Captions already saved are kept; start the container and retry.")
    except httpx.HTTPStatusError:
        job.update(status="failed", message="llama.cpp rejected the image request. Check its logs and retry. Captions already saved are kept.")
    except (OSError, ValueError) as exc:
        job.update(status="failed", message=str(exc))
    except Exception:
        logging.exception("Local captioning job failed")
        job.update(status="failed", message="Could not generate captions. Check the backend and llama.cpp logs.")
    finally:
        try:
            write_job(job)
        finally:
            try:
                finish_gpu(gpu)
            finally:
                cancelled.unlink(missing_ok=True)
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()


def start_captioning(req):
    CAPTIONING_DIR.mkdir(parents=True, exist_ok=True)
    lock = (CAPTIONING_DIR / ".lock").open("a")
    gpu = None
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CaptioningBusy("A captioning job is already running. Wait for it or cancel it first.") from exc
        source, images = dataset_images(req.datasetPath)
        gpu = reserve_gpu("captioning")
        check_captioning_engine()
        job = {"captioningId": str(uuid4()), "status": "queued", "datasetPath": str(source),
               "modelInfo": req.modelInfo.model_dump(), "overwrite": req.overwrite,
               "total": len(images), "processed": 0, "generated": 0, "skipped": 0, "currentFile": ""}
        write_job(job)
        (CAPTIONING_DIR / ".active").write_text(job["captioningId"])
        mark_gpu_running(gpu, job["captioningId"])
        Thread(target=run_captioning, args=(job.copy(), images, lock, gpu), daemon=True).start()
        return job
    except Exception:
        if gpu is not None:
            finish_gpu(gpu)
        lock.close()
        raise


def get_captioning_status(job_id):
    job = read_job(job_id)
    if job["status"] in {"queued", "running"}:
        active = CAPTIONING_DIR / ".active"
        if active.exists() and active.read_text() != job_id:
            job = read_job(job_id)
            if job["status"] not in {"queued", "running"}:
                return job
            job.update(status="failed", message="Captioning was interrupted. Saved captions are kept; generate again to resume.")
            write_job(job)
            return job
        with (CAPTIONING_DIR / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return job
            job = read_job(job_id)
            if job["status"] not in {"queued", "running"}:
                return job
            job.update(status="failed", message="Captioning was interrupted by a backend restart. Saved captions are kept; generate again to resume.")
            write_job(job)
    return job


def cancel_captioning(job_id):
    job = get_captioning_status(job_id)
    if job["status"] in {"queued", "running"}:
        (CAPTIONING_DIR / f"{job_id}.cancel").touch()
    return job
