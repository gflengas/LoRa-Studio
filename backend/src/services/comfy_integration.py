import json
import os
from pathlib import Path
import re
import secrets
import struct
import tempfile
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from uuid import UUID, uuid4

import httpx
from src.config import COMFYUI_URL, COMFYUI_OUTPUT, MODELS_DIR, INFERENCE_OUTPUT, TRAINING_DIR
from src.services.comfy_workflows import MODEL_PROFILES, create_workflow
from src.services.gpu_resources import gpu_operation, watch_gpu


def call_comfy(method, path, **kwargs):
    response = httpx.request(method, f"{COMFYUI_URL}{path}", timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


@lru_cache(maxsize=128)
def read_model_header(path, size, modified):
    # Read only the safetensors header. Size/mtime invalidate the cache on replacement.
    try:
        with open(path, "rb") as file:
            header_size = struct.unpack("<Q", file.read(8))[0]
            if not 0 < header_size <= min(32 * 1024 * 1024, size - 8):
                return {}
            header = json.loads(file.read(header_size))
        if not isinstance(header, dict):
            return {}

        # Do not offer a partially downloaded or malformed checkpoint.
        data_size = size - 8 - header_size
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            offsets = tensor.get("data_offsets", [])
            if (len(offsets) != 2 or not all(type(value) is int for value in offsets)
                    or not 0 <= offsets[0] <= offsets[1] <= data_size):
                return {}

        return header
    except (OSError, ValueError, TypeError, AttributeError, struct.error):
        return {}


def component_available(category, name, filenames):
    root = (MODELS_DIR / category).resolve()
    path = (root / name).resolve()
    if name not in filenames or not path.is_relative_to(root):
        return False
    try:
        stat = path.stat()
        return bool(read_model_header(str(path), stat.st_size, stat.st_mtime_ns))
    except OSError:
        return False


def lora_base_model(header):
    """Identify supported transformer adapters from their paired matrix shapes."""
    families = set()
    pairs = 0
    matched = set()
    for key, tensor in header.items():
        match = re.fullmatch(r"(.+)\.(lora_A|lora_down)(\.default)?\.weight", key)
        if not match:
            continue
        module, down, suffix = match.groups()
        if re.search(r"(?:^|[._])(?:lora_te\d*|text_encoders?)[._]", module):
            return None
        up = "lora_B" if down == "lora_A" else "lora_up"
        partner_name = f"{module}.{up}{suffix or ''}.weight"
        partner = header.get(partner_name, {})
        a, b = tensor.get("shape", []), partner.get("shape", [])
        if (not isinstance(a, list) or not isinstance(b, list) or len(a) != 2 or len(b) != 2
                or not all(type(size) is int and size > 0 for size in a + b)
                or a[0] != b[1]):
            return None
        pairs += 1
        matched.update((key, partner_name))
        module = module.lower().replace(".", "_")
        if (re.search(r"(?:^|_)(?:layers|noise_refiner|context_refiner)_\d+_(?:attention|feed_forward|adaln_modulation)_", module)
                and 3840 in (a[1], b[0])):
            families.add("z-image-turbo")
        if (re.search(r"(?:^|_)transformer_blocks_\d+_(?:attn|img_mlp|img_mod|txt_mlp|txt_mod)_", module)
                and 4096 in (a[1], b[0])):
            families.add("qwen-image-2.1-turbo")
        if (re.search(r"(?:^|_)(?:single_)?transformer_blocks_\d+_(?:attn|ff|ff_context|norm\d*|proj_mlp|proj_out)|(?:^|_)(?:double|single)_blocks_\d+_(?:img_attn|txt_attn|img_mlp|txt_mlp|img_mod|txt_mod|linear\d|modulation)", module)
                and 3072 in (a[1], b[0])):
            families.add("flux-1-dev")
    matrices = {key for key in header if re.search(r"\.(?:lora_A|lora_B|lora_down|lora_up)(?:\.default)?\.weight$", key)}
    return next(iter(families)) if pairs and len(families) == 1 and matched == matrices else None


JOB_LORA_STEM_RE = re.compile(r"^([0-9a-f-]{36})(?:_step(\d+))?$", re.IGNORECASE)


def _read_json_sidecar(path, max_bytes=1024**2):
    try:
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= max_bytes:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def _training_job_metadata(stem):
    match = JOB_LORA_STEM_RE.fullmatch(stem)
    if not match:
        return {}
    job_id = match.group(1)
    checkpoint_step = int(match.group(2)) if match.group(2) else None
    job_path = TRAINING_DIR / job_id / "job.json"
    job = _read_json_sidecar(job_path, max_bytes=2 * 1024 * 1024)
    if not job:
        return {"trainingId": job_id, **({"checkpointStep": checkpoint_step, "steps": checkpoint_step} if checkpoint_step else {})}
    settings = job.get("settings") if isinstance(job.get("settings"), dict) else {}
    total_steps = job.get("steps") or settings.get("steps")
    meta = {"trainingId": job_id}
    if checkpoint_step is not None:
        meta["checkpointStep"] = checkpoint_step
        meta["steps"] = checkpoint_step
    elif isinstance(total_steps, int) and total_steps > 0:
        meta["steps"] = total_steps
    if isinstance(total_steps, int) and total_steps > 0:
        meta["totalSteps"] = total_steps
    resolution = settings.get("resolution")
    if isinstance(resolution, str) and resolution.strip():
        meta["resolution"] = resolution.strip()
    return meta


def lora_details(path, header):
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}
    custom = _read_json_sidecar(path.with_suffix(".meta.json"), max_bytes=64 * 1024)
    # Optional standard Civitai metadata supplies its display name and triggers.
    info = _read_json_sidecar(path.with_suffix(".civitai.info"))
    has_custom_name = isinstance(custom.get("name"), str) and bool(custom["name"].strip())
    name = (custom.get("name") if has_custom_name else None) or info.get("name") or metadata.get("modelspec.title") or metadata.get("ss_output_name") or path.stem
    if not isinstance(name, str):
        name = path.stem
    words = info.get("trainedWords") or metadata.get("modelspec.trigger_phrase") or []
    if not words:
        try:
            frequencies = json.loads(metadata.get("ss_tag_frequency", "{}"))
            tags = {tag for group in frequencies.values() if isinstance(group, dict) for tag in group}
            if metadata.get("ss_output_name") in tags:
                words = [metadata["ss_output_name"]]
            elif len(tags) == 1:
                words = list(tags)
        except (ValueError, TypeError, AttributeError):
            pass
    if isinstance(words, str):
        words = words.split(",")
    if not isinstance(words, list):
        words = []
    words = list(dict.fromkeys(word.strip(" ,.\n\t") for word in words
                               if isinstance(word, str) and 0 < len(word.strip(" ,.\n\t")) <= 128))[:8]
    return name.strip()[:256], words, has_custom_name


def get_loras(filenames):
    root = (MODELS_DIR / "loras").resolve()
    loras = []
    for name in sorted(set(filenames), key=str.casefold):
        path = (root / name).resolve()
        if path.suffix.lower() != ".safetensors" or not path.is_relative_to(root):
            continue
        try:
            stat = path.stat()
            header = read_model_header(str(path), stat.st_size, stat.st_mtime_ns)
            base_model = lora_base_model(header)
            if not base_model:
                continue
            label, words, has_custom_name = lora_details(path, header)
            training_meta = _training_job_metadata(path.stem)
            if training_meta.get("checkpointStep") and not has_custom_name:
                label = f"{label} (step {training_meta['checkpointStep']})"
            entry = {
                "id": name,
                "name": label,
                "baseModelId": base_model,
                "triggerWords": words,
                "createdAt": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "sizeMb": round(stat.st_size / (1024 * 1024), 1),
                **training_meta,
            }
            loras.append(entry)
        except OSError:
            continue
    counts = Counter(lora["name"] for lora in loras)
    for lora in loras:
        if counts[lora["name"]] > 1:
            lora["name"] += f" ({Path(lora['id']).stem[:8]})"
    return loras


def _resolve_lora_path(lora_id):
    if not lora_id or "\0" in lora_id or Path(lora_id).is_absolute():
        raise FileNotFoundError("LoRA not found.")
    root = (MODELS_DIR / "loras").resolve()
    candidate = root / lora_id
    if candidate.is_symlink() or candidate.suffix.lower() != ".safetensors":
        raise FileNotFoundError("LoRA not found.")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError("LoRA not found.")
    return root, resolved


def rename_lora(lora_id, new_name):
    _, path = _resolve_lora_path(lora_id)
    meta_path = path.with_suffix(".meta.json")
    existing = _read_json_sidecar(meta_path, max_bytes=64 * 1024)
    existing["name"] = new_name.strip()[:120]
    temporary = meta_path.with_suffix(".meta.tmp")
    temporary.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    temporary.replace(meta_path)
    return {"status": "renamed", "id": lora_id, "name": existing["name"]}


def delete_lora(lora_id):
    root, path = _resolve_lora_path(lora_id)
    path.unlink()
    for suffix in (".meta.json", ".civitai.info"):
        sidecar = path.with_suffix(suffix)
        try:
            if not sidecar.is_symlink() and sidecar.is_file() and sidecar.resolve().is_relative_to(root):
                sidecar.unlink()
        except OSError:
            pass
    return {"status": "deleted", "id": lora_id}


def resolve_component(category, profile, filenames):
    spec = profile[category]
    if isinstance(spec, (tuple, list)):
        return list(spec) if all(component_available(category, item, filenames) for item in spec) else None
    candidates = [spec]
    if category == "diffusion_models":
        candidates.extend(profile.get("diffusion_models_fallback", ()))
    for candidate in candidates:
        if component_available(category, candidate, filenames):
            return candidate
    return None


def get_models():
    # ComfyUI supplies the filenames it can load; local headers identify compatible models.
    models = []
    categories = {category: call_comfy("GET", f"/models/{category}")
                  for category in ("diffusion_models", "text_encoders", "vae")}
    for model_id, profile in MODEL_PROFILES.items():
        resolved = {category: resolve_component(category, profile, filenames)
                    for category, filenames in categories.items()}
        if all(resolved.values()):
            models.append({
                "id": model_id,
                **{key: profile[key] for key in ("name", "family", "defaults", "fixedSteps")},
                "diffusionModel": resolved["diffusion_models"],
            })
    loras = get_loras(call_comfy("GET", "/models/loras"))
    return {"models": models, "loras": loras, "inferenceAvailable": bool(models)}


def start_inference(settings):
    catalog = get_models()
    selected_model = next((model for model in catalog["models"] if model["id"] == settings.modelId), None)
    if selected_model is None:
        raise ValueError("Select an available model")
    if settings.loraId:
        lora = next((item for item in catalog.get("loras", []) if item["id"] == settings.loraId), None)
        if lora is None:
            raise ValueError("The selected LoRA is missing, incomplete or unsupported. Refresh the LoRA list.")
        if lora["baseModelId"] != settings.modelId:
            raise ValueError("The selected LoRA is not compatible with this base model.")
    seed = settings.seed if settings.seed is not None else secrets.randbits(32)
    job_id = str(uuid4())
    workflow = create_workflow(settings, seed, diffusion_model=selected_model.get("diffusionModel"), job_id=job_id)

    with gpu_operation("inference") as gpu:
        # Persist identity before submitting, including if the HTTP response is lost.
        INFERENCE_OUTPUT.mkdir(parents=True, exist_ok=True)
        job = {"seed": seed, "settings": settings.model_dump()}
        (INFERENCE_OUTPUT / f"{job_id}.json").write_text(json.dumps(job))
        watch_gpu(gpu, job_id)
        call_comfy("POST", "/prompt", json={"prompt": workflow, "prompt_id": job_id})
        return {"status": "queued", "jobId": job_id}


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def _is_complete_png(data):
    return len(data) > len(PNG_SIGNATURE) + len(PNG_IEND) and data.startswith(PNG_SIGNATURE) and data.endswith(PNG_IEND)


def _atomic_write_bytes(target, data):
    with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, delete=False) as temp:
        temp.write(data)
    os.replace(temp.name, target)


def _image_payload(job_id, job, index):
    settings = job["settings"]
    return {
        "index": index,
        "url": f"/api/inference/images/{job_id}_{index}.png",
        "seed": (job["seed"] + index) % 4294967296,
        "width": settings["width"],
        "height": settings["height"],
    }


def _collect_partial_images(job_id, job):
    """Stage finished SaveImage PNGs as ComfyUI writes them so the UI can stream outputs live."""
    total = job["settings"]["images"]
    ready = []
    comfy_dir = COMFYUI_OUTPUT / "LoRA-Studio"
    for index in range(total):
        target = INFERENCE_OUTPUT / f"{job_id}_{index}.png"
        if not target.is_file():
            source = comfy_dir / f"{job_id}_{index}_00001_.png"
            try:
                if source.is_file() and not source.is_symlink():
                    data = source.read_bytes()
                    if _is_complete_png(data):
                        _atomic_write_bytes(target, data)
            except OSError:
                pass
        if target.is_file():
            ready.append(_image_payload(job_id, job, index))
    return ready


def get_inference_status(job_id):
    job_id = str(UUID(job_id))
    job_path = INFERENCE_OUTPUT / f"{job_id}.json"
    job = json.loads(job_path.read_text())
    settings = job["settings"]
    if "result" in job:
        return job["result"]

    history = call_comfy("GET", f"/history/{job_id}").get(job_id)
    if not history:
        queue = call_comfy("GET", "/queue")
        for key, status in [("queue_running", "running"), ("queue_pending", "queued")]:
            if any(item[1] == job_id for item in queue.get(key, [])):
                partial = _collect_partial_images(job_id, job) if status == "running" else []
                return {
                    "status": status,
                    "images": partial,
                    "completedCount": len(partial),
                    "totalCount": settings["images"],
                }
        # Check again in case the job completed between the two requests.
        history = call_comfy("GET", f"/history/{job_id}").get(job_id)
        if not history:
            return {"status": "failed", "message": "Generation disappeared from the engine. Please retry."}

    if history.get("status", {}).get("status_str") == "error":
        return {"status": "failed", "message": "ComfyUI could not generate the image. Check its container logs."}
    if not history.get("status", {}).get("completed"):
        partial = _collect_partial_images(job_id, job)
        return {
            "status": "running",
            "images": partial,
            "completedCount": len(partial),
            "totalCount": settings["images"],
        }

    # Copy completed images to the app so they remain available after stopping Docker.
    images = []
    for index in range(settings["images"]):
        outputs = history.get("outputs", {}).get(str(12 + index * 3), {}).get("images", [])
        if not outputs:
            return {"status": "failed", "message": "ComfyUI returned no image for this generation."}
        target = INFERENCE_OUTPUT / f"{job_id}_{index}.png"
        if not target.is_file():
            output = outputs[0]
            response = httpx.get(f"{COMFYUI_URL}/view", params={
                "filename": output["filename"], "subfolder": output.get("subfolder", ""), "type": "output"
            }, timeout=30)
            response.raise_for_status()
            _atomic_write_bytes(target, response.content)
        images.append(_image_payload(job_id, job, index))
    job["result"] = {
        "status": "completed",
        "images": images,
        "completedCount": len(images),
        "totalCount": settings["images"],
    }
    # Atomic replacement prevents overlapping status requests from reading partial JSON.
    with tempfile.NamedTemporaryFile(mode="w", dir=INFERENCE_OUTPUT, delete=False) as temp:
        json.dump(job, temp)
    os.replace(temp.name, job_path)
    return job["result"]
