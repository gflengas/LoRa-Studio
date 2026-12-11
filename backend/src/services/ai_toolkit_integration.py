import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from contextlib import contextmanager
from uuid import uuid4

from src.config import (
    PROJECT_ROOT, MODELS_DIR, TRAINING_DIR, TRAINING_OUTPUT, TRAINING_IMAGE, FLUX_DEV_MODEL,
)
from src.services.caption_prompts import format_subject_description
from src.services.gpu_resources import gpu_operation, watch_gpu


class TrainingUnavailable(RuntimeError):
    pass


class TrainingBusy(RuntimeError):
    pass


def get_training_models():
    # AI Toolkit downloads/caches its own weights when training starts.
    return {"models": [
        {"id": "z-image-turbo", "name": "Z-Image Turbo"},
        {"id": "flux-1-dev", "name": "FLUX.1 Dev"},
    ]}


def call_docker(*args, timeout=30):
    """Run Docker directly; request values are never interpreted by a shell."""
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise TrainingUnavailable("Docker is unavailable or timed out. Check Docker and retry.") from exc


def check_training_engine():
    if call_docker("info", "--format", "{{.ServerVersion}}").returncode:
        raise TrainingUnavailable("Cannot reach Docker. Start Docker and check your docker group permissions.")
    if call_docker("image", "inspect", TRAINING_IMAGE).returncode:
        raise TrainingUnavailable(
            "Training image is missing. Run docker compose -f compose.training.yml --profile training build trainer."
        )


@contextmanager
def training_lock():
    # Cross-process lock also covers multiple Flask/Gunicorn workers.
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    with (TRAINING_DIR / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_job(job):
    path = TRAINING_DIR / job["trainingId"] / "job.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, indent=2))
    temporary.replace(path)


def read_job(job_id):
    return json.loads((TRAINING_DIR / job_id / "job.json").read_text())


def link_or_copy_image(source, target):
    """Hardlink dataset images when possible to avoid duplicating bytes; preserve mtime on copy."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def dataset_latent_cache_key(model_id, dataset_folder):
    """Fingerprint image bytes and ordering so identical datasets safely reuse VAE latents."""
    digest = hashlib.sha256(model_id.encode("utf-8"))
    for path in sorted(dataset_folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()[:24]


def prepare_dataset(dataset_path, output_folder):
    """Snapshot local images and paired captions so training never changes the originals."""
    from PIL import Image, UnidentifiedImageError

    source = Path(dataset_path).expanduser()
    if not source.is_absolute() or not source.is_dir():
        raise ValueError("datasetPath must be an existing absolute directory path.")
    source = source.resolve()
    if source == Path(source.anchor) or output_folder.resolve().is_relative_to(source):
        raise ValueError("Choose the specific image dataset folder, not the filesystem or project root.")
    count, entries, total_bytes, captions = 0, 0, 0, set()
    try:
        for directory, folders, filenames in os.walk(source, followlinks=False):
            folders[:] = sorted(name for name in folders if not name.startswith(".") and not (Path(directory) / name).is_symlink())
            entries += len(filenames) + len(folders)
            if entries > 5000:
                raise ValueError("Dataset folder exceeds 5,000 entries.")
            for name in sorted(filenames):
                image_path = Path(directory) / name
                if name.startswith(".") or image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                caption_path = image_path.with_suffix(".txt")
                if image_path.is_symlink() or caption_path.is_symlink():
                    raise ValueError("Dataset images and captions must be regular files, not symbolic links.")
                if not caption_path.is_file():
                    raise ValueError(f"Missing caption for {name}. Generate captions from the training page or add a matching .txt file.")
                if caption_path in captions:
                    raise ValueError(f"Multiple images share the caption {caption_path.name}. Give them different filenames.")
                captions.add(caption_path)
                size = image_path.stat().st_size
                total_bytes += size
                if count >= 500 or total_bytes > 2 * 1024**3:
                    raise ValueError("Dataset exceeds 500 images or 2 GB.")
                if caption_path.stat().st_size > 16000 or size > 50 * 1024**2:
                    raise ValueError("An image exceeds 50 MB or a caption exceeds 16 KB.")
                caption = caption_path.read_text(encoding="utf-8-sig").strip()
                if not caption:
                    raise ValueError(f"Caption for {name} is empty.")
                with Image.open(image_path) as image:
                    if image.width * image.height > 55_000_000 or min(image.size) < 256:
                        raise ValueError("Images must be at least 256px per side and at most 55 megapixels.")
                    image.verify()
                target = output_folder / f"image_{count:04d}{image_path.suffix.lower()}"
                link_or_copy_image(image_path, target)
                target.with_suffix(".txt").write_text(caption, encoding="utf-8")
                count += 1
        if not count:
            raise ValueError("Dataset folder contains no JPG, PNG or WebP images.")
        return count
    except (UnicodeError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Dataset contains an invalid image or UTF-8 caption.") from exc


def build_sample_prompts(model_info):
    """Build diverse natural-language preview prompts to spot likeness vs. overfitting."""
    anchor = f"{model_info.name}, {format_subject_description(model_info.type, model_info.characteristics)}"
    if model_info.type == "human":
        return [
            f"A close-up portrait photograph of {anchor}, looking at the camera, soft natural daylight, neutral studio background",
            f"A medium candid photograph of {anchor}, wearing a dark tailored jacket, smiling slightly, standing on a sunlit city street, shallow depth of field",
            f"A cinematic photograph of {anchor}, wearing a casual sweater, seated in a warm dimly lit cafe, dramatic side lighting",
        ]
    if model_info.type == "pet":
        return [
            f"A close-up photograph of {anchor}, looking at the camera, soft natural daylight, neutral background",
            f"A full-body photograph of {anchor}, sitting on green grass in a sunny park, shallow depth of field",
            f"A candid indoor photograph of {anchor}, resting on a cozy living room rug, warm window light",
        ]
    return [
        f"A clean studio product photograph of {anchor}, centered on a matte light gray surface, soft diffused lighting",
        f"A lifestyle photograph of {anchor}, placed on a rustic wooden table next to a window, warm afternoon sunlight",
        f"A dramatic close-up photograph of {anchor}, angled three-quarter view, moody directional lighting, dark textured background",
    ]


def build_training_config(req, job_id):
    """Translate the existing camelCase training settings into Ostris's job format."""
    settings = req.settings
    save_interval = min(settings.saveEvery, settings.steps)
    disable_sampling = settings.sampleEvery == 0
    sample_interval = save_interval if settings.sampleEvery is None else min(settings.sampleEvery, settings.steps)
    resolutions = [int(size) for size in settings.resolution.split(",")]
    # Differential Output Preservation requires runtime text encoding and cannot be combined with cached embeddings.
    cache_text_embeddings = settings.cacheTextEmbeddings and not settings.diffOutputPreservation
    is_flux = req.modelId == "flux-1-dev"
    # FLUX.1 Dev (12B FP8) needs ~60% layer offloading on 16 GB GPUs when lowVram is enabled.
    transformer_offload = (
        0.60 if is_flux and settings.lowVram and settings.transformerOffloadPercent == 0.0
        else settings.transformerOffloadPercent
    )
    # Disable CPU<->GPU layer offloading hooks completely when no layers are offloaded.
    layer_offloading = transformer_offload > 0 or not cache_text_embeddings
    lora_alpha = settings.loraAlpha if settings.loraAlpha is not None else settings.loraRank
    dop_class = {"human": "person", "pet": "pet", "item": "object"}[req.modelInfo.type]
    train_config = {
        "batch_size": settings.batchSize,
        "gradient_accumulation": settings.gradientAccumulation,
        "steps": settings.steps,
        "gradient_checkpointing": settings.gradientCheckpointing,
        "train_unet": True, "train_text_encoder": False,
        # Cache full captions and sample prompts before the toolkit unloads the encoder.
        "cache_text_embeddings": cache_text_embeddings,
        "skip_first_sample": settings.skipFirstSample,
        "disable_sampling": disable_sampling,
        "noise_scheduler": "flowmatch", "timestep_type": "sigmoid" if is_flux else "weighted",
        "optimizer": settings.optimizer, "lr": settings.learningRate,
        "lr_scheduler": settings.lrScheduler,
        "ema_config": {"use_ema": True, "ema_decay": 0.99} if settings.useEma else {"use_ema": False},
        "diff_output_preservation": settings.diffOutputPreservation,
        "dtype": "bf16",
    }
    if settings.lrScheduler == "linear":
        train_config["lr_scheduler_params"] = {"start_factor": 1.0, "end_factor": 0.0}
    if settings.diffOutputPreservation:
        train_config["diff_output_preservation_multiplier"] = 1.0
        train_config["diff_output_preservation_class"] = dop_class
    if is_flux:
        compile_enabled = settings.compileModel and transformer_offload == 0.0
        model_config = {
            "name_or_path": FLUX_DEV_MODEL,
            "is_flux": True, "quantize": True, "qtype": "qfloat8",
            "quantize_te": True, "qtype_te": "qfloat8", "low_vram": settings.lowVram,
            "layer_offloading": layer_offloading,
            "layer_offloading_transformer_percent": transformer_offload,
            "layer_offloading_text_encoder_percent": 1.0 if (layer_offloading or settings.lowVram) else 0.0,
            "compile": compile_enabled,
            "block_compile": compile_enabled,
        }
        sample_guidance, sample_steps = 3.5, 20
    else:
        model_config = {
            # Force full precision for the adapter merge before runtime quantization.
            "name_or_path": "Comfy-Org/z_image_turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
            "extras_name_or_path": "Tongyi-MAI/Z-Image-Turbo",
            "arch": "zimage", "quantize": True, "qtype": "qfloat8",
            "quantize_te": True, "qtype_te": "qfloat8", "low_vram": settings.lowVram,
            "layer_offloading": layer_offloading,
            "layer_offloading_transformer_percent": transformer_offload,
            "layer_offloading_text_encoder_percent": 1.0 if layer_offloading else 0.0,
            "compile": settings.compileModel,
            "block_compile": settings.compileModel,
            "assistant_lora_path": "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors",
        }
        sample_guidance, sample_steps = 1, 9
    return {"job": "extension", "config": {
        "name": req.modelInfo.name,
        "process": [{
            "type": "sd_trainer", "training_folder": f"/output/{job_id}",
            "device": "cuda:0", "trigger_word": req.modelInfo.name, "training_seed": settings.seed,
            "network": {"type": "lora", "linear": settings.loraRank, "linear_alpha": lora_alpha},
            "save": {"dtype": "bf16", "save_every": save_interval, "max_step_saves_to_keep": 4},
            "datasets": [{
                "folder_path": "/job/dataset", "caption_ext": "txt",
                "caption_dropout_rate": settings.captionDropoutRate,
                "cache_latents_to_disk": True,
                "resolution": resolutions,
            }],
            "train": train_config,
            "model": model_config,
            "sample": {
                "sampler": "flowmatch", "sample_every": max(1, sample_interval),
                "width": max(resolutions), "height": max(resolutions),
                "seed": settings.seed, "walk_seed": False,
                "guidance_scale": sample_guidance, "sample_steps": sample_steps,
                "neg": "",
                "prompts": build_sample_prompts(req.modelInfo),
            },
        }],
    }}


def train_LoRa_locally(req):
    """Prepare an isolated dataset and submit one on-demand AI Toolkit container."""
    with gpu_operation("training") as gpu, training_lock():
        check_training_engine()
        label = "lora-studio.project=" + hashlib.sha256(str(PROJECT_ROOT).encode()).hexdigest()[:16]
        active = call_docker("ps", "-aq", "--filter", f"label={label}",
                             "--filter", "status=running", "--filter", "status=created",
                             "--filter", "status=restarting", "--filter", "status=paused")
        if active.returncode:
            raise TrainingUnavailable("Could not check running training jobs.")
        if active.stdout.strip():
            raise TrainingBusy("A local training job is already running. Wait for it or cancel it first.")
        job_id = str(uuid4())
        folder = TRAINING_DIR / job_id
        dataset = folder / "dataset"
        dataset.mkdir(parents=True)
        try:
            image_count = prepare_dataset(req.datasetPath, dataset)
            latent_cache_key = dataset_latent_cache_key(req.modelId, dataset)
            config = build_training_config(req, job_id)
            (folder / "config.json").write_text(json.dumps(config, indent=2))
        except Exception:
            shutil.rmtree(folder)
            raise
        latent_cache = TRAINING_DIR / "cache" / "latents" / latent_cache_key
        for path in (TRAINING_DIR / "cache", latent_cache, dataset / "_latent_cache", TRAINING_OUTPUT, MODELS_DIR):
            path.mkdir(parents=True, exist_ok=True)
        container = f"lora-training-{job_id}"
        job = {
            "trainingId": job_id, "status": "starting", "modelId": req.modelId,
            "name": req.modelInfo.name, "triggerWord": req.modelInfo.name,
            "modelType": req.modelInfo.type, "settings": req.settings.model_dump(),
            "imageCount": image_count, "steps": req.settings.steps,
            "datasetPath": str(Path(req.datasetPath).expanduser().resolve()),
            "outputPath": str(TRAINING_OUTPUT / job_id / req.modelInfo.name),
            "container": container, "trainingUrl": f"/api/training/{job_id}",
        }
        write_job(job)
        watch_gpu(gpu, job_id)
        try:
            extra_env = ["--env", f"HF_TOKEN={os.getenv('HF_TOKEN')}"] if os.getenv("HF_TOKEN") else []
            created = call_docker(
                "create", "--name", container, "--label", label, "--gpus", "all",
                "--restart", "no", "--user", f"{os.getuid()}:{os.getgid()}",
                "--env", f"SEED={req.settings.seed}",
                "--env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "--env", "TORCHINDUCTOR_CACHE_DIR=/cache/inductor",
                "--env", "TRITON_CACHE_DIR=/cache/triton",
                *extra_env,
                "--shm-size", "2g", "--log-opt", "max-size=10m", "--log-opt", "max-file=2",
                "--mount", f"type=bind,src={folder},dst=/job",
                "--mount", f"type=bind,src={latent_cache},dst=/job/dataset/_latent_cache",
                "--mount", f"type=bind,src={TRAINING_DIR / 'cache'},dst=/cache",
                "--mount", f"type=bind,src={TRAINING_OUTPUT},dst=/output",
                "--mount", f"type=bind,src={MODELS_DIR.resolve()},dst=/models",
                TRAINING_IMAGE, "/job/config.json",
            )
            if created.returncode:
                raise TrainingUnavailable("Could not create the training container: " + created.stderr[-2000:])
            started = call_docker("start", container)
            if started.returncode:
                raise TrainingUnavailable("Could not start training. Check NVIDIA Container Toolkit: " + started.stderr[-2000:])
        except TrainingUnavailable as exc:
            job.update(status="failed", message=str(exc))
            write_job(job)
            # A timed-out start may still have launched the container. Keep its
            # identity so status/cancel can reconcile it; never silently remove it.
            raise TrainingUnavailable(f"{exc} Job status: /api/training/{job_id}") from exc
        job["status"] = "running"
        write_job(job)
        return {key: value for key, value in job.items() if key != "container"}


SAMPLE_FILENAME_RE = re.compile(r"^(\d+)__(\d+)_(\d+)\.(jpg|jpeg|png|webp)$", re.IGNORECASE)


def _job_output_dir(job_id, job):
    output_root = TRAINING_OUTPUT.resolve()
    directory = (output_root / job_id / job["name"]).resolve()
    if not directory.is_relative_to(output_root):
        raise FileNotFoundError("Invalid training output directory.")
    return directory


def _samples_dir(job_id, job):
    return _job_output_dir(job_id, job) / "samples"


def _find_checkpoint_artifact(job_id, job, step):
    if step <= 0:
        return None
    out_dir = _job_output_dir(job_id, job)
    candidates = [out_dir / f"{job['name']}_{step:09d}.safetensors"]
    if step == job.get("steps"):
        candidates.append(out_dir / f"{job['name']}.safetensors")
    for candidate in candidates:
        try:
            if (not candidate.is_symlink() and candidate.is_file()
                    and candidate.resolve().is_relative_to(out_dir)
                    and candidate.stat().st_size > 8):
                return candidate
        except OSError:
            continue
    return None


def _published_checkpoint_id(job_id, job, step):
    loras_dir = (MODELS_DIR / "loras").resolve()
    if step == job.get("steps"):
        final_target = loras_dir / f"{job_id}.safetensors"
        if final_target.is_file() and not final_target.is_symlink():
            return final_target.name
    step_target = loras_dir / f"{job_id}_step{step}.safetensors"
    if step_target.is_file() and not step_target.is_symlink():
        return step_target.name
    return None


def list_training_samples(job_id, job=None):
    job = job or read_job(job_id)
    samples_dir = _samples_dir(job_id, job)
    if not samples_dir.is_dir() or samples_dir.is_symlink():
        return []
    grouped = {}
    for entry in samples_dir.iterdir():
        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
            continue
        match = SAMPLE_FILENAME_RE.fullmatch(entry.name)
        if not match:
            continue
        timestamp = int(match.group(1))
        step = int(match.group(2))
        prompt_index = int(match.group(3))
        grouped.setdefault(step, []).append((
            prompt_index,
            timestamp,
            {
                "filename": entry.name,
                "url": f"/api/training/{job_id}/samples/{entry.name}",
                "promptIndex": prompt_index,
            },
        ))
    return [
        {
            "step": step,
            "images": [item[2] for item in sorted(entries, key=lambda row: (row[0], row[1]))],
            "checkpointAvailable": _find_checkpoint_artifact(job_id, job, step) is not None,
            "publishedLoraId": _published_checkpoint_id(job_id, job, step),
        }
        for step, entries in sorted(grouped.items())
    ]


def publish_training_checkpoint(job_id, step):
    if step <= 0:
        raise ValueError("Step must be a positive integer.")
    with training_lock():
        job = read_job(job_id)
        artifact = _find_checkpoint_artifact(job_id, job, step)
        if artifact is None:
            raise FileNotFoundError(f"Checkpoint for step {step} is not available.")
        if step == job.get("steps") and artifact.name == f"{job['name']}.safetensors":
            dest_name = f"{job_id}.safetensors"
        else:
            dest_name = f"{job_id}_step{step}.safetensors"
        destination = (MODELS_DIR / "loras").resolve() / dest_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".part")
        shutil.copyfile(artifact, temporary)
        temporary.replace(destination)
        return {
            "status": "published",
            "step": step,
            "loraId": destination.name,
            "loraPath": str(destination.resolve()),
            "job": _public_job(job),
        }


def get_training_sample_file(job_id, filename):
    if not SAMPLE_FILENAME_RE.fullmatch(filename):
        raise FileNotFoundError("Sample image not found.")
    job = read_job(job_id)
    samples_dir = _samples_dir(job_id, job)
    target = samples_dir / filename
    if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(samples_dir):
        raise FileNotFoundError("Sample image not found.")
    return samples_dir, filename


def _public_job(job):
    payload = {key: value for key, value in job.items() if key != "container"}
    payload["samples"] = list_training_samples(job["trainingId"], job)
    return payload


def get_training_status(job_id):
    with training_lock():
        job = read_job(job_id)
        if job["status"] in {"completed", "cancelled"} or job.get("finished"):
            return _public_job(job)
        state_result = call_docker("inspect", "--format", "{{json .State}}", job["container"])
        if state_result.returncode:
            # A stopped daemon is not evidence that the job failed.
            if call_docker("info", "--format", "{{.ServerVersion}}").returncode:
                raise TrainingUnavailable("Cannot reach Docker to check training. Start Docker and retry.")
            job.update(status="failed", finished=True, message="Training container is missing.")
        else:
            state = json.loads(state_result.stdout)
            logs = call_docker("logs", "--tail", "200", job["container"])
            if logs.returncode:
                raise TrainingUnavailable("Could not read training logs. Retry the status request.")
            job["logs"] = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", logs.stdout + logs.stderr)[-24000:]
            if state["Running"]:
                job["status"] = "running"
            elif state["Status"] == "created":
                job["status"] = "starting"
            else:
                job.update(status="failed", finished=True, exitCode=state["ExitCode"])
                artifact = TRAINING_OUTPUT / job_id / job["name"] / f"{job['name']}.safetensors"
                if state["ExitCode"] == 0 and artifact.is_file() and artifact.stat().st_size > 8:
                    destination = MODELS_DIR / "loras" / f"{job_id}.safetensors"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(".part")
                    shutil.copyfile(artifact, temporary)
                    temporary.replace(destination)
                    job.update(status="completed", loraPath=str(destination.resolve()), loraId=destination.name)
                else:
                    job["message"] = state.get("Error") or "Training exited without a final LoRA. Check the logs."
        write_job(job)
        return _public_job(job)


def cancel_training(job_id):
    with training_lock():
        job = read_job(job_id)
        if job["status"] in {"completed", "cancelled"} or job.get("finished"):
            return _public_job(job)
        container = job["container"]
    stopped = call_docker("stop", "--time", "15", container, timeout=25)
    if stopped.returncode:
        raise TrainingUnavailable("Could not stop the training container. Check Docker and retry.")
    with training_lock():
        job = read_job(job_id)
        if not (job["status"] in {"completed", "cancelled"} or job.get("finished")):
            job.update(status="cancelled", finished=True)
            write_job(job)
        return _public_job(job)
