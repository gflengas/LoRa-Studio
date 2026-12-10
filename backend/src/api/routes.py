from flask import Blueprint, request, jsonify, send_from_directory, current_app
from .schemas import LocalTrainingRequest, InferenceRequest, InferenceResponse, CaptioningRequest, LoraRenameRequest
from pydantic import ValidationError
import httpx
import re
from src.services.comfy_integration import (
    get_models, start_inference, get_inference_status, rename_lora, delete_lora,
)
from src.config import INFERENCE_OUTPUT
from src.services.ai_toolkit_integration import (
    train_LoRa_locally, get_training_status, cancel_training, get_training_models,
    get_training_sample_file, publish_training_checkpoint, TrainingUnavailable, TrainingBusy,
)
from src.services.llamacpp_integration import (
    start_captioning, get_captioning_status, cancel_captioning,
    CaptioningUnavailable, CaptioningBusy,
)
from src.services.gpu_resources import gpu_status, GpuBusy, GpuUnavailable
from pathlib import Path

api = Blueprint('api', __name__)

@api.route('/health', methods=['GET'])
def health():
    return jsonify(status='ok')


@api.route('/gpu', methods=['GET'])
def gpu_availability():
    return jsonify(gpu_status())


@api.route('/models', methods=['GET'])
def list_models():
    try:
        return jsonify(get_models())
    except httpx.RequestError:
        return jsonify(status="error", message="ComfyUI is stopped. Start the inference container, then refresh."), 503
    except Exception:
        current_app.logger.exception("Could not read ComfyUI models")
        return jsonify(status="error", message="Could not read the ComfyUI model catalog."), 502


@api.route('/loras/<path:lora_id>', methods=['PATCH'])
def update_lora_name(lora_id):
    try:
        req = LoraRenameRequest.model_validate(request.get_json(silent=True))
        return jsonify(rename_lora(lora_id, req.name))
    except ValidationError as e:
        return jsonify(status="error", message=e.errors()[0]["msg"]), 400
    except FileNotFoundError:
        return jsonify(status="error", message="LoRA not found."), 404


@api.route('/loras/<path:lora_id>', methods=['DELETE'])
def remove_lora(lora_id):
    try:
        return jsonify(delete_lora(lora_id))
    except FileNotFoundError:
        return jsonify(status="error", message="LoRA not found."), 404


@api.route('/inference', methods=['POST'])
def generate_image():
    try:
        # Validate settings and submit the workflow to the local engine.
        req_data = InferenceRequest.model_validate(request.get_json(silent=True))
        inference_info = start_inference(req_data)
        response = InferenceResponse(**inference_info)
        return jsonify(response.model_dump()), 202
    except ValidationError as e:
        return jsonify(status="error", message=e.errors()[0]["msg"]), 400
    except GpuBusy as e:
        return jsonify(status="error", message=str(e)), 409
    except GpuUnavailable as e:
        return jsonify(status="error", code="gpu_unavailable", message=str(e)), 503
    except ValueError as e:
        return jsonify(status="error", message=str(e)), 400
    except httpx.RequestError:
        return jsonify(status="error", message="Cannot reach ComfyUI. Start the inference container and retry."), 503
    except Exception:
        current_app.logger.exception("Could not submit ComfyUI generation")
        return jsonify(status="error", message="Could not submit generation. Check the backend and ComfyUI logs."), 502


@api.route('/inference/<uuid:job_id>', methods=['GET'])
def inference_status(job_id):
    try:
        return jsonify(get_inference_status(str(job_id)))
    except FileNotFoundError:
        return jsonify(status="error", message="Generation not found."), 404
    except httpx.RequestError:
        return jsonify(status="error", message="ComfyUI disconnected. Start the container and retry."), 503
    except Exception:
        current_app.logger.exception("Could not read ComfyUI generation")
        return jsonify(status="error", message="Could not read generation results. Check the backend logs."), 502


@api.route('/inference/images/<filename>', methods=['GET'])
def inference_image(filename):
    # Only expose generated PNGs, not job metadata or arbitrary files.
    if not re.fullmatch(r"[0-9a-f-]{36}_[0-3]\.png", filename):
        return jsonify(status="error", message="Image not found."), 404
    return send_from_directory(INFERENCE_OUTPUT, filename, mimetype="image/png")

@api.route('/training/models', methods=['GET'])
def training_models():
    return jsonify(get_training_models())


@api.route('/training/folders', methods=['GET'])
def training_folders():
    # Browse directories on the same PC as the backend; no image upload needed.
    try:
        folder = Path(request.args.get("path") or Path.home()).expanduser()
        if not folder.is_absolute():
            return jsonify(status="error", message="Enter an absolute folder path."), 400
        folder = folder.resolve(strict=True)
        if not folder.is_dir():
            return jsonify(status="error", message="Select a folder, not a file."), 400
        folders = []
        for entry in folder.iterdir():
            if not entry.name.startswith(".") and not entry.is_symlink() and entry.is_dir():
                folders.append({"name": entry.name, "path": str(entry)})
                if len(folders) > 1000:
                    return jsonify(status="error", message="Too many folders to browse. Enter a more specific path."), 400
        return jsonify(path=str(folder), parent=str(folder.parent) if folder != folder.parent else None,
                       folders=sorted(folders, key=lambda entry: entry["name"].casefold()))
    except FileNotFoundError:
        return jsonify(status="error", message="Folder not found."), 404
    except (OSError, RuntimeError, ValueError):
        return jsonify(status="error", message="Cannot read this folder. Check its path and permissions."), 400


@api.route('/training/start', methods=['POST'])
def start_training():
    try:
        req_data = LocalTrainingRequest.model_validate(request.get_json(silent=True))
        return jsonify(train_LoRa_locally(req_data)), 202
    except ValidationError as e:
        return jsonify(status="error", message=e.errors()[0]["msg"]), 400
    except (TrainingBusy, GpuBusy) as e:
        return jsonify(status="error", message=str(e)), 409
    except (TrainingUnavailable, GpuUnavailable) as e:
        return jsonify(status="error", message=str(e)), 503
    except ValueError as e:
        return jsonify(status="error", message=str(e)), 400
    except Exception:
        current_app.logger.exception("Could not start local training")
        return jsonify(status="error", message="Could not start training. Check the backend logs."), 500


@api.route('/captioning/start', methods=['POST'])
def generate_captions():
    try:
        req_data = CaptioningRequest.model_validate(request.get_json(silent=True))
        return jsonify(start_captioning(req_data)), 202
    except ValidationError as exc:
        return jsonify(status="error", message=exc.errors()[0]["msg"]), 400
    except (CaptioningBusy, GpuBusy) as exc:
        return jsonify(status="error", message=str(exc)), 409
    except (CaptioningUnavailable, GpuUnavailable) as exc:
        return jsonify(status="error", message=str(exc)), 503
    except (OSError, ValueError) as exc:
        return jsonify(status="error", message=str(exc)), 400
    except Exception:
        current_app.logger.exception("Could not start local captioning")
        return jsonify(status="error", message="Could not start captioning. Check the backend logs."), 500


@api.route('/captioning/<uuid:job_id>', methods=['GET'])
def captioning_status(job_id):
    try:
        return jsonify(get_captioning_status(str(job_id)))
    except FileNotFoundError:
        return jsonify(status="error", message="Captioning job not found."), 404


@api.route('/captioning/<uuid:job_id>/cancel', methods=['POST'])
def stop_captioning(job_id):
    try:
        return jsonify(cancel_captioning(str(job_id)))
    except FileNotFoundError:
        return jsonify(status="error", message="Captioning job not found."), 404


@api.route('/training/<uuid:job_id>', methods=['GET'])
def training_status(job_id):
    try:
        return jsonify(get_training_status(str(job_id)))
    except FileNotFoundError:
        return jsonify(status="error", message="Training job not found."), 404
    except TrainingUnavailable as e:
        return jsonify(status="error", message=str(e)), 503
    except Exception:
        current_app.logger.exception("Could not read training status")
        return jsonify(status="error", message="Could not read training status. Check the backend logs."), 502


@api.route('/training/<uuid:job_id>/samples/<filename>', methods=['GET'])
def training_sample_image(job_id, filename):
    try:
        samples_dir, safe_name = get_training_sample_file(str(job_id), filename)
        return send_from_directory(samples_dir, safe_name, max_age=3600)
    except FileNotFoundError:
        return jsonify(status="error", message="Sample image not found."), 404


@api.route('/training/<uuid:job_id>/checkpoints/<int:step>/publish', methods=['POST'])
def publish_checkpoint(job_id, step):
    try:
        return jsonify(publish_training_checkpoint(str(job_id), step))
    except FileNotFoundError as e:
        return jsonify(status="error", message=str(e)), 404
    except ValueError as e:
        return jsonify(status="error", message=str(e)), 400


@api.route('/training/<uuid:job_id>/cancel', methods=['POST'])
def stop_training(job_id):
    try:
        return jsonify(cancel_training(str(job_id)))
    except FileNotFoundError:
        return jsonify(status="error", message="Training job not found."), 404
    except TrainingUnavailable as e:
        return jsonify(status="error", message=str(e)), 503
    except Exception:
        current_app.logger.exception("Could not cancel training")
        return jsonify(status="error", message="Could not cancel training. Check the backend logs."), 502
