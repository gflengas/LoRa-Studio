# LoRA Studio

A Vue 3 + TypeScript frontend for image inference, model selection, and LoRA
training, with a Flask API. The UI uses native HTML controls, plain CSS, Lucide
icons, and locally served Inter fonts.

## Current status

- **Inference:** local Z-Image Turbo and Qwen-Image-2.1 Turbo generation through an on-demand ComfyUI container,
  with queued jobs, output gallery, download and seed reuse.
- **Model selection:** inference dropdowns discover complete Qwen-Image and Z-Image packages from ComfyUI; use the adjacent refresh icons to rescan.
  Compatible local transformer LoRAs can be selected with adjustable strength and trigger-word insertion.
- **Training:** local Z-Image Turbo LoRA jobs through Ostris AI Toolkit, with a
  dataset folder browser, live logs, cancellation and local output paths.

## Run locally without Docker

Requirements: Node.js 22.12+ (or another version supported by Vite), npm, and
Python 3.11. The frontend and backend run natively; GPU engines run in Docker.

From the repository root:

```bash
python3.11 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
cd Frontend
npm ci
cp .env.example .env.local
```

Alternatively, provision Python with `uv venv --python 3.11 backend/.venv`, then
install packages with `uv pip install --python backend/.venv/bin/python -r
backend/requirements.txt` from the repository root.

Start the backend in one terminal:

```bash
cd backend
.venv/bin/python -m flask --app app run --host 127.0.0.1 --port 5000
```

Start the frontend in another terminal:

```bash
cd Frontend
npm run dev
```

Open <http://127.0.0.1:3000>. Backend health is available at
<http://127.0.0.1:5000/api/health>. Keep both terminals running; Ctrl+C stops
each service.

Vite forwards `/api` requests to `http://127.0.0.1:5000`. To change that target,
set `API_PROXY_TARGET` in `Frontend/.env.local`. Use `VITE_API_URL` only when
calling a separate API origin. Restart Vite after changing environment variables.

## Local captioning server (Qwen4)

Qwen4-35B-A3B runs in an on-demand llama.cpp CUDA 13 container, using
ISTA-DASLab's non-uniform GSQ-RCO `IQ3_XXS` GGUF, the full BF16 n-gram table
(memory-mapped from SSD via `--ple`, `--load-mode mmap`, `--lazy-mode on`), and
matching BF16 vision projector (57.40 GB total on disk). The Docker image is
pinned by digest. The training page's **Generate Captions** button sends images
to this server one at a time using the identity-preserving subject description
prompts and optional characteristics.

From the repository root, with Docker and NVIDIA Container Toolkit configured
as described below:

```bash
python3 captioning/download_model.py
docker compose -f compose.captioning.yml up -d captioner
docker compose -f compose.captioning.yml logs -f captioner
```

The downloader needs Python 3 and curl. It saves weights to
`models/captioning/qwen4-35b/`, verifies the pinned revision, sizes and SHA-256
checksums from `captioning/model.json`, and resumes interrupted `.part` downloads.
Run only one downloader at a time. Weights are ignored by Git and mounted
read-only in the container.

Open <http://127.0.0.1:8080> for chat and image attachments. The server loads
Qwen4 on the first request; `/health` confirms server readiness. The OpenAI-compatible endpoint
is `/v1/chat/completions`, with model name `qwen4-35b` (override via `CAPTION_MODEL`). The port is accessible
only on this PC. Images are sent in requests rather than giving the server
access to dataset folders. Use **Generate Captions** on the training page to save
one description beside each image. Captioning uses non-thinking mode.
The BF16 token embedding stays in system RAM and the 40.96 GB BF16 n-gram table
stays memory-mapped on SSD (0 VRAM); llama.cpp automatically fits the remaining
weights (~13.9 GiB GPU weights + projector) into available VRAM with
`--n-gpu-layers auto --fit on` and spills only the few overflow layers to RAM.
Defaults are one request slot, 4096 context tokens, eight CPU threads and a
2048 MiB GPU memory margin. `CAPTION_CONTEXT`, `CAPTION_THREADS` and
`CAPTION_VRAM_MARGIN` override these values when recreating the container. LoRA
Studio unloads the model after each captioning job. Direct chat requests also
release model memory after 30 idle seconds. Loading the model again adds
latency to the next request. The server can stay running alongside ComfyUI. To
stop or restart it manually:

```bash
docker compose -f compose.captioning.yml stop captioner
docker compose -f compose.captioning.yml start captioner
```

The container has `restart: "no"`; the app does not start it automatically.

## Local inference (start only when needed)

Keep Vue and Flask running natively as above. ComfyUI runs separately in Docker
with GPU access through NVIDIA Container Toolkit. The container has `restart: "no"`
and is not started automatically by the app.

### 1. Install Docker and enable GPU access (CachyOS / Arch)

Install the NVIDIA driver appropriate for your GPU first; `nvidia-smi` must work
on the host. Then run these once in your terminal:

```bash
sudo pacman -Syu --needed docker docker-compose nvidia-container-toolkit curl
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl start docker
sudo usermod -aG docker "$USER"
```

If Docker was already running when its runtime configuration changed, run
`sudo systemctl restart docker` (this affects other running containers).
Log out and back in to apply the group membership, or run `newgrp docker` for
one terminal. Membership of the docker group grants administrator-level access.
We use `start`, not `enable`, to avoid enabling Docker at boot.
See the [NVIDIA setup guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
for other distributions. Verify the host and Docker before continuing:

```bash
nvidia-smi
docker info
docker compose version
```

### 2. Clone and create the host folders

For a fresh checkout (skip cloning if you already have the repository):

```bash
git clone https://github.com/gflengas/LoRa-Studio.git
cd LoRa-Studio
```

Run the remaining commands from that repository directory. Use your regular
user for these folders and model downloads, so the container can write outputs:

```bash
mkdir -p models/diffusion_models models/text_encoders models/vae models/loras
mkdir -p outputs/comfyui outputs/inference .runtime/comfyui-input .runtime/comfyui-user
```

```text
LoRa-Studio/
├── Frontend/                    # Native Vue app, port 3000
├── backend/                     # Native Flask API, port 5000
├── comfyui/
│   ├── Dockerfile               # Downloads pinned ComfyUI and Python/CUDA dependencies
│   ├── download_models.py       # Resumable model downloads with SHA-256 checks
│   └── models.json              # Official source revisions, filenames and checksums
├── compose.inference.yml        # Starts only ComfyUI, port 8188
├── models/                      # Host files mounted read-only at /opt/ComfyUI/models
│   ├── diffusion_models/        # Z-Image and Qwen generation weights
│   ├── text_encoders/           # Prompt encoders
│   ├── vae/                     # Image decoders
│   └── loras/                   # Local and downloaded LoRA adapters
├── outputs/
│   ├── comfyui/                 # Engine originals, mounted at /data/output
│   └── inference/               # Flask copies and job JSON, served by our API
└── .runtime/
    ├── comfyui-input/           # Mounted at /data/input
    └── comfyui-user/            # Mounted at /data/user; settings, caches and logs
```

Model weights, outputs and runtime data are ignored by Git. ComfyUI source and
its Python environment live inside the Docker image; no host ComfyUI checkout
or Python environment is required. The frontend/backend setup is described above.

### 3. Download the models

Install Python 3 if needed, then run:

```bash
python3 comfyui/download_models.py
```

This downloads **Z-Image Turbo INT8 and Qwen-Image-2.1 Turbo INT8**, including their encoders and VAEs, into the folders above. Allow
about **31.9 GB for these weights**, plus extra space for the Docker image and
outputs. It uses pinned official Comfy Org files from `comfyui/models.json`,
checks sizes and SHA-256 hashes, and renames `.part` files only after verification.
Run the same command to resume an interrupted download; existing complete files
are verified and reused. Do not run two copies of the downloader simultaneously.

### 4. Build and launch ComfyUI

The container defaults to UID/GID 1000. If your IDs differ, run
`export LOCAL_UID=$(id -u) LOCAL_GID=$(id -g)` before the first `up` command.

```bash
docker compose -f compose.inference.yml up --build -d comfyui
docker compose -f compose.inference.yml logs -f comfyui
```

The first build downloads ComfyUI, PyTorch/CUDA and the remaining dependencies;
it can take several minutes. The image includes the compiler needed by Triton.
Press Ctrl+C to leave the log viewer; the container keeps running. Check GPU
access and engine readiness with:

```bash
docker compose -f compose.inference.yml exec comfyui python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
curl --fail http://127.0.0.1:8188/system_stats
```

Both services bind to loopback: ComfyUI's Docker port is accessible only on this
PC, and the native Flask launch above uses `127.0.0.1`. Start the native frontend
and backend using the earlier instructions.

### 5. Use, stop and restart

Wait for ComfyUI to start, then use the refresh icon beside **Base model** on the inference page at
<http://127.0.0.1:3000> and generate an image. ComfyUI itself is available at
<http://127.0.0.1:8188>. Stop it to release GPU memory:

```bash
docker compose -f compose.inference.yml stop comfyui
```

Use `docker compose -f compose.inference.yml start comfyui` for subsequent starts.
If Docker itself is stopped, run `sudo systemctl start docker` first. No boot-time
service enabling is needed. After joining the docker group, open a new login
session or run `newgrp docker` in your terminal.

Models are mounted read-only. Engine outputs remain
in `outputs/comfyui`; Flask copies completed images and job metadata to
`outputs/inference`, so downloaded results remain accessible with ComfyUI stopped.
Polling once after completion is required to copy the result.

### Model discovery and inference settings

Text-to-image supports 512–1024 dimensions in multiples of 64, with 1–4 images.

Both supported packages are discovered through ComfyUI. All three files for a
package must be present and complete; use the filenames below, then click
the refresh icon beside **Base model** on the inference page.

| Model | `models/diffusion_models/` | `models/text_encoders/` | `models/vae/` |
| --- | --- | --- | --- |
| [Z-Image Turbo](https://huggingface.co/Comfy-Org/z_image_turbo) | `z_image_turbo_int8_convrot.safetensors` | `qwen_3_4b.safetensors` | `ae.safetensors` |
| [Qwen-Image-2.1 Turbo](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | `qwen_image_2.1_turbo_int8_convrot.safetensors` | `qwen3vl_8b_int8_convrot.safetensors` | `qwen_image_2.1_vae_bf16.safetensors` |

The six component files total about 31.9 GB.
Download into a `.part` file and rename only when complete. Refresh the model
list after adding files; no `.env` change or restart is needed. Header checks are
cached by file size and modification time. The component profiles select the
matching workflow; arbitrary new architectures still require a workflow.

Selecting a model applies its sampling defaults: Z-Image Turbo uses 8 steps,
and Qwen Turbo uses its fixed official 8-step sigma schedule. Both workflows
use guidance 1 with their required conditioning. Qwen steps are fixed in the UI
and enforced by the API. Precision stays in the backend profiles.

`COMFYUI_URL` can be set in the repository-root `.env`. `MODELS_DIR` optionally
changes the backend's model root; it must match the host directory mounted into
ComfyUI.

API flow: `GET /api/models`, `POST /api/inference` (202 with `jobId`), then
`GET /api/inference/<jobId>` until completed or failed. Completed results contain
local image URLs and seeds. Multiple images use consecutive seeds.

### Using a LoRA for inference

1. Put a complete `.safetensors` adapter in `models/loras/` (subfolders work).
2. Select its base model on **Inference** and press the refresh icon beside
   **LoRA**. Only adapters compatible with that model appear.
3. Select the adapter, set **LoRA strength** (0–2; default 0.8), and use
   **Add trigger words** if the adapter has known triggers. This button adds
   missing triggers to the prompt without repeating them.
4. Generate normally. Choose **None** to use the base model; strength 0 also
   disables the adapter's effect.

Discovery uses ComfyUI's file list and reads safetensors headers without loading
weights. Standard PEFT/Ostris and Kohya transformer LoRAs are identified from
paired matrices and architecture dimensions. Incomplete, unrecognized and
text-encoder adapters are omitted. Qwen-Image 2.1 uses a different architecture
from earlier Qwen-Image models; their LoRAs are excluded. The API revalidates
availability and compatibility before reserving the GPU.

Names and triggers come from embedded metadata or an optional standard
`<filename>.civitai.info` JSON file (`name` and `trainedWords`). No online lookup
is needed during inference. Locally trained adapters are saved into this same
folder; refresh LoRAs after training completes.

The supplied example, [ZiT Gothic Lines](https://civitai.com/models/599757?modelVersionId=2924569),
uses Z-Image Turbo and trigger `G0thicL1nes`. Its file is
`ZiTMythG0thicL1nes.safetensors`; Civitai currently requires login to download it.

The workflow applies `LoraLoaderModelOnly` before model sampling or Qwen's
conditioning cache. `loraId` and `strength` are saved with each inference job.

## Training from the local frontend

1. Open **Training**, enter a LoRA name/trigger word, and select a base model.
   The adjacent refresh icon reloads supported training models from
   `GET /api/training/models`; Z-Image Turbo is currently supported. This list
   is independent of ComfyUI; AI Toolkit downloads/caches its own weights.
2. Optionally fill in the subject characteristics. These values and the trigger
   name are included in the original human/pet/item caption prompt.
3. Browse to a dataset folder on this PC, or paste its absolute path. Click
   **Generate Captions** below the folder picker if captions are needed. Start
   the captioning container first. Images are processed sequentially, including
   subfolders, and each description is saved beside its image as a UTF-8 `.txt`
   file (`photo.jpg` → `photo.txt`). Existing captions are preserved unless
   **Replace existing captions** is selected. Progress, cancellation and recovery
   after refreshing the page are supported.
4. Review captions and the Z-Image Turbo settings (512px, rank-16 defaults).
   The app releases model memory automatically; keep both engine containers up.
5. Start training. The page polls progress, shows logs and local output paths,
   and lets you stop the job. The last job ID is kept in browser storage so
   refreshing the page reconnects to it; training continues independently.

Folder browsing uses `GET /api/training/folders?path=...` on the local backend.
Keep the frontend and API bound to loopback as shown above.

Captioning uses `POST /api/captioning/start` with `datasetPath`, `modelInfo`
(name, type, characteristics string) and optional `overwrite` (default false).
Poll `GET /api/captioning/<captioningId>` for counts and the current filename;
`POST /api/captioning/<captioningId>/cancel` stops after the current request.
Completed captions survive cancellation or a failed image request. Jobs are kept
under `.runtime/captioning/`. If the backend restarts during a job, generate again
with replacement unchecked to continue from existing captions. `LLAMACPP_URL`
optionally overrides the backend's default `http://127.0.0.1:8080` endpoint.

Captioning, local training and image generation share one GPU reservation.
Starting any of them blocks the other actions in the UI and returns HTTP 409
from their start endpoints until the workload and memory cleanup finish. The
reservation is shared across backend workers and survives browser refreshes;
background monitors release it even if the page is closed. `GET /api/gpu`
reports the active operation. ComfyUI unloads its models through `/free`, and
llama.cpp uses `/models/unload`; their containers remain running. CUDA contexts
can retain a small amount of VRAM. Direct requests to the engines' own ports
bypass the app's reservation, so use LoRA Studio for coordinated workloads.

## Local Z-Image Turbo training backend

Build the separate training image once (Docker and NVIDIA setup is shared with
inference). Run Flask from a login session with Docker group access:

```bash
backend/.venv/bin/python -m pip install -r backend/requirements.txt
docker compose -f compose.training.yml --profile training build trainer
```

Flask launches one GPU container per request; it exits when training finishes,
uses `restart: no`, and exposes no ports. The backend frees idle inference and
captioning models before submitting training. An active GPU task blocks other
GPU tasks until it completes. Training and captioning use the local engines.

Use an existing local folder containing JPG/PNG/WebP images and matching UTF-8
`.txt` captions (subfolders are allowed). Include the subject trigger in your
captions. Images must be at least 256px per side. Generate missing captions with
the separate captioning action before training. The backend snapshots the dataset
into the job folder, leaving your originals untouched. No upload is needed.

Send `POST /api/training/start` with the absolute dataset directory:

```json
{
  "modelId": "z-image-turbo",
  "modelInfo": {"name": "person_xyz", "type": "human"},
  "datasetPath": "/absolute/path/to/person-dataset",
  "settings": {
    "steps": 1000,
    "loraRank": 16,
    "loraAlpha": null,
    "learningRate": 0.0001,
    "lrScheduler": "constant",
    "batchSize": 1,
    "gradientAccumulation": 1,
    "resolution": "512",
    "optimizer": "adamw8bit",
    "captionDropoutRate": 0.05,
    "useEma": false,
    "diffOutputPreservation": false,
    "cacheTextEmbeddings": true,
    "transformerOffloadPercent": 0.0,
    "lowVram": true,
    "gradientCheckpointing": true,
    "compileModel": true,
    "skipFirstSample": true,
    "sampleEvery": null,
    "saveEvery": 250,
    "seed": 42
  }
}
```

Settings are optional; the example shows the defaults. Model names use letters,
digits, underscores or hyphens and also serve as trigger words. `resolution`
accepts `512`, `768`, `1024` or a comma-separated combination. Start at 512 on a
16 GB GPU; actual memory use must be checked on the dataset.

- Submission returns HTTP 202 with `trainingId` and `trainingUrl`.
- Poll `GET /api/training/<trainingId>` for status and the last 200 log lines.
- Cancel with `POST /api/training/<trainingId>/cancel`.
- `outputPath` points to the local checkpoint/sample directory. On completion,
  `loraPath` points to the final adapter in `models/loras/`; no download is needed.
- HTTP 400 indicates invalid input; 409 indicates a busy GPU workflow; 503
  indicates unavailable Docker, missing training image or a launch failure.

The pinned AI Toolkit revision uses its v2 Z-Image Turbo training adapter, a
BF16 transformer before the adapter merge, then float8 quantization, gradient
checkpointing, `low_vram` loading, a `constant` learning-rate schedule
(`lrScheduler`, with optional `cosine` / `linear` and optional LoRA EMA via
`useEma`), and block-level `torch.compile` (`compileModel: true`). By default it caches full caption
embeddings, caption-dropout embeddings and preview prompts, unloads the text
encoder before the training loop, and keeps all transformer layers on the GPU
(`transformerOffloadPercent: 0.0`, with layer offloading disabled completely).
Optional Differential Output Preservation (`diffOutputPreservation: true`)
preserves base-model realism by comparing trigger-word outputs against the
generic subject class (automatically disabling cached text embeddings and
keeping text-encoder offloading active). Dataset images are hardlinked into the
job snapshot when on the same filesystem, and VAE latents are cached in a
content-addressed directory under `.runtime/training/cache/latents/` so repeated
experiments on the same dataset skip re-encoding. TorchInductor and Triton
compilation caches persist under `.runtime/training/cache/`, so the one-time
compile cost is reused on future runs. Sampling skips step 0 (`skipFirstSample:
true`) and renders three diverse natural-language preview prompts using the
toolkit's 9-step, guidance-1 Turbo preset at the largest selected training
resolution (`sampleEvery: 0` disables preview sampling).

These quality and speed/VRAM options are available in the Training UI under
**Advanced Options** as well as the API (`loraAlpha`, `lrScheduler`,
`gradientAccumulation`, `useEma`, `diffOutputPreservation`, `compileModel`,
`cacheTextEmbeddings`, `transformerOffloadPercent`, `lowVram`,
`gradientCheckpointing`, `skipFirstSample`, `sampleEvery`). If VRAM runs tight
at higher resolutions or larger batch sizes, raise `transformerOffloadPercent`
(e.g. `0.1` or `0.3`, which automatically re-enables layer offloading); keep
`gradientCheckpointing` enabled on 16 GB GPUs. Settings are saved separately for
each job; existing training containers keep their generated configuration.
The first job downloads the BF16 transformer (about 12.3 GB), adapter, text
encoder, VAE and tokenizer/config files as needed. These can add roughly 21 GB;
the existing INT8 inference checkpoint is not used as the training source.
Downloads require network access and persist for later jobs.

Storage:

- `.runtime/training/<id>/`: prepared dataset, generated config and job status.
- `.runtime/training/cache/`: Hugging Face and compilation caches.
- `outputs/training/<id>/`: checkpoints, samples and optimizer state.
- `models/loras/<id>.safetensors`: receives the final adapter when completion
  is polled. Training weights are retained in the Hugging Face cache above.

Completed results remain available after Docker stops. Stopped containers are
retained for diagnostics; remove a specific one with
`docker rm lora-training-<trainingId>` after completion/cancellation. Do not
remove active containers. Completed LoRAs become available through the inference refresh icon.

## Development

```bash
cd Frontend
npm run typecheck
npm run build
npm run format
```

The build writes static files to `Frontend/dist`. `npm run preview` serves the
build on port 3000 with the same API proxy; stop the dev server first. Deployment
needs a static file server and an `/api` proxy to Flask.

- `Frontend/src/App.vue`: page navigation and shared state.
- `Frontend/src/components/`: feature components using typed Vue bindings.
- `Frontend/src/composables/useModels.ts`: model discovery and selection.
- `Frontend/src/api.ts`: backend requests.
- `Frontend/src/style.css`: shared colors, controls, and responsive layouts.
- `backend/src/api/`: Flask routes and request/response schemas.

The frontend uses Vue state, native controls and fetch without additional UI
or state management libraries.

## Verification scope

The frontend build checks Vue and TypeScript. Run backend tests with
`cd backend && .venv/bin/python -m unittest discover -s tests -v`.
They cover validation, unavailable engines, model filtering, submission/seeds,
image persistence, local dataset handling, training lifecycle and cancellation.

Qwen-Image and Z-Image base-model generation, local Qwen3.6 captioning and a
two-step Z-Image training job have been verified through the app on an RTX
5060 Ti (16 GB). The GPU handoff was checked with both engine servers running;
competing jobs were rejected until the active job and memory cleanup finished.

The training check verifies execution and adapter saving. A full portrait
training run and evaluation of identity quality remain to be done.

## License

[Apache License 2.0](LICENSE.md).
