"""One GPU workload across Flask workers; engines may stay running while idle."""
from contextlib import contextmanager
import fcntl
import json
import logging
import os
import subprocess
from threading import Thread
import time
from uuid import uuid4

import httpx
from src.config import GPU_DIR, COMFYUI_URL, LLAMACPP_URL


class GpuBusy(RuntimeError):
    pass


class GpuUnavailable(RuntimeError):
    pass


def read_state():
    path = GPU_DIR / "state.json"
    return json.loads(path.read_text()) if path.exists() else {"busy": False}


def write_state(state):
    temporary = GPU_DIR / "state.tmp"
    temporary.write_text(json.dumps(state))
    temporary.replace(GPU_DIR / "state.json")


def engine_request(method, url, *, optional=False, **kwargs):
    try:
        response = httpx.request(method, url, timeout=15, **kwargs)
        response.raise_for_status()
        return response
    except httpx.ConnectError as exc:
        if optional:
            return None  # A stopped engine has no loaded model to free.
        raise GpuUnavailable("Cannot check the active GPU engine. Restore its connection before starting another task.") from exc
    except httpx.HTTPError as exc:
        raise GpuUnavailable("Could not release or check GPU resources. Check the engine containers and retry.") from exc


def release_models():
    """Unload weights without stopping either server. Never interrupt ComfyUI work."""
    queue = engine_request("GET", f"{COMFYUI_URL}/queue", optional=True)
    if queue is not None:
        data = queue.json()
        if data.get("queue_running") or data.get("queue_pending"):
            raise GpuBusy("Image generation is running in ComfyUI. Wait for it to finish.")
        engine_request("POST", f"{COMFYUI_URL}/free", json={"unload_models": True, "free_memory": True})
        # /free schedules cleanup on ComfyUI's worker and returns an empty body.
        time.sleep(0.3)
        deadline = time.monotonic() + 20
        while True:
            stats = engine_request("GET", f"{COMFYUI_URL}/system_stats").json()
            # cudaMallocAsync retains a small allocator pool even after unloading.
            if all(device.get("torch_vram_total", 0) <= 128 * 1024**2 for device in stats.get("devices", [])):
                break
            if time.monotonic() >= deadline:
                raise GpuUnavailable("ComfyUI has not released its model memory yet. Wait and retry.")
            time.sleep(0.2)

    models = engine_request("GET", f"{LLAMACPP_URL}/models", optional=True)
    if models is not None:
        for model in models.json().get("data", []):
            if model.get("status", {}).get("value") not in {"unloaded", "failed"}:
                engine_request("POST", f"{LLAMACPP_URL}/models/unload", json={"model": model["id"]})
        deadline = time.monotonic() + 20
        while any(model.get("status", {}).get("value") not in {"unloaded", "failed"}
                  for model in engine_request("GET", f"{LLAMACPP_URL}/models").json().get("data", [])):
            if time.monotonic() >= deadline:
                raise GpuUnavailable("llama.cpp has not released its model yet. Recreate the captioning container with the current Compose configuration.")
            time.sleep(0.2)


def workload_running(state):
    if state["operation"] == "training" and state.get("jobId"):
        try:
            result = subprocess.run(["docker", "inspect", "--format", "{{json .State}}",
                                     f"lora-training-{state['jobId']}"], capture_output=True, text=True, timeout=10)
            if result.returncode:
                daemon = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                        capture_output=True, text=True, timeout=10)
                if daemon.returncode:
                    raise GpuUnavailable("Cannot reach Docker to check the training job.")
                return False
            container = json.loads(result.stdout)
            return container.get("Running") or container.get("Status") in {"restarting", "paused"}
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GpuUnavailable("Cannot check the training container. Check Docker and retry.") from exc
    if state["operation"] == "inference" and state.get("jobId"):
        queue = engine_request("GET", f"{COMFYUI_URL}/queue").json()
        return bool(queue.get("queue_running") or queue.get("queue_pending"))
    # Caption workers hold the lock for the entire dataset. An unlocked caption
    # reservation means its backend died; unload that orphan before proceeding.
    return False


def unlock(lease):
    fcntl.flock(lease["lock"], fcntl.LOCK_UN)
    lease["lock"].close()


def finish_gpu(lease):
    state = lease["state"]
    try:
        state.update(phase="releasing", message="Releasing GPU memory…")
        write_state(state)
        release_models()
        write_state({"busy": False})
    except (GpuBusy, GpuUnavailable) as exc:
        # Keep a recoverable reservation if cleanup fails; never allow overlap.
        state.update(message=str(exc))
        write_state(state)
        logging.warning("GPU cleanup pending: %s", exc)
    finally:
        unlock(lease)


def monitor_gpu(lease):
    while True:
        try:
            if not workload_running(lease["state"]):
                break
        except GpuUnavailable as exc:
            lease["state"]["message"] = str(exc)
            write_state(lease["state"])
        time.sleep(1)
    finish_gpu(lease)


def mark_gpu_running(lease, job_id):
    lease["state"].update(jobId=job_id, phase="running")
    write_state(lease["state"])


def watch_gpu(lease, job_id):
    mark_gpu_running(lease, job_id)
    lease["watch"] = True


def locked_lease():
    GPU_DIR.mkdir(parents=True, exist_ok=True)
    lock = (GPU_DIR / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {"lock": lock, "state": read_state()}
    except BaseException:
        lock.close()
        raise


def recover_gpu(lease):
    if lease["state"].get("busy"):
        if workload_running(lease["state"]):
            Thread(target=monitor_gpu, args=(lease,), daemon=True).start()
            lease["transferred"] = True
            return False  # The monitor now owns the lock, including after a restart.
        release_models()
        write_state({"busy": False})
    return True


def gpu_status():
    try:
        lease = locked_lease()
    except BlockingIOError:
        return read_state()
    try:
        if not recover_gpu(lease):
            return lease["state"]
        unlock(lease)
        return {"busy": False}
    except (GpuBusy, GpuUnavailable) as exc:
        state = {**lease["state"], "busy": True, "message": str(exc)}
        unlock(lease)
        return state


def reserve_gpu(operation):
    try:
        lease = locked_lease()
    except BlockingIOError as exc:
        state = read_state()
        raise GpuBusy(f"GPU busy: {state.get('operation', 'another task')}. Wait for it to finish or cancel it first.") from exc
    try:
        if not recover_gpu(lease):
            raise GpuBusy(f"GPU busy: {lease['state']['operation']}. Wait for it to finish.")
        lease["state"] = {"busy": True, "operation": operation, "reservationId": str(uuid4()),
                          "ownerPid": os.getpid(), "phase": "preparing", "jobId": None}
        write_state(lease["state"])
        release_models()
        return lease
    except BaseException:
        # recover_gpu transfers ownership only when it starts a monitor.
        if not lease.get("transferred") and not lease["lock"].closed:
            unlock(lease)
        raise


@contextmanager
def gpu_operation(operation):
    lease = reserve_gpu(operation)
    try:
        yield lease
    finally:
        if lease.get("watch"):
            Thread(target=monitor_gpu, args=(lease,), daemon=True).start()
        else:
            finish_gpu(lease)
