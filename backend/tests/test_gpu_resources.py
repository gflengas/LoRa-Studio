from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import httpx
from PIL import Image
from app import app
from src.services import gpu_resources as gpu, comfy_integration as comfy, llamacpp_integration as captions


class GpuResourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for module, name, value in ((gpu, "GPU_DIR", self.root / "gpu"),
                                    (captions, "CAPTIONING_DIR", self.root / "captions")):
            override = patch.object(module, name, value)
            override.start()
            self.addCleanup(override.stop)
        override = patch.object(gpu, "release_models")
        self.release_models = override.start()
        self.addCleanup(override.stop)
        self.client = app.test_client()
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        Image.new("RGB", (512, 512)).save(self.dataset / "image.png")
        self.body = {"datasetPath": str(self.dataset), "modelInfo": {"name": "person", "type": "human"}}

    def test_all_start_routes_reject_every_other_workload(self):
        catalog = {"models": [{"id": "z-image-turbo"}]}
        with patch.object(comfy, "get_models", return_value=catalog), patch.object(comfy, "call_comfy") as engine:
            for owner in ("captioning", "training", "inference"):
                with gpu.gpu_operation(owner):
                    state = self.client.get("/api/gpu").json
                    self.assertTrue(state["busy"])
                    self.assertEqual(state["operation"], owner)
                    for url, body in (
                        ("/api/captioning/start", self.body),
                        ("/api/training/start", self.body),
                        ("/api/inference", {"modelId": "z-image-turbo", "prompt": "A portrait"}),
                    ):
                        response = self.client.post(url, json=body)
                        self.assertEqual(response.status_code, 409, (owner, url, response.json))
                        self.assertIn(owner, response.json["message"])
                self.assertFalse(self.client.get("/api/gpu").json["busy"])
            engine.assert_not_called()

    def test_failed_request_releases_memory_before_next_workload(self):
        with self.assertRaisesRegex(ValueError, "invalid"):
            with gpu.gpu_operation("training"):
                raise ValueError("invalid dataset")
        self.assertFalse(gpu.gpu_status()["busy"])
        self.assertEqual(self.release_models.call_count, 2)  # Before and after the job.
        with gpu.gpu_operation("captioning"):
            self.assertTrue(gpu.gpu_status()["busy"])

    def test_failed_unload_keeps_gpu_blocked_until_cleanup_succeeds(self):
        lease = gpu.reserve_gpu("captioning")
        self.release_models.side_effect = gpu.GpuUnavailable("cleanup pending")
        gpu.finish_gpu(lease)
        self.assertTrue(gpu.gpu_status()["busy"])
        with self.assertRaises(gpu.GpuUnavailable):
            gpu.reserve_gpu("training")
        self.release_models.side_effect = None
        self.assertFalse(gpu.gpu_status()["busy"])

    def test_backend_restart_adopts_running_job_and_releases_without_browser(self):
        lease = gpu.reserve_gpu("training")
        gpu.watch_gpu(lease, "test-job")
        gpu.unlock(lease)  # Simulate the old Flask process exiting.
        running = Event()
        running.set()
        with patch.object(gpu, "workload_running", side_effect=lambda state: running.is_set()):
            self.assertTrue(gpu.gpu_status()["busy"])
            with self.assertRaises(gpu.GpuBusy):
                gpu.reserve_gpu("captioning")
            running.clear()
            deadline = time.monotonic() + 3
            while gpu.gpu_status()["busy"] and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(gpu.gpu_status()["busy"])


class EngineCleanupTests(unittest.TestCase):
    def response(self, data):
        return httpx.Response(200, json=data)

    def test_unloads_both_models_and_allows_small_cuda_allocator_pool(self):
        unloaded = {"data": [{"id": "qwen3.6-35b", "status": {"value": "unloaded"}}]}
        loaded = {"data": [{"id": "qwen3.6-35b", "status": {"value": "loaded"}}]}
        replies = [self.response({"queue_running": [], "queue_pending": []}),
                   httpx.Response(200), self.response({"devices": [{"torch_vram_total": 64 * 1024**2}]}),
                   self.response(loaded), self.response({"success": True}), self.response(unloaded)]
        with patch.object(gpu, "engine_request", side_effect=replies) as engine, patch.object(gpu.time, "sleep"):
            gpu.release_models()
        calls = engine.call_args_list
        self.assertTrue(calls[1].args[1].endswith("/free"))
        self.assertEqual(calls[1].kwargs["json"], {"unload_models": True, "free_memory": True})
        self.assertTrue(calls[4].args[1].endswith("/models/unload"))
        self.assertEqual(calls[4].kwargs["json"], {"model": "qwen3.6-35b"})

    def test_external_comfy_work_is_never_interrupted(self):
        with patch.object(gpu, "engine_request", return_value=self.response({"queue_running": [[1, "job"]]})) as engine:
            with self.assertRaises(gpu.GpuBusy):
                gpu.release_models()
            self.assertEqual(engine.call_count, 1)


if __name__ == "__main__":
    unittest.main()
