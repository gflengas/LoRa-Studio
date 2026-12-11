import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from app import app
import src.services.comfy_integration as comfy
import src.api.routes as routes


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "inference"
        self.comfy_output = Path(self.temp.name) / "comfyui"
        self.output.mkdir()
        self.comfy_output.mkdir()
        for name in ("gpu_operation", "watch_gpu"):
            override = patch.object(comfy, name)
            override.start()
            self.addCleanup(override.stop)
        for module in (comfy, routes):
            override = patch.object(module, "INFERENCE_OUTPUT", self.output)
            override.start()
            self.addCleanup(override.stop)
        comfy_out_override = patch.object(comfy, "COMFYUI_OUTPUT", self.comfy_output)
        comfy_out_override.start()
        self.addCleanup(comfy_out_override.stop)
        self.client = app.test_client()
        self.body = {"modelId": "z-image-turbo", "prompt": "A portrait photograph", "seed": 0}

    def test_invalid_settings_do_not_reach_engine(self):
        with patch.object(comfy, "call_comfy") as engine:
            for changes in ({"width": 513}, {"width": 1280, "height": 1280}, {"images": 5}, {"prompt": " "}, {"seed": -1},
                            {"negativePrompt": "blur"}, {"guidance": 7}, {"modelId": "unsupported"}):
                result = self.client.post("/api/inference", json={**self.body, **changes})
                self.assertEqual(result.status_code, 400)
            self.assertEqual(self.client.post("/api/inference", data="not json").status_code, 400)
            engine.assert_not_called()

    def test_portrait_and_landscape_aspect_presets_are_accepted(self):
        job_id = str(uuid4())
        with patch.object(comfy, "get_models", return_value={"models": [{"id": "z-image-turbo"}]}), \
                patch.object(comfy, "call_comfy", return_value={"prompt_id": job_id}):
            for width, height in ((832, 1216), (896, 1152), (1216, 832)):
                res = self.client.post("/api/inference", json={**self.body, "width": width, "height": height})
                self.assertEqual(res.status_code, 202, res.json)

    def test_stopped_engine_returns_actionable_error(self):
        with patch.object(comfy, "call_comfy", side_effect=httpx.ConnectError("offline")):
            response = self.client.get("/api/models")
            self.assertEqual(response.status_code, 503)
            self.assertIn("Start", response.json["message"])

    def test_submission_preserves_seed_zero_and_rejects_unknown_model(self):
        job_id = str(uuid4())
        with patch.object(comfy, "get_models", return_value={"models": [{"id": "z-image-turbo"}]}):
            with patch.object(comfy, "call_comfy", return_value={"prompt_id": job_id}) as engine:
                response = self.client.post("/api/inference", json={**self.body, "images": 2})
                self.assertEqual(response.status_code, 202)
                graph = engine.call_args.kwargs["json"]["prompt"]
                self.assertEqual(graph["10"]["inputs"]["seed"], 0)
                self.assertEqual(graph["13"]["inputs"]["seed"], 1)
                self.assertEqual(self.client.post("/api/inference", json={**self.body, "modelId": "bad"}).status_code, 400)
                self.assertEqual(self.client.post("/api/inference", json={**self.body, "loraId": "unsupported"}).status_code, 400)
                self.assertEqual(engine.call_count, 1)

    def test_completed_image_survives_engine_shutdown(self):
        job_id = str(uuid4())
        (self.output / f"{job_id}.json").write_text(json.dumps({
            "seed": 123, "settings": {"width": 1024, "height": 768, "images": 1}
        }))
        history = {job_id: {"status": {"completed": True, "status_str": "success"},
                           "outputs": {"12": {"images": [{"filename": "test.png", "subfolder": ""}]}}}}
        image = httpx.Response(200, content=b"png-image", request=httpx.Request("GET", "http://localhost/view"))
        with patch.object(comfy, "call_comfy", return_value=history), patch.object(comfy.httpx, "get", return_value=image):
            response = self.client.get(f"/api/inference/{job_id}")
            self.assertEqual(response.json["status"], "completed")
            url = response.json["images"][0]["url"]
        with patch.object(comfy, "call_comfy", side_effect=AssertionError("Engine should not be needed")):
            self.assertEqual(self.client.get(f"/api/inference/{job_id}").json["status"], "completed")
            with self.client.get(url) as image_response:
                self.assertEqual(image_response.data, b"png-image")
        self.assertEqual(self.client.get(f"/api/inference/images/{job_id}.json").status_code, 404)
        self.assertEqual(self.client.get(f"/api/inference/{uuid4()}").status_code, 404)

    def test_running_generation_streams_completed_partial_images(self):
        job_id = str(uuid4())
        (self.output / f"{job_id}.json").write_text(json.dumps({
            "seed": 100, "settings": {"width": 896, "height": 1152, "images": 3}
        }))
        comfy_dir = self.comfy_output / "LoRA-Studio"
        comfy_dir.mkdir(parents=True)
        valid_png = comfy.PNG_SIGNATURE + b"IHDRdata" + comfy.PNG_IEND
        # Image 0 is finished, image 1 is still being written (truncated), image 2 hasn't started.
        (comfy_dir / f"{job_id}_0_00001_.png").write_bytes(valid_png)
        (comfy_dir / f"{job_id}_1_00001_.png").write_bytes(comfy.PNG_SIGNATURE + b"partial")

        def fake_comfy(method, path, **kwargs):
            if path.startswith("/history/"):
                return {}
            if path == "/queue":
                return {"queue_running": [[0, job_id]], "queue_pending": []}
            raise AssertionError(f"Unexpected call {path}")

        with patch.object(comfy, "call_comfy", side_effect=fake_comfy):
            res = self.client.get(f"/api/inference/{job_id}")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["status"], "running")
            self.assertEqual(res.json["completedCount"], 1)
            self.assertEqual(res.json["totalCount"], 3)
            self.assertEqual(len(res.json["images"]), 1)
            self.assertEqual(res.json["images"][0]["seed"], 100)
            with self.client.get(res.json["images"][0]["url"]) as img_res:
                self.assertEqual(img_res.data, valid_png)

        # Once image 1 finishes flushing, it streams on the next poll.
        (comfy_dir / f"{job_id}_1_00001_.png").write_bytes(valid_png)
        with patch.object(comfy, "call_comfy", side_effect=fake_comfy):
            res = self.client.get(f"/api/inference/{job_id}")
            self.assertEqual(res.json["completedCount"], 2)
            self.assertEqual([img["seed"] for img in res.json["images"]], [100, 101])


if __name__ == "__main__":
    unittest.main()
