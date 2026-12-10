import base64
import io
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import httpx
from PIL import Image
from app import app
import src.services.llamacpp_integration as captions
from src.services.caption_prompts import description_prompt
from src.services.ai_toolkit_integration import prepare_dataset


def reply(text="A photo of person_xyz, brown eyes, curly hair.", finish="stop"):
    return httpx.Response(200, request=httpx.Request("POST", "http://localhost/v1/chat/completions"),
                          json={"choices": [{"message": {"content": text}, "finish_reason": finish}]})


class CaptioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("reserve_gpu", "finish_gpu", "mark_gpu_running"):
            override = patch.object(captions, name)
            override.start()
            self.addCleanup(override.stop)
        override = patch.object(captions, "CAPTIONING_DIR", self.root / "jobs")
        override.start()
        self.addCleanup(override.stop)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.client = app.test_client()
        self.body = {"datasetPath": str(self.dataset), "modelInfo": {
            "name": "person_xyz", "type": "human", "characteristics": "eyeColor: brown, age: 35",
        }}

    def image(self, name):
        path = self.dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), "red").save(path)
        return path

    def wait_job(self, job_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/captioning/{job_id}")
            if response.json["status"] not in {"queued", "running"}:
                return response.json
            time.sleep(0.01)
        self.fail("Caption worker did not finish")

    def test_sequential_sidecars_prompt_mime_and_training_compatibility(self):
        self.image("a.png")
        self.image("nested/b.jpg")
        self.image("nested/c.webp")
        (self.dataset / "a.txt").write_text("hand-written caption")
        payloads = []
        clients = []
        def describe(self_client, *args, **kwargs):
            clients.append(self_client)
            payloads.append(kwargs["json"])
            return reply("A photo of person_xyz, brown eyes.\nCurly hair.")
        with patch.object(captions, "check_captioning_engine"), patch.object(captions.httpx.Client, "post", autospec=True, side_effect=describe):
            response = self.client.post("/api/captioning/start", json=self.body)
            self.assertEqual(response.status_code, 202, response.json)
            job = self.wait_job(response.json["captioningId"])
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual((job["total"], job["processed"], job["generated"], job["skipped"]), (3, 3, 2, 1))
        self.assertEqual((self.dataset / "a.txt").read_text(), "hand-written caption")
        self.assertEqual((self.dataset / "nested/b.txt").read_text(), "A photo of person_xyz, brown eyes. Curly hair.\n")
        self.assertEqual(len(payloads), 2)
        self.assertIs(clients[0], clients[1])
        self.assertTrue(payloads[0]["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(payloads[1]["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/webp;base64,"))
        for payload in payloads:
            self.assertEqual(payload["model"], "qwen4-35b")
            self.assertEqual(payload["temperature"], 0.01)
            self.assertEqual(payload["messages"][0]["role"], "system")
            self.assertEqual(payload["messages"][0]["content"],
                             description_prompt("person_xyz", "human", self.body["modelInfo"]["characteristics"]))
            self.assertEqual(payload["messages"][1]["role"], "user")
        snapshot = self.root / "snapshot"
        snapshot.mkdir()
        self.assertEqual(prepare_dataset(str(self.dataset), snapshot), 3)

    def test_large_and_exif_rotated_images_are_prepared_for_fast_captioning(self):
        large = self.dataset / "large.png"
        Image.new("RGB", (2400, 1200), "blue").save(large)
        mime, encoded = captions.encode_image_for_captioning(large)
        self.assertEqual(mime, "image/jpeg")
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
            self.assertEqual(decoded.size, (1024, 512))
        rotated = self.dataset / "rotated.jpg"
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 CW
        Image.new("RGB", (600, 400), "green").save(rotated, exif=exif)
        mime, encoded = captions.encode_image_for_captioning(rotated)
        self.assertEqual(mime, "image/jpeg")
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
            self.assertEqual(decoded.size, (400, 600))
        phone50 = self.dataset / "phone50.png"
        Image.new("L", (6128, 8160), 0).save(phone50)
        mime, encoded = captions.encode_image_for_captioning(phone50)
        self.assertEqual(mime, "image/jpeg")
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
            self.assertEqual(max(decoded.size), 1024)

    def test_overwrite_is_explicit_and_incomplete_response_preserves_existing(self):
        self.image("a.png")
        sidecar = self.dataset / "a.txt"
        sidecar.write_text("original")
        with patch.object(captions, "check_captioning_engine"), patch.object(captions.httpx.Client, "post", return_value=reply(finish="length")):
            response = self.client.post("/api/captioning/start", json={**self.body, "overwrite": True})
            self.assertEqual(self.wait_job(response.json["captioningId"])["status"], "failed")
        self.assertEqual(sidecar.read_text(), "original")
        with patch.object(captions, "check_captioning_engine"), patch.object(captions.httpx.Client, "post", return_value=reply()):
            response = self.client.post("/api/captioning/start", json={**self.body, "overwrite": True})
            self.assertEqual(self.wait_job(response.json["captioningId"])["generated"], 1)
        self.assertTrue(sidecar.read_text().startswith("A photo of person_xyz"))
        self.assertFalse(list(self.dataset.glob(".caption-*")))

    def test_invalid_paths_symlinks_and_colliding_names_rejected_before_llm(self):
        with patch.object(captions, "check_captioning_engine") as engine:
            for path in ("relative", "/", str(self.root / "missing")):
                response = self.client.post("/api/captioning/start", json={**self.body, "datasetPath": path})
                self.assertEqual(response.status_code, 400, response.json)
            self.image("a.png")
            (self.dataset / "a.txt").symlink_to(self.root / "outside.txt")
            self.assertEqual(self.client.post("/api/captioning/start", json=self.body).status_code, 400)
            (self.dataset / "a.txt").unlink()
            self.image("a.jpg")
            response = self.client.post("/api/captioning/start", json=self.body)
            self.assertEqual(response.status_code, 400)
            self.assertIn("Multiple images", response.json["message"])
            engine.assert_not_called()

    def test_unreachable_container_and_unknown_job(self):
        self.image("a.png")
        with patch.object(captions.httpx, "get", side_effect=httpx.ConnectError("offline")):
            response = self.client.post("/api/captioning/start", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertIn("Start the captioning container", response.json["message"])
        self.assertFalse((self.dataset / "a.txt").exists())
        self.assertEqual(self.client.get("/api/captioning/00000000-0000-0000-0000-000000000000").status_code, 404)

    def test_one_job_at_a_time_and_cancel_before_next_image(self):
        self.image("a.png")
        self.image("b.png")
        entered, release = Event(), Event()
        def describe(*args, **kwargs):
            entered.set()
            release.wait(2)
            return reply()
        with patch.object(captions, "check_captioning_engine"), patch.object(captions.httpx.Client, "post", side_effect=describe) as llm:
            response = self.client.post("/api/captioning/start", json=self.body)
            job_id = response.json["captioningId"]
            try:
                self.assertTrue(entered.wait(1))
                self.assertEqual(self.client.post("/api/captioning/start", json=self.body).status_code, 409)
                self.assertEqual(self.client.post(f"/api/captioning/{job_id}/cancel").status_code, 200)
            finally:
                release.set()
            job = self.wait_job(job_id)
            self.assertEqual(job["status"], "cancelled")
            self.assertEqual(llm.call_count, 1)
            self.assertFalse(list(self.dataset.glob("*.txt")))

    def test_all_original_subject_prompts_include_user_information(self):
        for kind, expected in (("human", "variable scene elements"), ("pet", "Collar, accessories"), ("item", "Placement, surface")):
            prompt = description_prompt("subject_xyz", kind, "known characteristics")
            self.assertIn(expected, prompt)
            self.assertIn("subject_xyz", prompt)
            self.assertIn("known characteristics", prompt)

    def test_subject_formatter_turns_key_value_characteristics_into_natural_prose(self):
        from src.services.caption_prompts import format_subject_description
        self.assertEqual(
            format_subject_description("human", "age: 30, gender: male, eyeColor: brown, bodyType: average, ethnicity: white"),
            "a 30-year-old white man with brown eyes and an average build",
        )
        self.assertEqual(format_subject_description("human", ""), "a person")
        self.assertEqual(
            format_subject_description("pet", "species: Dog, color: Golden, distinctiveTrait: Fluffy tail"),
            "a golden dog with fluffy tail",
        )
        self.assertEqual(format_subject_description("item", "purpose: Espresso machine"), "an espresso machine")
        self.assertEqual(format_subject_description("item", ""), "an object")
        prompt = description_prompt("person_xyz", "human", "")
        self.assertIn('"A photo of person_xyz, a person"', prompt)
        self.assertNotIn("person_xyz, ,", prompt)

    def test_interrupted_job_reports_failure_and_keeps_saved_captions(self):
        self.image("a.png")
        (self.dataset / "a.txt").write_text("saved before restart")
        captions.CAPTIONING_DIR.mkdir()
        job_id = "00000000-0000-0000-0000-000000000001"
        job = {"captioningId": job_id, "status": "running", "generated": 1}
        (captions.CAPTIONING_DIR / f"{job_id}.json").write_text(json.dumps(job))
        (captions.CAPTIONING_DIR / ".active").write_text(job_id)
        response = self.client.get(f"/api/captioning/{job_id}")
        self.assertEqual(response.json["status"], "failed")
        self.assertEqual((self.dataset / "a.txt").read_text(), "saved before restart")


if __name__ == "__main__":
    unittest.main()
