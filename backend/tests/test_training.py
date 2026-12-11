import json
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from PIL import Image
from app import app
import src.api.routes as routes
import src.services.ai_toolkit_integration as training


def result(stdout="", code=0, stderr=""):
    return CompletedProcess([], code, stdout, stderr)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("gpu_operation", "watch_gpu"):
            override = patch.object(training, name)
            override.start()
            self.addCleanup(override.stop)
        for module in (training, routes):
            for name, relative in (("MODELS_DIR", "models"),
                                   ("TRAINING_DIR", "jobs"), ("TRAINING_OUTPUT", "output")):
                if hasattr(module, name):
                    override = patch.object(module, name, self.root / relative)
                    override.start()
                    self.addCleanup(override.stop)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.client = app.test_client()
        self.body = {"modelInfo": {"name": "person_xyz", "type": "human"},
                     "datasetPath": str(self.dataset)}

    def prepare_images(self):
        Image.new("RGB", (512, 512), "red").save(self.dataset / "photo.png")
        (self.dataset / "photo.txt").write_text("person_xyz wearing a red shirt")

    def start(self):
        self.prepare_images()
        with patch.object(training, "call_docker", return_value=result()) as docker:
            response = self.client.post("/api/training/start", json=self.body)
        self.assertEqual(response.status_code, 202, response.json)
        return response.json, docker

    def test_folder_browser_returns_directories_and_validates_paths(self):
        (self.dataset / "portraits").mkdir()
        (self.dataset / ".hidden").mkdir()
        (self.dataset / "photo.txt").write_text("caption")
        (self.dataset / "linked").symlink_to(self.root, target_is_directory=True)
        with patch.object(training, "call_docker") as docker:
            response = self.client.get("/api/training/folders", query_string={"path": str(self.dataset)})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["path"], str(self.dataset))
            self.assertEqual(response.json["parent"], str(self.root))
            self.assertEqual(response.json["folders"], [{"name": "portraits", "path": str(self.dataset / "portraits")}])
            for path, expected in (("relative", 400), (str(self.dataset / "missing"), 404),
                                   (str(self.dataset / "photo.txt"), 400), ("/bad\0path", 400)):
                response = self.client.get("/api/training/folders", query_string={"path": path})
                self.assertEqual(response.status_code, expected)
            docker.assert_not_called()

    def test_training_catalog_is_independent_of_comfyui_and_docker(self):
        with patch.object(training, "call_docker") as docker, patch.object(routes, "get_models") as comfy:
            response = self.client.get("/api/training/models")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["models"], [
                {"id": "z-image-turbo", "name": "Z-Image Turbo"},
                {"id": "flux-1-dev", "name": "FLUX.1 Dev"},
            ])
            docker.assert_not_called()
            comfy.assert_not_called()

    def test_local_validation_rejects_invalid_or_obsolete_options_before_docker(self):
        with patch.object(training, "call_docker") as docker:
            for changes in ({"settings": {"steps": -1}}, {"settings": {"resolution": "513"}},
                            {"settings": {"learningRate": float("nan")}},
                            {"settings": {"cacheTextEmbeddings": "true"}},
                            {"settings": {"transformerOffloadPercent": -0.1}},
                            {"settings": {"transformerOffloadPercent": 1.1}},
                            {"settings": {"transformerOffloadPercent": float("nan")}},
                            {"settings": {"transformerOffloadPercent": float("inf")}},
                            {"settings": {"lowVram": "false"}},
                            {"settings": {"gradientCheckpointing": "false"}},
                            {"settings": {"compileModel": "true"}},
                            {"settings": {"skipFirstSample": "true"}},
                            {"settings": {"sampleEvery": -1}},
                            {"settings": {"sampleEvery": "250"}},
                            {"settings": {"loraAlpha": 0}},
                            {"settings": {"loraAlpha": 129}},
                            {"settings": {"gradientAccumulation": 0}},
                            {"settings": {"gradientAccumulation": 9}},
                            {"settings": {"lrScheduler": "invalid"}},
                            {"settings": {"useEma": "true"}},
                            {"settings": {"diffOutputPreservation": "false"}},
                            {"settings": {"autoCaptioning": True}}, {"settings": {"autoCaptioning": False}},
                            {"modelInfo": {"name": "../../escape"}}, {"modelId": "qwen"}, {"engine": "unknown"}):
                response = self.client.post("/api/training/start", json={**self.body, **changes})
                self.assertEqual(response.status_code, 400, response.json)
            docker.assert_not_called()

    def test_dataset_rejects_missing_captions_symlinks_and_nonlocal_paths(self):
        self.prepare_images()
        (self.dataset / "photo.txt").unlink()
        with patch.object(training, "call_docker", return_value=result()) as docker:
            response = self.client.post("/api/training/start", json=self.body)
            self.assertEqual(response.status_code, 400, response.json)
            self.assertFalse(any(call.args[0] == "create" for call in docker.call_args_list))
        outside = self.root / "caption.txt"
        outside.write_text("caption")
        (self.dataset / "photo.txt").symlink_to(outside)
        with patch.object(training, "call_docker", return_value=result()):
            response = self.client.post("/api/training/start", json=self.body)
            self.assertEqual(response.status_code, 400)
            (self.dataset / "photo.txt").unlink()
            (self.dataset / "photo.txt").write_text("person_xyz")
            Image.new("RGB", (512, 512), "blue").save(self.dataset / "photo.jpg")
            response = self.client.post("/api/training/start", json=self.body)
            self.assertEqual(response.status_code, 400)
            self.assertIn("Multiple images", response.json["message"])
            for path in ("relative/dataset", "/", str(self.root / "missing")):
                response = self.client.post("/api/training/start", json={**self.body, "datasetPath": path})
                self.assertEqual(response.status_code, 400)

    def test_submission_maps_settings_and_preserves_captions(self):
        job, docker = self.start()
        folder = training.TRAINING_DIR / job["trainingId"]
        self.assertEqual((folder / "dataset/image_0000.txt").read_text(), "person_xyz wearing a red shirt")
        self.assertEqual((folder / "dataset/image_0000.png").stat().st_ino, (self.dataset / "photo.png").stat().st_ino)
        config = json.loads((folder / "config.json").read_text())["config"]["process"][0]
        self.assertEqual(config["train"]["lr"], 1e-4)
        self.assertEqual(config["train"]["lr_scheduler"], "constant")
        self.assertEqual(config["train"]["gradient_accumulation"], 1)
        self.assertEqual(config["train"]["ema_config"], {"use_ema": False})
        self.assertFalse(config["train"]["diff_output_preservation"])
        self.assertTrue(config["train"]["cache_text_embeddings"])
        self.assertTrue(config["train"]["gradient_checkpointing"])
        self.assertTrue(config["train"]["skip_first_sample"])
        self.assertFalse(config["train"]["disable_sampling"])
        self.assertFalse(config["train"].get("unload_text_encoder", False))
        self.assertEqual(config["network"]["linear"], 16)
        self.assertEqual(config["network"]["linear_alpha"], 16)
        self.assertEqual(config["datasets"][0]["resolution"], [512])
        self.assertEqual(config["datasets"][0]["caption_dropout_rate"], 0.05)
        self.assertEqual(config["model"]["arch"], "zimage")
        self.assertTrue(config["model"]["low_vram"])
        self.assertTrue(config["model"]["compile"])
        self.assertTrue(config["model"]["block_compile"])
        self.assertFalse(config["model"]["layer_offloading"])
        self.assertEqual(config["model"]["layer_offloading_transformer_percent"], 0.0)
        self.assertEqual(config["model"]["layer_offloading_text_encoder_percent"], 0.0)
        self.assertIn("_bf16", config["model"]["name_or_path"])
        self.assertIn("_v2.safetensors", config["model"]["assistant_lora_path"])
        self.assertEqual(config["sample"]["guidance_scale"], 1)
        create = next(call.args for call in docker.call_args_list if call.args[0] == "create")
        self.assertIn("SEED=42", create)
        self.assertIn("TORCHINDUCTOR_CACHE_DIR=/cache/inductor", create)
        self.assertIn("TRITON_CACHE_DIR=/cache/triton", create)
        self.assertTrue(any(arg.endswith(",dst=/job/dataset/_latent_cache") for arg in create))
        self.assertNotIn("--rm", create)

    def test_performance_options_are_saved_for_each_job(self):
        self.prepare_images()
        configs = []
        cases = (
            ({"cacheTextEmbeddings": False, "transformerOffloadPercent": 0.3}, True, 1.0, False, 250),
            ({"cacheTextEmbeddings": True, "transformerOffloadPercent": 0.1}, True, 1.0, False, 250),
            ({"cacheTextEmbeddings": True, "transformerOffloadPercent": 0, "lowVram": False,
              "gradientCheckpointing": False, "compileModel": False, "skipFirstSample": False, "sampleEvery": 0}, False, 0.0, True, 1),
            ({"sampleEvery": 500}, False, 0.0, False, 500),
        )
        for overrides, expected_offload, expected_te_offload, expected_disable_sampling, expected_sample_every in cases:
            with self.subTest(overrides=overrides):
                with patch.object(training, "call_docker", return_value=result()):
                    response = self.client.post("/api/training/start", json={**self.body, "settings": overrides})
                self.assertEqual(response.status_code, 202, response.json)
                path = training.TRAINING_DIR / response.json["trainingId"] / "config.json"
                saved = path.read_text()
                config = json.loads(saved)["config"]["process"][0]
                self.assertEqual(config["model"]["layer_offloading"], expected_offload)
                self.assertEqual(config["model"]["layer_offloading_text_encoder_percent"], expected_te_offload)
                self.assertEqual(config["train"]["disable_sampling"], expected_disable_sampling)
                self.assertEqual(config["sample"]["sample_every"], expected_sample_every)
                if "lowVram" in overrides:
                    self.assertEqual(config["model"]["low_vram"], overrides["lowVram"])
                if "gradientCheckpointing" in overrides:
                    self.assertEqual(config["train"]["gradient_checkpointing"], overrides["gradientCheckpointing"])
                if "compileModel" in overrides:
                    self.assertEqual(config["model"]["compile"], overrides["compileModel"])
                    self.assertEqual(config["model"]["block_compile"], overrides["compileModel"])
                if "skipFirstSample" in overrides:
                    self.assertEqual(config["train"]["skip_first_sample"], overrides["skipFirstSample"])
                configs.append((path, saved))
        for path, saved in configs:
            self.assertEqual(path.read_text(), saved)

    def test_identical_datasets_reuse_latent_cache_and_changes_invalidate_it(self):
        self.prepare_images()
        mounts = []
        for _ in range(2):
            with patch.object(training, "call_docker", return_value=result()) as docker:
                response = self.client.post("/api/training/start", json=self.body)
                self.assertEqual(response.status_code, 202)
                create = next(call.args for call in docker.call_args_list if call.args[0] == "create")
                mounts.append(next(arg for arg in create if arg.endswith(",dst=/job/dataset/_latent_cache")))
        self.assertEqual(mounts[0], mounts[1])
        Image.new("RGB", (512, 512), "green").save(self.dataset / "photo.png")
        with patch.object(training, "call_docker", return_value=result()) as docker:
            response = self.client.post("/api/training/start", json=self.body)
            self.assertEqual(response.status_code, 202)
            create = next(call.args for call in docker.call_args_list if call.args[0] == "create")
            changed_mount = next(arg for arg in create if arg.endswith(",dst=/job/dataset/_latent_cache"))
        self.assertNotEqual(mounts[0], changed_mount)

    def test_portrait_preview_uses_subject_context_and_training_resolution(self):
        request = routes.LocalTrainingRequest.model_validate({
            **self.body,
            "modelInfo": {"name": "person_xyz", "type": "human",
                          "characteristics": "age: 30, gender: male, eyeColor: brown, bodyType: average, ethnicity: white"},
            "settings": {"resolution": "768"},
        })
        config = training.build_training_config(request, str(uuid4()))["config"]["process"][0]
        self.assertEqual(config["datasets"][0]["resolution"], [768])
        self.assertEqual((config["sample"]["width"], config["sample"]["height"]), (768, 768))
        prompts = config["sample"]["prompts"]
        self.assertEqual(len(prompts), 3)
        for prompt in prompts:
            self.assertIn("person_xyz, a 30-year-old white man with brown eyes and an average build", prompt)
            self.assertNotIn("eyeColor:", prompt)

    def test_phase_a_quality_options_and_dop_disables_cached_embeddings(self):
        request = routes.LocalTrainingRequest.model_validate({
            **self.body,
            "modelInfo": {"name": "person_xyz", "type": "human"},
            "settings": {
                "loraRank": 16,
                "loraAlpha": 8,
                "lrScheduler": "cosine",
                "gradientAccumulation": 2,
                "useEma": True,
                "diffOutputPreservation": True,
                "cacheTextEmbeddings": True,
                "transformerOffloadPercent": 0.0,
            },
        })
        config = training.build_training_config(request, str(uuid4()))["config"]["process"][0]
        self.assertEqual(config["network"]["linear_alpha"], 8)
        self.assertEqual(config["train"]["lr_scheduler"], "cosine")
        self.assertEqual(config["train"]["gradient_accumulation"], 2)
        self.assertEqual(config["train"]["ema_config"], {"use_ema": True, "ema_decay": 0.99})
        self.assertTrue(config["train"]["diff_output_preservation"])
        self.assertEqual(config["train"]["diff_output_preservation_class"], "person")
        self.assertEqual(config["train"]["diff_output_preservation_multiplier"], 1.0)
        # DOP is mutually exclusive with cached embeddings and keeps TE layer offloading on.
        self.assertFalse(config["train"]["cache_text_embeddings"])
        self.assertTrue(config["model"]["layer_offloading"])
        self.assertEqual(config["model"]["layer_offloading_text_encoder_percent"], 1.0)
        linear_req = routes.LocalTrainingRequest.model_validate({**self.body, "settings": {"lrScheduler": "linear"}})
        linear_cfg = training.build_training_config(linear_req, str(uuid4()))["config"]["process"][0]
        self.assertEqual(linear_cfg["train"]["lr_scheduler_params"], {"start_factor": 1.0, "end_factor": 0.0})

    def test_fifty_megapixel_images_are_accepted_and_oversized_rejected(self):
        path = self.dataset / "phone50mp.png"
        Image.new("L", (6128, 8160), 0).save(path)
        (self.dataset / "phone50mp.txt").write_text("person_xyz outdoors")
        out = self.root / "snap50"
        out.mkdir()
        self.assertEqual(training.prepare_dataset(str(self.dataset), out), 1)
        Image.new("L", (7500, 7500), 0).save(path)
        out2 = self.root / "snap56"
        out2.mkdir()
        with self.assertRaisesRegex(ValueError, "55 megapixels"):
            training.prepare_dataset(str(self.dataset), out2)

    def test_unavailable_and_busy_engines(self):
        with patch.object(training, "call_docker", return_value=result(code=1)):
            self.assertEqual(self.client.post("/api/training/start", json=self.body).status_code, 503)
        with patch.object(training, "call_docker", side_effect=[result(), result(code=1)]):
            response = self.client.post("/api/training/start", json=self.body)
            self.assertEqual(response.status_code, 503)
            self.assertIn("build trainer", response.json["message"])
        for calls in ([result(), result(), result("active")],):
            with patch.object(training, "call_docker", side_effect=calls):
                self.assertEqual(self.client.post("/api/training/start", json=self.body).status_code, 409)

    def test_exit_zero_without_artifact_is_failed(self):
        job, _ = self.start()
        state = {"Running": False, "Status": "exited", "ExitCode": 0}
        with patch.object(training, "call_docker", side_effect=[result(json.dumps(state)), result("finished")]):
            response = self.client.get(job["trainingUrl"])
        self.assertEqual(response.json["status"], "failed")
        self.assertEqual(response.json["logs"], "finished")

    def test_completion_survives_docker_shutdown_and_returns_local_path(self):
        job, _ = self.start()
        output = training.TRAINING_OUTPUT / job["trainingId"] / job["name"] / f"{job['name']}.safetensors"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"fake adapter for transport test")
        state = {"Running": False, "Status": "exited", "ExitCode": 0}
        with patch.object(training, "call_docker", side_effect=[result(json.dumps(state)), result("trained")]):
            response = self.client.get(job["trainingUrl"])
        self.assertEqual(response.json["status"], "completed")
        with patch.object(training, "call_docker", side_effect=AssertionError("Docker must not be needed")):
            self.assertEqual(self.client.get(job["trainingUrl"]).json["status"], "completed")
            self.assertEqual(Path(response.json["loraPath"]).read_bytes(), output.read_bytes())
            self.assertNotIn("modelUrl", response.json)

    def test_cancellation_and_missing_job(self):
        job, _ = self.start()
        with patch.object(training, "call_docker", return_value=result()) as docker:
            response = self.client.post(job["trainingUrl"] + "/cancel")
            self.assertEqual(response.json["status"], "cancelled")
            docker.assert_called_once_with("stop", "--time", "15", f"lora-training-{job['trainingId']}", timeout=25)
        with patch.object(training, "call_docker", side_effect=AssertionError("Already cancelled")):
            self.assertEqual(self.client.get(job["trainingUrl"]).json["status"], "cancelled")
        self.assertEqual(self.client.get(f"/api/training/{uuid4()}").status_code, 404)

    def test_docker_disconnect_does_not_mark_job_failed(self):
        job, _ = self.start()
        with patch.object(training, "call_docker", return_value=result(code=1)):
            self.assertEqual(self.client.get(job["trainingUrl"]).status_code, 503)
        self.assertEqual(training.read_job(job["trainingId"])["status"], "running")

    def test_launch_failure_retains_identity_for_recovery(self):
        self.prepare_images()
        with patch.object(training, "call_docker", side_effect=[
            result(), result(), result(), result(), result(code=1, stderr="GPU runtime error"),
        ]):
            response = self.client.post("/api/training/start", json=self.body)
        self.assertEqual(response.status_code, 503)
        self.assertIn("/api/training/", response.json["message"])
        stored = list(training.TRAINING_DIR.glob("*/job.json"))
        self.assertEqual(len(stored), 1)
        self.assertEqual(json.loads(stored[0].read_text())["status"], "failed")

    def test_nonzero_exit_never_publishes_checkpoint(self):
        job, _ = self.start()
        output = training.TRAINING_OUTPUT / job["trainingId"] / job["name"] / f"{job['name']}.safetensors"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"checkpoint before failure")
        state = {"Running": False, "Status": "exited", "ExitCode": 137, "OOMKilled": True}
        with patch.object(training, "call_docker", side_effect=[result(json.dumps(state)), result("out of memory")]):
            response = self.client.get(job["trainingUrl"])
        self.assertEqual(response.json["status"], "failed")
        self.assertNotIn("modelUrl", response.json)

    def test_training_samples_grouped_by_step_and_served_safely(self):
        job, _ = self.start()
        samples_dir = training.TRAINING_OUTPUT / job["trainingId"] / job["name"] / "samples"
        samples_dir.mkdir(parents=True)
        (samples_dir / ".thumbs").mkdir()
        (samples_dir / ".hidden.jpg").write_bytes(b"hidden")
        (samples_dir / "notes.txt").write_text("ignore")
        outside = self.root / "secret.jpg"
        outside.write_bytes(b"secret")
        (samples_dir / "1796916667997__000000300_2.jpg").symlink_to(outside)
        for name, color in (
            ("1796916659620__000000300_1.jpg", "green"),
            ("1796916651215__000000300_0.jpg", "red"),
            ("1796917454512__000000600_0.jpg", "blue"),
        ):
            Image.new("RGB", (64, 64), color).save(samples_dir / name)

        state = {"Running": True, "Status": "running", "ExitCode": 0}
        with patch.object(training, "call_docker", side_effect=[result(json.dumps(state)), result("running")]):
            response = self.client.get(job["trainingUrl"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["samples"], [
            {
                "step": 300,
                "images": [
                    {
                        "filename": "1796916651215__000000300_0.jpg",
                        "url": f"/api/training/{job['trainingId']}/samples/1796916651215__000000300_0.jpg",
                        "promptIndex": 0,
                    },
                    {
                        "filename": "1796916659620__000000300_1.jpg",
                        "url": f"/api/training/{job['trainingId']}/samples/1796916659620__000000300_1.jpg",
                        "promptIndex": 1,
                    },
                ],
                "checkpointAvailable": False,
                "publishedLoraId": None,
            },
            {
                "step": 600,
                "images": [
                    {
                        "filename": "1796917454512__000000600_0.jpg",
                        "url": f"/api/training/{job['trainingId']}/samples/1796917454512__000000600_0.jpg",
                        "promptIndex": 0,
                    },
                ],
                "checkpointAvailable": False,
                "publishedLoraId": None,
            },
        ])

        ok = self.client.get(f"/api/training/{job['trainingId']}/samples/1796916651215__000000300_0.jpg")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.mimetype, "image/jpeg")
        ok.close()
        for bad in ("1796916667997__000000300_2.jpg", "notes.txt", ".hidden.jpg", "missing__000000300_0.jpg"):
            res = self.client.get(f"/api/training/{job['trainingId']}/samples/{bad}")
            self.assertEqual(res.status_code, 404)

    def test_publish_intermediate_checkpoint_to_loras(self):
        job, _ = self.start()
        out_dir = training.TRAINING_OUTPUT / job["trainingId"] / job["name"]
        samples_dir = out_dir / "samples"
        samples_dir.mkdir(parents=True)
        Image.new("RGB", (64, 64), "red").save(samples_dir / "1796916651215__000000300_0.jpg")
        ckpt = out_dir / f"{job['name']}_000000300.safetensors"
        ckpt.write_bytes(b"checkpoint-step-300-weights")

        missing = self.client.post(f"/api/training/{job['trainingId']}/checkpoints/600/publish")
        self.assertEqual(missing.status_code, 404)

        published = self.client.post(f"/api/training/{job['trainingId']}/checkpoints/300/publish")
        self.assertEqual(published.status_code, 200, published.json)
        expected_id = f"{job['trainingId']}_step300.safetensors"
        self.assertEqual(published.json["loraId"], expected_id)
        self.assertEqual((training.MODELS_DIR / "loras" / expected_id).read_bytes(), ckpt.read_bytes())
        self.assertEqual(published.json["job"]["samples"][0]["checkpointAvailable"], True)
        self.assertEqual(published.json["job"]["samples"][0]["publishedLoraId"], expected_id)

    def test_flux_1_dev_training_config_enables_16gb_offloading_and_flux_sampling(self):
        req = routes.LocalTrainingRequest.model_validate({
            **self.body,
            "modelId": "flux-1-dev",
            "settings": {"resolution": "768", "lowVram": True, "transformerOffloadPercent": 0.0, "compileModel": True},
        })
        cfg = training.build_training_config(req, str(uuid4()))["config"]["process"][0]
        self.assertTrue(cfg["model"]["is_flux"])
        self.assertTrue(cfg["model"]["layer_offloading"])
        self.assertEqual(cfg["model"]["layer_offloading_transformer_percent"], 0.60)
        self.assertEqual(cfg["sample"]["neg"], "")
        self.assertFalse(cfg["model"]["compile"])
        self.assertEqual(cfg["train"]["timestep_type"], "sigmoid")
        self.assertEqual((cfg["sample"]["guidance_scale"], cfg["sample"]["sample_steps"]), (3.5, 20))

        # With lowVram off (24GB+ GPUs), offload stays 0 and torch.compile stays enabled.
        high_vram_req = routes.LocalTrainingRequest.model_validate({
            **self.body,
            "modelId": "flux-1-dev",
            "settings": {"lowVram": False, "transformerOffloadPercent": 0.0, "compileModel": True},
        })
        high_cfg = training.build_training_config(high_vram_req, str(uuid4()))["config"]["process"][0]
        self.assertFalse(high_cfg["model"]["layer_offloading"])
        self.assertTrue(high_cfg["model"]["compile"])


if __name__ == "__main__":
    unittest.main()
