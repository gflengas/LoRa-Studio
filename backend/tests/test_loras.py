import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from app import app
from src.services import comfy_integration as comfy
from src.services.comfy_workflows import create_workflow
from src.api.schemas import InferenceRequest


class LoraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        override = patch.object(comfy, "MODELS_DIR", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.client = app.test_client()

    def adapter(self, name, family="z", width=None, metadata=None, kohya=False):
        if family == "z":
            module, default_w = "diffusion_model.layers.0.attention.to_q", 3840
        elif family == "flux":
            module, default_w = "transformer.transformer_blocks.0.attn.to_q", 3072
        else:
            module, default_w = "transformer.transformer_blocks.0.attn.to_q", 4096
        width = width or default_w
        down, up = "lora_A", "lora_B"
        if kohya:
            if family == "flux":
                module = "lora_unet_double_blocks_0_img_attn_qkv"
            else:
                module = "lora_unet_" + module.replace("diffusion_model.", "").replace(".", "_")
            down, up = "lora_down", "lora_up"
        header, offset = {"__metadata__": metadata or {}}, 0
        for suffix, shape in [(down, [2, width]), (up, [width, 2])]:
            end = offset + shape[0] * shape[1] * 2
            header[f"{module}.{suffix}.weight"] = {"shape": shape, "dtype": "F16", "data_offsets": [offset, end]}
            offset = end
        path = self.root / "loras" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.write_header(path, header, offset)
        return path

    def write_header(self, path, header, size):
        encoded = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * size)

    def test_architecture_and_compatibility_use_shapes_instead_of_filenames(self):
        self.adapter("arbitrary.safetensors")
        self.adapter("nested/other.safetensors", "qwen")
        self.adapter("flux-portrait.safetensors", "flux")
        self.adapter("flux-kohya.safetensors", "flux", kohya=True)
        self.adapter("old-qwen.safetensors", "qwen", width=2048)
        self.adapter("kohya.safetensors", kohya=True)
        loras = comfy.get_loras([
            "arbitrary.safetensors", "nested/other.safetensors", "flux-portrait.safetensors",
            "flux-kohya.safetensors", "old-qwen.safetensors", "kohya.safetensors",
        ])
        self.assertEqual({item["id"]: item["baseModelId"] for item in loras}, {
            "arbitrary.safetensors": "z-image-turbo",
            "kohya.safetensors": "z-image-turbo",
            "flux-portrait.safetensors": "flux-1-dev",
            "flux-kohya.safetensors": "flux-1-dev",
            "nested/other.safetensors": "qwen-image-2.1-turbo",
        })

    def test_partial_corrupt_escaping_and_orphaned_adapters_are_excluded(self):
        valid = self.adapter("valid.safetensors")
        partial = self.adapter("partial.safetensors")
        partial.write_bytes(partial.read_bytes()[:-1])
        broken = valid.with_name("broken.safetensors")
        broken.write_bytes(b"not a safetensor")
        outside = self.root / "outside.safetensors"
        outside.write_bytes(valid.read_bytes())
        valid.with_name("linked.safetensors").symlink_to(outside)
        orphan = self.adapter("orphan.safetensors")
        header = comfy.read_model_header(str(orphan), orphan.stat().st_size, orphan.stat().st_mtime_ns)
        del header[next(key for key in header if key.endswith("lora_B.weight"))]
        self.write_header(orphan, header, 30720)
        ids = ["valid.safetensors", "partial.safetensors", "broken.safetensors", "linked.safetensors",
               "orphan.safetensors", "valid.safetensors.part", "../outside.safetensors"]
        self.assertEqual([item["id"] for item in comfy.get_loras(ids)], ["valid.safetensors"])

    def test_embedded_and_civitai_trigger_metadata(self):
        path = self.adapter("person.safetensors", metadata={"ss_output_name": "person_xyz",
            "ss_tag_frequency": json.dumps({"dataset": {"person_xyz": 1}})})
        lora = comfy.get_loras([path.name])[0]
        self.assertEqual((lora["name"], lora["triggerWords"]), ("person_xyz", ["person_xyz"]))
        path.with_suffix(".civitai.info").write_text(json.dumps({"name": "Gothic Lines", "trainedWords": ["G0thicL1nes"]}))
        lora = comfy.get_loras([path.name])[0]
        self.assertEqual((lora["name"], lora["triggerWords"]), ("Gothic Lines", ["G0thicL1nes"]))
        path.with_suffix(".civitai.info").write_text("broken")
        self.assertEqual(comfy.get_loras([path.name])[0]["triggerWords"], ["person_xyz"])

    def test_file_replacement_and_removal_are_detected_without_restart(self):
        path = self.adapter("changing.safetensors")
        self.assertEqual(comfy.get_loras([path.name])[0]["baseModelId"], "z-image-turbo")
        self.adapter(path.name, "qwen")
        self.assertEqual(comfy.get_loras([path.name])[0]["baseModelId"], "qwen-image-2.1-turbo")
        path.unlink()
        self.assertEqual(comfy.get_loras([path.name]), [])

    def test_incompatible_or_unknown_lora_is_rejected_before_gpu_submission(self):
        catalog = {"models": [{"id": "qwen-image-2.1-turbo"}, {"id": "z-image-turbo"}],
                   "loras": [{"id": "portrait.safetensors", "baseModelId": "z-image-turbo"}]}
        with patch.object(comfy, "get_models", return_value=catalog), patch.object(comfy, "gpu_operation") as gpu, patch.object(comfy, "call_comfy") as engine:
            for lora in ("portrait.safetensors", "../outside.safetensors", "/absolute.safetensors"):
                response = self.client.post("/api/inference", json={"modelId": "qwen-image-2.1-turbo",
                    "prompt": "A portrait", "loraId": lora})
                self.assertEqual(response.status_code, 400, response.json)
            gpu.assert_not_called()
            engine.assert_not_called()

    def test_loader_is_before_model_sampling_and_qwen_cache_including_strength_zero(self):
        for model in ("z-image-turbo", "flux-1-dev", "qwen-image-2.1-turbo"):
            for strength in (0, 0.75):
                settings = InferenceRequest(modelId=model, prompt="A portrait", loraId="style.safetensors", strength=strength)
                graph = create_workflow(settings, 42)
                self.assertEqual(graph["50"]["class_type"], "LoraLoaderModelOnly")
                self.assertEqual(graph["50"]["inputs"], {"model": ["1", 0], "lora_name": "style.safetensors", "strength_model": strength})
                self.assertEqual(graph["7"]["inputs"]["model"], ["50", 0])
                for node in graph.values():
                    for value in node["inputs"].values():
                        if isinstance(value, list):
                            self.assertIn(value[0], graph)
        plain = create_workflow(InferenceRequest(modelId="z-image-turbo", prompt="A portrait"), 42)
        self.assertNotIn("50", plain)

    def test_valid_selection_and_strength_reach_the_engine_and_saved_job(self):
        with patch.object(comfy, "INFERENCE_OUTPUT", self.root / "output"), patch.object(comfy, "gpu_operation"), patch.object(comfy, "watch_gpu"), patch.object(comfy, "call_comfy", return_value={}) as engine:
            for model_id in ("z-image-turbo", "qwen-image-2.1-turbo"):
                catalog = {"models": [{"id": model_id}], "loras": [{"id": "styles/example.safetensors", "baseModelId": model_id}]}
                with patch.object(comfy, "get_models", return_value=catalog):
                    response = self.client.post("/api/inference", json={"modelId": model_id,
                        "prompt": "A portrait", "loraId": "styles/example.safetensors", "strength": 0.65})
                self.assertEqual(response.status_code, 202, response.json)
                inputs = engine.call_args.kwargs["json"]["prompt"]["50"]["inputs"]
                self.assertEqual((inputs["lora_name"], inputs["strength_model"]), ("styles/example.safetensors", 0.65))
                saved = json.loads((self.root / "output" / f"{response.json['jobId']}.json").read_text())
                self.assertEqual((saved["settings"]["loraId"], saved["settings"]["strength"]), ("styles/example.safetensors", 0.65))

    def test_lora_training_metadata_rename_and_delete(self):
        job_id = "11111111-2222-3333-4444-555555555555"
        jobs_dir = self.root / "jobs"
        (jobs_dir / job_id).mkdir(parents=True)
        (jobs_dir / job_id / "job.json").write_text(json.dumps({
            "trainingId": job_id, "steps": 1500, "settings": {"resolution": "768"},
        }))
        path = self.adapter(f"{job_id}_step1200.safetensors", metadata={"ss_output_name": "sample_subject"})
        with patch.object(comfy, "TRAINING_DIR", jobs_dir):
            lora = comfy.get_loras([path.name])[0]
            self.assertEqual(lora["name"], "sample_subject (step 1200)")
            self.assertEqual((lora["steps"], lora["totalSteps"], lora["resolution"], lora["checkpointStep"]),
                             (1200, 1500, "768", 1200))
            self.assertIn("createdAt", lora)
            self.assertGreaterEqual(lora["sizeMb"], 0.0)

            renamed = self.client.patch(f"/api/loras/{path.name}", json={"name": "Portrait v1"})
            self.assertEqual(renamed.status_code, 200, renamed.json)
            self.assertEqual(comfy.get_loras([path.name])[0]["name"], "Portrait v1")
            self.assertEqual(self.client.patch(f"/api/loras/{path.name}", json={"name": "  "}).status_code, 400)

            deleted = self.client.delete(f"/api/loras/{path.name}")
            self.assertEqual(deleted.status_code, 200, deleted.json)
            self.assertFalse(path.exists())
            self.assertFalse(path.with_suffix(".meta.json").exists())
            self.assertEqual(self.client.delete("/api/loras/../outside.safetensors").status_code, 404)


if __name__ == "__main__":
    unittest.main()
