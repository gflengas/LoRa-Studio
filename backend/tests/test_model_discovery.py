import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from src.services import comfy_integration as comfy
from src.services.comfy_workflows import MODEL_PROFILES


class ModelDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "models"
        override = patch.object(comfy, "MODELS_DIR", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.available = {category: [] for category in ("diffusion_models", "text_encoders", "vae")}
        for profile in MODEL_PROFILES.values():
            for category in self.available:
                spec = profile[category]
                items = spec if isinstance(spec, (tuple, list)) else (spec,)
                for item in items:
                    if item not in self.available[category]:
                        self.available[category].append(item)
                        self.component(category, item)
        self.available["loras"] = []

    def component(self, category, name):
        header = json.dumps({"weight": {"shape": [1], "dtype": "F16", "data_offsets": [0, 2]}}).encode()
        path = self.root / category / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")
        return path

    def discover(self):
        def engine(method, path):
            self.assertEqual(method, "GET")
            return self.available[path.removeprefix("/models/")]
        with patch.object(comfy, "call_comfy", side_effect=engine):
            return comfy.get_models()

    def test_only_complete_supported_packages_are_listed(self):
        catalog = self.discover()
        self.assertEqual([model["id"] for model in catalog["models"]],
                         ["z-image-turbo", "flux-1-dev", "qwen-image-2.1-turbo"])
        self.assertTrue(catalog["inferenceAvailable"])
        self.component("diffusion_models", "unrelated-model.safetensors")
        self.available["diffusion_models"].append("unrelated-model.safetensors")
        self.assertEqual(self.discover(), catalog)

    def test_files_must_be_visible_to_engine_and_present_on_disk(self):
        profile = MODEL_PROFILES["z-image-turbo"]
        self.available["vae"].remove(profile["vae"])
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["qwen-image-2.1-turbo"])
        self.available["vae"].append(profile["vae"])
        (self.root / "vae" / profile["vae"]).unlink()
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["qwen-image-2.1-turbo"])

    def test_corruption_replacement_and_removal_are_detected_without_restart(self):
        profile = MODEL_PROFILES["qwen-image-2.1-turbo"]
        path = self.root / "diffusion_models" / profile["diffusion_models"]
        path.write_bytes(path.read_bytes()[:-1])
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["z-image-turbo", "flux-1-dev"])
        path.write_bytes(b"broken")
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["z-image-turbo", "flux-1-dev"])
        self.component("diffusion_models", profile["diffusion_models"])
        self.assertEqual(len(self.discover()["models"]), 3)
        path.unlink()
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["z-image-turbo", "flux-1-dev"])

    def test_symlink_outside_model_folder_is_excluded(self):
        profile = MODEL_PROFILES["z-image-turbo"]
        path = self.root / "vae" / profile["vae"]
        outside = Path(self.temp.name) / "outside.safetensors"
        path.replace(outside)
        path.symlink_to(outside)
        self.assertEqual([model["id"] for model in self.discover()["models"]], ["qwen-image-2.1-turbo"])

    def test_flux_requires_both_text_encoders(self):
        flux = MODEL_PROFILES["flux-1-dev"]
        (self.root / "text_encoders" / flux["text_encoders"][1]).unlink()
        self.assertEqual([model["id"] for model in self.discover()["models"]],
                         ["z-image-turbo", "qwen-image-2.1-turbo"])

    def test_z_image_prefers_bf16_and_falls_back_to_int8(self):
        profile = MODEL_PROFILES["z-image-turbo"]
        fallback = profile["diffusion_models_fallback"][0]
        self.available["diffusion_models"].append(fallback)
        self.component("diffusion_models", fallback)
        models = {m["id"]: m for m in self.discover()["models"]}
        self.assertEqual(models["z-image-turbo"]["diffusionModel"], "z_image_turbo_bf16.safetensors")

        (self.root / "diffusion_models" / profile["diffusion_models"]).unlink()
        models = {m["id"]: m for m in self.discover()["models"]}
        self.assertEqual(models["z-image-turbo"]["diffusionModel"], fallback)


if __name__ == "__main__":
    unittest.main()
