import unittest

from src.api.schemas import InferenceRequest
from src.services import comfy_integration as comfy
from src.services.comfy_workflows import MODEL_PROFILES


class ComponentWorkflowTests(unittest.TestCase):
    def settings(self, model_id, **changes):
        return InferenceRequest(modelId=model_id, prompt="A portrait", **{
            **MODEL_PROFILES[model_id]["defaults"], **changes})

    def test_each_workflow_links_resolve_and_outputs_match_polling_contract(self):
        for model_id in MODEL_PROFILES:
            graph = comfy.create_workflow(self.settings(model_id, images=4), 4294967295)
            for node in graph.values():
                for value in node["inputs"].values():
                    if isinstance(value, list):
                        self.assertIn(value[0], graph)
            self.assertEqual([graph[str(12 + i * 3)]["class_type"] for i in range(4)], ["SaveImage"] * 4)
            if model_id in ("z-image-turbo", "flux-1-dev"):
                self.assertEqual(graph["13"]["inputs"]["seed"], 0)
            else:
                self.assertEqual(graph["41"]["inputs"]["noise_seed"], 0)
            if model_id == "flux-1-dev":
                self.assertEqual(graph["5"]["class_type"], "DualCLIPLoader")
                self.assertEqual(graph["60"]["class_type"], "FluxGuidance")
                self.assertEqual(graph["60"]["inputs"]["guidance"], 3.5)
                self.assertEqual(graph["7"]["class_type"], "ModelSamplingFlux")
                custom = comfy.create_workflow(self.settings(model_id, guidance=2.2), 1)
                self.assertEqual(custom["60"]["inputs"]["guidance"], 2.2)
            latent = graph["4"]["class_type"]
            expected = {"z-image-turbo": "EmptySD3LatentImage",
                        "flux-1-dev": "EmptySD3LatentImage",
                        "qwen-image-2.1-turbo": "EmptyLatentImage"}[model_id]
            self.assertEqual(latent, expected)

    def test_qwen_turbo_uses_official_eight_step_schedule(self):
        graph = comfy.create_workflow(self.settings("qwen-image-2.1-turbo"), 42)
        sigmas = [float(s) for s in graph["9"]["inputs"]["sigmas"].split(",")]
        self.assertEqual(len(sigmas), 9)
        self.assertEqual(sigmas[0], 1)
        self.assertEqual(sigmas[-1], 0)
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))
        self.assertEqual(graph["30"]["inputs"]["negative"], ["2", 1])
        for changes in ({"steps": 7}, {"steps": 30}):
            with self.assertRaises(ValueError):
                comfy.create_workflow(self.settings("qwen-image-2.1-turbo", **changes), 42)


if __name__ == "__main__":
    unittest.main()
