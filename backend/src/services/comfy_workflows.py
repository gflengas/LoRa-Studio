# Component filenames follow the official Comfy Org packages.
MODEL_PROFILES = {
    "z-image-turbo": {
        "name": "Z-Image Turbo", "family": "Z-Image",
        "diffusion_models": "z_image_turbo_bf16.safetensors",
        "diffusion_models_fallback": ("z_image_turbo_int8_convrot.safetensors",),
        "text_encoders": "qwen_3_4b.safetensors", "vae": "ae.safetensors",
        "defaults": {"steps": 9},
        "fixedSteps": False,
    },
    "qwen-image-2.1-turbo": {
        "name": "Qwen-Image-2.1 Turbo", "family": "Qwen-Image",
        "diffusion_models": "qwen_image_2.1_turbo_int8_convrot.safetensors",
        "text_encoders": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
        "defaults": {"steps": 8},
        "fixedSteps": True,
    },
}


def create_workflow(settings, seed, diffusion_model=None):
    profile = MODEL_PROFILES[settings.modelId]
    if profile["fixedSteps"] and settings.steps != profile["defaults"]["steps"]:
        raise ValueError(f"{profile['name']} requires steps={profile['defaults']['steps']}")

    family = profile["family"]
    clip_type = {"Z-Image": "lumina2", "Qwen-Image": "qwen_image"}[family]
    latent_type = {"Z-Image": "EmptySD3LatentImage",
                   "Qwen-Image": "EmptyLatentImage"}[family]
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": diffusion_model or profile["diffusion_models"], "weight_dtype": "default"}},
        "5": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": profile["text_encoders"], "type": clip_type, "device": "default"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": profile["vae"]}},
        "4": {"class_type": latent_type, "inputs": {
            "width": settings.width, "height": settings.height, "batch_size": 1}},
    }
    model, positive, negative = ["1", 0], ["2", 0], ["3", 0]
    if settings.loraId:
        graph["50"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": settings.loraId, "strength_model": settings.strength}}
        model = ["50", 0]
    if family == "Z-Image":
        graph["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": settings.prompt, "clip": ["5", 0]}}
        graph["7"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": 3}}
        graph["3"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": positive}}
        model = ["7", 0]
    else:
        graph["2"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["5", 0], "prompt": settings.prompt, "negative_prompt": "", "resolution": 1024}}
        negative = ["2", 1]
        graph["7"] = {"class_type": "QwenImage21Cache", "inputs": {
            "model": model, "device": "auto", "dtype": "default"}}
        model = ["7", 0]

        graph["8"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        # Official Turbo schedule; changing steps requires a different schedule.
        graph["9"] = {"class_type": "ManualSigmas", "inputs": {
            "sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}}
        graph["30"] = {"class_type": "CFGGuider", "inputs": {
            "model": model, "positive": positive, "negative": negative, "cfg": 1}}

    for index in range(settings.images):
        sampler, decoder, output = str(10 + index * 3), str(11 + index * 3), str(12 + index * 3)
        image_seed = (seed + index) % 4294967296
        if family == "Z-Image":
            graph[sampler] = {"class_type": "KSampler", "inputs": {
                "model": model, "positive": positive, "negative": negative,
                "latent_image": ["4", 0], "seed": image_seed, "steps": settings.steps,
                "cfg": 1, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}}
        else:
            noise = str(40 + index)
            graph[noise] = {"class_type": "RandomNoise", "inputs": {"noise_seed": image_seed}}
            graph[sampler] = {"class_type": "SamplerCustomAdvanced", "inputs": {
                "noise": [noise, 0], "guider": ["30", 0], "sampler": ["8", 0],
                "sigmas": ["9", 0], "latent_image": ["4", 0]}}
        graph[decoder] = {"class_type": "VAEDecode", "inputs": {"samples": [sampler, 0], "vae": ["6", 0]}}
        graph[output] = {"class_type": "SaveImage", "inputs": {
            "images": [decoder, 0], "filename_prefix": "LoRA-Studio/image"}}
    return graph
