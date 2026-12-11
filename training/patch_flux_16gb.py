"""Patch AI Toolkit's legacy FLUX.1 loader so it respects low_vram and layer_offloading on 16 GB GPUs.

Without this patch, toolkit/stable_diffusion_model.py moves the full FP8 FLUX.1 transformer (~12 GB)
and unquantized BF16 T5-XXL (~9.5 GB) onto CUDA simultaneously (~21.5 GB peak VRAM -> OOM on 16 GB).
"""
from pathlib import Path

TARGET = Path("/opt/ai-toolkit/toolkit/stable_diffusion_model.py")

OLD_BLOCK = """            if self.model_config.quantize:
                # patch the state dict method
                patch_dequantization_on_save(transformer)
                quantization_type = get_qtype(self.model_config.qtype)
                self.print_and_status_update("Quantizing transformer")
                quantize(transformer, weights=quantization_type, **self.model_config.quantize_kwargs)
                freeze(transformer)
                transformer.to(self.device_torch)
            else:
                transformer.to(self.device_torch, dtype=dtype)

            flush()

            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model_path, subfolder="scheduler")
            self.print_and_status_update("Loading VAE")
            if self.model_config.vae_path is not None:
                vae = load_vae(self.model_config.vae_path, dtype)
            else:
                vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae", torch_dtype=dtype)
            flush()
            
            self.print_and_status_update("Loading T5")
            tokenizer_2 = T5TokenizerFast.from_pretrained(base_model_path, subfolder="tokenizer_2", torch_dtype=dtype)
            text_encoder_2 = T5EncoderModel.from_pretrained(base_model_path, subfolder="text_encoder_2",
                                                            torch_dtype=dtype)

            text_encoder_2.to(self.device_torch, dtype=dtype)
            flush()

            if self.model_config.quantize_te:
                self.print_and_status_update("Quantizing T5")
                quantize(text_encoder_2, weights=get_qtype(self.model_config.qtype))
                freeze(text_encoder_2)
                flush()"""

NEW_BLOCK = """            from toolkit.memory_management import MemoryManager
            if self.model_config.quantize:
                # patch the state dict method
                patch_dequantization_on_save(transformer)
                quantization_type = get_qtype(self.model_config.qtype)
                self.print_and_status_update("Quantizing transformer")
                quantize(transformer, weights=quantization_type, **self.model_config.quantize_kwargs)
                freeze(transformer)
            else:
                transformer.to(dtype=dtype)

            if self.model_config.layer_offloading and self.model_config.layer_offloading_transformer_percent > 0:
                self.print_and_status_update(
                    f"Attaching Flux layer offloading ({self.model_config.layer_offloading_transformer_percent:.0%})"
                )
                MemoryManager.attach(
                    transformer,
                    self.device_torch,
                    offload_percent=self.model_config.layer_offloading_transformer_percent,
                )
            elif not self.low_vram:
                transformer.to(self.device_torch)

            flush()

            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model_path, subfolder="scheduler")
            self.print_and_status_update("Loading VAE")
            if self.model_config.vae_path is not None:
                vae = load_vae(self.model_config.vae_path, dtype)
            else:
                vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae", torch_dtype=dtype)
            flush()

            self.print_and_status_update("Loading T5")
            tokenizer_2 = T5TokenizerFast.from_pretrained(base_model_path, subfolder="tokenizer_2", torch_dtype=dtype)
            text_encoder_2 = T5EncoderModel.from_pretrained(base_model_path, subfolder="text_encoder_2",
                                                            torch_dtype=dtype)

            if self.model_config.quantize_te:
                self.print_and_status_update("Quantizing T5")
                te_qtype = self.model_config.qtype_te or self.model_config.qtype
                quantize(text_encoder_2, weights=get_qtype(te_qtype))
                freeze(text_encoder_2)
                flush()

            if self.model_config.layer_offloading or self.low_vram:
                te_offload = (
                    self.model_config.layer_offloading_text_encoder_percent
                    if self.model_config.layer_offloading
                    else 1.0
                )
                MemoryManager.attach(text_encoder_2, self.device_torch, offload_percent=te_offload)
            else:
                text_encoder_2.to(self.device_torch, dtype=dtype)
            flush()"""

source = TARGET.read_text(encoding="utf-8")
if OLD_BLOCK not in source:
    raise SystemExit("Could not find expected FLUX.1 loader block in stable_diffusion_model.py")
TARGET.write_text(source.replace(OLD_BLOCK, NEW_BLOCK, 1), encoding="utf-8")
print("Patched FLUX.1 16GB loader in", TARGET)
