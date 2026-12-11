from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from typing import Literal, Optional

class LocalTrainingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    steps: int = Field(default=1000, ge=1, le=10000, strict=True)
    loraRank: int = Field(default=16, ge=4, le=128, strict=True)
    loraAlpha: Optional[int] = Field(default=None, ge=1, le=128, strict=True)
    learningRate: float = Field(default=1e-4, gt=0, le=1e-3)
    lrScheduler: Literal["constant", "cosine", "linear"] = "constant"
    batchSize: int = Field(default=1, ge=1, le=4, strict=True)
    gradientAccumulation: int = Field(default=1, ge=1, le=8, strict=True)
    resolution: str = "512"
    optimizer: Literal["adamw8bit", "adamw"] = "adamw8bit"
    captionDropoutRate: float = Field(default=0.05, ge=0, le=0.5)
    useEma: bool = Field(default=False, strict=True)
    diffOutputPreservation: bool = Field(default=False, strict=True)
    cacheTextEmbeddings: bool = Field(default=True, strict=True)
    transformerOffloadPercent: float = Field(default=0.0, ge=0, le=1)
    lowVram: bool = Field(default=True, strict=True)
    gradientCheckpointing: bool = Field(default=True, strict=True)
    compileModel: bool = Field(default=True, strict=True)
    skipFirstSample: bool = Field(default=True, strict=True)
    sampleEvery: Optional[int] = Field(default=None, ge=0, le=10000, strict=True)
    saveEvery: int = Field(default=250, ge=1, le=1000, strict=True)
    seed: int = Field(default=42, ge=0, le=4294967295, strict=True)

    @field_validator("resolution")
    @classmethod
    def validate_resolutions(cls, value):
        parts = value.split(",")
        if not 1 <= len(parts) <= 3 or any(p.strip() not in {"512", "768", "1024"} for p in parts):
            raise ValueError("Resolution must contain 512, 768 or 1024, separated by commas")
        return ",".join(dict.fromkeys(p.strip() for p in parts))


class LocalModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    type: Literal["human", "item", "pet"] = "human"
    characteristics: str = Field(default="", max_length=2000)


class LocalTrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modelId: Literal["z-image-turbo", "flux-1-dev"] = "z-image-turbo"
    modelInfo: LocalModelInfo
    settings: LocalTrainingSettings = Field(default_factory=LocalTrainingSettings)
    datasetPath: str = Field(min_length=1, max_length=4096)


class CaptioningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modelInfo: LocalModelInfo
    datasetPath: str = Field(min_length=1, max_length=4096)
    overwrite: bool = Field(default=False, strict=True)


class InferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    modelId: Literal["z-image-turbo", "qwen-image-2.1-turbo", "flux-1-dev"]
    prompt: str = Field(min_length=1, max_length=8000)
    width: int = Field(default=1024, ge=512, le=1280, strict=True)
    height: int = Field(default=1024, ge=512, le=1280, strict=True)
    images: int = Field(default=1, ge=1, le=4, strict=True)
    steps: int = Field(default=8, ge=1, le=150, strict=True)
    seed: Optional[int] = Field(default=None, ge=0, le=4294967295, strict=True)
    loraId: Optional[str] = Field(default=None, max_length=1024)
    strength: float = Field(default=0.8, ge=0, le=2)
    guidance: Optional[float] = Field(default=None, ge=1.0, le=6.0)

    @field_validator("width", "height")
    @classmethod
    def validate_dimensions(cls, value):
        if value % 64:
            raise ValueError("Image dimensions must be multiples of 64")
        return value

    @model_validator(mode="after")
    def validate_total_pixels(self):
        if self.width * self.height > 1_310_720:
            raise ValueError("Image size exceeds maximum supported area (1.31 MP)")
        if self.guidance is not None and self.modelId != "flux-1-dev":
            raise ValueError("Model guidance is only supported for FLUX.1 Dev")
        return self

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value):
        if not value.strip():
            raise ValueError("Enter a prompt")
        return value.strip()


class InferenceResponse(BaseModel):
    status: str
    jobId: str


class LoraRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Enter a LoRA name")
        return cleaned
