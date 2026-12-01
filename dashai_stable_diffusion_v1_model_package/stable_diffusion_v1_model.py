from typing import Any, List, Optional

from DashAI.back.converters.hugging_face.pretrained_tool import (
    device_field,
    torch_device,
)
from DashAI.back.core.schema_fields import (
    float_field,
    int_field,
    schema_field,
    string_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.core.utils import MultilingualString
from DashAI.back.dependencies.downloads.downloadable import (
    HFDownloadableMixin,
    HFPretrainedDownloadMixin,
)
from DashAI.back.models.hugging_face.diffusion_memory import (
    GpuMemoryModeField,
    place_pipeline,
)
from DashAI.back.models.text_to_image_generation_model import (
    TextToImageGenerationTaskModel,
)


def negative_prompt_field():
    return schema_field(
        string_field(),
        placeholder="",
        description=(
            "Text describing what to keep out of the image. Leave it empty to skip it."
        ),
        alias=MultilingualString(
            en="Negative prompt",
            es="Prompt negativo",
            pt="Prompt negativo",
            de="Negativer Prompt",
            zh="负向提示词",
        ),
    )


def steps_field(default: int):
    return schema_field(
        int_field(ge=1, le=150),
        placeholder=default,
        description=(
            "Number of denoising steps. More steps refine the image but take longer."
        ),
        alias=MultilingualString(
            en="Inference steps",
            es="Pasos de inferencia",
            pt="Passos de inferência",
            de="Inferenzschritte",
            zh="推理步数",
        ),
    )


def guidance_field(default: float):
    return schema_field(
        float_field(ge=0.0, le=20.0),
        placeholder=default,
        description="How strongly the image follows the prompt.",
        alias=MultilingualString(
            en="Guidance scale",
            es="Escala de guía",
            pt="Escala de orientação",
            de="Führungsskala",
            zh="引导比例",
        ),
    )


def size_field(default: int, label: MultilingualString):
    return schema_field(
        int_field(ge=64, le=2048, multiple_of=8),
        placeholder=default,
        description=f"{label.en} of the generated image in pixels, a multiple of 8.",
        alias=label,
    )


def images_field():
    return schema_field(
        int_field(ge=1, le=4),
        placeholder=1,
        description="Number of images generated for each prompt.",
        alias=MultilingualString(
            en="Images per prompt",
            es="Imágenes por prompt",
            pt="Imagens por prompt",
            de="Bilder pro Prompt",
            zh="每个提示词的图像数",
        ),
    )


def seed_field():
    return schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Seed for reproducible images. A negative value draws a new seed on "
            "every run."
        ),
        alias=MultilingualString(
            en="Seed",
            es="Semilla",
            pt="Semente",
            de="Seed",
            zh="随机种子",
        ),
    )


class StableDiffusionV1Schema(BaseSchema):
    """Parameters of Stable Diffusion v1 with the defaults of its model cards."""

    negative_prompt: Optional[negative_prompt_field()] = None
    num_inference_steps: steps_field(50)
    guidance_scale: guidance_field(7.5)
    width: size_field(
        512,
        MultilingualString(
            en="Width", es="Ancho", pt="Largura", de="Breite", zh="宽度"
        ),
    )
    height: size_field(
        512,
        MultilingualString(en="Height", es="Altura", pt="Altura", de="Höhe", zh="高度"),
    )
    num_images_per_prompt: images_field()
    seed: seed_field()
    device: device_field()
    gpu_memory_mode: GpuMemoryModeField = "auto"


class StableDiffusion1GenerationModel(
    HFPretrainedDownloadMixin, TextToImageGenerationTaskModel
):
    """Shared Stable Diffusion v1 logic; each subclass fixes one checkpoint."""

    SCHEMA = StableDiffusionV1Schema
    HF_IGNORE_PATTERNS = [
        *HFDownloadableMixin.HF_IGNORE_PATTERNS,
        "*.bin",
        "*model.safetensors",
        "*non_ema*",
        "*.jpg",
        "*.ipynb_checkpoints*",
    ]

    def __init__(self, **kwargs: Any) -> None:
        """Load the pipeline from the component folder or the Hub.

        Parameters
        ----------
        **kwargs
            Values validated against ``StableDiffusionV1Schema``.
        """
        import torch
        from diffusers import StableDiffusionPipeline

        kwargs = self.validate_and_transform(kwargs)
        self.device = torch_device(kwargs["device"])
        pipeline = StableDiffusionPipeline.from_pretrained(
            self._pretrained_source(None),
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            variant="fp16",
        )
        self.pipeline = place_pipeline(pipeline, self.device, kwargs["gpu_memory_mode"])
        self.negative_prompt = kwargs["negative_prompt"]
        self.num_inference_steps = kwargs["num_inference_steps"]
        self.guidance_scale = kwargs["guidance_scale"]
        self.width = kwargs["width"]
        self.height = kwargs["height"]
        self.num_images_per_prompt = kwargs["num_images_per_prompt"]
        self.seed = kwargs["seed"]

    def generate(self, input: str) -> List[Any]:
        """Generate images for a prompt.

        Parameters
        ----------
        input : str
            Text prompt.

        Returns
        -------
        List[Any]
            Generated PIL images.
        """
        import torch

        generator = None
        if self.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
        output = self.pipeline(
            prompt=input,
            negative_prompt=self.negative_prompt,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            width=self.width,
            height=self.height,
            num_images_per_prompt=self.num_images_per_prompt,
            generator=generator,
        )
        return output.images


class StableDiffusion11(StableDiffusion1GenerationModel):
    """Stable Diffusion v1.1 checkpoint from CompVis."""

    MODEL_NAME: str = "CompVis/stable-diffusion-v1-1"
    DOWNLOAD_SIZE_BYTES: int = 2742233601
    DISPLAY_NAME: str = "Stable Diffusion v1.1"
    DESCRIPTION: str = (
        "Stable Diffusion v1.1 by CompVis, a latent text to image diffusion model "
        "trained 237k steps at 256 px on laion2B-en, then 194k steps at 512 px on "
        "laion high resolution. Open weights under the CreativeML OpenRAIL M "
        "license, no Hugging Face token needed. Download of about 2.7 GB."
    )


class StableDiffusion12(StableDiffusion1GenerationModel):
    """Stable Diffusion v1.2 checkpoint from CompVis."""

    MODEL_NAME: str = "CompVis/stable-diffusion-v1-2"
    DOWNLOAD_SIZE_BYTES: int = 2742233691
    DISPLAY_NAME: str = "Stable Diffusion v1.2"
    DESCRIPTION: str = (
        "Stable Diffusion v1.2 by CompVis, resumed from v1.1 and trained 515k "
        "steps at 512 px on laion improved aesthetics. Open weights under the "
        "CreativeML OpenRAIL M license, no Hugging Face token needed. Download "
        "of about 2.7 GB."
    )


class StableDiffusion13(StableDiffusion1GenerationModel):
    """Stable Diffusion v1.3 checkpoint from CompVis."""

    MODEL_NAME: str = "CompVis/stable-diffusion-v1-3"
    DOWNLOAD_SIZE_BYTES: int = 2742233165
    DISPLAY_NAME: str = "Stable Diffusion v1.3"
    DESCRIPTION: str = (
        "Stable Diffusion v1.3 by CompVis, resumed from v1.2 and trained 195k "
        "steps at 512 px on laion improved aesthetics with 10 percent text "
        "conditioning dropout for better classifier free guidance. Open weights "
        "under the CreativeML OpenRAIL M license, no Hugging Face token needed. "
        "Download of about 2.7 GB."
    )


class StableDiffusion14(StableDiffusion1GenerationModel):
    """Stable Diffusion v1.4 checkpoint from CompVis."""

    MODEL_NAME: str = "CompVis/stable-diffusion-v1-4"
    DOWNLOAD_SIZE_BYTES: int = 2742235913
    DISPLAY_NAME: str = "Stable Diffusion v1.4"
    DESCRIPTION: str = (
        "Stable Diffusion v1.4 by CompVis, resumed from v1.2 and trained 225k "
        "steps at 512 px on laion aesthetics v2 5+ with 10 percent text "
        "conditioning dropout for better classifier free guidance. Open weights "
        "under the CreativeML OpenRAIL M license, no Hugging Face token needed. "
        "Download of about 2.7 GB."
    )
