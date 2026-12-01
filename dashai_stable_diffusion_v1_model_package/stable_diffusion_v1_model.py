from typing import Any, List, Optional

from DashAI.back.core.schema_fields import (
    enum_field,
    float_field,
    int_field,
    schema_field,
    string_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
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
from DashAI.back.models.utils import DEVICE_ENUM, DEVICE_PLACEHOLDER, DEVICE_TO_IDX


class StableDiffusionV1Schema(BaseSchema):
    """Parameters shared by every Stable Diffusion v1 checkpoint."""

    negative_prompt: Optional[
        schema_field(
            string_field(),
            placeholder="",
            description="Text prompt for elements to avoid in the image.",
        )
    ] = None

    num_inference_steps: schema_field(
        int_field(ge=1),
        placeholder=15,
        description=(
            "Number of denoising steps. Higher usually leads to better quality but "
            "slower inference."
        ),
    )

    guidance_scale: schema_field(
        float_field(ge=0.0),
        placeholder=3.5,
        description=(
            "How strongly the model follows the prompt. Higher = closer to prompt, "
            "but may reduce image quality."
        ),
    )

    device: schema_field(
        enum_field(enum=DEVICE_ENUM),
        placeholder=DEVICE_PLACEHOLDER,
        description="Device for generation. Use GPU if available.",
    )

    seed: schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Random seed for reproducibility. Use negative value for random seed."
        ),
    )

    width: schema_field(
        int_field(ge=64, le=2048),
        placeholder=512,
        description="Width of the generated image. Must be a multiple of 8.",
    )

    height: schema_field(
        int_field(ge=64, le=2048),
        placeholder=512,
        description="Height of the generated image. Must be a multiple of 8.",
    )

    num_images_per_prompt: schema_field(
        int_field(ge=1),
        placeholder=1,
        description="Number of images to generate per prompt.",
    )

    gpu_memory_mode: GpuMemoryModeField = "auto"


class StableDiffusion1GenerationModel(
    HFPretrainedDownloadMixin, TextToImageGenerationTaskModel
):
    """Shared Stable Diffusion v1 text to image logic; each subclass fixes one
    checkpoint."""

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
        device_index = DEVICE_TO_IDX.get(kwargs["device"], -1)
        self.device = f"cuda:{device_index}" if device_index >= 0 else "cpu"
        pipeline = StableDiffusionPipeline.from_pretrained(
            self._pretrained_source(None),
            torch_dtype=torch.float16 if device_index >= 0 else torch.float32,
            variant="fp16",
        )
        self.pipeline = place_pipeline(
            pipeline, self.device, kwargs["gpu_memory_mode"]
        )
        self.negative_prompt = kwargs["negative_prompt"]
        self.num_inference_steps = kwargs["num_inference_steps"]
        self.guidance_scale = kwargs["guidance_scale"]
        self.seed = kwargs["seed"]
        self.width = kwargs["width"]
        self.height = kwargs["height"]
        self.num_images_per_prompt = kwargs["num_images_per_prompt"]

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
        if self.seed is not None and self.seed > 0:
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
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
