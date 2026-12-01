import diffusers
import pytest
import torch

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_stable_diffusion_v1_model_package import stable_diffusion_v1_model
from dashai_stable_diffusion_v1_model_package.stable_diffusion_v1_model import (
    StableDiffusion1GenerationModel,
    StableDiffusion11,
    StableDiffusion14,
)


@pytest.fixture
def fake_sd(monkeypatch, fake_pipeline):
    loaded = []
    placed = []

    def from_pretrained(source, **kwargs):
        loaded.append((source, kwargs))
        return fake_pipeline

    def place_pipeline(pipeline, device, mode):
        placed.append((device, mode))
        return pipeline

    monkeypatch.setattr(
        diffusers.StableDiffusionPipeline, "from_pretrained", from_pretrained
    )
    monkeypatch.setattr(stable_diffusion_v1_model, "place_pipeline", place_pipeline)
    return loaded, placed, fake_pipeline


def defaults(cls, **overrides):
    return {**schema_placeholder_defaults(cls), **overrides}


def test_not_downloaded_loads_the_hub_checkpoint(components_root, fake_sd):
    loaded, placed, _ = fake_sd

    StableDiffusion14(**defaults(StableDiffusion14, device="CPU"))

    source, kwargs = loaded[0]
    assert source == "CompVis/stable-diffusion-v1-4"
    assert kwargs == {"torch_dtype": torch.float32, "variant": "fp16"}
    assert placed == [("cpu", "auto")]


def test_downloaded_loads_the_component_folder(components_root, fake_sd):
    loaded, _, pipeline = fake_sd
    local = components_root / "StableDiffusion11" / "stable-diffusion-v1-1"
    local.mkdir(parents=True)
    (local / "model_index.json").write_text("{}")

    model = StableDiffusion11(**defaults(StableDiffusion11, device="CPU"))

    assert loaded[0][0] == str(local)
    assert loaded[0][1]["variant"] == "fp16"
    assert model.pipeline is pipeline


def test_gpu_loads_fp16_and_forwards_the_memory_mode(
    components_root, fake_sd, monkeypatch
):
    loaded, placed, _ = fake_sd
    monkeypatch.setitem(stable_diffusion_v1_model.DEVICE_TO_IDX, "GPU 0: Fake", 0)
    monkeypatch.setattr(
        StableDiffusion1GenerationModel,
        "validate_and_transform",
        lambda self, kwargs: kwargs,
    )

    StableDiffusion11(
        **defaults(
            StableDiffusion11,
            device="GPU 0: Fake",
            gpu_memory_mode="model",
            negative_prompt=None,
        )
    )

    assert loaded[0][1] == {"torch_dtype": torch.float16, "variant": "fp16"}
    assert placed == [("cuda:0", "model")]


def test_generate_forwards_the_parameters(components_root, fake_sd):
    _, _, pipeline = fake_sd
    model = StableDiffusion11(
        **defaults(
            StableDiffusion11,
            device="CPU",
            negative_prompt="blurry",
            num_inference_steps=30,
            guidance_scale=6.0,
            width=640,
            height=384,
            num_images_per_prompt=2,
        )
    )

    images = model.generate("a lighthouse at dawn")

    assert images == ["image"]
    call = pipeline.calls[0]
    assert call["prompt"] == "a lighthouse at dawn"
    assert call["negative_prompt"] == "blurry"
    assert call["num_inference_steps"] == 30
    assert call["guidance_scale"] == 6.0
    assert call["width"] == 640
    assert call["height"] == 384
    assert call["num_images_per_prompt"] == 2
    assert set(call) == {
        "prompt",
        "negative_prompt",
        "num_inference_steps",
        "guidance_scale",
        "width",
        "height",
        "num_images_per_prompt",
        "generator",
    }


def test_generate_uses_the_card_defaults(components_root, fake_sd):
    _, _, pipeline = fake_sd
    model = StableDiffusion11(**defaults(StableDiffusion11, device="CPU"))

    model.generate("a cat")

    call = pipeline.calls[0]
    assert call["negative_prompt"] is None
    assert call["num_inference_steps"] == 50
    assert call["guidance_scale"] == 7.5
    assert (call["width"], call["height"]) == (512, 512)
    assert call["num_images_per_prompt"] == 1


def test_seed_zero_builds_a_generator(components_root, fake_sd):
    _, _, pipeline = fake_sd
    model = StableDiffusion11(**defaults(StableDiffusion11, device="CPU", seed=0))

    model.generate("a cat")

    generator = pipeline.calls[0]["generator"]
    assert isinstance(generator, torch.Generator)
    assert generator.initial_seed() == 0
    assert generator.device.type == "cpu"


def test_negative_seed_passes_no_generator(components_root, fake_sd):
    _, _, pipeline = fake_sd
    model = StableDiffusion11(**defaults(StableDiffusion11, device="CPU", seed=-1))

    model.generate("a cat")

    assert pipeline.calls[0]["generator"] is None
