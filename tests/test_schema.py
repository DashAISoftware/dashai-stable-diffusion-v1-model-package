import pytest
from pydantic import ValidationError

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.models.utils import DEVICE_PLACEHOLDER

from dashai_stable_diffusion_v1_model_package.stable_diffusion_v1_model import (
    StableDiffusion11,
    StableDiffusion12,
    StableDiffusion13,
    StableDiffusion14,
    StableDiffusionV1Schema,
)

VARIANTS = [StableDiffusion11, StableDiffusion12, StableDiffusion13, StableDiffusion14]

PLACEHOLDERS = {
    "num_inference_steps": 50,
    "guidance_scale": 7.5,
    "width": 512,
    "height": 512,
    "num_images_per_prompt": 1,
    "seed": -1,
    "device": DEVICE_PLACEHOLDER,
    "gpu_memory_mode": "auto",
}

FIELD_ORDER = [
    "negative_prompt",
    "num_inference_steps",
    "guidance_scale",
    "width",
    "height",
    "num_images_per_prompt",
    "seed",
    "device",
    "gpu_memory_mode",
]

LABELS = {
    "negative_prompt": "Negative prompt",
    "num_inference_steps": "Inference steps",
    "guidance_scale": "Guidance scale",
    "width": "Width",
    "height": "Height",
    "num_images_per_prompt": "Images per prompt",
    "seed": "Seed",
    "device": "Device",
    "gpu_memory_mode": "GPU memory mode",
}

TRANSLATIONS = {
    "negative_prompt": (
        "Negative prompt",
        "Prompt negativo",
        "Prompt negativo",
        "Negativer Prompt",
        "负向提示词",
    ),
    "num_inference_steps": (
        "Inference steps",
        "Pasos de inferencia",
        "Etapas de inferência",
        "Inferenzschritte",
        "推理步数",
    ),
    "guidance_scale": (
        "Guidance scale",
        "Escala de guía",
        "Escala de orientação",
        "Führungsskala",
        "引导缩放值",
    ),
    "width": ("Width", "Ancho", "Largura", "Breite", "宽度"),
    "height": ("Height", "Altura", "Altura", "Höhe", "高度"),
    "num_images_per_prompt": (
        "Images per prompt",
        "Imágenes por prompt",
        "Imagens por prompt",
        "Bilder pro Prompt",
        "每提示词图像数",
    ),
    "seed": ("Seed", "Semilla", "Semente", "Seed", "随机种子"),
}

OUT_OF_BOUNDS = [
    ("num_inference_steps", 0),
    ("num_inference_steps", 151),
    ("guidance_scale", -0.5),
    ("guidance_scale", 20.5),
    ("width", 56),
    ("width", 2056),
    ("width", 516),
    ("height", 56),
    ("height", 2056),
    ("height", 516),
    ("num_images_per_prompt", 0),
    ("num_images_per_prompt", 5),
    ("gpu_memory_mode", "fast"),
]


def negative_prompt_placeholder(properties):
    branches = properties["negative_prompt"]["anyOf"]
    return next(b["placeholder"] for b in branches if "placeholder" in b)


@pytest.mark.parametrize("cls", VARIANTS)
def test_variants_share_the_card_schema(cls):
    assert cls.SCHEMA is StableDiffusionV1Schema


@pytest.mark.parametrize("cls", VARIANTS)
def test_removed_fields_are_absent(cls):
    properties = cls.get_schema()["properties"]
    assert "model_name" not in properties
    assert "huggingface_key" not in properties


@pytest.mark.parametrize("cls", VARIANTS)
def test_fields_follow_the_shared_order(cls):
    assert list(cls.get_schema()["properties"]) == FIELD_ORDER


@pytest.mark.parametrize("cls", VARIANTS)
def test_placeholders_match_the_model_cards(cls):
    properties = cls.get_schema()["properties"]
    for name, value in PLACEHOLDERS.items():
        assert properties[name]["placeholder"] == value, name
    assert negative_prompt_placeholder(properties) == ""


@pytest.mark.parametrize("cls", VARIANTS)
def test_form_labels_are_the_field_aliases(cls):
    properties = cls.get_schema()["properties"]
    assert {name: prop["title"].en for name, prop in properties.items()} == LABELS
    for name, prop in properties.items():
        title = prop["title"]
        assert all([title.es, title.pt, title.de, title.zh]), name


@pytest.mark.parametrize("cls", VARIANTS)
def test_form_labels_match_the_other_image_plugins(cls):
    properties = cls.get_schema()["properties"]
    for name, labels in TRANSLATIONS.items():
        title = properties[name]["title"]
        assert (title.en, title.es, title.pt, title.de, title.zh) == labels, name


@pytest.mark.parametrize("cls", VARIANTS)
def test_negative_prompt_is_optional(cls):
    assert "negative_prompt" not in cls.get_schema().get("required", [])
    assert "negative_prompt" not in schema_placeholder_defaults(cls)


@pytest.mark.parametrize("cls", VARIANTS)
def test_placeholder_defaults_validate(cls):
    values = cls.SCHEMA.model_validate(schema_placeholder_defaults(cls))
    assert values.negative_prompt is None
    assert values.model_dump(exclude={"negative_prompt"}) == PLACEHOLDERS


@pytest.mark.parametrize("cls", VARIANTS)
def test_bounds_hold_the_placeholders(cls):
    properties = cls.get_schema()["properties"]
    for name in ("num_inference_steps", "guidance_scale", "width", "height"):
        prop = properties[name]
        assert prop["minimum"] <= prop["placeholder"] <= prop["maximum"], name
    assert properties["width"]["multipleOf"] == 8
    assert properties["height"]["multipleOf"] == 8


@pytest.mark.parametrize(("field", "value"), OUT_OF_BOUNDS)
def test_values_past_the_bounds_are_rejected(field, value):
    values = {**schema_placeholder_defaults(StableDiffusion11), field: value}
    with pytest.raises(ValidationError):
        StableDiffusionV1Schema.model_validate(values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_inference_steps", 1),
        ("num_inference_steps", 150),
        ("guidance_scale", 0.0),
        ("guidance_scale", 20.0),
        ("width", 64),
        ("width", 2048),
        ("num_images_per_prompt", 4),
        ("negative_prompt", "blurry"),
    ],
)
def test_values_on_the_bounds_are_accepted(field, value):
    values = {**schema_placeholder_defaults(StableDiffusion11), field: value}
    assert getattr(StableDiffusionV1Schema.model_validate(values), field) == value
