from importlib.metadata import entry_points

from DashAI.back.credentials.huggingface_credential import HuggingFaceCredential
from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.text_to_image_generation_task import (
    TextToImageGenerationTask,
)

from dashai_stable_diffusion_v1_model_package import stable_diffusion_v1_model
from dashai_stable_diffusion_v1_model_package.stable_diffusion_v1_model import (
    StableDiffusion11,
    StableDiffusion12,
    StableDiffusion13,
    StableDiffusion14,
)

PACKAGE = "dashai_stable_diffusion_v1_model_package"
VARIANTS = [StableDiffusion11, StableDiffusion12, StableDiffusion13, StableDiffusion14]
VARIANT_NAMES = {cls.__name__ for cls in VARIANTS}


def plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith(f"{PACKAGE}.")
    ]


def test_entry_points_are_exactly_the_variants():
    assert {point.name for point in plugin_entry_points()} == VARIANT_NAMES
    assert len(plugin_entry_points()) == len(VARIANTS)


def test_each_entry_point_loads_its_class():
    for point in plugin_entry_points():
        loaded = point.load()
        assert loaded.__name__ == point.name
        assert loaded is getattr(stable_diffusion_v1_model, point.name)


def test_startup_discovery_lists_each_variant_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in VARIANT_NAMES:
        assert names.count(name) == 1
    assert "StableDiffusion1GenerationModel" not in names
    assert "StableDiffusionV1Model" not in names


def test_get_available_plugins_lists_each_variant_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.plugins.utils import get_available_plugins

    plugins = [
        cls for cls in get_available_plugins() if cls.__module__.startswith(PACKAGE)
    ]

    assert sorted(cls.__name__ for cls in plugins) == sorted(VARIANT_NAMES)


def test_variants_register_as_downloadable_generative_models(components_root):
    registry = ComponentRegistry(
        initial_components=[TextToImageGenerationTask, HuggingFaceCredential, *VARIANTS]
    )

    for cls in VARIANTS:
        entry = registry[cls.__name__]
        assert entry["type"] == "GenerativeModel"
        related = {
            item["name"] for item in registry.get_related_components(cls.__name__)
        }
        assert "TextToImageGenerationTask" in related
        assert entry["metadata"]["requires_download"] is True
        assert entry["metadata"]["download_size_bytes"] == cls.DOWNLOAD_SIZE_BYTES
        assert entry["required_credentials"] == []
        assert entry["credentials_satisfied"] is True
        assert entry["downloaded"] is False
