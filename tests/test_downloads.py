from unittest import mock

import pytest
from huggingface_hub.utils import filter_repo_objects

from DashAI.back.dependencies.downloads import downloadable
from DashAI.back.dependencies.downloads.downloadable import HFPretrainedDownloadMixin

from dashai_stable_diffusion_v1_model_package.stable_diffusion_v1_model import (
    StableDiffusion1GenerationModel,
    StableDiffusion11,
    StableDiffusion12,
    StableDiffusion13,
    StableDiffusion14,
)

EXPECTED = [
    (StableDiffusion11, "CompVis/stable-diffusion-v1-1", 2742233601),
    (StableDiffusion12, "CompVis/stable-diffusion-v1-2", 2742233691),
    (StableDiffusion13, "CompVis/stable-diffusion-v1-3", 2742233165),
    (StableDiffusion14, "CompVis/stable-diffusion-v1-4", 2742235913),
]

KEPT_FILES = [
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors",
    "safety_checker/model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "feature_extractor/preprocessor_config.json",
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "model_index.json",
]

DROPPED_FILES = [
    "unet/diffusion_pytorch_model.bin",
    "unet/diffusion_pytorch_model.safetensors",
    "unet/diffusion_pytorch_model.non_ema.safetensors",
    "unet/diffusion_pytorch_model.fp16.bin",
    "safety_checker/pytorch_model.bin",
    "text_encoder/model.safetensors",
    "scheduler/.ipynb_checkpoints/scheduler_config-checkpoint.json",
    "unet/diffusion_flax_model.msgpack",
    "v1-variants-scores.jpg",
]


@pytest.mark.parametrize(("cls", "repo_id", "size"), EXPECTED)
def test_download_declaration(cls, repo_id, size):
    assert issubclass(cls, HFPretrainedDownloadMixin)
    assert cls.REQUIRES_DOWNLOAD is True
    assert cls.MODEL_NAME == repo_id
    assert cls.hf_repos() == [(repo_id, "model")]
    assert cls.DOWNLOAD_SIZE_BYTES == size
    assert cls.get_metadata() == {
        "requires_download": True,
        "download_size_bytes": size,
    }
    assert not getattr(cls, "REQUIRED_CREDENTIALS", [])


def test_base_class_fixes_no_checkpoint():
    assert StableDiffusion1GenerationModel.hf_repos() == []


@pytest.mark.parametrize(("cls", "repo_id", "size"), EXPECTED)
def test_component_dir_and_download_state(components_root, cls, repo_id, size):
    assert cls.component_dir() == components_root / cls.__name__
    assert cls.is_downloaded() is False

    local = components_root / cls.__name__ / repo_id.split("/")[-1]
    local.mkdir(parents=True)
    assert cls.is_downloaded() is False
    (local / "model_index.json").write_text("{}")

    assert cls.is_downloaded() is True
    cls.delete()
    assert cls.is_downloaded() is False


def test_default_ignore_patterns_are_extended():
    patterns = StableDiffusion1GenerationModel.HF_IGNORE_PATTERNS
    for pattern in downloadable.HFDownloadableMixin.HF_IGNORE_PATTERNS:
        assert pattern in patterns
    for cls, _, _ in EXPECTED:
        assert cls.HF_IGNORE_PATTERNS == patterns


def test_ignore_patterns_keep_only_fp16_safetensors_and_configs():
    kept = list(
        filter_repo_objects(
            KEPT_FILES + DROPPED_FILES,
            ignore_patterns=StableDiffusion1GenerationModel.HF_IGNORE_PATTERNS,
        )
    )

    assert kept == KEPT_FILES


@pytest.mark.parametrize(("cls", "repo_id", "size"), EXPECTED)
def test_download_fetches_the_checkpoint_into_the_component_folder(
    components_root, cls, repo_id, size
):
    with mock.patch.object(downloadable, "snapshot_download") as snapshot:
        cls.download()

    snapshot.assert_called_once()
    kwargs = snapshot.call_args.kwargs
    assert kwargs["repo_id"] == repo_id
    assert kwargs["repo_type"] == "model"
    assert kwargs["local_dir"] == str(
        components_root / cls.__name__ / repo_id.split("/")[-1]
    )
    assert kwargs["ignore_patterns"] == cls.HF_IGNORE_PATTERNS
    assert "allow_patterns" not in kwargs
