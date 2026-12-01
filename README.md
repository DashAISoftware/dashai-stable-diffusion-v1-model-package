# Stable Diffusion v1 for DashAI

This plugin adds the four Stable Diffusion v1 checkpoints by CompVis to DashAI as text to image models, one model per checkpoint. DashAI downloads the weights of each model into its own folder, and sessions run them with the defaults of the official model cards.

## Included models

| Component | Display name | Checkpoint | Download size | Hugging Face access |
| --- | --- | --- | --- | --- |
| `StableDiffusion11` | Stable Diffusion v1.1 | [CompVis/stable-diffusion-v1-1](https://huggingface.co/CompVis/stable-diffusion-v1-1) | 2.7 GB | open |
| `StableDiffusion12` | Stable Diffusion v1.2 | [CompVis/stable-diffusion-v1-2](https://huggingface.co/CompVis/stable-diffusion-v1-2) | 2.7 GB | open |
| `StableDiffusion13` | Stable Diffusion v1.3 | [CompVis/stable-diffusion-v1-3](https://huggingface.co/CompVis/stable-diffusion-v1-3) | 2.7 GB | open |
| `StableDiffusion14` | Stable Diffusion v1.4 | [CompVis/stable-diffusion-v1-4](https://huggingface.co/CompVis/stable-diffusion-v1-4) | 2.7 GB | open |

How the checkpoints were trained, from their model cards:

- v1.1: 237k steps at 256 px on laion2B-en, then 194k steps at 512 px on laion high resolution.
- v1.2: resumed from v1.1, 515k steps at 512 px on laion improved aesthetics.
- v1.3: resumed from v1.2, 195k steps at 512 px on laion improved aesthetics with 10 percent text conditioning dropout.
- v1.4: resumed from v1.2, 225k steps at 512 px on laion aesthetics v2 5+ with 10 percent text conditioning dropout.

## Requirements

- DashAI 0.11.0 or newer.
- About 2.7 GB of free disk space for each downloaded model.
- A CUDA GPU with about 3 to 4 GB of free VRAM for 512 x 512 images; the weights load in float16 on the GPU. CPU works in float32, but it is slow.
- With `gpu_memory_mode` set to `auto`, DashAI measures the free VRAM when the model loads and offloads parts of the pipeline to system RAM when the GPU is short.

## Installation

Install the plugin from the Plugins page in DashAI, or install it into the Python environment that runs DashAI and restart DashAI:

```
pip install dashai_stable_diffusion_v1_model_package
```

## Downloading the weights

Each model shows a download control on its card in DashAI. It does the same as `POST /api/v1/component/<Name>/download`, for example `POST /api/v1/component/StableDiffusion14/download`. The files go to `<DashAI data folder>/components/<ClassName>/`, for example `~/.DashAI/components/StableDiffusion14/stable-diffusion-v1-4/`. Only the float16 safetensors weights are downloaded, together with the configs, tokenizer, scheduler and feature extractor. Delete the files from the same control.

A session cannot start until its model is downloaded. The CompVis checkpoints are open, so no Hugging Face account or token is needed.

## Parameters

All four models share these parameters. The defaults follow the model cards: 512 x 512 px training resolution, `guidance_scale=7.5` and 50 sampling steps.

| Name | Description | Default | Allowed range |
| --- | --- | --- | --- |
| `negative_prompt` | Text describing what to keep out of the image | empty | any text, optional |
| `num_inference_steps` | Number of denoising steps | 50 | 1 to 150 |
| `guidance_scale` | How strongly the image follows the prompt | 7.5 | 0 to 20 |
| `width` | Width of the image in pixels | 512 | 64 to 2048, multiple of 8 |
| `height` | Height of the image in pixels | 512 | 64 to 2048, multiple of 8 |
| `num_images_per_prompt` | Images generated for each prompt | 1 | 1 to 4 |
| `seed` | Seed for reproducible images; a negative value draws a new seed on every run | -1 | any integer |
| `device` | Device used for generation | first detected GPU, else CPU | detected GPUs or CPU |
| `gpu_memory_mode` | How much of the model stays on the GPU | `auto` | `auto`, `full`, `model`, `sequential` |

## Upgrading from 0.0.x

- The single `StableDiffusionV1Model` class and its `model_name` field are replaced by `StableDiffusion11`, `StableDiffusion12`, `StableDiffusion13` and `StableDiffusion14`, one class per checkpoint.
- Sessions created with `StableDiffusionV1Model` cannot be reopened after the upgrade. Create a new session with the matching model.
- The defaults changed to 50 steps (was 15) and a guidance scale of 7.5 (was 3.5). A seed of 0 is now a fixed seed; only negative seeds draw a new one.
- Older versions loaded the weights from the Hugging Face cache. Those copies under `~/.cache/huggingface/hub` (folders `models--CompVis--stable-diffusion-v1-*`) are no longer used and can be deleted.

## Development

Run the tests and build the package in the plugin's own virtual environment, never in DashAI's:

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

The tests never download weights or build a real pipeline.

## License

The model weights have their own licenses, set by CompVis on each model card:

- Stable Diffusion v1.1: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.2: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.3: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.4: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
