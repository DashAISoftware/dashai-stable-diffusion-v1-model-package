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

Each model card in DashAI has a download control that does the same as `POST /api/v1/component/<Name>/download`, for example `POST /api/v1/component/StableDiffusion14/download`. The files go to `<DashAI data folder>/components/<ClassName>/`, for example `~/.DashAI/components/StableDiffusion14/stable-diffusion-v1-4/`. The same control deletes them. A session cannot start until the model is downloaded.

The download keeps only the files the diffusers pipeline reads: the float16 safetensors weights together with the configs, tokenizer, scheduler and feature extractor. The CompVis checkpoints are open, so no Hugging Face account or token is needed.

## Parameters

All four models share these parameters. The defaults follow the model cards: 512 x 512 px training resolution, `guidance_scale=7.5` and 50 sampling steps.

| Name | Description | Default | Allowed range |
| --- | --- | --- | --- |
| `negative_prompt` | Text describing what to keep out of the image. Leave it empty to skip it. | empty | any text, optional |
| `num_inference_steps` | Number of denoising steps. More steps refine the image but take longer. | 50 | 1 to 150 |
| `guidance_scale` | How strongly the image follows the prompt. | 7.5 | 0 to 20 |
| `width` | Width of the generated image in pixels, a multiple of 8. | 512 | 64 to 2048, multiple of 8 |
| `height` | Height of the generated image in pixels, a multiple of 8. | 512 | 64 to 2048, multiple of 8 |
| `num_images_per_prompt` | Number of images generated for each prompt. | 1 | 1 to 4 |
| `seed` | Seed for reproducible images. A negative value draws a new seed on every run. | -1 | any integer |
| `device` | Device the model runs on. A GPU is much faster than the CPU. | first detected GPU, else CPU | CPU or a detected GPU |
| `gpu_memory_mode` | How much of the model is kept on the GPU. | `auto` | `auto`, `full`, `model`, `sequential` |

## Upgrading from 0.0.x

- The single `StableDiffusionV1Model` class and its `model_name` field are replaced by `StableDiffusion11`, `StableDiffusion12`, `StableDiffusion13` and `StableDiffusion14`, one class per checkpoint.
- Sessions created with `StableDiffusionV1Model` cannot be reopened. Create a new session with the matching model.
- New sessions start from the model card defaults: 50 steps, guidance 7.5, 512 x 512 (0.0.x used 15 steps, guidance 3.5, 512 x 512).
- A seed of 0 is now a fixed seed; only negative seeds draw a new one.
- Older versions loaded the weights from the global Hugging Face cache. Those copies under `~/.cache/huggingface/hub` are no longer used and can be deleted.

## Development

Run the tests and build the package from the plugin repository in its own virtual environment, never in DashAI's (Windows commands shown):

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

The tests never download weights or build a real pipeline.

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- Stable Diffusion v1.1: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.2: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.3: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.4: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
