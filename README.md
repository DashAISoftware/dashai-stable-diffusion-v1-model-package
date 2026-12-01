# Stable Diffusion v1 for DashAI

This plugin adds the Stable Diffusion v1.1, v1.2, v1.3 and v1.4 text to image models by CompVis to DashAI, one component per checkpoint: `StableDiffusion11`, `StableDiffusion12`, `StableDiffusion13` and `StableDiffusion14`. DashAI downloads the weights of each model into its own folder, and new sessions start from the defaults of the official model cards.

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

`StableDiffusion11`, `StableDiffusion12`, `StableDiffusion13` and `StableDiffusion14` share one schema, `StableDiffusionV1Schema`. The defaults follow the model cards: 512 x 512 px training resolution, `guidance_scale=7.5` and 50 sampling steps.

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `negative_prompt` | string, optional | empty | any text | Text describing what to keep out of the image. Leave it empty to skip it. |
| `num_inference_steps` | integer | 50 | 1 to 150 | Number of denoising steps. More steps refine the image but take longer. |
| `guidance_scale` | float | 7.5 | 0 to 20 | How strongly the image follows the prompt. |
| `width` | integer | 512 | 64 to 2048, multiple of 8 | Width of the generated image in pixels, a multiple of 8. |
| `height` | integer | 512 | 64 to 2048, multiple of 8 | Height of the generated image in pixels, a multiple of 8. |
| `num_images_per_prompt` | integer | 1 | 1 to 4 | Number of images generated for each prompt. |
| `seed` | integer | -1 | any integer | Seed for reproducible images. A negative value draws a new seed on every run. |
| `device` | choice | first detected GPU, else CPU | `CPU` or a detected GPU | Device the model runs on. A GPU is much faster than the CPU. |
| `gpu_memory_mode` | choice | `auto` | `auto`, `full`, `model`, `sequential` | How much of the model is kept on the GPU. |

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

## References

Model cards and code:

- CompVis. Stable Diffusion v1.1 model card. Hugging Face, 2022. https://huggingface.co/CompVis/stable-diffusion-v1-1
- CompVis. Stable Diffusion v1.2 model card. Hugging Face, 2022. https://huggingface.co/CompVis/stable-diffusion-v1-2
- CompVis. Stable Diffusion v1.3 model card. Hugging Face, 2022. https://huggingface.co/CompVis/stable-diffusion-v1-3
- CompVis. Stable Diffusion v1.4 model card. Hugging Face, 2022. https://huggingface.co/CompVis/stable-diffusion-v1-4
- CompVis. stable-diffusion, the official code of the latent text to image diffusion model. GitHub, 2022. https://github.com/CompVis/stable-diffusion

Papers:

1. Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser and Björn Ommer. High-Resolution Image Synthesis With Latent Diffusion Models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 10684 to 10695, 2022. [CVF open access](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html), [arXiv:2112.10752](https://arxiv.org/abs/2112.10752). The latent diffusion model behind all four checkpoints.

```bibtex
@InProceedings{Rombach_2022_CVPR,
    author    = {Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj\"orn},
    title     = {High-Resolution Image Synthesis With Latent Diffusion Models},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {10684-10695}
}
```

2. Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger and Ilya Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR volume 139, pages 8748 to 8763, 2021. [PMLR](https://proceedings.mlr.press/v139/radford21a.html), [arXiv:2103.00020](https://arxiv.org/abs/2103.00020). CLIP; the checkpoints use its ViT-L/14 text encoder.

```bibtex
@InProceedings{pmlr-v139-radford21a,
  title = 	 {Learning Transferable Visual Models From Natural Language Supervision},
  author =       {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle = 	 {Proceedings of the 38th International Conference on Machine Learning},
  pages = 	 {8748--8763},
  year = 	 {2021},
  editor = 	 {Meila, Marina and Zhang, Tong},
  volume = 	 {139},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {18--24 Jul},
  publisher =    {PMLR},
  pdf = 	 {http://proceedings.mlr.press/v139/radford21a/radford21a.pdf},
  url = 	 {https://proceedings.mlr.press/v139/radford21a.html},
}
```

3. Jonathan Ho and Tim Salimans. Classifier-Free Diffusion Guidance. arXiv:2207.12598, 2022; a short version appeared in the NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. [arXiv:2207.12598](https://arxiv.org/abs/2207.12598). The guidance that `guidance_scale` controls; v1.3 and v1.4 dropped 10 percent of the text conditioning during training to improve it.

```bibtex
@misc{ho2022classifierfreediffusionguidance,
      title={Classifier-Free Diffusion Guidance},
      author={Jonathan Ho and Tim Salimans},
      year={2022},
      eprint={2207.12598},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2207.12598},
}
```

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- Stable Diffusion v1.1: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.2: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.3: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)
- Stable Diffusion v1.4: [CreativeML OpenRAIL M](https://huggingface.co/spaces/CompVis/stable-diffusion-license)

The dependencies whose license differs from MIT:

- [diffusers](https://github.com/huggingface/diffusers): Apache License 2.0.
- [PyTorch](https://github.com/pytorch/pytorch) (`torch`): BSD 3 Clause license; its wheels also bundle third party code under their own licenses.
