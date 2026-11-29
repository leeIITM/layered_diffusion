# Layered Diffusion

A notebook prototype for composing images in background, midground, and foreground stages using pretrained Stable Diffusion, Canny-conditioned ControlNet, and inpainting.

![Saved inference-time comparison from the notebook resolution experiment](assets/readme/resolution-inference-time.png)

## How it works

The background starts from text or an edge-conditioned image. Midground and foreground stages can pass the image through, apply edge conditioning, or use inpainting with a fixed rectangular mask. Each stage receives the previous output. The notebook also exposes stage controls through a Gradio prototype.

```mermaid
flowchart LR
  A["Prompt or reference image"] --> B["Background"]
  B --> C["Midground"]
  C --> D["Foreground"]
  D --> E["Composite image"]
```

## Saved ablation

The saved layer-removal cell reports these CLIP model scores for its test prompt. These are prompt-specific scores, with higher values indicating greater similarity under the scoring model.

| Variant | CLIP score |
|---|---:|
| Full pipeline | 28.05 |
| Omit background | 27.01 |
| Omit midground | 30.54 |
| Omit foreground | 29.35 |

The ablation notebook also explores layer order, Canny thresholds, resolution, and sampling settings. The results depend on prompt, initialization, and model configuration. They do not establish a general improvement over single-pass generation.

## Files and usage

- [Composition notebook](compositional-pipeline.ipynb) — pretrained pipelines, stage functions, and Gradio interface.
- [Ablation notebook](ablation-study-final.ipynb) — saved experiments and diagnostic plots.
- [Project report](project_diffusion.pdf)

Use a GPU-backed Jupyter runtime with PyTorch, Diffusers, Transformers, Accelerate, safetensors, controlnet_aux, Pillow, and NumPy. Gradio supports the UI, and the analysis cells use plotting and image-processing libraries. Access to pretrained checkpoints is required. The saved notebook records an undefined variable when a midground or foreground Canny stage receives no image. Use an image input for that mode. A fresh execution and current checkpoint availability remain unverified.

## Credits and references

Kutraleeswaran Nattamai Harikrishnan, IIT Madras. The project uses pretrained models and refers to [DDPM](https://arxiv.org/abs/2006.11239), [DDIM](https://arxiv.org/abs/2010.02502), [latent diffusion](https://arxiv.org/abs/2112.10752), [ControlNet](https://arxiv.org/abs/2302.05543), [Transformer interpretability](https://arxiv.org/abs/2012.09838), and [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
