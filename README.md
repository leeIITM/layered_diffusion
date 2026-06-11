# 🎨 Layered Image Generation with Lightweight Diffusion Pipelines

> A compositional diffusion pipeline for structured, editable, and interpretable image generation using Stable Diffusion, ControlNet, and inpainting — built by [Kutraleeswaran Nattamai Harikrishnan](mailto:ae23b102@smail.iitm.ac.in), IIT Madras.

---

## 📌 Overview

Standard Stable Diffusion synthesizes entire images in one shot — making it difficult to edit individual scene components without regenerating from scratch. This project introduces a **three-stage compositional pipeline** that decomposes generation into:

| Layer | Method | Role |
|---|---|---|
| 🌄 Background | Text-to-Image (SD v1.5) | Global scene context — lighting, landscape, mood |
| 🏠 Midground | ControlNet (Canny / Inpainting) | Structural elements — buildings, bridges, paths |
| 🧍 Foreground | Masked Inpainting / Edge Control | Salient objects — characters, animals, vehicles |

Each layer is independently conditioned, saved as an intermediate output, and blended compositionally — giving you **precise, layer-wise control** without starting over.

---

## 🗂️ Pipeline Architecture

```
Prompt + Image Reference
        │
        ▼
┌──────────────────────┐
│   Background Layer   │  ← Text2Image (SD v1.5, cuda:0)
│  "misty forest..."   │
└──────────┬───────────┘
           │ Generated BG image
           ▼
┌──────────────────────┐
│   Midground Layer    │  ← ControlNet Canny / Inpainting (cuda:1)
│  "wooden bridge..."  │
└──────────┬───────────┘
           │ Generated MG image
           ▼
┌──────────────────────┐
│   Foreground Layer   │  ← Masked Inpainting / Edge (cuda:1)
│  "person in cloak..."│
└──────────┬───────────┘
           │
           ▼
     Final Composite
```

---

## ⚙️ Compute Setup

All experiments run on **Kaggle Notebooks** with dual NVIDIA T4 GPUs.

| Component | Model | Device |
|---|---|---|
| Text-to-Image | `runwayml/stable-diffusion-v1-5` | `cuda:0` |
| Inpainting | `runwayml/stable-diffusion-inpainting` | `cuda:1` |
| ControlNet | `lllyasviel/sd-controlnet-canny` | `cuda:1` |

Precision: `torch.float16` across all models.

---

## 🔬 Ablation Studies

### 4.1 Canny Edge Thresholding

Tested thresholds `(30,80)`, `(50,150)`, `(100,200)` with and without Gaussian blur preprocessing.

| Config | Effect |
|---|---|
| Low threshold `(30,80)` | Finer edges, more noise |
| High threshold `(100,200)` | Smoother, but oversimplified |
| Gaussian blur + Canny | Best edge continuity, reduced noise ✅ |

---

### 4.2 ControlNet Conditioning Scale

Swept `controlnet_conditioning_scale` from **0.3 → 1.2**.

| Scale | Behavior |
|---|---|
| 0.3 | Creative, weak edge adherence |
| **0.6–0.9** | Best balance of fidelity and realism ✅ |
| 1.2 | Rigid edge alignment, unnatural look |

---

### 4.3 Resolution Study

Generated at `256×256`, `384×384`, `512×512`.

| Resolution | Inference Time | GPU Memory | Quality |
|---|---|---|---|
| 256×256 | Fastest | Lowest | Low sharpness |
| **384×384** | Moderate | Moderate | Best tradeoff ✅ |
| 512×512 | Slowest | Highest | Highest detail |

---

### 4.4 Layer Removal Ablation

Prompt: *"A person standing in front of a house with trees in the background"*

| Variant | CLIP Score | Interpretation |
|---|---|---|
| Full Pipeline | 22.13 | Strong overall alignment |
| No Background | 15.25 | 🔴 Background critical for semantic grounding |
| No Midground | 24.99 | Midground less CLIP-critical in this context |
| No Foreground | 25.39 | Foreground may introduce misalignment in full pipeline |

> **Key finding:** Background prompts anchor the semantic meaning of the whole scene. Removing them causes the biggest CLIP score drop.

---

### 4.5 Layer Order Perturbation

Tested permutations: `BG→MG→FG`, `MG→BG→FG`, `FG→MG→BG`

| Order | CLIP Score | Notes |
|---|---|---|
| **BG → MG → FG** | **27.06** | Canonical order — best semantic flow ✅ |
| MG → BG → FG | 15.16 | Spatial grounding lost |
| FG → MG → BG | 17.08 | Background treated as filler |

> **Token attribution insight:** Canonical order produces balanced attribution across tokens like *scenic*, *mountain*, *person*. Non-canonical orders over-emphasize one layer's tokens, weakening scene coherence.

---

### 4.6 Inference Steps × CFG Scale Grid

Prompt: *"A scenic mountain landscape with a wooden house and a person"* at 512×512.

| Steps | CFG | Time (s) | Memory (GB) | Sharpness ↑ |
|---|---|---|---|---|
| 15 | 5 | 4.46 | 3.41 | 2038.23 |
| 15 | 7.5 | 4.64 | 3.41 | 2122.87 |
| 15 | 10 | 4.79 | 3.41 | 2202.87 |
| 30 | 5 | 8.77 | 3.41 | 1627.85 |
| 30 | 7.5 | 8.27 | 3.41 | 3577.58 |
| 30 | 10 | 7.89 | 3.41 | 4032.12 |
| **50** | **5** | **12.47** | **3.41** | **4550.24** ✅ |
| 50 | 7.5 | 12.27 | 3.41 | 2579.19 |
| 50 | 10 | 12.41 | 3.41 | 1710.30 |

> Peak GPU memory stayed constant at 3.41 GB across all configs — bottleneck is model architecture, not sampling depth. Sharpness peaks at (50 steps, CFG=5); higher CFG at deeper steps introduces oversaturation.

---

## 📊 Key Findings Summary

- ✅ **Canonical layer order (BG → MG → FG)** is critical — matches human scene perception and produces highest CLIP alignment
- ✅ **Background prompts** are the most semantically important layer for grounding
- ✅ **ControlNet scale 0.6–0.9** balances realism and structural fidelity
- ✅ **Gaussian blur before Canny** improves edge quality
- ✅ **384×384** is the sweet spot for quality vs. compute
- ✅ **50 steps, CFG=5** maximizes sharpness

---

## 🚀 Future Work

- **Layer-specific LoRA adapters** — targeted style/domain control per layer without full retraining
- **Adapter ablation** — quantify semantic drift and prompt-layer fidelity with/without adapters
- **Domain-specific conditioning** — architectural, medical, cultural motifs
- **Interactive Gradio UI** — swap adapters, edit layers, modify prompts in real time
- **Compositional video generation** — temporal consistency modules for frame-wise adapter control

---

## 📚 References

1. Ho et al. — [DDPM (NeurIPS 2020)](https://arxiv.org/abs/2006.11239)
2. Song et al. — [DDIM (ICLR 2021)](https://arxiv.org/abs/2010.02502)
3. Rombach et al. — [Latent Diffusion / Stable Diffusion (CVPR 2022)](https://arxiv.org/abs/2112.10752)
4. Zhang & Agrawala — [ControlNet (2023)](https://arxiv.org/abs/2302.05543)
5. Chefer et al. — [Transformer Interpretability (CVPR 2021)](https://arxiv.org/abs/2012.09838)
6. Jain & Wallace — [Attention is not Explanation (NAACL 2019)](https://arxiv.org/abs/1902.10186)
7. Li et al. — [Compositional Scene Generation (CVPR 2023)](https://arxiv.org/abs/2304.06678)

---

## 👤 Author

**Kutraleeswaran Nattamai Harikrishnan**  
Department of Aerospace Engineering, IIT Madras  
`ae23b102@smail.iitm.ac.in`

---

*This project was submitted as part of coursework at IIT Madras.*
