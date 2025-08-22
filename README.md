# layered_diffusion


## 📌 Project Title

**Layered Image Generation with Lightweight Diffusion Pipelines**

---

## 📜 Description

This project explores layered and compositional image generation using pretrained diffusion models such as Stable Diffusion 1.5.

It implements modular workflows to control different semantic layers—like backgrounds, midgrounds, and foregrounds—using strategies such as masking, inpainting, and ControlNet-based conditioning.

The goal is to enable interpretable, staged, and controllable image synthesis with minimal or no model fine-tuning.

---

## 🎯 Features

✅ Uses pretrained Stable Diffusion models (Hugging Face diffusers)
✅ Layer-wise generation with masks, semantic maps, or sketches
✅ ControlNet support for edge maps, segmentation, and pose conditioning
✅ Inpainting-based compositional control
✅ Optional Gradio demo for interactive generation

---

## ⚡ Goals

* Build a modular image generation pipeline for layered control
* Enable semantic conditioning at different stages
* Demonstrate layered synthesis via qualitative results and ablation studies

---

## 🔧 Tech Stack

* Python
* PyTorch
* Hugging Face diffusers
* ControlNet
* xformers (for memory efficiency)
* Gradio (optional UI)

---

## 📂 Deliverables

* Modular and reproducible code (compatible with local GPU or Colab/Kaggle)
* Example generated images showing layer-wise control
* Technical report (6–8 pages) describing the approach and results

---

## 💻 Hardware Requirements

* Recommended GPU with ≥12 GB VRAM

* Tested on 2 T4 GPUs

