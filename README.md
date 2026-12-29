# A Land-Use Assistant for Planning Offices

**Labelling and searching Sentinel-2 tiles.** Final project of Team DualCore (Rifat Faruk Zitu, Shahriar Sakib) for BK-IAC Generative AI and Deep Learning, CSE, BUET, Batch 33. It extends our Assignment 2 (4-class EuroSAT, colour histograms vs frozen ResNet-18) to 10 classes with fine-tuning, CLIP, Gemini and an open vision LLM.

**For:** planning-office staff who keep land-use maps up to date.
**In:** a 64×64 Sentinel-2 RGB tile, or a sentence such as "a motorway with an interchange".
**Out:** a land-use label with confidence and a review flag, or the 5 best-matching tiles.

> Work in progress: the notebook, results and full instructions are being added.

## Data and models
- EuroSAT RGB: https://github.com/phelber/EuroSAT (Helber et al., IEEE JSTARS 2019)
- ResNet-18 (torchvision, ImageNet weights), CLIP `openai/clip-vit-base-patch32`, `Qwen/Qwen2.5-VL-3B-Instruct`, Gemini 3.5 Flash-Lite (Google AI Studio API)

Only public EuroSAT tiles are sent to an API. No API key is stored in this repository; the notebook reads it from Colab or Kaggle secrets.
