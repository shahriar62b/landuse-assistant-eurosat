# A Land-Use Assistant for Planning Offices

**Labelling and searching Sentinel-2 tiles.** Final project of Team DualCore (Rifat Faruk Zitu, Shahriar Sakib), BK-IAC Generative AI and Deep Learning, CSE, BUET, Batch 33.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shahriar62b/landuse-assistant-eurosat/blob/main/notebooks/FP_LandUse_Assistant.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow)](https://huggingface.co/5AK13/resnet18-eurosat-landuse)

## The task
- **For:** staff at a planning office who keep land-use maps up to date from satellite images.
- **In:** a 64×64 Sentinel-2 RGB tile, or a sentence such as "a motorway with an interchange".
- **Out:** one of 10 land-use labels with a confidence and a review flag (confidence below 0.6), or the 5 best-matching tiles.
- **Pass rule:** a tile passes if the label is correct; a search query passes if at least 3 of its top 5 tiles have the intended class.

**What is new compared with our Assignment 2** (4 classes, colour histograms vs frozen ResNet-18): 10 classes, an MLP, fine-tuning, CLIP embeddings and zero-shot labels, Gemini and an open vision LLM with plain vs designed prompts, semantic search, a review flag, and a final test on fresh tiles.

## How to run one example
**Quickest (CPU, one minute):** label a tile with our fine-tuned ResNet-18 from Hugging Face.
```bash
pip install torch torchvision huggingface_hub safetensors pillow
python examples/predict_tile.py path/to/tile.jpg --repo 5AK13/resnet18-eurosat-landuse
```
Tested on: Windows 10, Python 3.11.9; AnnualCrop_536.jpg -> `{'land_use': 'AnnualCrop', 'confidence': 0.992, 'needs_review': False, 'runner_up': 'Highway'}`

Any EuroSAT RGB tile works, e.g. `AnnualCrop_536.jpg` from https://github.com/phelber/EuroSAT. Download EuroSAT_RGB.zip using the link on that page and unzip it to get the tiles.

**Full pipeline (GPU, 30–45 min):** open the notebook with the Colab badge above (or import it into Kaggle).
1. Choose a T4 GPU runtime.
2. Optional, for the Gemini comparison: add a secret named `GEMINI_API_KEY` (Colab: key icon on the left; Kaggle: Add-ons → Secrets). Without it the Gemini cells are skipped.
3. Run all. The last cell labels one fresh tile with the chosen final system and runs one search query.

The notebook downloads EuroSAT and all models itself. Outputs go to Google Drive (`DualCore_FP`) on Colab or `/kaggle/working/DualCore_FP` on Kaggle.

## Results (from our run; files in `results/`)
All comparisons on the same 200 practice tiles (LLMs: 50 of them; search: 10 queries):

| Version | Building blocks | Cases | Pass rate | Balanced accuracy |
|---|---|---|---|---|
| Baseline: colour histogram + LogReg | 1 Classical ML | 200 | 0.530 | 0.530 |
| ResNet-18 features + LogReg | 1 Classical ML + 3 CNN | 200 | 0.880 | 0.880 |
| ResNet-18 features + MLP (PyTorch) | 2 MLP + 3 CNN | 200 | 0.910 | 0.910 |
| CLIP embeddings + LogReg | 1 Classical ML + 7 Embedding | 200 | 0.940 | 0.940 |
| CLIP zero-shot (no training tiles) | 7 Embedding | 200 | 0.410 | 0.410 |
| Fine-tuned ResNet-18 | 3 CNN + A Transfer learning | 200 | 0.935 | 0.935 |
| Gemini (gemini-3.5-flash-lite), plain prompt | 8 LLM | 50 | 0.660 | 0.660 |
| Gemini (gemini-3.5-flash-lite), designed prompt | 8 LLM + C Prompt design | 50 | 0.660 | 0.660 |
| Qwen2.5-VL-3B-Instruct, plain prompt | 8 LLM | 50 | 0.260 | 0.260 |
| Qwen2.5-VL-3B-Instruct, designed prompt | 8 LLM + C Prompt design | 50 | 0.120 | 0.120 |
| Fine-tuned ResNet-18 on the same LLM cases | 3 CNN (reference) | 50 | 0.960 | 0.960 |
| CLIP semantic search | 7 Embedding + B Semantic search | 10 | 0.600 |  |
| keyword lookup | 3 CNN (labels only) | 10 | 0.300 |  |

**Final solution** (chosen on practice tiles): CLIP embeddings + LogReg. On 300 fresh final tiles it reaches **0.927** balanced accuracy against **0.590** for the colour-histogram baseline.

| Class | Baseline recall | Final recall |
|---|---|---|
| AnnualCrop | 0.53 | 0.90 |
| Forest | 0.93 | 0.97 |
| HerbaceousVegetation | 0.40 | 0.97 |
| Highway | 0.17 | 0.80 |
| Industrial | 0.87 | 1.00 |
| Pasture | 0.67 | 0.93 |
| PermanentCrop | 0.50 | 0.83 |
| Residential | 0.67 | 1.00 |
| River | 0.47 | 0.87 |
| SeaLake | 0.70 | 1.00 |

## Repository
- `notebooks/FP_LandUse_Assistant.ipynb`: the full pipeline, with the outputs of our run
- `results/`: comparison tables, final evaluation, search results, figures, and the saved LLM answers (`fp_llm_cache.json`, model replies only)
- `examples/predict_tile.py`: label one tile with the Hugging Face model

## Data, models and credits
- EuroSAT RGB: https://github.com/phelber/EuroSAT (P. Helber et al., IEEE JSTARS 2019)
- ResNet-18 (torchvision, ImageNet weights); CLIP `openai/clip-vit-base-patch32`; `Qwen/Qwen2.5-VL-3B-Instruct`; Gemini 3.5 Flash-Lite via Google AI Studio
- Only public EuroSAT tiles are sent to an API. No API key is stored in this repository.
- AI assistance: we used an AI coding assistant (Claude) to help write code and text; all experiments were run and checked by the team.

MIT licence.
