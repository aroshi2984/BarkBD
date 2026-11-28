# BarkNet-Lite and BarkBD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24288362.svg)](https://doi.org/10.5281/zenodo.24288362)
[![Dataset](https://img.shields.io/badge/Dataset-Mendeley%20Data-orange)](https://doi.org/10.17632/zgmrkh6gtw.1)

Code, trained models and results for the paper

**BarkNet-Lite: A Lightweight Texture and Colour Network with the BarkBD Benchmark for Bark-Based Tree Species Recognition in Bangladesh**
Aroshi Ali, Saad Ahmed, Md. Khalid Syfullah

---

## Overview

- **BarkBD** is a bark image dataset for Bangladesh: 14,258 uncropped smartphone photographs of 20 native tree species, collected in four districts (Rangpur, Dinajpur, Bogura, Cox's Bazar) under sunny, cloudy and rainy conditions. Labels were verified by an agroforestry specialist. A fixed 70/15/15 train/validation/test split is provided.
- **BarkNet-Lite** is a 2.96 M-parameter network, trained from random initialisation, that pairs a multi-scale texture pathway with a parallel colour-aware pathway.

| Result | Value |
|---|---|
| Test accuracy, 5 seeds (single image) | 96.64 ± 0.66 % |
| Reference run (used for all detailed analyses) | 95.91 % |
| BarkVN-50 / BarkNet 1.0 / TRUNK12 (retrained from scratch) | 95.86 % / 92.85 % / 69.76 % |
| On-device latency, FP32 TFLite, XNNPACK, 2 threads | 15.34 ± 0.39 ms |
| Parameters / model size | 2.96 M / 11.32 MB |

## Dataset

The images are hosted on Mendeley Data, not in this repository:
**https://doi.org/10.17632/zgmrkh6gtw.1**

## Repository structure

```
.
├── README.md
├── notebooks/                       Training and evaluation notebooks (run on Kaggle, GPU)
│   ├── train_barknet_lite_barkbd.ipynb    BarkNet-Lite on BarkBD (reference run)
│   ├── multiseed.ipynb                    Five-seed study (seeds 42-46)
│   ├── baselines_part1.ipynb              ImageNet-pre-trained baselines
│   ├── baselines_part2.ipynb              ImageNet-pre-trained baselines
│   ├── crossdata_barkvn50.ipynb           Retraining on BarkVN-50
│   ├── crossdata_barknet1.ipynb           Retraining on BarkNet 1.0
│   └── crossdata_trunk12.ipynb            Retraining on TRUNK12
├── certificate/                     Signed botanical-validation certificate for the species labels
├── figure_scripts/                  Scripts that draw paper figures from the result files
│   ├── make_fig_ablation_stage.py
│   ├── make_fig_efficiency_frontier.py
│   ├── make_fig_ondevice.py
│   └── Figures/                           Generated figures (PDF)
└── results/
    ├── reference_run/               Metrics, confusion matrix, predictions, training history
    ├── multiseed/                   Per-seed metrics and mean ± std (seeds 42-46)
    ├── baselines/                   Metrics of the ImageNet-pre-trained backbones
    ├── cross_dataset/               Metrics on BarkVN-50, BarkNet 1.0 and TRUNK12
    │   ├── barkvn50/
    │   ├── barknet1/
    │   └── trunk12/
    ├── stage_ablation/              Stage-level ablation metrics (one folder per removed stage) + McNemar tests
    ├── efficiency/                  On-device benchmark results for the three TFLite exports
    │                                (FP32, dynamic-range INT8, full-integer INT8)
    └── gradcam/                     Grad-CAM / Grad-CAM++ maps, faithfulness and sanity-check results
```

## Trained models

No model weights are included in this repository. The trained Keras and TensorFlow Lite models
are available from the corresponding author on reasonable request. All models can be re-created
with the notebooks in `notebooks/`.

## How to reproduce

1. Download BarkBD from Mendeley Data (link above).
2. Open a notebook from `notebooks/` on Kaggle or Colab with a GPU and change the dataset path
   (the notebooks use Kaggle paths such as `/kaggle/input/...`) to your copy of BarkBD.
3. Run all cells. The outputs are written in the same format as the files in `results/`.
4. Run the scripts in `figure_scripts/` to redraw the figures from the result files.

Main settings: input 224 × 224, Adam (learning rate 1e-3), batch size 32, 5-epoch warmup then cosine decay over 300 epochs, early stopping with patience 40, label smoothing 0.05, MixUp/CutMix. Implemented in TensorFlow/Keras.

## Citation

If you use this code, the models or the dataset, please cite the paper and the dataset.

**Paper (preprint)**

```bibtex
@misc{ali2026barknetlite,
  title         = {{BarkNet-Lite}: A Lightweight Texture and Colour Network with the {BarkBD} Benchmark for Bark-Based Tree Species Recognition in {Bangladesh}},
  author        = {Ali, Aroshi and Ahmed, Saad and Syfullah, Md. Khalid},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note          = {Preprint}
}
```

**Dataset**

```bibtex
@misc{ali2026barkbd,
  title     = {{BarkBD}},
  author    = {Ali, Aroshi and Ahmed, Saad and Syfullah, Khalid},
  year      = {2026},
  publisher = {Mendeley Data},
  version   = {V1},
  doi       = {10.17632/zgmrkh6gtw.1},
  url       = {https://doi.org/10.17632/zgmrkh6gtw.1}
}
```

**Code (this repository, archived on Zenodo; this DOI cites all versions)**

```bibtex
@software{ali2026barknetlite_code,
  title     = {{BarkNet-Lite} and {BarkBD}: code and models},
  author    = {Ali, Aroshi and Ahmed, Saad and Syfullah, Md. Khalid},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24288362},
  url       = {https://doi.org/10.5281/zenodo.24288362}
}
```

## Contact

Aroshi Ali — ali2607501@stud.kuet.ac.bd
