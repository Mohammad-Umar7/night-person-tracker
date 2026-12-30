# Night Person Tracker

Detects people in night footage from a fixed camera, follows each one with an ID, and
describes how they move (still, walking, running). Uses an ordinary camera, not thermal.

**Status: in progress.** Detection, tracking and basic motion run on recorded video. The first
night-trained model is measured below; a version that also uses movement is being tested.

## Results so far

Tested on the 3,463 LLVIP test photos, from streets the model never saw in training
(normal camera only, 640 px, YOLO26s).

| Test set | Model | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| All test streets | Pretrained | 71.7% | 79.6% | 44.1% |
| All test streets | **Night-trained** | **81.8%** | **90.0%** | **51.5%** |
| Three darkest streets | Pretrained | 61.6% | 71.7% | 38.1% |
| Three darkest streets | **Night-trained** | **76.5%** | **85.5%** | **46.3%** |

**Known weakness.** This first model is specialised to street cameras. On 80 dark clips from a
different, close-up camera (ARID), it found a person in 32% of frames, against 81% for the
pretrained model. Training on more varied photos is being added to fix this.

Published scores on the same photos, normal camera only:

| Model | AP50 | AP50-95 | Source |
|---|---|---|---|
| YOLOv3 | 87.1% | 46.6% | [LLVIP](https://arxiv.org/abs/2108.10831) |
| YOLOv5l | 90.8% | 52.7% | [LLVIP](https://arxiv.org/abs/2108.10831) |
| YOLOv8l | 91.9% | 54.0% | [InfraNet](https://arxiv.org/abs/2607.03795) |
| YOLOv11x | 91.5% | 54.7% | [YOLOv11-RGBT](https://arxiv.org/abs/2506.14696) |

These come from the papers, not from our own runs, and training settings differ.

## How it works

1. **Detect**: YOLO26, starting from pretrained weights and fine-tuned on night images
2. **Track**: BoT-SORT, set up for a camera that does not move
3. **Motion**: speed in body heights per second, so it works at any distance without calibration

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

Install a CUDA build of PyTorch first if you want to use an NVIDIA GPU.

## Use

```
nightwatch track video.mp4 --out outputs/tracked.mp4
```

## Data

Training uses [LLVIP](https://github.com/bupt-ai-cz/LLVIP), which is free for non-commercial
use. It is not included in this repository. See [docs/DATA.md](docs/DATA.md).

## Licence

AGPL-3.0, because the project builds on Ultralytics YOLO. The dataset has its own terms.
