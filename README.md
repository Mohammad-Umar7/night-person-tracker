# Night Person Tracker

Detects people in night footage from a fixed camera, follows each one with an ID, and
describes how they move (still, walking, running). Uses an ordinary camera, not thermal.

**Status: in progress.** Detection, tracking and motion run on recorded video. The models
below are measured; a larger single one is being trained.

## Results so far

Tested on the 3,463 LLVIP test photos, from streets the model never saw in training, with standard
single-look scoring. The final model is a YOLO26m at 960 px.

| Test set | Model | Recall | AP50 | AP50-95 |
|---|---|---|---|---|
| All test streets | Pretrained | 71.7% | 79.6% | 44.1% |
| All test streets | First night model | 81.8% | 90.0% | 51.5% |
| All test streets | **Final model** | **87.2%** | **92.3%** | **55.4%** |
| Three darkest streets | Pretrained | 61.6% | 71.7% | 38.1% |
| Three darkest streets | First night model | 76.5% | 85.5% | 46.3% |
| Three darkest streets | **Final model** | **83.6%** | **89.4%** | **51.9%** |

AP50 is how well people are found. AP50-95 also asks for exact boxes.

### Against published scores

Same official training and test photos, normal camera only. These come from the papers, not from our
own runs, and training settings differ.

| One model, one look at each photo | AP50 | AP50-95 | Source |
|---|---|---|---|
| RT-DETR | 92.5% | **55.9%** | [SA-DETR](https://www.mdpi.com/1999-4893/20/1/12), table 3 |
| **This project, large, 640 px** | **93.2%** | 55.3% | [results](results/final_pair_test.json) |
| **This project, medium, 960 px** | 92.3% | 55.4% | [results](results/final_medium_test.json) |
| YOLOv11x | 91.5% | 54.7% | [YOLOv11-RGBT](https://arxiv.org/abs/2506.14696), table 9 |
| YOLOv5l, robust training | 92.0% | 54.1% | [arXiv 2612.04661](https://arxiv.org/abs/2612.04661), table II |
| YOLOv8l | 91.9% | 54.0% | [Fusion-Mamba](https://arxiv.org/abs/2404.09146), table 1 |
| DINO R50 | 91.6% | 53.8% | [DAMSDet](https://arxiv.org/abs/2403.00326), table 3 |
| YOLOv5l | 90.8% | 52.7% | [LLVIP](https://arxiv.org/abs/2108.10831), table 3 |

| Two models together | AP50 | AP50-95 | Source |
|---|---|---|---|
| **This project, large + medium** | 93.3% | 56.6% | [results](results/final_pair_test.json) |
| **The same, plus a mirrored copy of each photo** | **93.7%** | **57.1%** | [results](results/final_pair_test.json) |

Read these tables with care:

- **This model sees more than the others.** Its fourth input channel shows what moved compared with
  earlier frames of the same camera. The published models look at one photo at a time.
- **One model against one model, the lead is split.** Our large model finds more people, RT-DETR draws
  boxes more exactly. Only our two models together are ahead on both, and that costs more computing.
- **Some papers report more** (up to 95.7% AP50 and 59.8% AP50-95) with their own random split of LLVIP or
  without naming the split. Neighbouring frames of a fixed camera are nearly identical, so those scores
  are not comparable with the official test.
- Models that also use the thermal camera reach about 98% AP50.
- This is what we found in open papers up to December 2026. Paywalled papers were not checked.

**Known weakness.** The first night model is specialised to street cameras. On 80 dark clips from a
different, close-up camera (ARID), it found a person in 32% of frames, against 81% for the
pretrained model. The final model has not been checked on those clips yet. A version trained on more
varied photos is planned for everyday use.

## How it works

1. **Detect**: YOLO26, starting from pretrained weights and fine-tuned on night images. A fourth
   input channel shows what moved, which raised both scores in our tests
2. **Track**: BoT-SORT, set up for a camera that does not move
3. **Motion**: speed in body heights per second, so it works at any distance without calibration.
   A small video network that names actions (walking, running, sitting down, standing up, still) is
   connected but still being trained

Every choice and what it gained or lost is written down in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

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
