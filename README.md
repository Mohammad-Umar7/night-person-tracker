# Night Person Tracker

Detects people in night footage from a fixed camera, follows each one with an ID, and
describes how they move (still, walking, running). Uses an ordinary camera, not thermal.

**Status: early.** Detection, tracking and basic motion run on recorded video. Night
fine-tuning is in progress; results will be added here once measured.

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
