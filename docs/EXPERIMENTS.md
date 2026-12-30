# Experiment log

Choices are made on three validation scenes (05, 12, 18) that are never trained on.
The seven official test scenes are only for final scores.

All runs: YOLO26s, 640 px, 12 passes, same seed and settings unless stated.

## 1. Photos only

Best validation pass: AP50 89.0%, AP50-95 45.7%.

On ARID clips (dark, close-up, another camera) this model got **worse** than the pretrained
one: a person found in 32% of frames instead of 81%. See experiment 4.

## 2. Add a motion channel ("plain")

The fourth input channel is the difference between this frame and the median of the previous
seven, in log brightness. Past frames only.

Best validation pass: AP50 92.2%, AP50-95 47.9%. That is 3.2 and 2.3 points above photos only,
and it was ahead in 11 of 12 passes on AP50-95 (12 of 12 on AP50).

## 3. A better motion map ("signed")

Looking at the plain maps showed a bug. In several training scenes headlights lit most of the
picture, the code took that for a moving camera, and wiped the map. Changes:

- subtract wide, smooth changes (headlight glow) and keep edges
- judge "the camera moved" after that subtraction
- line up past frames when the camera shakes a little
- keep the sign, so lighter and darker changes look different

Measured without training, on training scenes only (`scripts/score_motion_map.py`):

| Map | People vs background (0.5 = random) | Blank maps |
|---|---|---|
| plain | 0.682 | 19.9% |
| signed | 0.769 | 3.3% |

Blurring the map scored higher still (0.825), but the measure favours filled-in blobs and the
network can blur by itself, so the sharp version was kept.

## 4. Varied, darkened photos

COCO photos of people, mostly darkened, mixed into training so the model does not forget
close-up and indoor views.
