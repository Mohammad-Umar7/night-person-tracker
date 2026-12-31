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

Trained on the new map, best validation pass: AP50 92.1%, AP50-95 47.5%. That is **level with the
plain map** (92.2%, 47.9%), not better.

These validation scenes cannot settle it: the plain map is blank in only 1 to 4% of their photos,
against 58 to 86% in scenes such as 03 and 07. So both maps get a rematch, 8 passes each, holding
out scenes 03 and 07 (many headlights) and 13 and 16 (few) instead. The winner of that is kept.

What the models still miss (every fourth validation photo, 935 people, confidence 0.25):

| | Photos only | Plain map | Signed map |
|---|---|---|---|
| People found | 85% | 89% | 89% |
| False boxes | 172 | 106 | 92 |
| Found, under 70 px tall (75 people) | 59% | 60% | 63% |
| Mean overlap of found boxes | 0.762 | 0.761 | 0.763 |

Motion finds more people but does not make the boxes tighter. Small people are the weak spot.

**Rematch result: the signed map wins and is kept.** It led on all 8 passes for AP50 and AP50-95.
Best passes:

| Held-out streets | Plain AP50 | AP50-95 | Signed AP50 | AP50-95 |
|---|---|---|---|---|
| All four | 85.8% | 47.2% | **87.8%** | **48.9%** |
| Many headlights (03, 07) | 85.9% | 49.0% | **87.9%** | **50.6%** |
| Few headlights (13, 16) | 85.7% | 45.2% | **87.9%** | **47.4%** |

The gain is just as large on streets with few headlights, so the headlight fix alone does not
explain it. The scenes that wiped the plain map during training are a likely reason, but that was
not tested separately.

## 4. Varied, darkened photos

COCO photos of people, mostly darkened, mixed into training so the model does not forget
close-up and indoor views.

8,000 such photos were added to the 10,730 night street photos (signed map, 12 passes).

| Model | Street validation AP50 | AP50-95 | Dark close-up clips: frames with a person found |
|---|---|---|---|
| Pretrained | not run | not run | 86% |
| Streets only | 92.1% | 47.5% | 35% |
| Streets + varied photos | 91.3% | 46.5% | 82% |

The clips are 36 from the ARID training part (24 walking or running), so the ARID test part stays
unused for this choice. The varied photos repair almost all of the close-up loss and cost about
one point on streets. One model cannot be best at both, so two will be trained: one for street
cameras and one for general use.

On 800 varied photos kept out of training, AP50 is 6.6% for streets only and 75.5% with varied photos.

## 5. Walking or running from boxes alone

Checked on 84 walking and running clips from the ARID training part. Fixed speed limits are right in
55% of clips, close to guessing. No single box measurement separates the two well: the best are
up-and-down bobbing (0.67) and median speed (0.66), where 0.5 is random. Many people run towards the
camera or on the spot, so their boxes barely move. This needs a model that looks at the person, not
only at the box.

ARID's "Sit" and "Stand" clips show sitting down and getting up, so a network trained on them
recognises those movements, not someone who stays seated or still.

## 6. A larger model

YOLO26l with the signed map, 640 px, batch 8, 12 passes. Same validation scenes as experiments 1 to 3.

| Model | Best pass | AP50 | AP50-95 |
|---|---|---|---|
| YOLO26s | 12 | 92.1% | 47.5% |
| YOLO26l | 9 | 92.5% | 48.0% |

A small gain. The large model peaked at pass 9 and then slipped, a sign that 16 training scenes are
few for a model this size.

Measured on this laptop (RTX 4070 Laptop, 8 GB): YOLO26m at 960 px needs 8.8 GB with batch 6,
which spills into system memory and takes 62 minutes per pass. It is trained with batch 4 instead.

## 7. Bigger pictures

YOLO26m with the signed map at 960 px, batch 4, 12 passes. Same validation scenes.

| Model | Picture size | Best pass | AP50 | AP50-95 |
|---|---|---|---|---|
| YOLO26s | 640 | 12 | 92.1% | 47.5% |
| YOLO26l | 640 | 9 | 92.5% | 48.0% |
| YOLO26m | 960 | 9 | **93.1%** | **48.4%** |

The best so far, with a smaller model than the 640 px runner-up. Passes jump by more than the
differences in this table, so the ranking of the top two is not certain.

## 8. Recognising actions from the person

R(2+1)D-18 pretrained on Kinetics, trained on 606 ARID training clips and checked on 173 clips from
recording groups it never saw. Best pass: 67% of clips right over four actions (random is 25%).

| True action | Walking | Running | Sitting down | Standing up |
|---|---|---|---|---|
| Walking | 56 | 3 | 0 | 0 |
| Running | 20 | 23 | 0 | 0 |
| Sitting down | 0 | 0 | 8 | 32 |
| Standing up | 1 | 0 | 1 | 29 |

Walking and running are told apart in 77% of those clips. Speed limits on boxes managed 55%, on
other clips. Nearly half of the runs are still called walking, and sitting down is mostly called
standing up. The best pass was chosen on these same clips, so the numbers are slightly flattering.

## 9. Learning from a thermal teacher

LLVIP has a thermal photo for every normal one. A YOLO26m that sees both was trained first (640 px,
10 passes), then a YOLO26l that sees only the normal camera was trained to imitate it. Thermal is
used in training only. Same validation scenes.

| Model | Sees at test time | Best pass | AP50 | AP50-95 |
|---|---|---|---|---|
| Teacher, YOLO26m | normal + thermal | 10 | 96.6% | 55.7% |
| YOLO26l, no teacher (batch 8) | normal | 9 | 92.5% | **48.0%** |
| YOLO26l, taught (batch 6) | normal | 11 | 91.8% | 47.0% |

**Dropped.** The teacher is far better, but that did not carry over: the taught model is slightly
worse. Batch size also differed, so this does not show that teaching hurts, only that this setup did
not help. The teacher's scores are not comparable with camera-only results.

The gap between the two shows how much of the remaining error is information the normal camera does
not capture.

## 10. Merging the model's overlapping guesses

No training here, only what happens to the boxes afterwards. YOLO26s with the signed map, scored on two
separate groups of streets that each model never trained on. Numbers are AP50 / AP50-95.

| Rule | Scenes 05, 12, 18 | Scenes 03, 07, 13, 16 |
|---|---|---|
| Keep the surest box, overlap limit 0.7 (standard scoring) | 92.4 / 47.9 | 87.4 / 48.2 |
| Overlap limit 0.6 | 92.5 / 47.3 | 87.9 / 47.8 |
| Overlap limit 0.8 | 91.6 / 48.0 | 86.3 / 48.3 |
| Average the guesses that agree (0.8) | 92.4 / 47.9 | 87.3 / 48.2 |
| Average, plus a mirrored copy of the photo | 92.6 / **48.3** | 87.3 / **48.6** |

Averaging alone does nothing. With a mirrored copy it adds about 0.4 points of AP50-95 in both groups,
at twice the running time. Any result that uses it will say so, because the published models are
scored on one look.

The live tools use Ultralytics' prediction default of 0.5 for overlaps, while scoring uses 0.7. That
costs about a point of AP50-95 but gives fewer double boxes on screen.

## 11. Mixing photos to the end, and averaging passes

The larger models dropped by about a point of AP50-95 when training stopped mixing photos together
(mosaic) for its last three passes. To test that, the 960 px medium model was continued from its pass
9 for three passes with mixing left on.

| Continued from pass 9 | Pass 1 | Pass 2 | Pass 3 |
|---|---|---|---|
| Mixing stops (original run) | 47.1 | 47.6 | 47.7 |
| Mixing stays on | 47.5 | 47.7 | 47.5 |

**No real difference.** Pass 9 (48.4) was partly a lucky pass, so the best-pass scores in experiments
1 to 9 are flattering by up to a point. The typical level of this model is nearer 47.7.

Averaging the weights of several passes gives a steadier model:

| 960 px medium | AP50 | AP50-95 |
|---|---|---|
| Pass 9 (picked with these streets) | 93.1 | 48.4 |
| Pass 12 | 93.3 | 47.7 |
| Passes 9 and 12 averaged | 93.3 | 48.2 |
| The same plus the last pass with mixing on | **93.4** | 48.2 |

The single passes in the last row average 47.8. The final model learns from every training street, so
there are no unseen streets left to pick a pass with. It uses the average of its last four passes, a
number fixed before the official test.

## 12. Final model on the official test

YOLO26m, 960 px, photo plus signed motion map, trained on all 19 training streets for 12 passes, last
four passes averaged. The recipe was fixed on the practice streets first. The test streets were used
once for this model, after training, with standard single-look scoring.

| Test streets | Model | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|---|
| All (3,463 photos) | Pretrained YOLO26s | 89.2% | 71.7% | 79.6% | 44.1% |
| All | First night model, photo only | 92.0% | 81.8% | 90.0% | 51.5% |
| All | **Final model** | 91.5% | **87.2%** | **92.3%** | **55.4%** |
| Three darkest | Pretrained YOLO26s | 86.9% | 61.6% | 71.7% | 38.1% |
| Three darkest | First night model, photo only | 90.3% | 76.5% | 85.5% | 46.3% |
| Three darkest | **Final model** | 88.6% | **83.6%** | **89.4%** | **51.9%** |

It takes 23 ms per photo on an RTX 4070 Laptop GPU.

The final model differs from the first in four ways at once (movement, size, resolution, training
streets), so this table does not say how much each one adds. Experiments 1 to 11 do that on the
practice streets.

**Against published scores.** Before this test the best normal-camera results we knew were 91.9% AP50 and
54.7% AP50-95, and the final model is above both. A wider search afterwards found a higher one on the
same official split: RT-DETR with 92.5% and 55.9%, a baseline in the SA-DETR paper. That is now the
score to beat. The next model is again chosen on the practice streets only, and every model that is run
on the official test will be listed here, not just the best one.

## 13. Two models together

A large model (YOLO26l, 640 px, same recipe, last four passes averaged) was trained as a partner for the
final medium one. Boxes that overlap by more than 0.6 count as the same person and are averaged, surer
boxes counting more.

The rule was chosen on the practice streets, with versions of both models that never saw those streets.
The overlap setting hardly matters there: 0.55, 0.65 and 0.75 stay within 0.1 points.

| Practice streets | Looks | AP50 | AP50-95 |
|---|---|---|---|
| Medium, 960 px | 1 | 93.1% | 48.5% |
| Large, 640 px | 1 | 92.5% | 48.1% |
| Both | 2 | 93.4% | 49.5% |
| Both, plus mirrored photos | 4 | **93.7%** | **49.8%** |

Official test, everything that was run:

| Official test | Looks | AP50 | AP50-95 |
|---|---|---|---|
| Medium, 960 px | 1 | 92.3% | 55.5% |
| Large, 640 px | 1 | 93.2% | 55.3% |
| Medium, plus mirrored photos | 2 | 92.6% | 56.0% |
| Large, plus mirrored photos | 2 | 93.4% | 56.0% |
| Both models | 2 | 93.3% | 56.6% |
| Both models, plus mirrored photos | 4 | **93.7%** | **57.1%** |
| RT-DETR, published | 1 | 92.5% | 55.9% |

Both models together beat the published score. That is two models against one, so it is not an equal
comparison. With one model and one look, the large model leads on finding people (93.2% against 92.5%),
and no model of ours reaches 55.9% for exact boxes yet.

These numbers come from `nightwatch ensemble`, which gives the same score as `nightwatch eval` for a
single model to within 0.1 points (55.48% here against 55.41% for the medium model).

**Next, decided before training it:** one large model at 960 px with the same recipe. Both changes helped
on their own on the practice streets. It trains with 3 photos per step instead of 4, because 4 do not fit
safely in 8 GB of graphics memory. It will be run on the official test once and listed here, whatever
it scores.
