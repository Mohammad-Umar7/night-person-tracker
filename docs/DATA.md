# Data

## LLVIP

Night street scenes from surveillance-style viewpoints, with a box around every pedestrian.
Read and accept the [terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md)
first: non-commercial use only.

```
python scripts/fetch_data.py images     # about 2.7 GB, skips the thermal images
python scripts/fetch_data.py videos     # optional: three raw night videos, about 0.2 GB
nightwatch prepare --out data/night640 --max-side 640   # for training
nightwatch prepare                                      # original size, for testing
```

The download continues where it stopped if you run it again.

## Splits

| Split | Scenes |
|---|---|
| train | 01-18 and 25, except the validation scenes |
| val | 05, 12, 18 |
| test | 19-24 and 26 (the official test set) |

Whole scenes are held out. Neighbouring frames are nearly identical, so splitting by frame
would leak training scenes into the test and make the scores look better than they are.

## MOT17

Two night scenes from [MOTChallenge](https://motchallenge.net/data/MOT17/), used only to score
tracking, never for training. MOT17-04 is filmed by a fixed camera. Both scenes are well lit, so
`nightwatch bench --light 25` darkens them and adds sensor noise to test low light.

```
python scripts/fetch_data.py mot         # about 0.35 GB
```

## ARID

Short clips of people walking, running, sitting and standing in real darkness, used to check motion
recognition. From [ARID](https://xuyu0010.github.io/arid.html) by Xu et al., licensed CC BY 4.0.

```
python scripts/fetch_data.py actions     # about 1.1 GB, four of the eleven actions
```

## Certificate errors

If antivirus software scans HTTPS traffic, Python may report `CERTIFICATE_VERIFY_FAILED`.
Add the antivirus root certificate to a CA file and point `SSL_CERT_FILE` and
`REQUESTS_CA_BUNDLE` at it. Do not turn verification off.
