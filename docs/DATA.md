# Data

## LLVIP

Night street scenes from surveillance-style viewpoints, with a box around every pedestrian.
Read and accept the [terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md)
first: non-commercial use only.

```
python scripts/fetch_llvip.py images     # about 2.7 GB, skips the thermal images
python scripts/fetch_llvip.py videos     # optional: three raw night videos, about 0.2 GB
nightwatch prepare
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

If antivirus software scans HTTPS traffic, Python may report `CERTIFICATE_VERIFY_FAILED`.
Add the antivirus root certificate to a CA file and point `SSL_CERT_FILE` and
`REQUESTS_CA_BUNDLE` at it. Do not turn verification off.
