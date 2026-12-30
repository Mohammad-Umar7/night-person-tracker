"""Download only the parts of each dataset this project uses.

LLVIP also holds thermal images and MOT17 also holds daytime scenes; both are
skipped. Progress is saved per chunk, so an interrupted download continues.
"""
import argparse
import json
import os
import pathlib
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests
from remote_zip import RemoteFile, resolve

IMAGES = "1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv"
VIDEOS = "1a0zNvj1mBh1v_HFWJ43LFbNEq8YLXB9-"
MOT17 = "https://motchallenge.net/data/MOT17.zip"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip"
COCO_LABELS = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
ARID = "1s1fenc8fDEXCIHFDv_eI0Fa42xisff3w"
CHUNK = 8 << 20
local = threading.local()


def chunks_for(members, size, tail_start):
    """Chunk indexes covering the wanted members plus the central directory."""
    need = set(range(tail_start // CHUNK, (size - 1) // CHUNK + 1))
    for m in members:
        end = m.header_offset + 30 + len(m.filename.encode()) + 4096 + m.compress_size
        need.update(range(m.header_offset // CHUNK, min(end, size - 1) // CHUNK + 1))
    return need


def get(url, start, stop):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    for attempt in range(20):  # about ten minutes, enough to ride out a wifi drop
        try:
            r = local.s.get(url, headers={"Range": f"bytes={start}-{stop}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == stop - start + 1:
                return r.content
            if "Quota exceeded" in r.text[:500]:
                raise RuntimeError("Google Drive download quota exceeded, run this again tomorrow")
        except requests.RequestException:
            pass
        time.sleep(min(2**attempt, 40))
    raise RuntimeError(f"failed at byte {start}")


def fetch(source, wanted, tmp, out, workers):
    url = resolve(source)
    remote = RemoteFile(url, 8 << 20)
    with zipfile.ZipFile(remote) as z:
        members = [m for m in z.infolist() if not m.is_dir() and wanted(m.filename)]
        need = chunks_for(members, remote.size, z.start_dir)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    state = tmp.with_suffix(".done.json")
    done = set(json.loads(state.read_text())) if state.exists() and tmp.exists() else set()
    if not tmp.exists():
        tmp.touch()
        if os.name == "nt":  # otherwise Windows fills gigabytes of gaps with zeros first
            subprocess.run(["fsutil", "sparse", "setflag", str(tmp)], check=False, capture_output=True)
        with open(tmp, "r+b") as f:
            f.truncate(remote.size)
    todo, lock, t0, n = sorted(need - done), threading.Lock(), time.time(), 0
    print(f"{len(members)} files, {len(need) * CHUNK / 1e9:.2f} GB, {len(todo)} chunks left", flush=True)
    with open(tmp, "r+b") as f, ThreadPoolExecutor(workers) as pool:

        def job(i):
            nonlocal n
            a = i * CHUNK
            data = get(url, a, min(a + CHUNK, remote.size) - 1)
            with lock:
                f.seek(a)
                f.write(data)
                done.add(i)
                n += 1
                if n % 20 == 0 or n == len(todo):
                    f.flush()
                    state.write_text(json.dumps(sorted(done)))
                    rate = n * CHUNK / 1e6 / (time.time() - t0)
                    print(f"{n}/{len(todo)} chunks, {rate:.1f} MB/s", flush=True)

        list(pool.map(job, todo))
    root = out.resolve()
    with zipfile.ZipFile(tmp) as z:
        for m in members:  # reading a member also checks its CRC
            if not (root / m.filename).resolve().is_relative_to(root):
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
            z.extract(m, root)
    print(f"extracted {len(members)} files to {out}", flush=True)


def varied(data, count, workers):
    """COCO photos with people, taken from the front of the archive to keep the download small."""
    from nightwatch.varied import pick

    labels = data / "coco/instances_train2017.json"
    if not labels.exists():
        name = "annotations/instances_train2017.json"
        fetch(COCO_LABELS, name.__eq__, data / "downloads/coco_labels.part", data / "coco", workers)
        (data / "coco" / name).replace(labels)
    with zipfile.ZipFile(RemoteFile(COCO, 8 << 20)) as z:
        order = [n.split("/")[-1] for n in z.namelist() if n.endswith(".jpg")]
    chosen = pick(labels, order, count)
    (data / "coco/chosen.json").write_text(json.dumps(chosen))
    fetch(COCO, lambda n: n.split("/")[-1] in chosen, data / "downloads/coco.part", data / "coco", workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["images", "thermal", "videos", "mot", "actions", "varied"])
    p.add_argument("--videos", nargs="*", default=["02", "05", "06"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--count", type=int, default=8800, help="number of varied photos")
    p.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    a = p.parse_args()
    if a.what == "images":
        keep = ("LLVIP/visible/", "LLVIP/Annotations/")
        fetch(IMAGES, lambda n: n.startswith(keep), a.data / "downloads/images.part", a.data / "llvip", a.workers)
    elif a.what == "mot":
        keep = ("MOT17/train/MOT17-04-FRCNN/", "MOT17/train/MOT17-10-FRCNN/")
        fetch(MOT17, lambda n: n.startswith(keep), a.data / "downloads/mot.part", a.data, min(a.workers, 4))
    elif a.what == "thermal":  # only ever used to teach during training
        keep = "LLVIP/infrared/train/"
        fetch(IMAGES, lambda n: n.startswith(keep), a.data / "downloads/images.part", a.data / "llvip", a.workers)
    elif a.what == "varied":
        varied(a.data, a.count, a.workers)
    elif a.what == "actions":
        keep = tuple(f"clips_v1/{c}/" for c in ("Walk", "Run", "Sit", "Stand"))
        fetch(ARID, lambda n: n.startswith(keep), a.data / "downloads/arid.part", a.data / "arid", a.workers)
    else:
        names = {f"LLVIP_raw_data/LLVIP_raw_videos/visible/{v}.mp4" for v in a.videos}
        names.add("LLVIP_raw_data/LLVIP_raw_videos/README.md")
        fetch(VIDEOS, names.__contains__, a.data / "downloads/videos.part", a.data / "llvip", a.workers)


if __name__ == "__main__":
    main()
