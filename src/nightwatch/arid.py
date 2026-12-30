"""Check detection and motion on ARID: real clips of people filmed in the dark.

Every clip shows somebody doing one named action, but there are no boxes. So this
measures two things that need no boxes: in how many frames a person is found, and
whether walking and running are told apart.
"""
import json
import pathlib

import cv2
import numpy as np

from .lowlight import brightness
from .motion import RUNNING, WALKING, MotionAnalyzer
from .pipeline import TRACKER, person_class


def read_split(folder, part, actions):
    """Clips of the official ARID split as (path, action)."""
    folder, clips = pathlib.Path(folder), []
    for line in (folder / f"AID11_split1_{part}.txt").read_text().splitlines():
        name = next((w for w in line.replace("\\", "/").split() if w.endswith(".mp4")), None)
        if name and (action := name.split("/")[-1].split("_")[0]) in actions:
            clips.append((folder / "clips_v1" / action / name.split("/")[-1], action))
    return sorted(clips)


def track_clip(model, path, imgsz=640, device=0):
    """Follow people through one clip and return their boxes per ID."""
    cap = cv2.VideoCapture(str(path))
    fps, n, light, found, tracks = cap.get(cv2.CAP_PROP_FPS) or 30.0, 0, [], 0, {}
    if model.predictor is not None and getattr(model.predictor, "trackers", None):
        model.predictor.trackers[0].reset()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        light.append(brightness(frame))
        r = model.track(frame, persist=True, tracker=str(TRACKER), classes=[person_class(model.names)],
                        conf=0.08, imgsz=imgsz, device=device, verbose=False)[0]
        found += bool(len(r.boxes)) and float(r.boxes.conf.max()) >= 0.4
        if r.boxes.id is not None:
            for i, b in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()):
                tracks.setdefault(i, []).append([n, *(round(v, 1) for v in b)])
        n += 1
    cap.release()
    return {"fps": fps, "frames": n, "light": round(float(np.mean(light)), 1) if light else 0,
            "found": found, "tracks": tracks}


def run_split(folder, weights, part, actions, imgsz=640, device=0, limit=None):
    from ultralytics import YOLO

    model, out = YOLO(weights), []
    clips = read_split(folder, part, actions)
    if limit and len(clips) > limit:  # spread evenly over all scenes and actions
        clips = [clips[i] for i in np.linspace(0, len(clips) - 1, limit).round().astype(int)]
    for path, action in clips:
        out.append({"clip": path.name, "action": action, **track_clip(model, path, imgsz, device)})
    return out


def moving_state(clip, **thresholds):
    """Walking or running for the longest track, or None when nobody was followed."""
    if not clip["tracks"]:
        return None
    rows = max(clip["tracks"].values(), key=len)
    m, seen = MotionAnalyzer(**thresholds), []
    for n, *box in rows:
        seen.append(m.update(n / clip["fps"], [1], [box])[1].state)
    return RUNNING if seen.count(RUNNING) >= max(0.2 * len(seen), 1) else WALKING


def summarise(clips, **thresholds):
    frames = sum(c["frames"] for c in clips)
    move = [c for c in clips if c["action"] in ("Walk", "Run")]
    want = {"Walk": WALKING, "Run": RUNNING}
    right = sum(moving_state(c, **thresholds) == want[c["action"]] for c in move)
    return {"clips": len(clips), "frames": frames,
            "mean_brightness": round(float(np.mean([c["light"] for c in clips])), 1),
            "frames_with_person_found": round(sum(c["found"] for c in clips) / max(frames, 1), 4),
            "walk_run_clips": len(move), "walk_run_accuracy": round(right / max(len(move), 1), 4)}


def save(clips, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clips))
