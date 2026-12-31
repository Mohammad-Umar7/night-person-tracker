"""Command line entry point."""
import argparse
import json
import pathlib


def main(argv=None):
    p = argparse.ArgumentParser(prog="nightwatch", description="Detect and track people at night")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("prepare", help="convert LLVIP to YOLO format")
    d.add_argument("--llvip", type=pathlib.Path, default=pathlib.Path("data/llvip/LLVIP"))
    d.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/night"))
    d.add_argument("--motion", choices=["plain", "signed"], help="add a channel that shows what moved")
    d.add_argument("--max-side", type=int, help="shrink train and val images for faster training")

    h = sub.add_parser("fold", help="hold out other scenes, or none for the final model")
    h.add_argument("data", type=pathlib.Path, help="folder made by prepare")
    h.add_argument("name")
    h.add_argument("--scenes", nargs="*", default=[], help="scene numbers to validate on")

    q = sub.add_parser("teacher-set", help="photo + thermal copies of the training photos")
    q.add_argument("--night", type=pathlib.Path, default=pathlib.Path("data/signed640"))
    q.add_argument("--thermal", type=pathlib.Path, default=pathlib.Path("data/llvip/LLVIP/infrared/train"))
    q.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/teacher640"))

    x = sub.add_parser("mix", help="add varied, darkened photos of people to the training set")
    x.add_argument("--night", type=pathlib.Path, default=pathlib.Path("data/signed640"))
    x.add_argument("--coco", type=pathlib.Path, default=pathlib.Path("data/coco"))
    x.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/mix640"))

    t = sub.add_parser("track", help="track people in a video")
    t.add_argument("source")
    t.add_argument("--weights", default="yolo26s.pt")
    t.add_argument("--out", default="outputs/tracked.mp4")
    t.add_argument("--start", type=float, default=0.0, help="second to start from")
    t.add_argument("--seconds", type=float, help="how much to process")
    t.add_argument("--imgsz", type=int, help="picture size, normally the one the model was trained on")
    t.add_argument("--enhance", action="store_true", help="denoise and brighten first")
    t.add_argument("--action", type=pathlib.Path, help="trained action network, to name what people do")
    t.add_argument("--device", default="0", help="GPU number, or cpu")

    f = sub.add_parser("train", help="fine-tune on the night images")
    f.add_argument("--weights", default="yolo26s.pt")
    f.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/night/data.yaml"))
    f.add_argument("--epochs", type=int, default=15)
    f.add_argument("--imgsz", type=int, default=640)
    f.add_argument("--batch", type=int, default=16)
    f.add_argument("--workers", type=int, default=4, help="photo loading processes, fewer need less memory")
    f.add_argument("--name", default="night")
    f.add_argument("--teacher", type=pathlib.Path, help="weights of a photo + thermal model to learn from")
    f.add_argument("--teacher-set", type=pathlib.Path, help="folder made by teacher-set")
    f.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="change training settings")
    f.add_argument("--keep-passes", action="store_true", help="save every pass, to average them later")
    f.add_argument("--resume", action="store_true", help="continue an interrupted run")

    v = sub.add_parser("average", help="average the last passes of a training run")
    v.add_argument("run", type=pathlib.Path, help="for example runs/night")
    v.add_argument("--passes", type=int, default=4)
    v.add_argument("--out", type=pathlib.Path, required=True)

    e = sub.add_parser("eval", help="score a detector on the night test images")
    e.add_argument("--weights", default="yolo26s.pt")
    e.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/night/data.yaml"))
    e.add_argument("--split", choices=["val", "test"], default="test")
    e.add_argument("--imgsz", type=int, help="picture size, normally the one the model was trained on")
    e.add_argument("--workers", type=int, default=2, help="photo loading processes, fewer need less memory")
    e.add_argument("--darkest", action="store_true", help="only the three darkest test scenes")
    e.add_argument("--save", type=pathlib.Path, help="write the scores to this JSON file")

    g = sub.add_parser("ensemble", help="score mirrored looks or several models together")
    g.add_argument("--weights", nargs="+", required=True)
    g.add_argument("--folders", nargs="+", type=pathlib.Path, required=True, help="prepared data for each model")
    g.add_argument("--split", choices=["val", "test"], default="val")
    g.add_argument("--mirror", action="store_true", help="every model also looks at a mirrored copy")
    g.add_argument("--nms", type=float, default=0.7, help="overlap at which one model drops double boxes")
    g.add_argument("--overlap", type=float, default=0.6, help="overlap at which two looks mean the same person")
    g.add_argument("--save", type=pathlib.Path, help="write the scores to this JSON file")

    b = sub.add_parser("bench", help="score tracking on a labelled MOT17 sequence")
    b.add_argument("--sequence", type=pathlib.Path, default=pathlib.Path("data/MOT17/train/MOT17-04-FRCNN"))
    b.add_argument("--weights", default="yolo26s.pt")
    b.add_argument("--light", type=float, help="simulate darkness: target mean brightness, 0-255")
    b.add_argument("--enhance", action="store_true", help="denoise and brighten first")
    b.add_argument("--imgsz", type=int, help="picture size, normally the one the model was trained on")
    b.add_argument("--frames", type=int, help="only the first N frames")
    b.add_argument("--save", type=pathlib.Path, help="write the scores to this JSON file")

    c = sub.add_parser("compare", help="side-by-side video of two detectors")
    c.add_argument("source", nargs="+", help="video files or folders of images")
    c.add_argument("--before", default="yolo26s.pt")
    c.add_argument("--after", default="runs/night/weights/best.pt")
    c.add_argument("--out", default="outputs/compare.mp4")
    c.add_argument("--conf", type=float, default=0.4)
    c.add_argument("--imgsz", type=int, help="picture size, normally the one the model was trained on")
    c.add_argument("--image-fps", type=float, default=4.0, help="speed for folders of images")
    c.add_argument("--limit", type=int, default=150, help="most frames to take from each source")
    c.add_argument("--match", default="*.jpg", help="which images to take from a folder")

    m = sub.add_parser("dark-clips", help="check detection and motion on real dark clips (ARID)")
    m.add_argument("--folder", type=pathlib.Path, default=pathlib.Path("data/arid"))
    m.add_argument("--weights", default="yolo26s.pt")
    m.add_argument("--part", choices=["train", "test"], default="test")
    m.add_argument("--limit", type=int, help="use this many clips, spread evenly")
    m.add_argument("--tracks", type=pathlib.Path, help="also keep every box, to retune motion later")
    m.add_argument("--save", type=pathlib.Path, help="write the scores to this JSON file")
    k = sub.add_parser("action-crops", help="cut the person out of the dark action clips")
    k.add_argument("--folder", type=pathlib.Path, default=pathlib.Path("data/arid"))
    k.add_argument("--weights", default="yolo26s.pt")
    k.add_argument("--part", choices=["train", "test"], default="train")
    k.add_argument("--device", default="0")
    k.add_argument("--out", type=pathlib.Path, required=True)

    n = sub.add_parser("action-train", help="teach the action network")
    n.add_argument("--crops", type=pathlib.Path, required=True)
    n.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs/action.pt"))
    n.add_argument("--epochs", type=int, default=20)

    o = sub.add_parser("action-check", help="check still and walking labels on a labelled MOT17 street")
    o.add_argument("--sequence", type=pathlib.Path, default=pathlib.Path("data/MOT17/train/MOT17-04-FRCNN"))
    o.add_argument("--action", type=pathlib.Path, default=pathlib.Path("runs/action.pt"))
    o.add_argument("--frames", type=int, help="only the first N frames")
    o.add_argument("--save", type=pathlib.Path, help="write the scores to this JSON file")
    a = p.parse_args(argv)

    if a.cmd == "prepare":
        from .dataset import build

        result = build(a.llvip, a.out, a.max_side, a.motion)
    elif a.cmd == "fold":
        from .dataset import make_fold

        result = {"data": str(make_fold(a.data, tuple(a.scenes), a.name))}
    elif a.cmd == "teacher-set":
        from .teacher import build_teacher_set

        result = build_teacher_set(a.night, a.thermal, a.out)
    elif a.cmd == "mix":
        from .varied import build_mix

        chosen = json.loads((a.coco / "chosen.json").read_text())
        result = build_mix(a.coco / "train2017", chosen, a.night, a.out)
    elif a.cmd == "train":
        from .train import read_overrides, train

        result = train(a.weights, a.data, a.epochs, a.imgsz, a.batch, a.workers, a.name, resume=a.resume,
                       teacher=a.teacher, teacher_set=a.teacher_set, overrides=read_overrides(a.set),
                       keep_passes=a.keep_passes)
    elif a.cmd == "average":
        from .average import average, last_passes

        result = average(last_passes(a.run / "weights", a.passes), a.out)
    elif a.cmd == "eval":
        from .evaluate import DARKEST, evaluate

        result = evaluate(a.weights, a.data, a.split, a.imgsz, workers=a.workers,
                          scenes=DARKEST if a.darkest else None)
    elif a.cmd == "ensemble":
        from .ensemble import ensemble

        result = ensemble(a.weights, a.folders, a.split, a.mirror, a.nms, a.overlap)
    elif a.cmd == "compare":
        from .compare import compare

        result = compare(a.source, a.before, a.after, a.out, a.conf, a.imgsz, a.image_fps, a.limit, a.match)
    elif a.cmd == "action-crops":
        from .action import FILMED, store_crops
        from .arid import read_split
        from .detector import Detector

        index = store_crops(read_split(a.folder, a.part, FILMED), Detector(a.weights, device=a.device), a.out)
        result = {"clips": len(index), "without_person": sum(v["found"] == 0 for v in index.values())}
    elif a.cmd == "action-check":
        from .check_action import check

        result = check(a.sequence, a.action, a.frames)
    elif a.cmd == "action-train":
        from .train_action import train as train_action

        result = train_action(a.crops, a.out, a.epochs)
    elif a.cmd == "dark-clips":
        from .arid import run_split, save, summarise

        clips = run_split(a.folder, a.weights, a.part, ("Walk", "Run", "Sit", "Stand"), limit=a.limit)
        if a.tracks:
            save(clips, a.tracks)
        result = {"weights": a.weights, "part": a.part, **summarise(clips)}
    elif a.cmd == "bench":
        from .benchmark import benchmark

        result = benchmark(a.sequence, a.weights, a.light, a.enhance, a.imgsz, a.frames)
    else:
        from .pipeline import run

        result = run(a.source, a.weights, a.out, a.start, a.seconds, a.imgsz, a.enhance, a.device, a.action)
    if getattr(a, "save", None):
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
