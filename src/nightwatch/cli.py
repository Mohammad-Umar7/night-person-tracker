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

    t = sub.add_parser("track", help="track people in a video")
    t.add_argument("source")
    t.add_argument("--weights", default="yolo26s.pt")
    t.add_argument("--out", default="outputs/tracked.mp4")
    t.add_argument("--start", type=float, default=0.0, help="second to start from")
    t.add_argument("--seconds", type=float, help="how much to process")
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--enhance", action="store_true", help="denoise and brighten first")
    a = p.parse_args(argv)

    if a.cmd == "prepare":
        from .dataset import build

        result = build(a.llvip, a.out)
    else:
        from .pipeline import run

        result = run(a.source, a.weights, a.out, a.start, a.seconds, a.imgsz, a.enhance)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
