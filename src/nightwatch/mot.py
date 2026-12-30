"""Score tracking against MOT17 ground truth: MOTA, IDF1 and ID switches."""
import configparser
import pathlib
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

PEDESTRIAN = 1
# MOT17 rule: a detection on one of these is neither right nor wrong
IGNORED = {2, 7, 8, 12}  # on a vehicle, static person, distractor, reflection


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def read_sequence(folder):
    folder, cfg = pathlib.Path(folder), configparser.ConfigParser()
    cfg.read(folder / "seqinfo.ini")
    truth = defaultdict(list)
    for line in (folder / "gt" / "gt.txt").read_text().splitlines():
        f, i, x, y, w, h, active, cls, _ = (float(v) for v in line.split(","))
        kind = int(cls)
        if (kind == PEDESTRIAN and active) or kind in IGNORED:
            truth[int(f)].append((int(i), kind == PEDESTRIAN, (x, y, x + w, y + h)))
    return sorted((folder / "img1").glob("*.jpg")), dict(truth), cfg.getfloat("Sequence", "frameRate")


def _match(iou, threshold):
    if not iou.size:
        return []
    r, c = linear_sum_assignment(np.where(iou >= threshold, -iou, 1e3))
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= threshold]


def score(truth, predictions, threshold=0.5):
    """`truth`: frame -> [(id, counts, box)], `predictions`: frame -> [(id, box)]."""
    total = misses = false = switches = tracked = 0
    last, overlap = {}, defaultdict(int)
    gt_len, pr_len = defaultdict(int), defaultdict(int)
    for f in sorted(set(truth) | set(predictions)):
        gt, pr = truth.get(f, []), predictions.get(f, [])
        iou = iou_matrix([g[2] for g in gt], [p[1] for p in pr])
        skip = {j for i, j in _match(iou, threshold) if not gt[i][1]}
        g_keep = [i for i, g in enumerate(gt) if g[1]]
        p_keep = [j for j in range(len(pr)) if j not in skip]
        iou = iou[np.ix_(g_keep, p_keep)]
        gid, pid = [gt[i][0] for i in g_keep], [pr[j][0] for j in p_keep]
        # keep last frame's pairs when they still overlap, as the MOTA definition requires
        fixed = [(i, pid.index(last[g])) for i, g in enumerate(gid)
                 if last.get(g) in pid and iou[i, pid.index(last[g])] >= threshold]
        rest = iou.copy()
        for i, j in fixed:
            rest[i, :], rest[:, j] = 0, 0
        pairs = fixed + _match(rest, threshold)
        for i, j in pairs:
            switches += gid[i] in last and last[gid[i]] != pid[j]
            last[gid[i]] = pid[j]
        for i, j in zip(*np.nonzero(iou >= threshold)):
            overlap[gid[i], pid[j]] += 1
        for g in gid:
            gt_len[g] += 1
        for p in pid:
            pr_len[p] += 1
        total, tracked = total + len(gid), tracked + len(pairs)
        misses, false = misses + len(gid) - len(pairs), false + len(pid) - len(pairs)
    if not total:
        raise ValueError("no ground truth people")
    gs, ps = list(gt_len), list(pr_len)
    table = np.array([[overlap.get((g, p), 0) for p in ps] for g in gs]).reshape(len(gs), len(ps))
    r, c = linear_sum_assignment(-table)
    idtp = int(table[r, c].sum())
    return {"MOTA": round(1 - (misses + false + switches) / total, 4),
            "IDF1": round(2 * idtp / (total + sum(pr_len.values())), 4),
            "recall": round(tracked / total, 4), "precision": round(tracked / max(tracked + false, 1), 4),
            "id_switches": int(switches), "people": len(gs), "predicted_ids": len(ps), "boxes": total}
