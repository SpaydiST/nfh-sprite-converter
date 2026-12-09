"""Поиск пар консоль (Export) <-> оригинал (kds1) по размеру и силуэту, для всех персонажей."""
import glob, os, pickle, sys
import cv2
import numpy as np
from PIL import Image

KDS = "kds1"
ORIG_DIRS = ["neighbor", "woody", "dog", "chili", "doorback", "doorleft", "doorright"]
SCALE = 1.25


def solid_crop(a, thr=200):
    m = a[..., 3] > thr
    if m.sum() < 50:
        return None
    ys, xs = np.where(m)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def index_originals():
    idx = []
    for d in ORIG_DIRS:
        for f in glob.glob(f"{KDS}/{d}/*.png"):
            try:
                a = np.asarray(Image.open(f).convert("RGBA"))
            except Exception:
                continue
            b = solid_crop(a)
            if b is None:
                continue
            x0, x1, y0, y1 = b
            mask = cv2.resize((a[y0:y1, x0:x1, 3] > 200).astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
            idx.append(dict(f=f, d=d, w=x1 - x0, h=y1 - y0, x0=x0, y0=y0, shape=a.shape[:2], m=mask))
    return idx


def match(console_files, idx, iou_min=0.93):
    by = {}
    for i, o in enumerate(idx):
        by.setdefault((o["w"], o["h"]), []).append(i)
    out = []
    for cf in console_files:
        a = np.asarray(Image.open(cf).convert("RGBA"))
        b = solid_crop(a)
        if b is None:
            continue
        x0, x1, y0, y1 = b
        tw, th = round((x1 - x0) * SCALE), round((y1 - y0) * SCALE)
        mask = cv2.resize((a[y0:y1, x0:x1, 3] > 200).astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
        best = (0, None)
        for dw in (-1, 0, 1):
            for dh in (-1, 0, 1):
                for i in by.get((tw + dw, th + dh), []):
                    om = idx[i]["m"]
                    iou = np.minimum(mask, om).sum() / max(np.maximum(mask, om).sum(), 1e-6)
                    if iou > best[0]:
                        best = (iou, i)
        if best[1] is not None and best[0] >= iou_min:
            o = idx[best[1]]
            # сдвиг: пиксель консоли (после x1.25) -> координаты оригинала
            lx = o["x0"] - round(x0 * SCALE)
            ly = o["y0"] - round(y0 * SCALE)
            out.append(dict(c=cf, o=o["f"], d=o["d"], iou=float(best[0]), lx=lx, ly=ly))
    return out


if __name__ == "__main__":
    idx = index_originals()
    print("originals", len(idx))
    cons = sorted(glob.glob(sys.argv[1] + "/**/*.png", recursive=True))
    print("console", len(cons))
    prs = match(cons, idx)
    print("pairs", len(prs))
    from collections import Counter
    print(Counter(p["d"] for p in prs))
    pickle.dump(prs, open(sys.argv[2], "wb"))
