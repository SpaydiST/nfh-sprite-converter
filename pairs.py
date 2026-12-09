"""Сопоставление консольных кадров с оригинальными: масштаб 1.25 + целочисленный сдвиг по силуэту."""
import glob, os
import cv2
import numpy as np
from PIL import Image

CONS = "Export/level_peeping/level_peeping.cap/cap/animations/044_doorright_q_woody_enter"
ORIG = "kds1/doorright"
SCALE = 1.25


def upscale_rgba(im, scale=SCALE):
    """Бикубика в premultiplied-альфе -> float RGBA [0..1] (rgb не premultiplied)."""
    a = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    w, h = round(a.shape[1] * scale), round(a.shape[0] * scale)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    a = np.clip(a, 0, 1)
    rgb = np.where(a[..., 3:4] > 0, a[..., :3] / np.maximum(a[..., 3:4], 1e-6), 0)
    return np.concatenate([np.clip(rgb, 0, 1), a[..., 3:4]], -1)


def find_pairs():
    O = [(os.path.basename(f), np.asarray(Image.open(f).convert("RGBA"))) for f in sorted(glob.glob(ORIG + "/W_*.png"))]
    P = 100
    out = []
    for cf in sorted(glob.glob(CONS + "/*.png")):
        c = Image.open(cf)
        ca = cv2.resize((np.asarray(c.convert("RGBA"))[..., 3] > 200).astype(np.float32), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        best = (-1,)
        for n, o in O:
            oa = np.pad((o[..., 3] > 200).astype(np.float32), P)
            r = cv2.matchTemplate(oa, ca, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best[0]:
                best = (mx, n, loc[0] - P, loc[1] - P, o)
        mx, n, lx, ly, o = best
        x = upscale_rgba(c)
        H, W = x.shape[:2]
        # цель в системе координат увеличенной консоли + маска «оригинал здесь определён»
        tgt = np.zeros((H, W, 4), np.float32)
        valid = np.zeros((H, W), bool)
        y0, y1 = max(0, -ly), min(H, o.shape[0] - ly)
        x0, x1 = max(0, -lx), min(W, o.shape[1] - lx)
        tgt[y0:y1, x0:x1] = o[y0 + ly:y1 + ly, x0 + lx:x1 + lx] / 255.0
        valid[y0:y1, x0:x1] = True
        out.append(dict(name=os.path.basename(cf), orig=n, ncc=mx, x=x, t=tgt, v=valid))
    return out


if __name__ == "__main__":
    for p in find_pairs():
        print(p["name"][:14], p["orig"], round(float(p["ncc"]), 3), p["x"].shape, int(p["v"].sum()))
