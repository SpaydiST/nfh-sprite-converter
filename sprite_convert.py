#!/usr/bin/env python3
"""Конвертор спрайтов: масштаб -> резкость -> оттенок -> экспозиция -> постеризация -> TGA.

Пример:
  python sprite_convert.py "C:\\in_folder" "C:\\out_folder"
  python sprite_convert.py in.png out_dir --scale 1.25 --sharpen 1.0 --tint 0 --exposure 0 --levels 16

Нужен: pip install pillow numpy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".gif", ".webp", ".tga", ".tif", ".tiff"}


def gblur(a, sigma):
    r = max(1, int(sigma * 3))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    for ax in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r, r)
        ap = np.pad(a, pad, mode="edge")
        a = sum(k[i] * np.take(ap, range(i, i + a.shape[ax]), axis=ax) for i in range(2 * r + 1))
    return a


try:
    from numba import njit
except ImportError:  # без numba работает, но медленно
    def njit(f):
        return f


@njit
def _fs(a, k):
    h, w, c = a.shape
    for y in range(h):
        for x in range(w):
            for ch in range(c):
                old = a[y, x, ch]
                v = min(max(old, 0.0), 1.0)
                new = np.round(v * k) / k
                a[y, x, ch] = new
                err = old - new
                if x + 1 < w:
                    a[y, x + 1, ch] += err * 0.4375
                if y + 1 < h:
                    if x > 0:
                        a[y + 1, x - 1, ch] += err * 0.1875
                    a[y + 1, x, ch] += err * 0.3125
                    if x + 1 < w:
                        a[y + 1, x + 1, ch] += err * 0.0625
    return a


def fs_dither(img, levels):
    """Floyd-Steinberg по всем каналам (RGBA), как при конвертации в RGBA4444."""
    a = np.ascontiguousarray(img, dtype=np.float64).copy()
    return np.clip(_fs(a, float(levels - 1)), 0, 1)


def finish(rgb, al, levels, alpha_levels, dither):
    if dither and levels and levels > 1:
        out = fs_dither(np.concatenate([rgb, al], axis=-1), levels)
        return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")
    if levels and levels > 1:
        rgb = np.round(rgb * (levels - 1)) / (levels - 1)
    if alpha_levels and alpha_levels > 1:
        al = np.round(al * (alpha_levels - 1)) / (alpha_levels - 1)
    out = np.concatenate([rgb, al], axis=-1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


_NET = {}


def net_enhance(im, path, scale):
    """Бикубика x scale -> обученная сеть (GPU, если есть). Возвращает float RGBA [0..1]."""
    import cv2
    import torch
    from netmodel import Net
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if path not in _NET:
        sd = torch.load(path, map_location=dev)
        ch = sd["f.0.weight"].shape[0]
        n = sum(1 for k in sd if k.endswith(".weight"))
        m = Net(ch, n).to(dev)
        m.load_state_dict(sd)
        _NET[path] = m.eval()
    a = np.asarray(im, dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    a = np.clip(cv2.resize(a, (round(a.shape[1] * scale), round(a.shape[0] * scale)), interpolation=cv2.INTER_CUBIC), 0, 1)
    rgb = np.where(a[..., 3:4] > 0, a[..., :3] / np.maximum(a[..., 3:4], 1e-6), 0)
    x = np.concatenate([np.clip(rgb, 0, 1), a[..., 3:4]], -1)
    with torch.no_grad():
        y = _NET[path](torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(dev))[0].cpu().numpy().transpose(1, 2, 0)
    return y


def process(im, scale, sharpen, tint, exposure, levels, alpha_levels, contrast=0, saturation=0, autolevel=False, smooth=0.0, dither=False, net=None, net_sharpen=0.25):
    im = im.convert("RGBA")

    if net is not None:  # обученная на парах консоль->оригинал сеть заменяет шаги 1-4
        rgba = net_enhance(im, net, scale if not isinstance(scale, tuple) else scale[0])
        rgb, al = rgba[..., :3], rgba[..., 3:4]
        if net_sharpen:  # локальный контраст: компенсирует мягкость регрессии
            pm = rgb * al
            bl = gblur(pm.astype(np.float32), 1.0)
            q = np.clip(pm + (pm - bl) * net_sharpen, 0, 1)
            rgb = np.where(al > 0.02, q / np.maximum(al, 1e-3), 0).clip(0, 1)
        return finish(rgb, al, levels, alpha_levels, dither)

    # 1. Масштаб (бикубика) в premultiplied-альфе, чтобы не было ореолов на краях
    a = np.asarray(im, dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    if scale not in (1.0, (1.0, 1.0)):
        sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
        w, h = round(im.width * sx), round(im.height * sy)
        chans = [Image.fromarray(a[..., i]).resize((w, h), Image.BICUBIC) for i in range(4)]
        a = np.stack([np.asarray(c) for c in chans], axis=-1)
    if smooth:  # лёгкое размытие (в premultiplied) гасит зерно исходника до резкости/постеризации
        a = gblur(a, smooth)
    a = np.clip(a, 0, 1)
    al = a[..., 3:4]
    rgb = np.where(al > 0, a[..., :3] / np.maximum(al, 1e-6), 0)
    rgb = np.clip(rgb, 0, 1)

    # 1b. Авто-уровни по каждому каналу (растягивает диапазон, как Auto-Level в Paint.NET)
    if autolevel:
        m = al[..., 0] > 0.98
        if m.any():
            for c in range(3):
                lo, hi = np.percentile(rgb[..., c][m], [0.1, 99.9])
                if hi > lo:
                    rgb[..., c] = np.clip((rgb[..., c] - lo) / (hi - lo), 0, 1)

    # 2. Резкость (unsharp mask), amount = sharpen
    if sharpen:
        base = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))
        blur = np.asarray(base.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32) / 255.0
        rgb = np.clip(rgb + (rgb - blur) * sharpen, 0, 1)

    # 3. Оттенок: отрицательное = к розовому (меньше зелёного), положительное = к зелёному (мягко: -15 ~ -2% зелёного)
    if tint:
        rgb[..., 1] = np.clip(rgb[..., 1] * (1 + tint / 100.0 * 0.15), 0, 1)

    # 3b. Необязательно: контраст и насыщенность (-100..100), по умолчанию выкл
    if contrast:
        rgb = np.clip((rgb - 0.5) * (1 + contrast / 100.0) + 0.5, 0, 1)
    if saturation:
        lum = (rgb * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        rgb = np.clip(lum + (rgb - lum) * (1 + saturation / 100.0), 0, 1)

    # 4. Экспозиция: шкала -100..100 ~ +-1 EV, считается в линейном свете
    if exposure:
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        lin = lin * 2.0 ** (exposure / 100.0)
        lin = np.clip(lin, 0, 1)
        rgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)

    return finish(rgb, al, levels, alpha_levels, dither)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="файл или папка (рекурсивно)")
    p.add_argument("output", help="папка для результата (структура папок сохраняется)")
    p.add_argument("--scale", type=float, default=1.25, help="равномерный масштаб")
    p.add_argument("--scale-x", type=float, help="масштаб по ширине (с --scale-y перекрывает --scale)")
    p.add_argument("--scale-y", type=float, help="масштаб по высоте")
    p.add_argument("--sharpen", type=float, default=0.8)
    p.add_argument("--tint", type=float, default=0, help="<0 к розовому, >0 к зелёному")
    p.add_argument("--exposure", type=float, default=-10)
    p.add_argument("--levels", type=int, default=16, help="уровней на канал при постеризации")
    p.add_argument("--alpha-levels", type=int, default=16, help="постеризация альфы (0 = выкл)")
    p.add_argument("--contrast", type=float, default=0)
    p.add_argument("--saturation", type=float, default=0)
    p.add_argument("--autolevel", action=argparse.BooleanOptionalAction, default=True, help="авто-уровни (растяжка контраста)")
    p.add_argument("--smooth", type=float, default=0.0, help="радиус размытия против зерна (0 = выкл)")
    p.add_argument("--dither", action=argparse.BooleanOptionalAction, default=True, help="дизеринг Флойда-Стейнберга вместо простого округления (RGBA4444)")
    p.add_argument("--net", help="путь к весам сети (models/console2orig.pt): режим \"как оригинал\", игнорирует шаги резкости/оттенка/экспозиции/уровней")
    p.add_argument("--net-sharpen", type=float, default=0.25, help="доп. резкость после сети (0 = выкл)")
    p.add_argument("--ext", default=".tga", help="формат на выходе")
    a = p.parse_args()

    src, dst = Path(a.input), Path(a.output)
    files = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS)
    root = src.parent if src.is_file() else src
    if not files:
        sys.exit("Нет изображений")
    for f in files:
        out = dst / f.relative_to(root).with_suffix(a.ext)
        out.parent.mkdir(parents=True, exist_ok=True)
        r = process(Image.open(f), (a.scale_x or a.scale, a.scale_y or a.scale), a.sharpen, a.tint, a.exposure, a.levels, a.alpha_levels, a.contrast, a.saturation, a.autolevel, a.smooth, a.dither, a.net, a.net_sharpen)
        r.save(out)
    print(f"Готово: {len(files)} файл(ов) -> {dst}")


if __name__ == "__main__":
    main()
