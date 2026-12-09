#!/usr/bin/env python3
"""Собирает GIF / анимированный WebP из папок с кадрами.

Папка кадров находится автоматически: это любая папка, где есть хотя бы 2 PNG одной анимации
(full_frame_000_at_XXXX.png, N_enter_0000.png, ...). Сводные листы (*contact_sheet*) пропускаются.

Примеры:
  python make_anims.py "Export_converted_png\\level_peeping" gifs
  python make_anims.py "Export_converted_png" anims --format webp --bg checker --scale 3
  python make_anims.py "Export_converted_png\\level_peeping" cmp --compare "Export\\level_peeping"
  python make_anims.py "Export_converted_png" gifs --filter neighbor --pingpong --gallery

Нужен: pip install pillow numpy
"""
import argparse
import html
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAMED = {"white": (255, 255, 255), "black": (0, 0, 0), "gray": (128, 128, 128), "green": (0, 177, 64)}


# ---------- поиск анимаций ----------
def split_name(stem):
    m = re.match(r"^full_frame_(\d+)_at_", stem)
    if m:
        return "full_frame", int(m.group(1))
    m = re.match(r"^(.*?)[_-]?(\d+)$", stem)
    if m and m.group(1):
        return m.group(1), int(m.group(2))
    return stem, 0


def find_animations(root: Path, min_frames: int, name_filter):
    anims = []
    for d, _, files in os.walk(root):
        parts = {p.lower() for p in Path(d).relative_to(root).parts}
        if "static" in parts or any("атлас" in p or "atlas" in p for p in parts):
            continue  # статичные спрайты и атласы - не анимации
        groups = defaultdict(list)
        for f in files:
            if not f.lower().endswith(".png") or "contact_sheet" in f:
                continue
            key, idx = split_name(Path(f).stem)
            groups[key].append((idx, f))
        for key, items in groups.items():
            if len(items) < min_frames:
                continue
            items.sort()
            dp = Path(d)
            # имя: если в папке одна группа full_frame - имя папки; иначе имя папки + префикс
            name = dp.name if key == "full_frame" else f"{dp.name}_{key}" if len(groups) > 1 else dp.name
            rel = dp.relative_to(root)
            if name_filter and not any(s.lower() in str(rel / name).lower() for s in name_filter):
                continue
            anims.append(dict(name=name, rel=rel.parent if key == "full_frame" else rel, dir=dp, files=[dp / f for _, f in items]))
    anims.sort(key=lambda a: (str(a["rel"]), a["name"]))
    return anims


# ---------- кадры ----------
def parse_bg(s):
    s = s.strip().lower()
    if s in ("transparent", "none", "alpha"):
        return "transparent"
    if s == "checker":
        return "checker"
    if s in NAMED:
        return NAMED[s]
    s = s.lstrip("#")
    if re.fullmatch(r"[0-9a-f]{6}", s):
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    raise argparse.ArgumentTypeError(f"не понял фон '{s}': transparent, checker, white, black, gray, green или #RRGGBB")


def load_frames(files):
    ims = [Image.open(f).convert("RGBA") for f in files]
    W, H = max(i.width for i in ims), max(i.height for i in ims)
    out = []
    for im in ims:
        if im.size != (W, H):  # разные холсты: выравниваем по левому верхнему углу
            c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            c.paste(im, (0, 0))
            im = c
        out.append(im)
    return out


def union_bbox(frames, pad):
    box = None
    for im in frames:
        b = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
        if b:
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        return None
    W, H = frames[0].size
    return (max(0, box[0] - pad), max(0, box[1] - pad), min(W, box[2] + pad), min(H, box[3] + pad))


def checker(size, a=8, c1=(204, 204, 204), c2=(255, 255, 255)):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx // a + yy // a) % 2).astype(bool)
    arr = np.where(m[..., None], np.array(c1, np.uint8), np.array(c2, np.uint8)).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def flatten(im, bg, matte):
    """RGBA -> RGB на фоне. Для прозрачного фона подкладываем matte, чтобы по краям не было каймы."""
    base = checker(im.size) if bg == "checker" else Image.new("RGB", im.size, matte if bg == "transparent" else bg)
    base.paste(im, (0, 0), im)
    return base


def timings(n, fps, unit_ms, hold_ms):
    """Длительности кадров с накоплением округления: средняя скорость ровно fps, даже когда unit=10 мс (GIF)."""
    step = 1000.0 / fps
    out, prev = [], 0
    for i in range(n):
        cur = round((i + 1) * step / unit_ms) * unit_ms
        out.append(max(unit_ms, cur - prev))
        prev = cur
    out[-1] += hold_ms
    return out


# ---------- сборка ----------
def label_strip(w, text, font):
    s = Image.new("RGBA", (w, 18), (40, 40, 40, 255))
    d = ImageDraw.Draw(s)
    d.text((4, 2), text, fill=(255, 255, 255, 255), font=font)
    return s


def build(job):
    (a, o) = job
    out_dir = Path(o["out"]) / a["rel"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / a["name"]
    fmts = ["gif", "webp"] if o["format"] == "both" else [o["format"]]
    if all((stem.with_suffix("." + f)).exists() for f in fmts) and not o["force"]:
        return [str(stem.with_suffix("." + f)) for f in fmts], "пропущено"

    frames = load_frames(a["files"])
    if o["compare"]:
        other_dir = Path(o["compare"]) / a["dir"].relative_to(o["root"])
        ofiles = sorted(p for p in other_dir.glob("*.png") if "contact_sheet" not in p.name) if other_dir.is_dir() else []
        if len(ofiles) != len(frames):
            return [], f"нет пары в {other_dir} ({len(ofiles)} против {len(frames)})"
        other = [im.resize(frames[0].size, Image.BICUBIC) for im in load_frames(ofiles)]
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12)
        except OSError:
            font = ImageFont.load_default()
        W, H = frames[0].size
        merged = []
        for l, r in zip(other, frames):
            c = Image.new("RGBA", (W * 2 + 6, H + 18), (0, 0, 0, 0))  # подписи в отдельной полосе сверху
            c.paste(l, (0, 18)); c.paste(r, (W + 6, 18))
            c.paste(label_strip(W, o["label_a"], font), (0, 0))
            c.paste(label_strip(W, o["label_b"], font), (W + 6, 0))
            merged.append(c)
        frames = merged
    elif o["crop"]:
        box = union_bbox(frames, o["pad"])
        if box:
            frames = [im.crop(box) for im in frames]

    if o["scale"] != 1:
        w, h = round(frames[0].width * o["scale"]), round(frames[0].height * o["scale"])
        rs = Image.NEAREST if o["resample"] == "nearest" else Image.LANCZOS
        frames = [im.resize((w, h), rs) for im in frames]
    if o["pingpong"] and len(frames) > 2:
        frames = frames + frames[-2:0:-1]

    made = []
    for f in fmts:
        path = stem.with_suffix("." + f)
        if f == "webp":
            durs = timings(len(frames), o["fps"], 1, o["hold"])
            rgba = frames if o["bg"] == "transparent" else [flatten(im, o["bg"], o["matte"]).convert("RGBA") for im in frames]
            rgba[0].save(path, save_all=True, append_images=rgba[1:], duration=durs, loop=o["loop"],
                         lossless=o["webp_quality"] >= 100, quality=min(100, o["webp_quality"]), method=4, exact=True)
        else:
            save_gif(path, frames, o, timings(len(frames), o["fps"], 10, o["hold"]))
        made.append(str(path))
    return made, "ok"


def save_gif(path, frames, o, durs):
    transparent = o["bg"] == "transparent"
    rgb = [flatten(im, o["bg"], o["matte"]) for im in frames]
    # общая палитра на всю анимацию: цвета не мерцают от кадра к кадру
    sample = rgb if len(rgb) <= 24 else [rgb[i] for i in np.linspace(0, len(rgb) - 1, 24).astype(int)]
    sheet = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
    for i, s in enumerate(sample):
        sheet.paste(s, (0, i * s.height))
    ncol = 255 if transparent else 256
    pal = sheet.quantize(colors=ncol, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    dither = Image.Dither.FLOYDSTEINBERG if o["gif_dither"] else Image.Dither.NONE
    out = []
    for im, src in zip(rgb, frames):
        p = im.quantize(palette=pal, dither=dither)
        if transparent:
            arr = np.array(p)
            arr[np.array(src.getchannel("A")) < 128] = 255
            p = Image.fromarray(arr, "P")
            p.putpalette(pal.getpalette()[:765] + [0, 0, 0])
        out.append(p)
    kw = dict(save_all=True, append_images=out[1:], duration=durs, loop=o["loop"], optimize=False, disposal=2)
    if transparent:
        kw["transparency"] = 255
    out[0].save(path, **kw)


def write_gallery(out, results, title):
    items = defaultdict(list)
    for rel in results:
        p = Path(rel).relative_to(out)
        items[p.parts[0] if len(p.parts) > 1 else "."].append(p.as_posix())
    h = ["<!doctype html><meta charset=utf-8><title>%s</title>" % html.escape(title),
         "<style>body{font:14px system-ui;margin:16px;background:#222;color:#eee}h2{margin:24px 0 8px}"
         ".g{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;background:#333;padding:6px;border-radius:6px}"
         "img{display:block;max-height:260px;background:repeating-conic-gradient(#555 0 25%,#444 0 50%) 0 0/16px 16px}"
         "figcaption{font-size:11px;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
         "input{padding:6px;width:320px}</style>",
         "<input id=q placeholder='поиск по имени…'><script>"
         "q.oninput=()=>document.querySelectorAll('figure').forEach(f=>f.hidden=!f.textContent.toLowerCase().includes(q.value.toLowerCase()))"
         "</script>"]
    for k in sorted(items):
        h.append(f"<h2>{html.escape(k)} ({len(items[k])})</h2><div class=g>")
        for p in sorted(items[k]):
            h.append(f"<figure><img loading=lazy src='{html.escape(p)}'><figcaption title='{html.escape(p)}'>{html.escape(Path(p).stem)}</figcaption></figure>")
        h.append("</div>")
    (out / "index.html").write_text("\n".join(h), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="папка с кадрами (ищется рекурсивно)")
    ap.add_argument("output", type=Path, help="куда класть гифки (структура папок сохраняется)")
    ap.add_argument("--fps", type=float, default=12, help="логическая частота кадров игры (по умолчанию 12)")
    ap.add_argument("--format", choices=["gif", "webp", "both"], default="gif")
    ap.add_argument("--bg", type=parse_bg, default="white", help="transparent | checker | white | black | gray | green | #RRGGBB")
    ap.add_argument("--matte", type=parse_bg, default=(255, 255, 255), help="для --bg transparent: цвет под полупрозрачными краями (GIF умеет только 1-бит прозрачности)")
    ap.add_argument("--scale", type=float, default=1.0, help="увеличение (например 2 или 3)")
    ap.add_argument("--resample", choices=["nearest", "lanczos"], default="nearest")
    ap.add_argument("--pingpong", action="store_true", help="туда-обратно")
    ap.add_argument("--loop", type=int, default=0, help="число повторов, 0 = бесконечно")
    ap.add_argument("--hold", type=int, default=0, help="задержать последний кадр на N мс")
    ap.add_argument("--crop", action=argparse.BooleanOptionalAction, default=True, help="обрезать пустые поля общей рамкой для всех кадров")
    ap.add_argument("--pad", type=int, default=2, help="отступ при обрезке, px")
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--filter", nargs="*", default=[], help="только анимации, в пути которых есть эти подстроки (neighbor mother ...)")
    ap.add_argument("--gif-dither", action="store_true", help="дизеринг при сведении к 256 цветам GIF (обычно не нужен: спрайты уже с дизерингом)")
    ap.add_argument("--webp-quality", type=int, default=100, help="100 = без потерь; ниже = меньше файл, но размывает зерно")
    ap.add_argument("--compare", type=Path, help="папка-пара (например исходный Export): рядом \"до\" и \"после\" в одной гифке")
    ap.add_argument("--label-a", default="до")
    ap.add_argument("--label-b", default="после")
    ap.add_argument("--gallery", action="store_true", help="сделать index.html со всеми гифками и поиском")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--force", action="store_true", help="перезаписать готовое")
    ap.add_argument("--list", action="store_true", help="только показать найденные анимации")
    a = ap.parse_args()

    anims = find_animations(a.input, a.min_frames, a.filter)
    print(f"найдено анимаций: {len(anims)}", flush=True)
    if a.list:
        for x in anims[:200]:
            print(f"  {len(x['files']):3d} кадр.  {x['rel'] / x['name']}")
        return
    if not anims:
        sys.exit("ничего не найдено")
    opts = dict(out=str(a.output), format=a.format, bg=a.bg, matte=a.matte, fps=a.fps, scale=a.scale, resample=a.resample,
                pingpong=a.pingpong, loop=a.loop, hold=a.hold, crop=a.crop, pad=a.pad, gif_dither=a.gif_dither,
                webp_quality=a.webp_quality, compare=str(a.compare) if a.compare else "", label_a=a.label_a, label_b=a.label_b,
                force=a.force, root=str(a.input))
    results, skipped, bad = [], 0, []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (made, st) in enumerate(ex.map(build, [(x, opts) for x in anims], chunksize=4)):
            results += made
            if st == "пропущено":
                skipped += 1
            elif st != "ok":
                bad.append(st)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(anims)}", flush=True)
    print(f"готово: {len(results)} файлов, пропущено готовых {skipped}, без пары/ошибки {len(bad)}")
    for b in bad[:10]:
        print("  ", b)
    if a.gallery:
        write_gallery(a.output, [r for r in results if r.endswith((".gif", ".webp"))], f"Анимации: {a.input.name}")
        print("галерея:", a.output / "index.html")


if __name__ == "__main__":
    main()
