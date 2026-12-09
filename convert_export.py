#!/usr/bin/env python3
"""Зеркалирует всё дерево Export: кадры спрайтов обрабатываются сетью и сохраняются в PNG,
всё, что не PNG (звуки, ttf, заметки), копируется как есть.

Обрабатываются все *.png (включая gfxblob: шрифты и фоны, атласы, сводные листы).
Одинаковые кадры (по хэшу) считаются один раз. Повторный запуск продолжает с того места, где остановился.

  python convert_export.py                       # Export -> Export_converted_png
  python convert_export.py --only level_peeping  # только один уровень
  python convert_export.py --dry-run             # только посчитать, что будет сделано
"""
import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

import sprite_convert as sc

DEF_SRC = Path("Export")
DEF_DST = Path("Export_converted_png")


def classify(f: Path) -> str:
    """Все PNG (спрайты, атласы, сводные листы, шрифты и фоны из gfxblob) идут через сеть; остальное копируется."""
    return "convert" if f.suffix.lower() == ".png" else "copy"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEF_SRC)
    ap.add_argument("--dst", type=Path, default=DEF_DST)
    ap.add_argument("--net", default="models/console2orig_v3.pt")
    ap.add_argument("--net-sharpen", type=float, default=0.25)
    ap.add_argument("--only", nargs="*", default=[], help="имена папок верхнего уровня (например level_peeping)")
    ap.add_argument("--force", action="store_true", help="перезаписать уже готовые файлы")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = []
    for top in sorted(a.src.iterdir()):
        if a.only and top.name not in a.only:
            continue
        files += [top] if top.is_file() else sorted(x for x in top.rglob("*") if x.is_file())
    jobs = [(f, classify(f)) for f in files]
    n_conv = sum(1 for _, k in jobs if k == "convert")
    print(f"файлов {len(jobs)}: обработать {n_conv}, скопировать {len(jobs) - n_conv}", flush=True)
    if a.dry_run:
        return

    seen, t0, done, errors = {}, time.time(), 0, []
    for i, (f, kind) in enumerate(jobs):
        out = a.dst / f.relative_to(a.src)
        if out.exists() and out.stat().st_size > 0 and not a.force:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if kind == "copy":
                shutil.copy2(f, out)
            else:
                h = hashlib.md5(f.read_bytes()).hexdigest()
                if h in seen and seen[h].exists():
                    shutil.copyfile(seen[h], out)
                else:
                    im = sc.process(Image.open(f), 1.25, 0.8, 0, -10, 16, 16, 0, 0, True, 0.0, True, a.net, a.net_sharpen)
                    im.save(out, optimize=False, compress_level=6)
                    seen[h] = out
            done += 1
        except Exception as e:  # один битый файл не должен останавливать сутки работы
            errors.append((str(f), repr(e)))
            print("ОШИБКА", f, e, flush=True)
        if done and done % 2000 == 0:
            print(f"{i + 1}/{len(jobs)} готово {done}, {round(time.time() - t0)} с", flush=True)
    print(f"готово: {done} файлов за {round(time.time() - t0)} с, ошибок {len(errors)}", flush=True)
    if errors:
        (a.dst / "convert_errors.txt").write_text("\n".join(f"{p}\t{e}" for p, e in errors), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
