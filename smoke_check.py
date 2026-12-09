"""Проверка комплекта без игровых ресурсов: веса, инференс, квантование, GIF/WebP и копирование."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from netmodel import Net


def main():
    root = Path(__file__).resolve().parent
    weights = root / 'models/console2orig_v3.pt'
    net = Net(64, 10)
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    assert sum(p.numel() for p in net.parameters()) == 300100
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src, dst = tmp / 'Export', tmp / 'Output'
        frames = src / 'level_demo/sprites/animated/demo'
        frames.mkdir(parents=True)
        for i in range(3):
            im = Image.new('RGBA', (32, 32))
            ImageDraw.Draw(im).rectangle((5 + i, 5, 23 + i, 28), fill=(180, 90, 50, 255))
            im.save(frames / f'full_frame_{i:03d}_at_0000.png')
        (src / 'note.txt').write_bytes(b'copy exactly')
        def run(*args):
            subprocess.run([sys.executable, *map(str, args)], cwd=root, check=True)
        run('convert_export.py', '--src', src, '--dst', dst, '--net', weights)
        converted = dst / frames.relative_to(src) / 'full_frame_000_at_0000.png'
        with Image.open(converted) as im:
            assert im.size == (40, 40) and im.mode == 'RGBA'
            assert np.all(np.asarray(im) % 17 == 0)
        assert (dst / 'note.txt').read_bytes() == b'copy exactly'
        assert not (dst / 'convert_errors.txt').exists()
        run('make_anims.py', dst, tmp / 'Animations', '--format', 'both', '--jobs', '1', '--gallery')
        for ext in ('gif', 'webp'):
            found = list((tmp / 'Animations').rglob('*.' + ext))
            assert len(found) == 1
            with Image.open(found[0]) as im:
                assert im.n_frames >= 2
        assert (tmp / 'Animations/index.html').exists()
    print('OK: weights, PNG x1.25, RGBA quantization, copy, GIF, WebP, gallery')


if __name__ == '__main__':
    main()
