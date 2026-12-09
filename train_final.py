"""Воспроизводимый запуск финального L1-обучения; игровые данные поставляются отдельно."""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

import train2
import train3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs', type=Path, default=Path('pairs_peeping.pkl'))
    ap.add_argument('--items', type=Path, default=Path('items.pkl'))
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    if a.steps < 1:
        ap.error('--steps должен быть положительным')
    if not torch.cuda.is_available():
        ap.error('Исторический код обучения требует CUDA; инференс поддерживает CPU.')
    if a.items.exists():
        items = pickle.loads(a.items.read_bytes())
    else:
        items = train2.build(pickle.loads(a.pairs.read_bytes()))
        a.items.write_bytes(pickle.dumps(items))
    if not items:
        ap.error('Нет выровненных пар')
    cutoff = np.percentile([i['err'] for i in items], 90)
    keep = [i for i in items if i['err'] < cutoff]
    if not keep or not any(min(i['v'].shape) >= 64 for i in keep):
        ap.error('Нет пригодных патчей 64x64 после фильтрации')
    test = []
    training = keep
    if a.evaluate:
        groups = sorted({i['grp'] for i in keep})
        if len(groups) < 2:
            ap.error('Нужно хотя бы две группы анимаций')
        count = min(len(groups) - 1, max(4, len(groups) // 8))
        hold = set(np.random.RandomState(1).choice(groups, size=count, replace=False))
        training = [i for i in keep if i['grp'] not in hold]
        test = [i for i in keep if i['grp'] in hold]
        print('Отложенные группы:', sorted(hold), flush=True)
    if not any(min(i['v'].shape) >= 64 for i in training):
        ap.error('В тренировочной части нет патчей 64x64')
    print('Пары:', len(items), 'после фильтра:', len(keep), 'train:', len(training), 'test:', len(test), flush=True)
    net = train3.train(training, a.steps, gw=0.0).eval()
    for label, fn in [('bicubic', lambda i: i['x']), ('L1', lambda i: train2.predict(net, i['x']))]:
        scores = [train2.metric(fn(i), i) for i in test]
        scores = [s for s in scores if s is not None]
        if scores:
            print(label, 'RGB, alpha:', np.mean(scores, axis=0).tolist(), flush=True)
    out = a.output or Path('models/holdout_l1.pt' if a.evaluate else 'models/console2orig_v3.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out)
    print('Сохранено:', out)


if __name__ == '__main__':
    main()
