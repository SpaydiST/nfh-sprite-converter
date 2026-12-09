"""Обучение сети на всех найденных парах (сосед, Вуди, собака, двери). Отложенные анимации — для честной проверки."""
import os, pickle, re, sys
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from netmodel import Net
import pairs as P
import sprite_convert as sc

dev = "cuda"


def build(prs):
    items = []
    for p in prs:
        x = P.upscale_rgba(Image.open(p["c"]))
        o = np.asarray(Image.open(p["o"]).convert("RGBA"), dtype=np.float32) / 255.0
        H, W = x.shape[:2]
        best = None
        bx = np.stack([gaussian_filter(x[..., c] * x[..., 3], 1.5) for c in range(3)] + [gaussian_filter(x[..., 3], 1.5)], -1)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                lx, ly = p["lx"] + dx, p["ly"] + dy
                t = np.zeros((H, W, 4), np.float32)
                v = np.zeros((H, W), bool)
                y0, y1 = max(0, -ly), min(H, o.shape[0] - ly)
                x0, x1 = max(0, -lx), min(W, o.shape[1] - lx)
                if y1 - y0 < H * 0.6 or x1 - x0 < W * 0.5:
                    continue
                t[y0:y1, x0:x1] = o[y0 + ly:y1 + ly, x0 + lx:x1 + lx]
                v[y0:y1, x0:x1] = True
                bt = np.stack([gaussian_filter(t[..., c] * t[..., 3], 1.5) for c in range(3)] + [gaussian_filter(t[..., 3], 1.5)], -1)
                e = np.abs(bx - bt)[v].mean()
                if best is None or e < best[0]:
                    best = (e, t, v)
        if best is None:
            continue
        items.append(dict(name=os.path.basename(p["c"]), grp=p["d"] + ":" + re.sub(r"_?\d+\.png$", "", os.path.basename(p["o"])),
                          err=float(best[0]), x=x, t=best[1], v=best[2]))
    return items


def to_t(a):
    return torch.from_numpy(a.transpose(2, 0, 1)).float()[None].to(dev)


def train(items, steps, ch=64, n=10, seed=0, log=True):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = Net(ch, n).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = [to_t(i["x"]) for i in items]
    T = [to_t(i["t"]) for i in items]
    V = [torch.from_numpy(i["v"]).float()[None, None].to(dev) for i in items]
    for s in range(steps):
        xs, ts, vs = [], [], []
        while len(xs) < 8:
            k = rng.randint(len(items))
            H, W = items[k]["v"].shape
            cs = 64
            if H < cs or W < cs:
                continue
            y = rng.randint(0, H - cs + 1)
            x = rng.randint(0, W - cs + 1)
            xs.append(X[k][..., y:y + cs, x:x + cs]); ts.append(T[k][..., y:y + cs, x:x + cs]); vs.append(V[k][..., y:y + cs, x:x + cs])
        xb, tb, vb = torch.cat(xs), torch.cat(ts), torch.cat(vs)
        out = net(xb)
        wa = tb[:, 3:4]
        l_rgb = ((out[:, :3] - tb[:, :3]) ** 2 * wa * vb).sum() / ((wa * vb).sum() * 3 + 1e-6)
        l_a = ((out[:, 3:] - tb[:, 3:]) ** 2 * vb).sum() / (vb.sum() + 1e-6)
        loss = l_rgb + l_a
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and s % 1000 == 0:
            print("step", s, float(loss.detach()), flush=True)
    return net


def predict(net, x):
    with torch.no_grad():
        return net(to_t(x))[0].cpu().numpy().transpose(1, 2, 0)


def metric(pred, it, sigma=1.2):
    t, v = it["t"], it["v"]
    m = v & (t[..., 3] > 0.5) & (pred[..., 3] > 0.5)
    if m.sum() < 20:
        return None
    bp = np.stack([gaussian_filter(pred[..., c] * pred[..., 3], sigma) for c in range(3)], -1)
    bt = np.stack([gaussian_filter(t[..., c] * t[..., 3], sigma) for c in range(3)], -1)
    return float(np.abs(bp - bt)[m].mean() * 255), float(np.abs(pred[..., 3] - t[..., 3])[v].mean() * 255)


def classic(it):
    im = Image.open(it["_c"])
    r = sc.process(im, 1.25, 0.8, 0, -10, 0, 0, 0, 0, True, 0.0, False)
    return np.asarray(r, dtype=np.float32) / 255.0


if __name__ == "__main__":
    prs = pickle.load(open("pairs_peeping.pkl", "rb"))
    cache = "items.pkl"
    if os.path.exists(cache):
        items = pickle.load(open(cache, "rb"))
    else:
        items = build(prs)
        for it, p in zip(items, [p for p in prs]):
            pass
        pickle.dump(items, open(cache, "wb"))
    errs = np.array([i["err"] for i in items])
    print("items", len(items), "align err median", np.median(errs), "p90", np.percentile(errs, 90))
    keep = [i for i in items if i["err"] < np.percentile(errs, 90)]
    print("kept", len(keep))
    groups = sorted({i["grp"] for i in keep})
    rng = np.random.RandomState(1)
    hold_g = set(rng.choice(groups, size=max(4, len(groups) // 8), replace=False))
    print("holdout groups", sorted(hold_g))
    tr = [i for i in keep if i["grp"] not in hold_g]
    te = [i for i in keep if i["grp"] in hold_g]
    print("train", len(tr), "test", len(te))
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    net = train(tr, steps)
    old = Net().to(dev)
    old.load_state_dict(torch.load("models/console2orig.pt"))
    old.eval()
    res = {"bicubic": [], "oldnet": [], "newnet": []}
    for i in te:
        for k, f in (("bicubic", lambda z: z["x"]), ("oldnet", lambda z: predict(old, z["x"])), ("newnet", lambda z: predict(net, z["x"]))):
            m = metric(f(i), i)
            if m: res[k].append(m)
    for k, v in res.items():
        a = np.array(v)
        print(k, "rgb", a[:, 0].mean().round(2), "alpha", a[:, 1].mean().round(2), "n", len(a))
    # по группам
    for g in sorted(hold_g):
        its = [i for i in te if i["grp"] == g]
        a = [metric(predict(net, i["x"]), i) for i in its]
        b = [metric(i["x"], i) for i in its]
        a = [z for z in a if z]; b = [z for z in b if z]
        if a: print(g, len(its), "new", np.mean([z[0] for z in a]).round(2), "bicubic", np.mean([z[0] for z in b]).round(2))
    torch.save(net.state_dict(), "models/net_holdout2.pt")
    # финал: все данные
    if "final" in sys.argv:
        net = train(keep, steps)
        torch.save(net.state_dict(), "models/console2orig_v2.pt")
        print("saved v2")
