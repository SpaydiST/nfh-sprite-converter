"""v3: L1 + градиентный штраф (против мыла). Сравнение на отложенных анимациях."""
import pickle, sys, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
import train2 as T
from netmodel import Net
dev = "cuda"

def grad(x):
    gx = x[..., :, 1:] - x[..., :, :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy

def train(items, steps, ch=64, n=10, gw=2.0, seed=0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = Net(ch, n).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = [T.to_t(i["x"]) for i in items]; Tt = [T.to_t(i["t"]) for i in items]
    V = [torch.from_numpy(i["v"]).float()[None, None].to(dev) for i in items]
    ok = [k for k, i in enumerate(items) if min(i["v"].shape) >= 64]
    for s in range(steps):
        xs, ts, vs = [], [], []
        while len(xs) < 8:
            k = ok[rng.randint(len(ok))]; H, W = items[k]["v"].shape; cs = 64
            y = rng.randint(0, H - cs + 1); x = rng.randint(0, W - cs + 1)
            xs.append(X[k][..., y:y+cs, x:x+cs]); ts.append(Tt[k][..., y:y+cs, x:x+cs]); vs.append(V[k][..., y:y+cs, x:x+cs])
        xb, tb, vb = torch.cat(xs), torch.cat(ts), torch.cat(vs)
        out = net(xb); wa = tb[:, 3:4]
        # premult-RGB: сравниваем цвет*альфа, чтобы фон не влиял
        po, pt = out[:, :3] * out[:, 3:4], tb[:, :3] * wa
        l1 = ((po - pt).abs() * vb).sum() / (vb.sum() * 3 + 1e-6)
        la = ((out[:, 3:] - tb[:, 3:]).abs() * vb).sum() / (vb.sum() + 1e-6)
        # градиент слегка сглаженной цели (убирает шум дизеринга)
        k3 = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32, device=dev) / 16
        k3 = k3[None, None].repeat(3, 1, 1, 1)
        pts = F.conv2d(pt, k3, padding=1, groups=3)
        gox, goy = grad(po); gtx, gty = grad(pts)
        lg = (gox - gtx).abs().mean() + (goy - gty).abs().mean()
        loss = l1 + la + gw * lg
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net

if __name__ == "__main__":
    items = pickle.load(open("items.pkl", "rb"))
    errs = np.array([i["err"] for i in items]); keep = [i for i in items if i["err"] < np.percentile(errs, 90)]
    rng = np.random.RandomState(1); groups = sorted({i["grp"] for i in keep}); hold = set(rng.choice(groups, size=max(4, len(groups)//8), replace=False))
    tr = [i for i in keep if i["grp"] not in hold]; te = [i for i in keep if i["grp"] in hold]
    def prem(a): return np.stack([a[..., c] * a[..., 3] for c in range(3)], -1)
    def hf(a, m, s=0.6):
        g = gaussian_filter(prem(a).mean(-1), s); gy, gx = np.gradient(g); return np.hypot(gx, gy)[m].mean()
    steps = int(sys.argv[1]); gws = [float(z) for z in sys.argv[2:]]
    base = Net(64, 10).to(dev); base.load_state_dict(torch.load("models/net_holdout2.pt")); base.eval()
    def ev(net, name):
        e, h, o = [], [], []
        for it in te:
            y = T.predict(net, it["x"]); m = it["v"] & (it["t"][..., 3] > 0.9) & (y[..., 3] > 0.9)
            if m.sum() < 100: continue
            e.append(T.metric(y, it)[0]); h.append(hf(y, m)); o.append(hf(it["t"], m))
        print(name, "err", round(np.mean(e), 2), "edge", round(np.mean(h), 4), "orig edge", round(np.mean(o), 4), flush=True)
    ev(base, "v2 (L2)")
    for gw in gws:
        net = train(tr, steps, gw=gw); net.eval(); ev(net, f"L1+grad gw={gw}")
        torch.save(net.state_dict(), f"models/net_h3_gw{gw}.pt")
