import pickle, numpy as np, torch, torch.nn.functional as F
from gwp.calibration.tracr_torch import TracrTorch
from gwp.analysis.probes import collect
from gwp.groups import run
from gwp.s3 import expected_after_patches
torch.set_num_threads(2)
soft = TracrTorch(pickle.load(open("artifacts/calibration/tracr_psc_S3_k0_soft20.pkl", "rb")), "S3")
rng = np.random.default_rng(31990)
xb, xs = rng.integers(0, 6, size=(2, 3000, 6))
hook, pos, t = "resid_post4", 1, 5
y = torch.as_tensor(expected_after_patches(xb, [("c", pos, xs)], 0, True)[:, t])
src = collect(soft, xs, [hook])[hook][:, pos].float()
cd = soft.dims("c")
for init in ("random", "c_dims"):
    g = torch.Generator().manual_seed(0)
    W = torch.randn(src.shape[1], 2, generator=g)
    if init == "c_dims":
        W = torch.zeros(src.shape[1], 2); W[cd[0], 0] = 1; W[cd[1], 1] = 1; W += 0.05 * torch.randn(W.shape, generator=g)
    W.requires_grad_()
    opt = torch.optim.Adam([W], lr=1e-2)
    for step in range(301):
        idx = torch.randint(0, 3000, (512,), generator=g)
        Q = torch.linalg.qr(W).Q
        def h(r, Q=Q, s=src[idx]):
            r = r.clone(); r[:, pos + 1] = r[:, pos + 1] + (s - r[:, pos + 1]) @ Q @ Q.T; return r
        out = run(soft, torch.as_tensor(xb[idx]), {hook: h})[:, t]
        loss = F.cross_entropy(out, y[idx])
        opt.zero_grad(); loss.backward()
        if step % 100 == 0:
            print(init, step, round(loss.item(), 3), "acc", round((out.argmax(-1) == y[idx]).float().mean().item(), 3), "grad", float(W.grad.norm()), "logit range", round(float(out.max() - out.min()), 2))
        opt.step()
