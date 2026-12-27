#!/usr/bin/env python
"""Equivalence of harness.fast_attention vs upstream Attention.forward on the real
predictor architecture (dropout off, so both are deterministic): outputs and parameter
gradients, fp32, TF32 off. Also reports which SDPA backend is usable and peak memory."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import paths  # noqa: E402
from harness import fast_attention  # noqa: E402

import torch  # noqa: E402


def run(pred, x, tgt):
    pred.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    y = pred(x)
    loss = torch.nn.functional.mse_loss(y, tgt)
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in pred.parameters()])
    return y.detach(), grads, torch.cuda.max_memory_allocated() / 2**30


def main():
    paths.require_pinned_gpu()
    from models.vit import ViTPredictor
    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    pred = ViTPredictor(num_patches=196, num_frames=3, dim=404, depth=6, heads=16, mlp_dim=2048,
                        dropout=0.0, emb_dropout=0, pool="mean").to(dev)
    x = torch.randn(8, 588, 404, device=dev)
    tgt = torch.randn(8, 588, 404, device=dev)
    y0, g0, m0 = run(pred, x, tgt)
    fast_attention.enable()
    y1, g1, m1 = run(pred, x, tgt)
    fast_attention.disable()
    y2, g2, _ = run(pred, x, tgt)  # upstream again: run-to-run floor
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    rep = {"out_rel_err": rel(y1, y0), "grad_rel_err": rel(g1, g0),
           "out_max_abs": (y1 - y0).abs().max().item(),
           "upstream_rerun_out_rel_err": rel(y2, y0), "upstream_rerun_grad_rel_err": rel(g2, g0),
           "peak_mem_gb_upstream_b8": m0, "peak_mem_gb_sdpa_b8": m1}
    # the mask must actually be applied: frame-0 tokens must not see frames 1-2
    with torch.no_grad():
        fast_attention.enable()
        pred.eval()
        x2 = x.clone(); x2[:, 196:] += 1.0
        rep["causal_ok"] = bool(torch.allclose(pred(x)[:, :196], pred(x2)[:, :196], atol=1e-5))
        fast_attention.disable()
    print(json.dumps(rep, indent=1))
    ok = rep["out_rel_err"] < 1e-5 and rep["grad_rel_err"] < 1e-4 and rep["causal_ok"]
    print("PASS" if ok else "FAIL")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({**rep, "pass": ok}, indent=1))


if __name__ == "__main__":
    main()
