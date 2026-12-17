"""WikiText-2 scoring routines extracted from the team's eval_partial_ppl.py."""

import math
import torch
import torch.nn.functional as F
import numpy as np

BATCH = 8


def nll_from_logits(logits, ids, mask=None):
    """Per-row (sum NLL [float64], n scored targets). Target t+1 is scored iff
    both positions t and t+1 are real tokens (mask = 1); padding never counts."""
    B, T, V = logits.shape
    lp = logits[:, :-1].float()
    tgt = ids[:, 1:].to(lp.device)
    nll = (
        F.cross_entropy(lp.reshape(-1, V), tgt.reshape(-1), reduction="none")
        .view(B, T - 1)
        .double()
    )
    if mask is None:
        valid = torch.ones_like(nll, dtype=torch.bool)
    else:
        m = mask.to(lp.device).bool()
        valid = m[:, 1:] & m[:, :-1]
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    return nll.sum(1), valid.sum(1)


@torch.no_grad()
def layerwise_nll(model, windows, batch=BATCH):
    """Sequential full-model forward, one decoder layer on the GPU at a time.
    windows: [N, T] long (full, unpadded). Returns per-window (nll, n)."""
    from moe_calib import model_utils as MU

    N, T = windows.shape
    hs = [MU.embed(model, windows[i : i + batch]) for i in range(0, N, batch)]
    for L in range(MU.num_layers(model)):
        with MU.layer_on_gpu(model, L):
            hs = [MU.run_layer(model, L, h) for h in hs]
    nll, cnt = [], []
    for bi, h in enumerate(hs):
        for j in range(h.shape[0]):  # one window of logits at a time (152k vocab)
            logits = model.lm_head(model.model.norm(h[j : j + 1]))
            s, n = nll_from_logits(logits, windows[bi * batch + j : bi * batch + j + 1])
            nll.append(float(s[0]))
            cnt.append(int(n[0]))
        hs[bi] = None
    return np.array(nll, dtype=np.float64), np.array(cnt, dtype=np.int64)


def ppl_record(nll, cnt, seconds):
    tot, n = float(nll.sum()), int(cnt.sum())
    return dict(
        total_nll=tot,
        total_tokens=n,
        mean_nll=tot / n,
        ppl=math.exp(tot / n),
        per_window_nll=nll.tolist(),
        per_window_tokens=cnt.tolist(),
        eval_s=seconds,
    )
