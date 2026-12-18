"""Controlled FP32 Hessian accumulation-order intervention (Section 8.2): helpers.

How the pipeline accumulates a Hessian (moe_calib/profiler.py, moe_calib/hessian.py; unchanged):
  * the calibration Profiler replays one decoder layer per calibration sequence (batch 1) in the order of `chosen`;
  * for every routed expert a forward pre-hook on gate_proj / down_proj receives the sequence's routed rows X and
    BlockHessianAccumulator.add performs H[key][block] += Xf.T @ Xf in FP32 (unit weights for FR / FC);
  * block = (i * K) // n of the sequence's replay position i (K = 4, n = 128: four contiguous blocks of 32);
  * GPTQ receives the sum of the four blocks and, with act-order, sorts columns by diag(H) descending.

Intervention (as in the original study): the replay order is permuted with
numpy.random.default_rng(seed).permutation(128), every sequence KEEPS THE BLOCK OF ITS ORIGINAL POSITION, the
routing of every token is fixed to the original assignment R_O, and GPTQ applies the act-order permutation P_O
captured under the original order instead of re-deriving it from the reordered Hessian. Each (expert, block)
therefore receives exactly the same per-sequence contributions, and only the order of the FP32 additions inside a
block changes. Without the P_O override a reordered Hessian whose diagonal moves by one ULP can reorder columns
and change GPTQ for a reason other than the addition order itself.

Routing control: `ControlledProfiler` runs the MoE block through a verbatim copy of the transformers 4.51.3
Qwen2MoeSparseMoeBlock.forward whose `selected_experts` passes through a provider. In mode "assert" (the original
protocol) the provider checks that the natural top-k equals R_O for every token and passes the natural tensor
through, so the computation is op-for-op that of the class forward; in mode "force" it substitutes R_O.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from . import model_utils as MU
from .profiler import Profiler

ORDER_SEEDS = (20261121, 20261122, 20261123, 20261124, 20261125)
REPEAT = ("FR", 20261121)          # the first configuration (FR, then FC; seeds ascending) whose Hessians change
STRATEGIES = ("FR", "FC")
PROJ = ("gate_proj", "up_proj", "down_proj")
PROJ_H = {"gate_proj": "gu", "up_proj": "gu", "down_proj": "down"}
K = 4


# ---------------------------------------------------------------- orders and blocks
def positional_blocks(n, k=K):
    """The Profiler's default block rule (Profiler.run with blocks=None): contiguous k-way split of positions."""
    return [(i * k) // max(n, 1) for i in range(n)]


def index_permutation(seed, n=128):
    return [int(x) for x in np.random.default_rng(seed).permutation(n)]


def order_spec(chosen, seed, k=K):
    """(replay order, blocks) for one accumulation order; seed None is the original order. Every sequence keeps
    the block of its original replay position."""
    chosen = [int(s) for s in chosen]
    n = len(chosen)
    block_of = dict(zip(chosen, positional_blocks(n, k)))
    perm = list(range(n)) if seed is None else index_permutation(seed, n)
    order = [chosen[j] for j in perm]
    return order, [block_of[s] for s in order]


def within_block_orders(order, blocks, k=K):
    return {b: [s for s, x in zip(order, blocks) if x == b] for b in range(k)}


def configurations():
    """The 13 configurations of the study: original order and five orders per strategy, then the repeat."""
    return [(c, s) for c in STRATEGIES for s in (None,) + ORDER_SEEDS] + [(REPEAT[0] + "_repeat", REPEAT[1])]


# ---------------------------------------------------------------- hashing
def tensor_sha(t):
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def perm_sha(p):
    return hashlib.sha256(torch.as_tensor(p).to(torch.int64).contiguous().cpu().numpy().tobytes()).hexdigest()


def obj_sha(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def routing_sha(table):
    """sha256 over {sid: ordered top-k [T, k]} in sid order."""
    h = hashlib.sha256()
    for sid in sorted(table):
        h.update(int(sid).to_bytes(8, "little", signed=True))
        h.update(table[sid].to(torch.int64).contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def natural_perm(H):
    """The solver's own act-order (moe_calib/gptq.py): dead columns get diag 1, then argsort(diag, descending)."""
    d = torch.diag(H).clone().float()
    d[d == 0] = 1.0
    return torch.argsort(d, descending=True)


def expert_token_counts(table, sids, n_experts):
    """Tokens routed to each expert over `sids` under the routing table (a token counts once per expert)."""
    c = torch.zeros(n_experts, dtype=torch.long)
    for sid in sids:
        s = table[int(sid)].reshape(-1).long()
        c.scatter_add_(0, s, torch.ones_like(s))
    return c


def members_key(key, block):
    return f"{key[0]}.{key[1]}.{key[2]}.b{block}"


# ---------------------------------------------------------------- forced MoE forward
def make_forced_forward(blk, provider):
    """Verbatim Qwen2MoeSparseMoeBlock.forward (transformers 4.51.3) except that `selected_experts` is passed through
    provider(selected_experts). If the provider returns the natural tensor itself the computation is op-for-op the
    class forward. For a substituted assignment the router weights are the softmax probabilities of the forced
    experts; they scale only the block output, never a Hessian (the Profiler hooks read expert INPUTS)."""
    def forward(hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = blk.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, blk.top_k, dim=-1)
        if blk.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        forced = provider(selected_experts)
        if forced is not selected_experts:
            forced = forced.to(selected_experts.device, selected_experts.dtype)
            assert forced.shape == selected_experts.shape, (forced.shape, selected_experts.shape)
            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float).gather(1, forced)
            if blk.norm_topk_prob:
                routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            selected_experts = forced
        routing_weights = routing_weights.to(hidden_states.dtype)
        final_hidden_states = torch.zeros((batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype,
                                          device=hidden_states.device)
        expert_mask = F.one_hot(selected_experts, num_classes=blk.num_experts).permute(2, 1, 0)
        for expert_idx in range(blk.num_experts):
            expert_layer = blk.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
        shared_expert_output = blk.shared_expert(hidden_states)
        shared_expert_output = F.sigmoid(blk.shared_expert_gate(hidden_states)) * shared_expert_output
        final_hidden_states = final_hidden_states + shared_expert_output
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits
    return forward


@contextmanager
def block_override(model, layer, provider):
    blk = MU.moe_block(model, layer)
    assert "forward" not in blk.__dict__, "MoE block already overridden"
    blk.forward = make_forced_forward(blk, provider)
    try:
        yield blk
    finally:
        del blk.forward


def assert_no_override(model, layers=None):
    """Evaluation must run the class forward of every MoE block (no forced routing outside calibration)."""
    for L in (layers if layers is not None else range(MU.num_layers(model))):
        assert "forward" not in MU.moe_block(model, L).__dict__, f"layer {L}: MoE forward is overridden"


# ---------------------------------------------------------------- profilers
class RecordingProfiler(Profiler):
    """The unmodified Profiler plus read-only records in `record`:
      routing[(L, sid)]   ordered top-k of every token (the block's own ops: softmax(dim=1, fp32), topk(k)), int16
      members[(key, b)]   sequence ids that contributed rows to (expert key, block b), in accumulation order
    Nothing it records feeds back into the computation."""

    def __init__(self, model, layer, record, **kw):
        super().__init__(model, layer, **kw)
        self.record = record
        record.setdefault("routing", {})
        record.setdefault("members", {})
        if self.acc is not None:
            # weak reference: no profiler <-> accumulator cycle, so free() releases the GPU Hessians at once
            acc_cls, members, ref = type(self.acc), record["members"], weakref.ref(self)

            def add(key, X, block, weight=1.0, row_weight=None):
                prof = ref()
                if X.numel() > 0:
                    members.setdefault((key, int(block)), []).append(int(prof.cur_seq))
                return acc_cls.add(prof.acc, key, X, block, weight, row_weight)
            self.acc.add = add

    def run(self, cache, seq_ids, blocks=None, weights=None, routing_only=False):
        out = super().run(cache, seq_ids, blocks=blocks, weights=weights, routing_only=routing_only)
        self.record.setdefault("seq_counts", {})[self.L] = {int(s): {int(k[1]): int(v) for k, v in c.items()}
                                                            for s, c in self.seq_counts.items()}
        return out

    def _record_routing(self, sel):
        self.record["routing"][(self.L, int(self.cur_seq))] = sel.detach().to("cpu", torch.int16).clone()

    def _gate_hook(self, module, inputs, output):
        super()._gate_hook(module, inputs, output)
        if type(self) is RecordingProfiler:
            probs = F.softmax(output, dim=1, dtype=torch.float)
            self._record_routing(torch.topk(probs, self.topk, dim=-1).indices)


class ControlledProfiler(RecordingProfiler):
    """Hessian-building Profiler of the controlled study. run() replays `order` with `blocks` instead of the
    caller's `chosen` with positional blocks, and layer L's MoE block takes its selected experts from the routing
    table `table` ({sid: LongTensor [T, k]}). mode "assert": the table must equal the natural top-k for every token
    (AssertionError otherwise) and the natural tensor is used; mode "force": the table replaces the natural
    selection. The caller (E3) must pass exactly the original `chosen`, positional blocks and unit weights."""

    def __init__(self, model, layer, record, chosen, order, blocks, table, mode="assert", **kw):
        super().__init__(model, layer, record, **kw)
        assert mode in ("assert", "force")
        self.chosen, self.order, self.blocks = [int(s) for s in chosen], [int(s) for s in order], list(blocks)
        assert sorted(self.order) == sorted(self.chosen) and len(set(self.order)) == len(self.order)
        assert len(self.blocks) == len(self.order)
        self.table, self.mode, self._ov = table, mode, None
        self.n_seq = self.n_tok = self.n_ordered_diff = 0

    def _provider(self, natural):
        sid = int(self.cur_seq)
        forced = self.table[sid].to(natural.device, natural.dtype)
        assert forced.shape == natural.shape, (sid, forced.shape, natural.shape)
        n_diff = int((forced != natural).any(-1).sum())
        self.n_seq += 1
        self.n_tok += natural.shape[0]
        self.n_ordered_diff += n_diff
        if self.mode == "assert":
            if n_diff:
                raise AssertionError(f"layer {self.L} sequence {sid}: natural routing differs from the frozen "
                                     f"original routing on {n_diff} tokens")
            self._record_routing(natural)
            return natural
        self._record_routing(forced)
        return forced

    def attach(self, routing_only=False):
        super().attach(routing_only)
        self._ov = block_override(self.model, self.L, self._provider)
        self._ov.__enter__()
        return self

    def detach(self):
        if self._ov is not None:
            self._ov.__exit__(None, None, None)
            self._ov = None
        super().detach()

    def run(self, cache, seq_ids, blocks=None, weights=None, routing_only=False):
        assert [int(s) for s in seq_ids] == self.chosen, "caller did not pass the original replay order"
        assert blocks is None, "caller passed explicit blocks"
        assert weights is None or all(w == 1.0 for w in weights), "non-unit weights"
        out = super().run(cache, self.order, blocks=self.blocks, weights=[1.0] * len(self.order),
                          routing_only=routing_only)
        self.record.setdefault("stats", {})[self.L] = self.stats()
        return out

    def stats(self):
        return dict(n_seq=self.n_seq, n_tokens=self.n_tok, n_ordered_diff=self.n_ordered_diff, mode=self.mode)


# ---------------------------------------------------------------- E3 patching
@contextmanager
def patched_e3(E3, hessian_profiler, perms=None, on_hessian=None, on_quant=None):
    """Patch e3_allocation for one quantization pass.
      hessian_profiler(model, layer, K, **kw) builds the calibration (Hessian) Profiler; the held-out
        reconstruction Profiler (collect_holdout=True) stays the plain original.
      perms: None (the solver derives act-order from diag H) or {"L.e.proj": LongTensor} passed to the solver's
        actorder_override for every projection of every expert.
      on_hessian(L, e, acc) is called before each expert is quantized; on_quant(L, e, infos, perms_used) after,
        with the solver's read-only info dicts (info['perm'] is the permutation actually applied).
    The read-only `infos` path of the solver is numerically identical to the default path."""
    orig_prof, orig_q = E3.Profiler, E3.quantize_from_acc_or_fallback

    def factory(model, layer, K=K, collect_hessian=True, collect_holdout=False, **kw):
        if collect_hessian and not collect_holdout:
            return hessian_profiler(model, layer, K, **kw)
        return orig_prof(model, layer, K=K, collect_hessian=collect_hessian, collect_holdout=collect_holdout, **kw)

    def qwrap(model, acc, L, e, bits, group_size, percdamp):
        if on_hessian is not None:
            on_hessian(L, e, acc)
        p = None if perms is None else {k: perms[f"{L}.{e}.{k}"] for k in PROJ}
        infos = {}
        Wq, fb = orig_q(model, acc, L, e, bits, group_size, percdamp, perms=p, infos=infos)
        if on_quant is not None:
            on_quant(L, e, infos, p)
        return Wq, fb

    E3.Profiler, E3.quantize_from_acc_or_fallback = factory, qwrap
    try:
        yield
    finally:
        E3.Profiler, E3.quantize_from_acc_or_fallback = orig_prof, orig_q


class PassRecorder:
    """Collects, for one quantization pass, everything the integrity checks compare across configurations:
    Hessian digests, per-block raw token counts, the natural act-order of every Hessian, the applied permutation
    of every projection, RTN fallbacks, and (through the profilers) routing and block membership."""

    def __init__(self):
        self.record = {}
        self.hessian_sha, self.block_tokens, self.natural = {}, {}, {}
        self.applied, self.overridden, self.profilers = {}, {}, {}

    def on_hessian(self, L, e, acc):
        for pj in ("gu", "down"):
            key = (L, e, pj)
            sk = f"{L}.{e}.{pj}"
            self.block_tokens[sk] = [int(x) for x in acc.raw_n[key].tolist()]
            if acc.tokens(key) > 0:
                H = acc.H_sum(key, list(range(acc.K)))
                self.hessian_sha[sk] = tensor_sha(H)
                self.natural[sk] = natural_perm(H).cpu()
                assert bool(torch.isfinite(H).all()), f"non-finite Hessian {sk}"

    def on_quant(self, L, e, infos, perms_used):
        for k in PROJ:
            if "perm" in infos.get(k, {}):
                self.applied[f"{L}.{e}.{k}"] = infos[k]["perm"].long().cpu()
        self.overridden[f"{L}.{e}"] = perms_used is not None

    def members(self):
        return {members_key(k, b): list(v) for (k, b), v in self.record.get("members", {}).items()}

    def routing(self, layer):
        return {sid: t for (L, sid), t in self.record.get("routing", {}).items() if L == layer}


# ---------------------------------------------------------------- statistics
def gap_summary(ppl):
    """ppl: {(method, order): PPL}. FC - FR gap for the five shuffled orders (sample SD, ddof 1)."""
    gaps = [ppl[("FC", s)] - ppl[("FR", s)] for s in ORDER_SEEDS]
    return dict(gaps=gaps, sd=float(np.std(gaps, ddof=1)), all_positive=all(g > 0 for g in gaps),
                gap_oo=ppl[("FC", None)] - ppl[("FR", None)])
