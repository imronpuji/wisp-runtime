"""Model-free SuffixDecoding + SpecMoEOff speculative decoding for low-VRAM MoE inference.

Grounded in:
  - SuffixDecoding (2025): "Extreme Speculative Decoding for Emerging AI Applications"
    (model-free suffix-tree / n-gram prompt+output lookup, 0 extra VRAM, ideal for coding/agents)
  - SpecMoEOff (arXiv:2508.21706) & SP-MoE (arXiv:2510.10302):
    amortizing MoE expert PCIe offloading latency across multi-token speculative verification.

Mathematically 100% lossless: greedy verification matches argmax token-for-token;
stochastic verification uses exact rejection sampling (Leviathan et al. / Chen et al.).
"""

from __future__ import annotations

import torch


class SuffixDrafter:
    """Fast O(1) incremental suffix-lookup drafter over prompt + generated tokens (0 extra VRAM)."""

    def __init__(self, max_n: int = 5, min_n: int = 2, max_draft: int = 4):
        self.max_n = max_n
        self.min_n = min_n
        self.max_draft = max_draft
        self.tokens: list[int] = []
        # Maps n-gram tuple -> most recent end index in `self.tokens`
        self._idx: dict[tuple[int, ...], int] = {}

    def reset(self, prompt_ids: list[int]):
        self.tokens = list(prompt_ids)
        self._idx.clear()
        # Index last 16K tokens of prompt (covers recent files, tool schemas, and conversation)
        n_tok = len(self.tokens)
        start = max(0, n_tok - 16384)
        toks = self.tokens
        idx = self._idx
        for n in range(self.min_n, self.max_n + 1):
            for end in range(start + n, n_tok):
                idx[tuple(toks[end - n : end])] = end

    def append(self, new_ids: list[int]):
        toks = self.tokens
        idx = self._idx
        for tid in new_ids:
            toks.append(int(tid))
            end = len(toks) - 1  # index up to previous token so we never self-match current tail
            for n in range(self.min_n, self.max_n + 1):
                if end >= n:
                    idx[tuple(toks[end - n : end])] = end

    def draft(self, cur_token: int) -> list[int]:
        """Propose up to `max_draft` continuation tokens matching the longest recent suffix."""
        toks = self.tokens
        n_tok = len(toks)
        idx = self._idx
        # Candidate tail ends with cur_token (which is not yet in self.tokens)
        for n in range(self.max_n, self.min_n - 1, -1):
            if n_tok < n - 1:
                continue
            key = tuple(toks[n_tok - (n - 1) :]) + (int(cur_token),) if n > 1 else (int(cur_token),)
            pos = idx.get(key)
            if pos is not None and pos < n_tok:
                out = toks[pos : pos + self.max_draft]
                if out:
                    return out
        return []


@torch.no_grad()
def speculative_step(
    dec,
    drafter: SuffixDrafter,
    cur_token: torch.Tensor,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 40,
) -> tuple[list[int], torch.Tensor, int, int]:
    """Execute one speculative decode step.

    Returns:
      emitted_ids: list of accepted draft tokens (0..m) + 1 verified bonus token (always >= 1 token)
      next_token:  scalar CUDA int64 tensor for the next step (bonus token)
      n_draft:     number of draft tokens proposed (0 if fell back to CUDA-graphed 1-token decode)
      n_accepted:  number of draft tokens accepted (0..n_draft)
    """
    cur_id = int(cur_token.item())
    draft_ids = drafter.draft(cur_id)
    if not draft_ids:
        logits = dec.next(cur_token)
        nxt = _sample_token(logits, temp, top_p, top_k)
        drafter.append([cur_id])
        return [cur_id], nxt, 0, 0

    pos0 = dec.kv.pos
    seq = [cur_id] + draft_ids
    seq_t = torch.tensor(seq, dtype=torch.long, device=dec.dev)
    logits_all = dec.verify_tokens(seq_t, start=pos0)  # [1 + m, vocab]

    m = len(draft_ids)
    accepted = 0
    bonus_t = None

    if temp <= 0.0:
        preds = logits_all.argmax(dim=-1).tolist()
        for j in range(m):
            if preds[j] == draft_ids[j]:
                accepted += 1
            else:
                bonus_t = torch.tensor(preds[j], dtype=torch.long, device=dec.dev)
                break
        if bonus_t is None:
            bonus_t = torch.tensor(preds[m], dtype=torch.long, device=dec.dev)
    else:
        # Exact lossless verification: accept draft token j with probability p_target(d_j)
        # (since suffix draft is deterministic Dirac delta at d_j, exact rejection sampling
        # accepts d_j with prob p_target(d_j) and on rejection resamples from p_target).
        for j in range(m):
            probs = _filtered_probs(logits_all[j : j + 1], temp, top_p, top_k)[0]
            dj = draft_ids[j]
            if torch.rand((), device=probs.device).item() < probs[dj].item():
                accepted += 1
            else:
                # Resample from normalized residual distribution (1 - delta_dj) * p
                probs[dj] = 0.0
                s = probs.sum()
                if s > 0:
                    probs = probs / s
                    bonus_t = torch.multinomial(probs, 1)[0]
                else:
                    bonus_t = torch.tensor(dj, dtype=torch.long, device=dec.dev)
                break
        if bonus_t is None:
            bonus_t = _sample_token(logits_all[m : m + 1], temp, top_p, top_k)

    # Rewind KV cache to keep exact accepted prefix (cur_id + accepted draft tokens)
    keep_pos = pos0 + 1 + accepted
    if keep_pos < dec.kv.pos:
        dec.kv.truncate(keep_pos)

    emitted = [cur_id] + draft_ids[:accepted]
    drafter.append(emitted)
    return emitted, bonus_t, m, accepted


def _filtered_probs(logits: torch.Tensor, temp: float, top_p: float, top_k: int) -> torch.Tensor:
    p = torch.softmax(logits.float() / max(temp, 1e-5), dim=-1)
    if top_k > 0 and top_k < p.shape[-1]:
        vals, idx = p.topk(top_k, dim=-1)
        out = torch.zeros_like(p)
        out.scatter_(-1, idx, vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9))
        return out
    return p


def _sample_token(logits: torch.Tensor, temp: float, top_p: float, top_k: int) -> torch.Tensor:
    if temp <= 0.0:
        return logits.argmax(-1).reshape(())
    p = torch.softmax(logits.float() / temp, dim=-1)
    top, idx = p.topk(min(top_k, p.shape[-1]), dim=-1)
    return idx.gather(-1, torch.multinomial(top / top.sum(dim=-1, keepdim=True), 1)).reshape(())
