"""Diagnose any numerical divergence between eager and CUDA-graph decode.
Checks whether low-cosine steps (like the cos=0.92 outlier in docs/results.md) are caused by
a near-tie in MoE router top-k selection flipped by bf16 rounding.

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores \\
    python scripts/diagnose_graph_outlier.py --bits 4 --vram-gb 8 --steps 48 --n-prompts 6
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("WISP_FUSED", "2")
import torch
import torch.nn.functional as F

from wisp import runner
from wisp.budget import plan_slots
from wisp.graphdec import GraphDecoder
from wisp.model import configure, nbytes_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=8)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    a = ap.parse_args()

    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    slots = plan_slots(a.vram_gb, nbytes_of(model), rt.store, cfg, 1024)["slots"]
    configure(rt, slots, "lru", "transfer", vram_cap_gb=a.vram_gb)
    prompts = runner.load_prompts("data/prompts.jsonl", tok, a.n_prompts, 128)
    dec = GraphDecoder(model, rt, tmax=128 + a.steps + 8)

    tot_agree = tot = top5 = 0
    worst = 0.0
    cosmin = 1.0
    outliers = []

    with torch.no_grad():
        for p, (_, ids) in enumerate(prompts):
            ids = ids.cuda()
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            pk, t = out.past_key_values, out.logits[:, -1].argmax(-1)
            dec.load_kv(pk, ids.shape[1])
            ag = 0
            for step in range(a.steps):
                rt.recorder = []
                ref = model(input_ids=t[:, None], past_key_values=pk, use_cache=True)
                pk = ref.past_key_values
                eager_sel = [(l, s[0].tolist()) for l, s in rt.recorder if s.shape[0] == 1]

                rt.recorder = []
                g = dec.next(t).float()
                graph_sel = [(l, s[0].tolist()) for l, s in rt.recorder if s.shape[0] == 1]
                rt.recorder = None

                r = ref.logits[:, -1].float()
                cos = F.cosine_similarity(r, g).item()
                diff = (r - g).abs().max().item()
                ag += int((r.argmax(-1) == g.argmax(-1)).item())
                top5 += int(g.argmax(-1).item() in r.topk(5, -1).indices[0].tolist())
                worst = max(worst, diff)
                cosmin = min(cosmin, cos)

                # Compare selected expert sets per layer
                n_flip_layers = 0
                first_flip = None
                for (le, se), (lg, sg) in zip(eager_sel, graph_sel, strict=True):
                    if set(se) != set(sg):
                        n_flip_layers += 1
                        if first_flip is None:
                            first_flip = (le, sorted(set(se) - set(sg)), sorted(set(sg) - set(se)))
                if cos < 0.995 or n_flip_layers > 0:
                    outliers.append((p, step, cos, diff, n_flip_layers, first_flip, r.argmax(-1).item() == g.argmax(-1).item()))
                t = r.argmax(-1)
            tot_agree += ag
            tot += a.steps
            print(f"prompt {p}: top-1 agreement {ag}/{a.steps}", flush=True)

    print(f"\ntop-1 agreement: {tot_agree / tot:.1%}   graph top-1 inside eager top-5: {top5 / tot:.1%}")
    print(f"max |logit diff|: {worst:.3f}   min cosine similarity: {cosmin:.5f}")
    flip_steps = [o for o in outliers if o[4] > 0]
    low_cos = [o for o in outliers if o[2] < 0.995]
    print(f"steps with >=1 expert-routing flip: {len(flip_steps)}/{tot}")
    print(f"steps with cos < 0.995: {len(low_cos)}/{tot}")
    if low_cos:
        low_cos_with_flip = [o for o in low_cos if o[4] > 0]
        print(f"  of cos < 0.995 steps, {len(low_cos_with_flip)}/{len(low_cos)} had an expert-routing flip!")
        for o in sorted(low_cos, key=lambda x: x[2])[:8]:
            print(f"  p={o[0]} step={o[1]:2d} cos={o[2]:.5f} maxdiff={o[3]:.3f} flip_layers={o[4]:2d} first_flip={o[5]} top1_eq={o[6]}")


if __name__ == "__main__":
    main()
