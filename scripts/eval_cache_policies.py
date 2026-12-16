"""Compare cache eviction policies on a real MoE routing trace (data/trace_b{bits}.npz).
Policies:
  - lru     : standard Least Recently Used
  - wsa     : WiSP exponential-decay frequency
  - slru    : Segmented LRU (probationary 20% + protected 80%) - resists one-hit-wonder scan pollution
  - s3fifo  : S3-FIFO (SOSP'23: small 10% FIFO + main 90% FIFO with 2-bit freq + ghost queue)
  - clock   : Second-chance / Clock-2 (2-bit frequency counter, O(1) amortized)

Usage:
  python scripts/eval_cache_policies.py --trace data/trace_b4.npz --slots 250,600,1100,1800,2600
"""

import argparse
import os
import sys
from collections import OrderedDict, deque

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wisp.sim import load_trace, simulate


def sim_slru(ids, L, E, slots, prot_frac=0.8, warm_frac=0.25):
    """Segmented LRU: new keys enter probationary; second hit promotes to protected."""
    T = ids.shape[0]
    warm = int(T * warm_frac)
    max_prot = max(1, int(slots * prot_frac))
    prob = OrderedDict()  # key -> None
    prot = OrderedDict()  # key -> None
    miss = np.zeros(T, dtype=np.int64)
    for t in range(T):
        m = 0
        for l in range(L):
            keys = [l * E + int(e) for e in np.unique(ids[t, l])]
            pinned = set(keys)
            for k in keys:
                if k in prot:
                    prot.move_to_end(k)
                elif k in prob:
                    del prob[k]
                    prot[k] = None
                    if len(prot) > max_prot:
                        # demote LRU of protected to MRU of probationary
                        for dk in list(prot.keys()):
                            if dk not in pinned:
                                del prot[dk]
                                prob[dk] = None
                                break
                else:
                    m += 1
                    if len(prob) + len(prot) >= slots:
                        evicted = False
                        for ek in list(prob.keys()):
                            if ek not in pinned:
                                del prob[ek]
                                evicted = True
                                break
                        if not evicted:
                            for ek in list(prot.keys()):
                                if ek not in pinned:
                                    del prot[ek]
                                    break
                    prob[k] = None
        miss[t] = m
    mv = miss[warm:]
    total = ids.shape[2] * L
    return float(1 - mv.mean() / total), float(mv.mean())


def sim_s3fifo(ids, L, E, slots, small_frac=0.1, warm_frac=0.25):
    """S3-FIFO (SOSP'23): Small FIFO (10%) + Main FIFO (90%) + Ghost FIFO."""
    T = ids.shape[0]
    warm = int(T * warm_frac)
    max_s = max(1, int(slots * small_frac))
    max_m = max(1, slots - max_s)
    small = deque()  # keys
    main = deque()
    ghost = deque()
    ghost_set = set()
    freq = {}  # key -> 0..3
    in_small = set()
    in_main = set()
    miss = np.zeros(T, dtype=np.int64)

    def evict_main(pinned):
        n = len(main)
        for _ in range(n * 4):
            k = main.popleft()
            if k in pinned:
                main.append(k)
                continue
            if freq[k] > 0:
                freq[k] -= 1
                main.append(k)
            else:
                in_main.remove(k)
                del freq[k]
                return True
        return False

    def evict_small(pinned):
        """Evict from small until one key is actually removed from the cache (or small has no evictable keys)."""
        tried = 0
        while small and tried < len(small) + 1:
            k = small.popleft()
            if k in pinned:
                small.append(k)
                tried += 1
                continue
            in_small.remove(k)
            if freq[k] > 0:
                # promote to main; if main is full, evict from main (which frees 1 total slot!)
                if len(main) >= max_m:
                    if not evict_main(pinned):
                        # cannot evict from main, drop k instead
                        del freq[k]
                        return True
                    main.append(k)
                    in_main.add(k)
                    freq[k] = 0
                    return True
                else:
                    main.append(k)
                    in_main.add(k)
                    freq[k] = 0
                    # total occupancy unchanged; keep trying to evict one item
                    tried = 0
            else:
                del freq[k]
                ghost.append(k)
                ghost_set.add(k)
                if len(ghost) > max_m:
                    gk = ghost.popleft()
                    ghost_set.discard(gk)
                return True
        return False

    for t in range(T):
        m = 0
        for l in range(L):
            keys = [l * E + int(e) for e in np.unique(ids[t, l])]
            pinned = set(keys)
            for k in keys:
                if k in in_small or k in in_main:
                    freq[k] = min(3, freq[k] + 1)
                else:
                    m += 1
                    while len(in_small) + len(in_main) >= slots:
                        if len(small) >= max_s:
                            if not evict_small(pinned):
                                assert evict_main(pinned)
                        else:
                            if not evict_main(pinned):
                                assert evict_small(pinned)
                    if k in ghost_set:
                        ghost_set.discard(k)
                        main.append(k)
                        in_main.add(k)
                        freq[k] = 0
                    else:
                        small.append(k)
                        in_small.add(k)
                        freq[k] = 0
                    assert len(in_small) + len(in_main) <= slots
        miss[t] = m
    mv = miss[warm:]
    total = ids.shape[2] * L
    return float(1 - mv.mean() / total), float(mv.mean())


def sim_clock(ids, L, E, slots, max_freq=3, warm_frac=0.25):
    """Clock-N (second-chance with saturating counter)."""
    T = ids.shape[0]
    warm = int(T * warm_frac)
    ring = [-1] * slots
    freq = [0] * slots
    k2s = {}
    free = list(range(slots - 1, -1, -1))
    hand = 0
    miss = np.zeros(T, dtype=np.int64)
    for t in range(T):
        m = 0
        for l in range(L):
            keys = [l * E + int(e) for e in np.unique(ids[t, l])]
            pinned = set(keys)
            for k in keys:
                s = k2s.get(k)
                if s is not None:
                    if freq[s] < max_freq:
                        freq[s] += 1
                else:
                    m += 1
                    if free:
                        s = free.pop()
                    else:
                        while True:
                            ck = ring[hand]
                            if ck not in pinned:
                                if freq[hand] == 0:
                                    s = hand
                                    del k2s[ck]
                                    hand = (hand + 1) % slots
                                    break
                                freq[hand] -= 1
                            hand = (hand + 1) % slots
                    ring[s] = k
                    freq[s] = 0
                    k2s[k] = s
        miss[t] = m
    mv = miss[warm:]
    total = ids.shape[2] * L
    return float(1 - mv.mean() / total), float(mv.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--slots", default="250,600,1100,1800,2600,4000")
    a = ap.parse_args()
    ids, L, E = load_trace(a.trace)
    print(f"Trace: {a.trace}  steps={ids.shape[0]}  L={L}  E={E}  k={ids.shape[2]}\n")
    print(f"{'Slots':>6} | {'LRU':>8} | {'WSA':>8} | {'SLRU':>8} | {'S3-FIFO':>8} | {'Clock-3':>8}")
    print("-" * 62)
    for s in [int(x) for x in a.slots.split(",")]:
        lru = simulate(ids, L, E, s, "lru")["hit_rate"]
        wsa = simulate(ids, L, E, s, "wsa")["hit_rate"]
        slru, _ = sim_slru(ids, L, E, s)
        s3, _ = sim_s3fifo(ids, L, E, s)
        clk, _ = sim_clock(ids, L, E, s)
        print(f"{s:6d} | {lru:7.2%} | {wsa:7.2%} | {slru:7.2%} | {s3:7.2%} | {clk:7.2%}", flush=True)


if __name__ == "__main__":
    main()
