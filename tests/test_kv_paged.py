import os

os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F

from wisp.kv_paged import SparsePagedKV


def test_paged_kv_matches_dense_attention():
    """When all historical pages fit in top_k_pages, SparsePagedKV matches exact dense GQA attention."""
    torch.manual_seed(0)
    L, Hq, Hk, D, P = 2, 4, 2, 16, 16
    G = Hq // Hk
    kv = SparsePagedKV(L, Hk, D, max_tokens=256, page_size=P, gpu_pages=16, top_k_pages=8, sink_pages=1, recent_pages=2, device="cpu", pin=False)
    T_pre = 50  # 3 full pages + 2 tail tokens
    k_all = torch.randn(1, Hk, T_pre + 5, D, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn(1, Hk, T_pre + 5, D, dtype=torch.bfloat16) * 0.5
    kv.write_chunk(0, k_all[:, :, :T_pre], v_all[:, :, :T_pre], start_pos=0)

    scale = D**-0.5
    for step in range(5):
        pos = T_pre + step
        q = torch.randn(1, Hq, 1, D, dtype=torch.bfloat16) * 0.5
        got = kv.decode_attn(0, q, k_all[:, :, pos : pos + 1], v_all[:, :, pos : pos + 1], pos, scale)
        kk = k_all[:, :, : pos + 1].unsqueeze(2).expand(1, Hk, G, pos + 1, D).reshape(1, Hq, pos + 1, D)
        vv = v_all[:, :, : pos + 1].unsqueeze(2).expand(1, Hk, G, pos + 1, D).reshape(1, Hq, pos + 1, D)
        ref = F.scaled_dot_product_attention(q, kk, vv, scale=scale)
        err = (got.float() - ref.float()).abs().max().item()
        assert err < 2e-2, f"step {step} err={err}"


def test_quest_needle_recall_from_long_history():
    """Needle hidden in the middle of 128 pages (2,048 tokens) is recalled with 100% accuracy via Quest bounding boxes."""
    torch.manual_seed(1)
    L, Hq, Hk, D, P = 1, 4, 2, 16, 16
    kv = SparsePagedKV(
        L, Hk, D, max_tokens=4096, page_size=P, gpu_pages=16, top_k_pages=4, sink_pages=1, recent_pages=2, device="cpu", pin=False
    )
    n_pages = 128
    # Fill 128 pages of background noise
    k_bg = torch.randn(1, Hk, n_pages * P, D, dtype=torch.bfloat16) * 0.2
    v_bg = torch.zeros(1, Hk, n_pages * P, D, dtype=torch.bfloat16)

    # Plant a distinct needle key+value at page 67, token 5
    needle_page = 67
    needle_pos = needle_page * P + 5
    needle_k = torch.ones(Hk, D, dtype=torch.bfloat16) * 3.0
    needle_v = torch.arange(D, dtype=torch.bfloat16).unsqueeze(0).expand(Hk, D) * 0.1
    k_bg[0, :, needle_pos, :] = needle_k
    v_bg[0, :, needle_pos, :] = needle_v

    kv.write_chunk(0, k_bg, v_bg, start_pos=0)

    # Query aligned with the needle key
    q = torch.ones(1, Hq, 1, D, dtype=torch.bfloat16) * 3.0
    selected = kv._select_pages(0, q, n_pages)
    assert needle_page in selected, f"needle page {needle_page} missed! selected={selected}"

    # Verify decode attention actually retrieves needle_v from CPU RAM into GPU cache!
    k_new = torch.zeros(1, Hk, 1, D, dtype=torch.bfloat16)
    v_new = torch.zeros(1, Hk, 1, D, dtype=torch.bfloat16)
    out = kv.decode_attn(0, q, k_new, v_new, n_pages * P, D**-0.5)
    # Output should closely match needle_v (softmax puts ~100% weight on needle_pos!)
    err = (out[0, 0, 0].float() - needle_v[0].float()).abs().max().item()
    assert err < 2e-2, f"needle value retrieval err={err}"
    assert kv.stats["kv_misses"] > 0  # confirmed it was paged in from host RAM!

    # Second identical query should be 100% GPU KV cache hits (temporal locality!)
    m_before = kv.stats["kv_misses"]
    kv.decode_attn(0, q, k_new, v_new, n_pages * P + 1, D**-0.5)
    assert kv.stats["kv_misses"] == m_before, "expected 100% KV cache hits on repeated query!"



def test_saw_int4_foscar_needle_retrieval():
    """SAW-INT4 (Hadamard BDR) + FOSCAR Affine-Folded INT4 paged decode retrieves evicted needle at ~2x smaller KV."""
    torch.manual_seed(7)
    L, Hk, Hq, D, P = 2, 2, 8, 64, 32
    kv4 = SparsePagedKV(
        L, Hk, D, max_tokens=512, page_size=P, gpu_pages=8, top_k_pages=2, sink_pages=1, recent_pages=2,
        device="cpu", pin=False, kv_bits=4, kascade_stride=2,
    )
    kv8 = SparsePagedKV(
        L, Hk, D, max_tokens=512, page_size=P, gpu_pages=8, top_k_pages=2, sink_pages=1, recent_pages=2,
        device="cpu", pin=False, kv_bits=8,
    )
    assert kv4.page_bytes < kv8.page_bytes * 0.55

    n_pages = 10
    k_bg = torch.randn(1, Hk, n_pages * P, D, dtype=torch.bfloat16) * 0.1
    v_bg = torch.randn(1, Hk, n_pages * P, D, dtype=torch.bfloat16) * 0.1
    needle_pos = 5 * P + 7
    needle_k = torch.ones(Hk, D, dtype=torch.bfloat16) * 3.0
    needle_v = torch.linspace(-1.0, 1.0, D, dtype=torch.bfloat16).unsqueeze(0).expand(Hk, D).clone()
    k_bg[0, :, needle_pos, :] = needle_k
    v_bg[0, :, needle_pos, :] = needle_v

    kv4.write_chunk(0, k_bg, v_bg, start_pos=0)
    q = torch.ones(1, Hq, 1, D, dtype=torch.bfloat16) * 3.0
    k_new = torch.zeros(1, Hk, 1, D, dtype=torch.bfloat16)
    v_new = torch.zeros(1, Hk, 1, D, dtype=torch.bfloat16)
    out = kv4.decode_attn(0, q, k_new, v_new, n_pages * P, D**-0.5)
    cos = torch.nn.functional.cosine_similarity(out[0, 0, 0].float(), needle_v[0].float(), dim=0).item()
    assert cos > 0.98, f"SAW-INT4 needle retrieval cos={cos}"
