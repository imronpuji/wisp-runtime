import os

os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn as nn

from wisp.int8_linear import Int8Embedding, Int8Linear, quantize_nonexperts_int8
from wisp.model import nbytes_of


def test_int8_linear_decode_and_prefill():
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    q = Int8Linear.from_linear(lin)
    assert q.weight.dtype == torch.int8
    # 1-token decode path (fused Triton INT8 GEMV)
    x1 = torch.randn(1, 1, 256, dtype=torch.bfloat16)
    ref1 = lin(x1).float()
    got1 = q(x1).float()
    assert (got1 - ref1).abs().max() / ref1.abs().max() < 0.02
    # Multi-token prefill path
    x8 = torch.randn(1, 8, 256, dtype=torch.bfloat16)
    ref8 = lin(x8).float()
    got8 = q(x8).float()
    assert (got8 - ref8).abs().max() / ref8.abs().max() < 0.02


def test_int8_embedding_and_model_savings():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(1)
    emb = nn.Embedding(100, 64, dtype=torch.bfloat16)
    qemb = Int8Embedding.from_embedding(emb)
    ids = torch.tensor([[3, 17, 42]])
    ref = emb(ids).float()
    got = qemb(ids).float()
    assert (got - ref).abs().max() / ref.abs().max() < 0.02

    cfg = Qwen3MoeConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    for l in m.model.layers:
        l.mlp = nn.Identity()  # simulate paged experts (resident non-experts only)
    b0 = nbytes_of(m)
    quantize_nonexperts_int8(m)
    b1 = nbytes_of(m)
    assert b1 < b0 * 0.65, f"expected significant savings: {b0} -> {b1}"
    assert isinstance(m.model.embed_tokens, Int8Embedding)
    assert isinstance(m.lm_head, Int8Linear)
    assert isinstance(m.model.layers[0].self_attn.q_proj, Int8Linear)
    assert isinstance(m.model.layers[0].self_attn.qkv_proj, Int8Linear)

    # Verify fused QKV matches individual q/k/v projections and shares storage (0 extra bytes)
    at = m.model.layers[0].self_attn
    x = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    qkv = at.qkv_proj(x)
    q, k, v = qkv.split((64, 32, 32), dim=-1)
    assert torch.allclose(q, at.q_proj(x))
    assert torch.allclose(k, at.k_proj(x))
    assert torch.allclose(v, at.v_proj(x))
    assert at.q_proj.weight.untyped_storage().data_ptr() == at.qkv_proj.weight.untyped_storage().data_ptr()


def test_fold_hadamard_vo_exactness():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from wisp.int8_linear import fold_hadamard_vo
    from wisp.kv_paged import apply_bdr, make_hadamard_bdr

    torch.manual_seed(2)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    H_rot = make_hadamard_bdr(32, device="cpu", dtype=torch.bfloat16)
    x = torch.randn(1, 1, 128, dtype=torch.bfloat16)
    at = m.model.layers[0].self_attn
    v_ref = apply_bdr(at.v_proj(x).view(1, 1, 2, 32), H_rot)
    o_in = torch.randn(1, 1, 4, 32, dtype=torch.bfloat16)
    o_ref = at.o_proj(apply_bdr(o_in, H_rot).reshape(1, 1, 128))

    quantize_nonexperts_int8(m)
    fold_hadamard_vo(m, H_rot)
    v_got = at.qkv_proj(x).split((128, 64, 64), dim=-1)[2].view(1, 1, 2, 32)
    o_got = at.o_proj(o_in.reshape(1, 1, 128))
    assert (v_got.float() - v_ref.float()).abs().max() / v_ref.float().abs().max() < 0.03
    assert (o_got.float() - o_ref.float()).abs().max() / o_ref.float().abs().max() < 0.03
