#!/usr/bin/env python3
"""Generate tiny committed GGUF fixtures for moss-tts.cpp unit tests.

Each subcommand writes one fixture into tests/fixtures/. The fixtures are
small (KB) and deterministic (fixed seed) so unit tests can assert exact
ggml-vs-numpy parity without the real 7 GB checkpoint.
"""
import argparse, numpy as np, gguf

def w_tiny(path):
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("moss.sample_rate", 24000)
    g.add_string("moss.kind", "tiny")
    a = np.arange(12, dtype=np.float32).reshape(3, 4)  # ne[0]=4, ne[1]=3
    g.add_tensor("probe", a)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_patchify(path):
    rng = np.random.default_rng(0)
    D, T, p = 3, 8, 2
    x = rng.standard_normal((D, T)).astype(np.float32)          # channel-first
    # reference down: (D,T)->(D,T/p,p)->(D,p,T/p)->(D*p,T/p)
    down = x.reshape(D, T // p, p).transpose(0, 2, 1).reshape(D * p, T // p)
    # reference up (inverse): (D*p,L)->(D,p,L)->(D,L,p)->(D,L*p)
    up = down.reshape(D, p, T // p).transpose(0, 2, 1).reshape(D, T)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("p", p); g.add_uint32("D", D); g.add_uint32("T", T)
    # gguf/ggml reverses numpy axis order, so a row-major (rows, cols) numpy
    # array lands as ggml ne[0]=cols, ne[1]=rows. Storing the channel-first
    # arrays directly therefore yields the desired ggml convention
    # ne[0]=time (fastest), ne[1]=channel.
    g.add_tensor("x",    np.ascontiguousarray(x))        # ggml ne[0]=T,   ne[1]=D
    g.add_tensor("down", np.ascontiguousarray(down))     # ggml ne[0]=T/p, ne[1]=D*p
    g.add_tensor("up",   np.ascontiguousarray(up))       # ggml ne[0]=T,   ne[1]=D
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_lngelu(path):
    from scipy.special import erf
    rng = np.random.default_rng(1); D, T = 5, 4
    x = rng.standard_normal((T, D)).astype(np.float32)
    w = rng.standard_normal(D).astype(np.float32); b = rng.standard_normal(D).astype(np.float32)
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    ln = ((x - mu) / np.sqrt(var + 1e-5)) * w + b
    gel = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("D", D); g.add_uint32("T", T)
    g.add_tensor("x", x); g.add_tensor("w", w); g.add_tensor("b", b)
    g.add_tensor("ln", ln.astype(np.float32)); g.add_tensor("gelu", gel.astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_rope(path):
    rng = np.random.default_rng(2); hd, T, H = 8, 5, 2   # head_dim, time, heads
    x = rng.standard_normal((H, T, hd)).astype(np.float32)
    base = 10000.0
    inv = base ** (-(np.arange(0, hd, 2) / hd))           # (hd/2,)
    pos = np.arange(T)[:, None] * inv[None, :]            # (T, hd/2)
    cos = np.cos(pos); sin = np.sin(pos)
    out = np.empty_like(x)
    for h in range(H):
        xe = x[h, :, 0::2]; xo = x[h, :, 1::2]            # interleaved pairs
        out[h, :, 0::2] = xe * cos - xo * sin
        out[h, :, 1::2] = xe * sin + xo * cos
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("hd", hd); g.add_uint32("T", T); g.add_uint32("H", H)
    g.add_tensor("x",   np.ascontiguousarray(x))          # numpy (H,T,hd) -> ggml ne0=hd,ne1=T,ne2=H
    g.add_tensor("out", np.ascontiguousarray(out))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def _rope_interleaved_np(x, base):
    # x: (T, n_head, head_dim). Interleaved (GPT-J / "normal") RoPE pairing
    # head-dim pairs (2i, 2i+1) — the SAME convention as w_rope above.
    T, NH, hd = x.shape
    inv = base ** (-(np.arange(0, hd, 2) / hd))           # (hd/2,)
    posa = np.arange(T)[:, None] * inv[None, :]           # (T, hd/2)
    cos = np.cos(posa)[:, None, :]; sin = np.sin(posa)[:, None, :]
    out = np.empty_like(x)
    xe = x[..., 0::2]; xo = x[..., 1::2]
    out[..., 0::2] = xe * cos - xo * sin
    out[..., 1::2] = xe * sin + xo * cos
    return out

def _gelu_new_np(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def _layernorm_np(z, w, b, eps):
    mu = z.mean(-1, keepdims=True); var = z.var(-1, keepdims=True)
    return ((z - mu) / np.sqrt(var + eps)) * w + b

def _gpt2_block_np(x, lw, hp):
    """One GPT-2 + interleaved-RoPE block over a full causal sequence x (T, H).

    lw: dict of ggml-orientation weights (cattn [3H,H], cproj [H,H], cfc [FF,H],
    mlp_cproj [H,FF]) + ln/biases. hp: dict(H,NH,HD,FF,base,eps). Returns (T, H).
    w_gpt2_block now computes its y_ref by calling THIS helper, so the
    validated-layer reference and the backbone reference share one source of
    truth by construction (no manual sync). The backbone stacks it over both
    layers and the whole sequence so prefill/decode parity is checked against
    the exact layer the C++ builds on.
    """
    H, NH, HD = hp["H"], hp["NH"], hp["HD"]
    base, eps = hp["base"], hp["eps"]
    T = x.shape[0]
    ln1 = _layernorm_np(x, lw["ln1_w"], lw["ln1_b"], eps)          # (T, H)
    qkv = ln1 @ lw["cattn_w"].T + lw["cattn_b"]                    # (T, 3H)
    q, k, v = qkv[:, :H], qkv[:, H:2 * H], qkv[:, 2 * H:]
    q = q.reshape(T, NH, HD); k = k.reshape(T, NH, HD); v = v.reshape(T, NH, HD)
    q = _rope_interleaved_np(q, base); k = _rope_interleaved_np(k, base)
    scale = 1.0 / np.sqrt(HD)
    out_heads = np.empty((T, NH, HD), dtype=np.float64)
    for h in range(NH):
        scores = (q[:, h, :] @ k[:, h, :].T) * scale              # (T_q, T_k)
        mask = np.triu(np.ones((T, T)), 1).astype(bool)           # keys > query masked
        scores = np.where(mask, -np.inf, scores)
        scores = scores - scores.max(-1, keepdims=True)
        e = np.exp(scores); attn = e / e.sum(-1, keepdims=True)
        out_heads[:, h, :] = attn @ v[:, h, :]
    concat = out_heads.reshape(T, H)
    attn_out = concat @ lw["cproj_w"].T + lw["cproj_b"]
    h_res = x + attn_out
    ln2 = _layernorm_np(h_res, lw["ln2_w"], lw["ln2_b"], eps)
    mlp_pre = ln2 @ lw["cfc_w"].T + lw["cfc_b"]
    if hp.get("act") == "silu":
        mlp_act = mlp_pre / (1.0 + np.exp(-mlp_pre))               # silu (v1.5 local)
    else:
        mlp_act = _gelu_new_np(mlp_pre)                            # gelu_new (default)
    mlp = mlp_act @ lw["mlp_cproj_w"].T + lw["mlp_cproj_b"]
    return (h_res + mlp).astype(np.float32)

def w_gpt2_block(path):
    """Tiny GPT-2 + interleaved-RoPE transformer block reference.

    H=8, n_head=2, head_dim=4, d_ff=16, T=3, rope_base=10000. All weights are
    stored in ggml orientation: a matmul weight mapping [in]->[out] is written
    as numpy [out, in] (gguf reverses axes to ggml ne0=in, ne1=out).
    """
    rng = np.random.default_rng(42)
    H, NH, HD, FF, T, base, eps = 8, 2, 4, 16, 3, 10000.0, 1e-5
    def R(a): return np.round(a, 4).astype(np.float32)
    def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def Vn(n):   return R(rng.standard_normal(n) * 0.5 + 1)
    def Bn(n):   return R(rng.standard_normal(n) * 0.1)

    x = R(rng.standard_normal((T, H)))                    # numpy (T,H) -> ggml ne0=H, ne1=T
    ln1_w, ln1_b = Vn(H), Bn(H)
    cattn_w, cattn_b = W(3 * H, H), Bn(3 * H)             # H -> 3H
    cproj_w, cproj_b = W(H, H), Bn(H)                     # H -> H
    ln2_w, ln2_b = Vn(H), Bn(H)
    cfc_w, cfc_b = W(FF, H), Bn(FF)                       # H -> FF
    mlp_cproj_w, mlp_cproj_b = W(H, FF), Bn(H)            # FF -> H

    # y_ref is computed via the shared single-layer, T-causal _gpt2_block_np
    # helper (the SAME helper the nano_backbone fixture stacks) so the layer-test
    # and backbone-test references can never silently desync.
    lw = dict(ln1_w=ln1_w, ln1_b=ln1_b, cattn_w=cattn_w, cattn_b=cattn_b,
              cproj_w=cproj_w, cproj_b=cproj_b, ln2_w=ln2_w, ln2_b=ln2_b,
              cfc_w=cfc_w, cfc_b=cfc_b, mlp_cproj_w=mlp_cproj_w, mlp_cproj_b=mlp_cproj_b)
    hp = dict(H=H, NH=NH, HD=HD, FF=FF, base=base, eps=eps)
    y = _gpt2_block_np(x, lw, hp)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("H", H); g.add_uint32("n_head", NH); g.add_uint32("head_dim", HD)
    g.add_uint32("d_ff", FF); g.add_uint32("T", T); g.add_float32("rope_base", base)
    g.add_tensor("x", np.ascontiguousarray(x))            # ggml ne0=H, ne1=T
    g.add_tensor("ln1_w", ln1_w); g.add_tensor("ln1_b", ln1_b)
    g.add_tensor("cattn_w", cattn_w); g.add_tensor("cattn_b", cattn_b)
    g.add_tensor("cproj_w", cproj_w); g.add_tensor("cproj_b", cproj_b)
    g.add_tensor("ln2_w", ln2_w); g.add_tensor("ln2_b", ln2_b)
    g.add_tensor("cfc_w", cfc_w); g.add_tensor("cfc_b", cfc_b)
    g.add_tensor("mlp_cproj_w", mlp_cproj_w); g.add_tensor("mlp_cproj_b", mlp_cproj_b)
    g.add_tensor("y_ref", R(y))                           # ggml ne0=H, ne1=T
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_gpt2_block_silu(path):
    """Same tiny GPT-2 block as w_gpt2_block but with a silu MLP activation.

    Exercises the v1.5-local silu path of gpt2_layer_forward (GPT2_SILU). Only
    the MLP nonlinearity differs; weights/inputs are identically seeded so the
    two fixtures isolate exactly the activation switch.
    """
    rng = np.random.default_rng(42)
    H, NH, HD, FF, T, base, eps = 8, 2, 4, 16, 3, 10000.0, 1e-5
    def R(a): return np.round(a, 4).astype(np.float32)
    def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def Vn(n):   return R(rng.standard_normal(n) * 0.5 + 1)
    def Bn(n):   return R(rng.standard_normal(n) * 0.1)

    x = R(rng.standard_normal((T, H)))                    # numpy (T,H) -> ggml ne0=H, ne1=T
    ln1_w, ln1_b = Vn(H), Bn(H)
    cattn_w, cattn_b = W(3 * H, H), Bn(3 * H)             # H -> 3H
    cproj_w, cproj_b = W(H, H), Bn(H)                     # H -> H
    ln2_w, ln2_b = Vn(H), Bn(H)
    cfc_w, cfc_b = W(FF, H), Bn(FF)                       # H -> FF
    mlp_cproj_w, mlp_cproj_b = W(H, FF), Bn(H)            # FF -> H

    lw = dict(ln1_w=ln1_w, ln1_b=ln1_b, cattn_w=cattn_w, cattn_b=cattn_b,
              cproj_w=cproj_w, cproj_b=cproj_b, ln2_w=ln2_w, ln2_b=ln2_b,
              cfc_w=cfc_w, cfc_b=cfc_b, mlp_cproj_w=mlp_cproj_w, mlp_cproj_b=mlp_cproj_b)
    hp = dict(H=H, NH=NH, HD=HD, FF=FF, base=base, eps=eps, act="silu")
    y = _gpt2_block_np(x, lw, hp)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("H", H); g.add_uint32("n_head", NH); g.add_uint32("head_dim", HD)
    g.add_uint32("d_ff", FF); g.add_uint32("T", T); g.add_float32("rope_base", base)
    g.add_tensor("x", np.ascontiguousarray(x))            # ggml ne0=H, ne1=T
    g.add_tensor("ln1_w", ln1_w); g.add_tensor("ln1_b", ln1_b)
    g.add_tensor("cattn_w", cattn_w); g.add_tensor("cattn_b", cattn_b)
    g.add_tensor("cproj_w", cproj_w); g.add_tensor("cproj_b", cproj_b)
    g.add_tensor("ln2_w", ln2_w); g.add_tensor("ln2_b", ln2_b)
    g.add_tensor("cfc_w", cfc_w); g.add_tensor("cfc_b", cfc_b)
    g.add_tensor("mlp_cproj_w", mlp_cproj_w); g.add_tensor("mlp_cproj_b", mlp_cproj_b)
    g.add_tensor("y_ref", R(y))                           # ggml ne0=H, ne1=T
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_nano_backbone(path):
    """Tiny 2-layer GPT-2 global backbone under the REAL gpt2.* names (ground truth).

    H=8, n_head=2, head_dim=4, d_ff=16, rope_base=10000, ln_eps=1e-5. Two layers
    stacked over time, then final LayerNorm (gpt2.output_norm.{weight,bias}).
    Writes input `embeds` (S=3, H) and `next_embed` (H), plus references:
      prefill_h_ref = final-LN( 2-layer causal forward over rows 0..2 )[row 2]
      decode_h_ref  = final-LN( 2-layer causal forward over rows 0..3 )[row 3]
    Because the block is causal, decode_one over the persistent KV cache (rows
    0..2 from prefill + row 3) must reproduce decode_h_ref — validating the cache.
    """
    rng = np.random.default_rng(440)
    H, NH, HD, FF, NL, S = 8, 2, 4, 16, 2, 3
    base, eps = 10000.0, 1e-5
    hp = dict(H=H, NH=NH, HD=HD, FF=FF, base=base, eps=eps)
    def R(a):  return np.round(a, 4).astype(np.float32)
    def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def Vn(n):   return R(rng.standard_normal(n) * 0.5 + 1)
    def Bn(n):   return R(rng.standard_normal(n) * 0.1)

    embeds     = R(rng.standard_normal((S, H)))           # numpy (S,H) -> ggml ne0=H, ne1=S
    next_embed = R(rng.standard_normal(H))                # position S (= 3)
    on_w, on_b = Vn(H), Bn(H)                             # final output_norm (LayerNorm)

    layers = []
    for _ in range(NL):
        layers.append(dict(
            ln1_w=Vn(H), ln1_b=Bn(H),
            cattn_w=W(3 * H, H), cattn_b=Bn(3 * H),       # H -> 3H
            cproj_w=W(H, H),     cproj_b=Bn(H),           # H -> H
            ln2_w=Vn(H), ln2_b=Bn(H),
            cfc_w=W(FF, H),      cfc_b=Bn(FF),            # H -> FF
            mlp_cproj_w=W(H, FF), mlp_cproj_b=Bn(H)))     # FF -> H

    def stack(seq):                                       # (T, H) -> (T, H) over both layers
        h = seq.copy()
        for lw in layers:
            h = _gpt2_block_np(h, lw, hp)
        return h

    # Prefill: full causal forward over rows 0..S-1; take last row + final LN.
    hp_full = stack(embeds)                               # (S, H)
    prefill_h_ref = R(_layernorm_np(hp_full[S - 1], on_w, on_b, eps))

    # Decode: append next_embed (position S) and re-run causal forward over all
    # S+1 rows; take the new last row + final LN. The C++ decode reaches this via
    # the persistent KV cache (rows 0..S-1) + this one new row.
    seq4 = np.concatenate([embeds, next_embed[None, :]], axis=0)   # (S+1, H)
    hd_full = stack(seq4)                                 # (S+1, H)
    decode_h_ref = R(_layernorm_np(hd_full[S], on_w, on_b, eps))

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("gpt2.hidden", H);   g.add_uint32("gpt2.n_head", NH)
    g.add_uint32("gpt2.head_dim", HD); g.add_uint32("gpt2.d_ff", FF)
    g.add_uint32("gpt2.n_layers", NL)
    g.add_float32("gpt2.rope_base", base); g.add_float32("gpt2.ln_eps", eps)
    for li, lw in enumerate(layers):
        b = f"gpt2.blk.{li}."
        g.add_tensor(b + "ln1.weight",       lw["ln1_w"]); g.add_tensor(b + "ln1.bias", lw["ln1_b"])
        g.add_tensor(b + "cattn.weight",     lw["cattn_w"]); g.add_tensor(b + "cattn.bias", lw["cattn_b"])
        g.add_tensor(b + "cproj.weight",     lw["cproj_w"]); g.add_tensor(b + "cproj.bias", lw["cproj_b"])
        g.add_tensor(b + "ln2.weight",       lw["ln2_w"]); g.add_tensor(b + "ln2.bias", lw["ln2_b"])
        g.add_tensor(b + "cfc.weight",       lw["cfc_w"]); g.add_tensor(b + "cfc.bias", lw["cfc_b"])
        g.add_tensor(b + "mlp_cproj.weight", lw["mlp_cproj_w"]); g.add_tensor(b + "mlp_cproj.bias", lw["mlp_cproj_b"])
    g.add_tensor("gpt2.output_norm.weight", on_w)
    g.add_tensor("gpt2.output_norm.bias",   on_b)
    g.add_tensor("embeds", np.ascontiguousarray(embeds))          # ggml ne0=H, ne1=S
    g.add_tensor("next_embed", np.ascontiguousarray(next_embed))  # ggml ne0=H
    g.add_tensor("prefill_h_ref", prefill_h_ref)                  # ggml ne0=H
    g.add_tensor("decode_h_ref", decode_h_ref)                    # ggml ne0=H
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_nano_local(path):
    """Tiny 1-layer GPT-2 depth (local) transformer under the REAL gptl.* names.

    H=8, n_head=2, head_dim=4, d_ff=16, rope_base=10000, ln_eps=1e-5. One GPT-2
    layer under gptl.blk.0.* + final LayerNorm (gptl.output_norm.{weight,bias}).
    Writes input `in` ([H, D=3]) — D depth positions at RoPE positions 0,1,2
    forming ONE growing causal sequence — and reference `out_ref` ([H, D]):
      out_ref[d] = final-LN( 1-layer causal forward over rows 0..D-1 )[row d]
    Because the block is causal, NanoLocal.step(d) over the per-frame KV cache
    (depths 0..d-1 + depth d) must reproduce out_ref[d] — validating that the
    per-frame depth cache accumulates a growing causal sequence within a frame.
    """
    rng = np.random.default_rng(540)
    H, NH, HD, FF, D = 8, 2, 4, 16, 3
    base, eps = 10000.0, 1e-5
    hp = dict(H=H, NH=NH, HD=HD, FF=FF, base=base, eps=eps)
    def R(a):  return np.round(a, 4).astype(np.float32)
    def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def Vn(n):   return R(rng.standard_normal(n) * 0.5 + 1)
    def Bn(n):   return R(rng.standard_normal(n) * 0.1)

    in_seq = R(rng.standard_normal((D, H)))               # numpy (D,H) -> ggml ne0=H, ne1=D
    on_w, on_b = Vn(H), Bn(H)                             # final output_norm (LayerNorm)

    lw = dict(
        ln1_w=Vn(H), ln1_b=Bn(H),
        cattn_w=W(3 * H, H), cattn_b=Bn(3 * H),           # H -> 3H
        cproj_w=W(H, H),     cproj_b=Bn(H),               # H -> H
        ln2_w=Vn(H), ln2_b=Bn(H),
        cfc_w=W(FF, H),      cfc_b=Bn(FF),                # H -> FF
        mlp_cproj_w=W(H, FF), mlp_cproj_b=Bn(H))          # FF -> H

    # Full D-length causal forward through the single layer, then final LN per
    # row. Row d is the depth-d output the per-frame cache must reproduce.
    h_full = _gpt2_block_np(in_seq, lw, hp)               # (D, H)
    out_ref = R(_layernorm_np(h_full, on_w, on_b, eps))   # (D, H)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("gptl.hidden", H);   g.add_uint32("gptl.n_head", NH)
    g.add_uint32("gptl.head_dim", HD); g.add_uint32("gptl.d_ff", FF)
    g.add_uint32("gptl.n_layers", 1)
    g.add_float32("gptl.rope_base", base); g.add_float32("gptl.ln_eps", eps)
    b = "gptl.blk.0."
    g.add_tensor(b + "ln1.weight",       lw["ln1_w"]); g.add_tensor(b + "ln1.bias", lw["ln1_b"])
    g.add_tensor(b + "cattn.weight",     lw["cattn_w"]); g.add_tensor(b + "cattn.bias", lw["cattn_b"])
    g.add_tensor(b + "cproj.weight",     lw["cproj_w"]); g.add_tensor(b + "cproj.bias", lw["cproj_b"])
    g.add_tensor(b + "ln2.weight",       lw["ln2_w"]); g.add_tensor(b + "ln2.bias", lw["ln2_b"])
    g.add_tensor(b + "cfc.weight",       lw["cfc_w"]); g.add_tensor(b + "cfc.bias", lw["cfc_b"])
    g.add_tensor(b + "mlp_cproj.weight", lw["mlp_cproj_w"]); g.add_tensor(b + "mlp_cproj.bias", lw["mlp_cproj_b"])
    g.add_tensor("gptl.output_norm.weight", on_w)
    g.add_tensor("gptl.output_norm.bias",   on_b)
    g.add_tensor("in",      np.ascontiguousarray(in_seq))   # ggml ne0=H, ne1=D
    g.add_tensor("out_ref", np.ascontiguousarray(out_ref))  # ggml ne0=H, ne1=D
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_local_v15(path):
    """Tiny synthetic v1.5 (GPT-J local) engine fixture (offline CI gate).

    Exercises the three merged v1.5 sub-paths numerically without the 7 GB
    checkpoint:
      * LocalTransformer gptj step (silu GPT-2 block + final LayerNorm w/ bias),
      * LocalAdapters bare-heads mode (identity to_local, direct tied audio heads
        with NO pad mask, binary local_text_head),
      * LocalEmbeddings.embed_sum out-of-range audio pad-code masking.

    Small dims: H=16 hidden, NH=2 heads, HD=8 head_dim, FF=32 d_ff, NVQ=3 audio
    channels, AV=5 audio vocab, TEXT=7 text embed rows. audio_pad_code == AV, one
    past the last valid audio row (0..AV-1), so a pad code lands out of range and
    must contribute zero to the embed sum.

    Weight orientation follows the file convention (== w_nano_local): a Linear
    [out,in] is stored as numpy (out,in); gguf reverses axes to ggml ne0=in,
    ne1=out. Head/embed tables [rows,H] store numpy (rows,H) -> ggml ne0=H,
    ne1=rows, so ggml_mul_mat(head, x) yields (rows,1) = head_np @ x. The
    reference local_out feeds a single depth-0 token through the SAME
    _gpt2_block_np helper (act="silu", T=1, RoPE pos 0 == identity) the gpt2
    layer test already trusts, then the final LayerNorm.
    """
    rng = np.random.default_rng(1505)
    H, NH, HD, FF, NVQ, AV, TEXT = 16, 2, 8, 32, 3, 5, 7
    base, eps = 1e6, 1e-6
    hp = dict(H=H, NH=NH, HD=HD, FF=FF, base=base, eps=eps, act="silu")
    def R(a):  return np.round(np.asarray(a, np.float32), 4).astype(np.float32)
    def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def Vn(n):   return R(rng.standard_normal(n) * 0.5 + 1)
    def Bn(n):   return R(rng.standard_normal(n) * 0.1)

    # --- GPT-J local block (1 layer) + final LayerNorm ---
    lw = dict(
        ln1_w=Vn(H), ln1_b=Bn(H),
        cattn_w=W(3 * H, H), cattn_b=Bn(3 * H),           # H -> 3H
        cproj_w=W(H, H),     cproj_b=Bn(H),               # H -> H
        ln2_w=Vn(H), ln2_b=Bn(H),
        cfc_w=W(FF, H),      cfc_b=Bn(FF),                # H -> FF
        mlp_cproj_w=W(H, FF), mlp_cproj_b=Bn(H))          # FF -> H
    on_w, on_b = Vn(H), Bn(H)                             # final output_norm (LayerNorm)

    # --- bare tied heads + embed tables ---
    lm_heads = [W(AV, H) for _ in range(NVQ)]             # audio channels 1..NVQ, (AV,H)
    local_text_head = W(2, H)                             # binary decision head, (2,H)
    embed_text  = W(TEXT, H)                              # lc.embed.0, (TEXT,H)
    embed_audio = [W(AV, H) for _ in range(NVQ)]          # lc.embed.1..NVQ, (AV,H)

    # --- numpy reference: depth-0 single-token forward ---
    x0 = R(rng.standard_normal(H))                        # depth-0 input hidden [H]
    hblk = _gpt2_block_np(x0[None, :], lw, hp)            # (1, H); RoPE pos 0 == identity
    local_out = R(_layernorm_np(hblk[0], on_w, on_b, eps))            # [H]
    audio_logits = [R(lm_heads[c] @ local_out) for c in range(NVQ)]   # each [AV]
    text_logits = R(local_text_head @ local_out)                      # [2]

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    # local (GPT-J) metadata
    g.add_string("local.arch", "gptj")
    g.add_uint32("local.hidden", H);     g.add_uint32("local.n_head", NH)
    g.add_uint32("local.head_dim", HD);  g.add_uint32("local.d_ff", FF)
    g.add_uint32("local.n_layers", 1)
    g.add_float32("local.rope_base", base); g.add_float32("local.ln_eps", eps)
    g.add_string("local.activation", "silu")
    # lc.* head/embed metadata
    g.add_uint32("lc.bare_heads", 1)
    g.add_uint32("lc.n_vq", NVQ)
    g.add_uint32("lc.audio_vocab", AV)
    g.add_uint32("lc.audio_pad_code", AV)                 # == AV -> out of range (rows 0..AV-1)
    g.add_uint32("lc.local_text_head_mode", 1)
    g.add_uint32("lc.stereo", 1)
    # local block tensors
    b = "local.blk.0."
    g.add_tensor(b + "ln1.weight",       lw["ln1_w"]); g.add_tensor(b + "ln1.bias", lw["ln1_b"])
    g.add_tensor(b + "cattn.weight",     lw["cattn_w"]); g.add_tensor(b + "cattn.bias", lw["cattn_b"])
    g.add_tensor(b + "cproj.weight",     lw["cproj_w"]); g.add_tensor(b + "cproj.bias", lw["cproj_b"])
    g.add_tensor(b + "ln2.weight",       lw["ln2_w"]); g.add_tensor(b + "ln2.bias", lw["ln2_b"])
    g.add_tensor(b + "cfc.weight",       lw["cfc_w"]); g.add_tensor(b + "cfc.bias", lw["cfc_b"])
    g.add_tensor(b + "mlp_cproj.weight", lw["mlp_cproj_w"]); g.add_tensor(b + "mlp_cproj.bias", lw["mlp_cproj_b"])
    g.add_tensor("local.output_norm.weight", on_w)
    g.add_tensor("local.output_norm.bias",   on_b)
    # bare tied heads
    for c in range(NVQ):
        g.add_tensor(f"lc.lm_head.{c + 1}.weight", lm_heads[c])   # ggml ne0=H, ne1=AV
    g.add_tensor("lc.local_text_head.weight", local_text_head)    # ggml ne0=H, ne1=2
    # embed tables (channel 0 = text, 1..NVQ = audio)
    g.add_tensor("lc.embed.0.weight", embed_text)                # ggml ne0=H, ne1=TEXT
    for c in range(NVQ):
        g.add_tensor(f"lc.embed.{c + 1}.weight", embed_audio[c]) # ggml ne0=H, ne1=AV
    # references
    g.add_tensor("ref.x0",        x0)                            # [H]
    g.add_tensor("ref.local_out", local_out)                    # [H]
    g.add_tensor("ref.local_text_logits", text_logits)          # [2]
    for c in range(NVQ):
        g.add_tensor(f"ref.audio_logits.{c + 1}", audio_logits[c])  # [AV]
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_transformer(path):
    from scipy.special import erf
    rng = np.random.default_rng(3)
    D, H, L, F, T = 8, 2, 2, 16, 4; hd = D // H; base = 10000.0
    def lin(o, i): return rng.standard_normal((o, i)).astype(np.float32) * 0.1
    x = rng.standard_normal((T, D)).astype(np.float32)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("D", D); g.add_uint32("H", H); g.add_uint32("L", L); g.add_uint32("F", F); g.add_uint32("T", T)
    g.add_tensor("x", x)
    inv = base ** (-(np.arange(0, hd, 2) / hd)); posm = np.arange(T)[:, None] * inv[None, :]
    cos = np.cos(posm); sin = np.sin(posm)
    def rope(v):  # v: (T, hd)
        o = np.empty_like(v); ve = v[:, 0::2]; vo = v[:, 1::2]
        o[:, 0::2] = ve * cos - vo * sin; o[:, 1::2] = ve * sin + vo * cos; return o
    h = x.copy()
    for l in range(L):
        n1w = rng.standard_normal(D).astype(np.float32); n1b = rng.standard_normal(D).astype(np.float32)
        n2w = rng.standard_normal(D).astype(np.float32); n2b = rng.standard_normal(D).astype(np.float32)
        qkv = lin(3 * D, D); ow = lin(D, D); l1 = lin(F, D); l2 = lin(D, F)
        ls1 = (rng.standard_normal(D).astype(np.float32) * 1.0); ls2 = (rng.standard_normal(D).astype(np.float32) * 1.0)
        for nm, t in [(f"l{l}.n1w", n1w),(f"l{l}.n1b", n1b),(f"l{l}.n2w", n2w),(f"l{l}.n2b", n2b),
                      (f"l{l}.qkv", qkv),(f"l{l}.ow", ow),(f"l{l}.l1", l1),(f"l{l}.l2", l2),
                      (f"l{l}.ls1", ls1),(f"l{l}.ls2", ls2)]:
            g.add_tensor(nm, t)
        mu = h.mean(-1, keepdims=True); var = h.var(-1, keepdims=True)
        hn = ((h - mu) / np.sqrt(var + 1e-5)) * n1w + n1b
        qkvp = hn @ qkv.T
        q, k, v = qkvp[:, :D], qkvp[:, D:2*D], qkvp[:, 2*D:]
        ao = np.zeros((T, D), np.float32)
        for hh in range(H):
            qh = rope(q[:, hh*hd:(hh+1)*hd]); kh = rope(k[:, hh*hd:(hh+1)*hd]); vh = v[:, hh*hd:(hh+1)*hd]
            sc = (qh @ kh.T) / np.sqrt(hd)
            mask = np.triu(np.full((T, T), -np.inf, np.float32), 1); sc = sc + mask
            sc = sc - sc.max(-1, keepdims=True); pmx = np.exp(sc); pmx /= pmx.sum(-1, keepdims=True)
            ao[:, hh*hd:(hh+1)*hd] = pmx @ vh
        h = h + (ao @ ow.T) * ls1
        mu = h.mean(-1, keepdims=True); var = h.var(-1, keepdims=True)
        hn = ((h - mu) / np.sqrt(var + 1e-5)) * n2w + n2b
        pre = hn @ l1.T
        ff = (0.5 * pre * (1 + erf(pre / np.sqrt(2)))) @ l2.T
        h = h + ff * ls2
    g.add_tensor("out", h.astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_transformer_masked(path):
    """Same tower as w_transformer but with a SLIDING-WINDOW causal mask.

    T=6, context=3: query t attends to keys j with 0 <= t-j < 3 (i.e. j in
    [t-2 .. t]). This exercises the ggml_soft_max_ext masked branch of
    run_transformer (the nullptr/diag_mask_inf branch is full-causal only).
    """
    from scipy.special import erf
    rng = np.random.default_rng(3)
    D, H, L, F, T = 8, 2, 2, 16, 6; hd = D // H; base = 10000.0
    context = 3
    def lin(o, i): return rng.standard_normal((o, i)).astype(np.float32) * 0.1
    x = rng.standard_normal((T, D)).astype(np.float32)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("D", D); g.add_uint32("H", H); g.add_uint32("L", L)
    g.add_uint32("F", F); g.add_uint32("T", T); g.add_uint32("context", context)
    g.add_tensor("x", x)
    inv = base ** (-(np.arange(0, hd, 2) / hd)); posm = np.arange(T)[:, None] * inv[None, :]
    cos = np.cos(posm); sin = np.sin(posm)
    def rope(v):  # v: (T, hd)
        o = np.empty_like(v); ve = v[:, 0::2]; vo = v[:, 1::2]
        o[:, 0::2] = ve * cos - vo * sin; o[:, 1::2] = ve * sin + vo * cos; return o
    # sliding-window causal additive mask: allowed iff 0 <= i-j < context.
    smask = np.full((T, T), -np.inf, np.float32)
    for i in range(T):
        for j in range(T):
            if 0 <= i - j < context:
                smask[i, j] = 0.0
    h = x.copy()
    for l in range(L):
        n1w = rng.standard_normal(D).astype(np.float32); n1b = rng.standard_normal(D).astype(np.float32)
        n2w = rng.standard_normal(D).astype(np.float32); n2b = rng.standard_normal(D).astype(np.float32)
        qkv = lin(3 * D, D); ow = lin(D, D); l1 = lin(F, D); l2 = lin(D, F)
        ls1 = (rng.standard_normal(D).astype(np.float32) * 1.0); ls2 = (rng.standard_normal(D).astype(np.float32) * 1.0)
        for nm, t in [(f"l{l}.n1w", n1w),(f"l{l}.n1b", n1b),(f"l{l}.n2w", n2w),(f"l{l}.n2b", n2b),
                      (f"l{l}.qkv", qkv),(f"l{l}.ow", ow),(f"l{l}.l1", l1),(f"l{l}.l2", l2),
                      (f"l{l}.ls1", ls1),(f"l{l}.ls2", ls2)]:
            g.add_tensor(nm, t)
        mu = h.mean(-1, keepdims=True); var = h.var(-1, keepdims=True)
        hn = ((h - mu) / np.sqrt(var + 1e-5)) * n1w + n1b
        qkvp = hn @ qkv.T
        q, k, v = qkvp[:, :D], qkvp[:, D:2*D], qkvp[:, 2*D:]
        ao = np.zeros((T, D), np.float32)
        for hh in range(H):
            qh = rope(q[:, hh*hd:(hh+1)*hd]); kh = rope(k[:, hh*hd:(hh+1)*hd]); vh = v[:, hh*hd:(hh+1)*hd]
            sc = (qh @ kh.T) / np.sqrt(hd)
            sc = sc + smask
            sc = sc - sc.max(-1, keepdims=True); pmx = np.exp(sc); pmx /= pmx.sum(-1, keepdims=True)
            ao[:, hh*hd:(hh+1)*hd] = pmx @ vh
        h = h + (ao @ ow.T) * ls1
        mu = h.mean(-1, keepdims=True); var = h.var(-1, keepdims=True)
        hn = ((h - mu) / np.sqrt(var + 1e-5)) * n2w + n2b
        pre = hn @ l1.T
        ff = (0.5 * pre * (1 + erf(pre / np.sqrt(2)))) @ l2.T
        h = h + ff * ls2
    g.add_tensor("out", h.astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_quantizer(path):
    rng = np.random.default_rng(4)
    IN, RVQ, CD, CS, NQ, T = 8, 6, 4, 5, 3, 7
    def wn(o, i): return rng.standard_normal((o, i)).astype(np.float32) * 0.2
    ipw = wn(RVQ, IN); ipb = rng.standard_normal(RVQ).astype(np.float32) * 0.1
    opw = wn(IN, RVQ); opb = rng.standard_normal(IN).astype(np.float32) * 0.1
    inp = [wn(CD, RVQ) for _ in range(NQ)]; inb = [rng.standard_normal(CD).astype(np.float32)*0.1 for _ in range(NQ)]
    outp = [wn(RVQ, CD) for _ in range(NQ)]; outb = [rng.standard_normal(RVQ).astype(np.float32)*0.1 for _ in range(NQ)]
    cb = [rng.standard_normal((CS, CD)).astype(np.float32) for _ in range(NQ)]
    latent = rng.standard_normal((T, IN)).astype(np.float32)
    def l2(a, ax): return a / (np.linalg.norm(a, axis=ax, keepdims=True) + 1e-12)
    z = latent @ ipw.T + ipb         # (T, RVQ)
    residual = z.copy(); codes = np.zeros((T, NQ), np.int64)
    for i in range(NQ):
        ze = residual @ inp[i].T + inb[i]          # (T, CD)
        e = l2(ze, 1); c = l2(cb[i], 1)            # (T,CD),(CS,CD)
        dist = (e**2).sum(1, keepdims=True) - 2 * e @ c.T + (c**2).sum(1)[None, :]
        idx = dist.argmin(1); codes[:, i] = idx
        zq = (cb[i][idx]) @ outp[i].T + outb[i]    # (T, RVQ)
        residual = residual - zq
    emb = np.zeros((T, RVQ), np.float32)
    for i in range(NQ):
        emb += (cb[i][codes[:, i]]) @ outp[i].T + outb[i]
    dec = emb @ opw.T + opb                        # (T, IN)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    for nm, t in [("ipw", ipw),("ipb", ipb),("opw", opw),("opb", opb),("latent", latent),("dec", dec)]:
        g.add_tensor(nm, t)
    g.add_tensor("codes", codes.astype(np.int32))
    for i in range(NQ):
        g.add_tensor(f"inp{i}", inp[i]); g.add_tensor(f"inb{i}", inb[i])
        g.add_tensor(f"outp{i}", outp[i]); g.add_tensor(f"outb{i}", outb[i]); g.add_tensor(f"cb{i}", cb[i])
    for k, vv in [("IN",IN),("RVQ",RVQ),("CD",CD),("CS",CS),("NQ",NQ),("T",T)]:
        g.add_uint32(k, vv)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_partial_decode(path):
    """Tiny ResidualLFQ for the partial-depth (first-k codebooks) decode path.

    Mirrors w_quantizer's structure but exercises dequantize with k < NQ: the
    latent is the sum of the first k out_proj_i(codebook_i[codes[i]]) followed by
    the full-width output_proj. The reference dec_k2 uses ONLY the first k=2
    codebooks. Codes are produced deterministically (seeded) and the reference
    arrays are rounded so the GGUF is byte-reproducible.
    """
    rng = np.random.default_rng(9)
    RVQ, CD, CS, NQ, T, OUT, K = 6, 2, 4, 4, 3, 8, 2
    def wn(o, i): return np.round(rng.standard_normal((o, i)).astype(np.float32) * 0.2, 4)
    opw = wn(OUT, RVQ); opb = np.round(rng.standard_normal(OUT).astype(np.float32) * 0.1, 4)
    outp = [wn(RVQ, CD) for _ in range(NQ)]
    outb = [np.round(rng.standard_normal(RVQ).astype(np.float32) * 0.1, 4) for _ in range(NQ)]
    cb = [np.round(rng.standard_normal((CS, CD)).astype(np.float32), 4) for _ in range(NQ)]
    # deterministic codes (T, NQ) in [0, CS)
    codes = rng.integers(0, CS, size=(T, NQ)).astype(np.int32)
    # partial decode using ONLY the first K codebooks
    emb_k = np.zeros((T, RVQ), np.float32)
    for i in range(K):
        emb_k += (cb[i][codes[:, i]]) @ outp[i].T + outb[i]   # (T, RVQ)
    dec_k2 = np.round(emb_k @ opw.T + opb, 4).astype(np.float32)   # (T, OUT)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_tensor("opw", opw); g.add_tensor("opb", opb)
    g.add_tensor("codes", codes)            # (T, NQ) -> ggml ne0=NQ, ne1=T
    g.add_tensor("dec_k2", dec_k2)          # (T, OUT) -> ggml ne0=OUT, ne1=T
    for i in range(NQ):
        g.add_tensor(f"outp{i}", outp[i]); g.add_tensor(f"outb{i}", outb[i]); g.add_tensor(f"cb{i}", cb[i])
    for k, vv in [("RVQ",RVQ),("CD",CD),("CS",CS),("NQ",NQ),("T",T),("OUT",OUT),("K",K)]:
        g.add_uint32(k, vv)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def w_audio_tokenizer_mini(path):
    """Tiny but STRUCTURALLY COMPLETE codec gguf.

    Same metadata schema (moss.at.* + enc/dec stage arrays) and the same tensor
    names the C++ loaders read, with small self-consistent dims so the full
    AudioTokenizer tower build + patchify + masked transformer + quantizer +
    gallocr memory path can be exercised end-to-end on CPU WITHOUT the 7 GB
    model. This mimics a POST-conversion gguf: projection convs are written as
    plain dense `.weight` tensors (no WN fusion needed for the fixture).

    Architecture (downsample = upsample = 8, latent dim 8):
      Encoder: 0 patch p=4 (1->4ch); 1 tf in4->d8(2h,2L,ff16)->out6;
               2 patch p=2 (6->12);  3 tf in12->d8(2h,2L,ff16)->out8.
      Quantizer: nq=2, cs=4, cd=2, rvq=8, in=8, out=8.
      Decoder: 0 tf in8->d8(2h,2L)->out12; 1 patch_up p=2 (12->6);
               2 tf in6->d8->out4;         3 patch_up p=4 (4->1).

    Projection presence follows the loader rule: input_proj present iff
    in_dim != d_model; output_proj present iff d_model != out_dim.
    """
    rng = np.random.default_rng(7)
    D, H, L, F = 8, 2, 2, 16          # transformer d_model / heads / layers / ff
    NQ, CS, CD, RVQ = 2, 4, 2, 8      # quantizer dims

    g = gguf.GGUFWriter(path, "moss-audio-tokenizer")

    # --- metadata (same keys the AudioTokenizer reads) ---
    g.add_uint32("moss.at.sample_rate", 24000)
    g.add_uint32("moss.at.downsample", 8)
    g.add_uint32("moss.at.num_quantizers", NQ)
    g.add_uint32("moss.at.codebook_size", CS)
    g.add_uint32("moss.at.codebook_dim", CD)
    g.add_uint32("moss.at.rvq_dim", RVQ)
    g.add_float32("moss.at.context_seconds", 10.0)

    # stage tables: (kind, patch, in_dim, d_model, n_heads, n_layers, d_ff, out_dim)
    enc_stages = [
        (0, 4, 0,  0, 0, 0, 0,  0),   # 0 patch p=4
        (1, 0, 4,  D, H, L, F,  6),   # 1 tf  in4 -> out6
        (0, 2, 0,  0, 0, 0, 0,  0),   # 2 patch p=2
        (1, 0, 12, D, H, L, F,  8),   # 3 tf  in12 -> out8 (latent)
    ]
    dec_stages = [
        (1, 0, 8,  D, H, L, F, 12),   # 0 tf  in8 -> out12
        (0, 2, 0,  0, 0, 0, 0,  0),   # 1 patch_up p=2
        (1, 0, 6,  D, H, L, F,  4),   # 2 tf  in6 -> out4
        (0, 4, 0,  0, 0, 0, 0,  0),   # 3 patch_up p=4
    ]
    def emit_stages(which, stages):
        g.add_uint32(f"moss.at.{which}.n_stages", len(stages))
        cols = ["kind", "patch", "in_dim", "d_model", "n_heads", "n_layers", "d_ff", "out_dim"]
        for j, name in enumerate(cols):
            g.add_array(f"moss.at.{which}.{name}", [int(s[j]) for s in stages])
    emit_stages("enc", enc_stages)
    emit_stages("dec", dec_stages)

    def lin(o, i):                # ggml ne0=i, ne1=o (== torch Linear.weight)
        return (rng.standard_normal((o, i)).astype(np.float32) * 0.2)
    def vec(n):
        return (rng.standard_normal(n).astype(np.float32) * 0.1)

    def emit_transformer(prefix, in_dim, d_model, n_heads, n_layers, d_ff, out_dim):
        if in_dim != d_model:
            g.add_tensor(f"{prefix}.input_proj.weight", lin(d_model, in_dim))
        if d_model != out_dim:
            g.add_tensor(f"{prefix}.output_proj.weight", lin(out_dim, d_model))
        for l in range(n_layers):
            b = f"{prefix}.transformer.layers.{l}."
            g.add_tensor(b + "norm1.weight", vec(d_model)); g.add_tensor(b + "norm1.bias", vec(d_model))
            g.add_tensor(b + "norm2.weight", vec(d_model)); g.add_tensor(b + "norm2.bias", vec(d_model))
            g.add_tensor(b + "self_attn.in_projs.0.weight", lin(3 * d_model, d_model))
            g.add_tensor(b + "self_attn.out_projs.0.weight", lin(d_model, d_model))
            g.add_tensor(b + "linear1.weight", lin(d_ff, d_model))
            g.add_tensor(b + "linear2.weight", lin(d_model, d_ff))
            g.add_tensor(b + "layer_scale_1.scale", vec(d_model))
            g.add_tensor(b + "layer_scale_2.scale", vec(d_model))

    # encoder/decoder transformer stages (prefix = "{enc|dec}.{stage index}")
    for which, stages in (("encoder", enc_stages), ("decoder", dec_stages)):
        for i, s in enumerate(stages):
            if s[0] == 1:
                emit_transformer(f"{which}.{i}", s[2], s[3], s[4], s[5], s[6], s[7])

    # --- quantizer (input_dim=8 == latent, output_dim=8 == decoder stage0 in) ---
    g.add_tensor("quantizer.input_proj.weight",  lin(RVQ, 8)); g.add_tensor("quantizer.input_proj.bias",  vec(RVQ))
    g.add_tensor("quantizer.output_proj.weight", lin(8, RVQ)); g.add_tensor("quantizer.output_proj.bias", vec(8))
    for i in range(NQ):
        b = f"quantizer.quantizers.{i}."
        g.add_tensor(b + "in_proj.weight",  lin(CD, RVQ)); g.add_tensor(b + "in_proj.bias",  vec(CD))
        g.add_tensor(b + "out_proj.weight", lin(RVQ, CD)); g.add_tensor(b + "out_proj.bias", vec(RVQ))
        g.add_tensor(b + "codebook.weight", rng.standard_normal((CS, CD)).astype(np.float32))

    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_codec_v2_block(path):
    """Tiny 1-stage / 1-layer transformer under the MOSS-Audio-Tokenizer-v2
    tensor NAMES (as opposed to the legacy Foundation/nano names).

    v2 decoder layer tensors:
      {prefix}.transformer.layers.{i}.self_attn.in_proj.weight  [d_model, 3*d_model]
      {prefix}.transformer.layers.{i}.self_attn.out_proj.weight [d_model, d_model]
      {prefix}.transformer.layers.{i}.ffn.0.weight              [d_model, d_ff]
      {prefix}.transformer.layers.{i}.ffn.2.weight              [d_ff, d_model]
    (Foundation/nano emit self_attn.in_projs.0 / out_projs.0 / linear1 / linear2.)
    norm1/2.{weight,bias}, layer_scale_1/2.scale, and the stage-level
    input_proj.weight / output_proj.weight ALREADY match v2 and are unchanged.

    This fixture pins the name-tolerant load_transformer: a loader that reads
    only the legacy names resolves qkv_w=null here and crashes. Uses a single
    decoder transformer stage `decoder.0` plus the moss.at.* metadata a one-stage
    decoder tower needs, so it can also be loaded via AudioTokenizer if desired.
    """
    rng = np.random.default_rng(11)
    D, H, L, F = 8, 2, 1, 16          # transformer d_model / heads / layers / ff
    IN, OUT = 6, 10                   # in_dim != d_model != out_dim -> both projs present

    g = gguf.GGUFWriter(path, "moss-audio-tokenizer")

    # metadata for a one-stage decoder tower (+ dims the offline test reads)
    g.add_uint32("moss.at.sample_rate", 24000)
    g.add_uint32("moss.at.downsample", 8)
    g.add_uint32("moss.at.num_quantizers", 2)
    g.add_uint32("moss.at.codebook_size", 4)
    g.add_uint32("moss.at.codebook_dim", 2)
    g.add_uint32("moss.at.rvq_dim", 8)
    g.add_float32("moss.at.context_seconds", 10.0)
    dec_stages = [(1, 0, IN, D, H, L, F, OUT)]   # single transformer stage
    g.add_uint32("moss.at.dec.n_stages", len(dec_stages))
    cols = ["kind", "patch", "in_dim", "d_model", "n_heads", "n_layers", "d_ff", "out_dim"]
    for j, name in enumerate(cols):
        g.add_array(f"moss.at.dec.{name}", [int(s[j]) for s in dec_stages])
    # dims the offline test uses to build the TransformerConfig
    for k, vv in [("D", D), ("H", H), ("L", L), ("F", F), ("IN", IN), ("OUT", OUT)]:
        g.add_uint32(k, vv)

    def lin(o, i):                    # ggml ne0=i, ne1=o (== torch Linear.weight)
        return (rng.standard_normal((o, i)).astype(np.float32) * 0.2)
    def vec(n):
        return (rng.standard_normal(n).astype(np.float32) * 0.1)

    prefix = "decoder.0"
    g.add_tensor(f"{prefix}.input_proj.weight", lin(D, IN))     # in_dim != d_model
    g.add_tensor(f"{prefix}.output_proj.weight", lin(OUT, D))   # d_model != out_dim
    for l in range(L):
        b = f"{prefix}.transformer.layers.{l}."
        g.add_tensor(b + "norm1.weight", vec(D)); g.add_tensor(b + "norm1.bias", vec(D))
        g.add_tensor(b + "norm2.weight", vec(D)); g.add_tensor(b + "norm2.bias", vec(D))
        # v2 NAMES (the point of this fixture):
        g.add_tensor(b + "self_attn.in_proj.weight",  lin(3 * D, D))
        g.add_tensor(b + "self_attn.out_proj.weight", lin(D, D))
        g.add_tensor(b + "ffn.0.weight", lin(F, D))
        g.add_tensor(b + "ffn.2.weight", lin(D, F))
        g.add_tensor(b + "layer_scale_1.scale", vec(D))
        g.add_tensor(b + "layer_scale_2.scale", vec(D))

    # a 1-token input for the offline forward (ne0=IN, ne1=T=1)
    g.add_tensor("x", (rng.standard_normal((1, IN)).astype(np.float32) * 0.5))

    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def _gelu_erf_np_nodep(x):
    # erf via numpy-only (math.erf elementwise) — no scipy dependency.
    import math
    vec = np.vectorize(math.erf)
    return (0.5 * x * (1.0 + vec(x / np.sqrt(2.0)))).astype(x.dtype)


def _codec_transformer_np(x, lw, in_proj, out_proj, d_model, n_heads, eps, base,
                          context=None):
    """One ProjectedTransformer stage over a (windowed-)causal sequence.

    Mirrors src/transformer.cpp run_transformer EXACTLY (mono codec path):
      x: (T, in_dim). optional input_proj (d_model,in_dim) -> (T,d_model).
      per layer: h=LN1(x); a=attn(h) (interleaved-RoPE, scale 1/sqrt(hd));
      x += ls1*a; h=LN2(x); h=gelu_erf(h@lin1.T)@lin2.T; x += ls2*h.
      optional output_proj (out_dim,d_model). All projections bias-free; norms
      have weight+bias; layer_scale is a per-channel vector.
    `context` mirrors the C++ per-stage sliding-window: query i attends to key j
    iff 0 <= i-j < context. context=None or context>=T degrades to plain causal
    (identical to build_window_mask in src/audio_tokenizer.cpp). This MUST use
    the SAME (correct) decoder context the fixed C++ computes so a wrong/doubled
    window in C++ diverges from this reference.
    Returns (T, out_dim).
    """
    if in_proj is not None:
        x = x @ in_proj.T                                  # (T, d_model)
    T = x.shape[0]
    hd = d_model // n_heads
    # Sliding-window causal mask: blocked iff key>query (future) OR too far back
    # (i-j >= context). context<=0 or >=T => plain causal (no extra clipping).
    iq = np.arange(T)[:, None]; jk = np.arange(T)[None, :]
    delta = iq - jk
    if context is not None and 0 < context < T:
        blocked = (delta < 0) | (delta >= context)
    else:
        blocked = (delta < 0)                                       # plain causal
    for L in lw:
        h = _layernorm_np(x, L["norm1_w"], L["norm1_b"], eps)        # (T, d_model)
        qkv = h @ L["qkv_w"].T                                       # (T, 3*d_model)
        q = qkv[:, :d_model]; k = qkv[:, d_model:2 * d_model]; v = qkv[:, 2 * d_model:]
        q = q.reshape(T, n_heads, hd); k = k.reshape(T, n_heads, hd); v = v.reshape(T, n_heads, hd)
        q = _rope_interleaved_np(q, base); k = _rope_interleaved_np(k, base)
        scale = 1.0 / np.sqrt(hd)
        out_heads = np.empty((T, n_heads, hd), dtype=np.float64)
        for hh in range(n_heads):
            scores = (q[:, hh, :] @ k[:, hh, :].T) * scale          # (T_q, T_k)
            scores = np.where(blocked, -np.inf, scores)
            scores = scores - scores.max(-1, keepdims=True)
            e = np.exp(scores); attn = e / e.sum(-1, keepdims=True)
            out_heads[:, hh, :] = attn @ v[:, hh, :]
        concat = out_heads.reshape(T, d_model)
        a = concat @ L["out_w"].T                                   # (T, d_model)
        x = x + a * L["ls1"]
        h = _layernorm_np(x, L["norm2_w"], L["norm2_b"], eps)
        h = _gelu_erf_np_nodep(h @ L["lin1_w"].T) @ L["lin2_w"].T
        x = x + h * L["ls2"]
    if out_proj is not None:
        x = x @ out_proj.T                                          # (T, out_dim)
    return x.astype(np.float32)


def _patch_up_np(x, p):
    """Mirror src/patchify.cpp patch_up: (L, D*p) -> (L*p, D).

    ggml: reshape (D, p, L) [ne0=L,ne1=p,ne2=D] then permute ne0<->ne1 ->
    (p, L, D) then reshape (D, L*p). In numpy row-major terms, x is (L, D*p)
    laid out as ne0=L fastest. Easiest faithful mirror: treat the ggml buffer
    element order directly.
    """
    L, Dp = x.shape
    D = Dp // p
    # Build a (D, p, L) array a[d,r,l] = x[l, r + p*d]
    # In ggml reshape_3d(x, L, p, D) over flat order l + L*dp, the triplet
    # (ne0=l, ne1=r, ne2=d) maps dp = r + p*d. So a[d, r, l] = x[l, r + p*d].
    a = np.empty((D, p, L), dtype=x.dtype)
    for d in range(D):
        for r in range(p):
            a[d, r, :] = x[:, r + p * d]
    # permute ne0<->ne1: now (r, l, d) i.e. b[d, l, r] = a[d, r, l]
    b = np.transpose(a, (0, 2, 1))                  # (D, L, r=p)
    # reshape_2d(L*p, D): ne0 = l*p + r (l outer, r inner)? ggml flat over
    # (r fastest within new ne0=L*p): new0 index = r + p*l -> out[d, l*p + r].
    out = np.empty((L * p, D), dtype=x.dtype)
    for d in range(D):
        for l in range(L):
            for r in range(p):
                out[l * p + r, d] = b[d, l, r]
    return out


def _patch_down_np(x, p):
    """Mirror src/patchify.cpp patch_down: (T, D) -> (T/p, D*p). Exact inverse
    of _patch_up_np in ggml buffer-element order.

    ggml: x is (ne0=T, ne1=D), flat = t + T*d. reshape_3d(p, T/p, D) gives
    triplet (ne0=r, ne1=q, ne2=d) with t = r + p*q. permute ne0<->ne1 -> (q,r,d)
    then reshape_2d(T/p, D*p) with the new ne1 index dp = r + p*d. So
      out[q, r + p*d] = x[r + p*q, d].
    """
    T, D = x.shape
    Tq = T // p
    out = np.empty((Tq, D * p), dtype=x.dtype)
    for q in range(Tq):
        for r in range(p):
            for d in range(D):
                out[q, r + p * d] = x[r + p * q, d]
    return out


def w_nano_codec(path, SR=16, CTX_SECONDS=1.0, assert_windows=True, NQ=4):
    """Tiny but STRUCTURALLY COMPLETE 48 kHz STEREO multi-stage "Cat" codec gguf.

    Same metadata schema (moss.at.* + enc/dec stage arrays) and the same tensor
    names the C++ AudioTokenizer reads, with small self-consistent dims so the
    stereo (channels=2, channel_interleave=1) multi-stage decode path can be
    exercised end-to-end on CPU WITHOUT the 7 GB Nano codec. This mimics a
    POST-conversion gguf: all projections are written as plain dense `.weight`
    tensors (no WN fusion needed for the fixture).

    Stereo semantics (mirrors the upstream channel-interleave): a stereo frame is
    `downsample` samples per channel; channel-interleave folds the 2 channels
    into the codec sequence, so each latent frame decodes to `downsample*channels`
    interleaved-stereo samples. The decode OUTPUT is already interleaved stereo,
    so the C++ decode just returns the raw codec waveform of length
    n_frames*downsample*channels.

    Architecture (multi-stage hierarchy, downsample = 2*4 = 8 per channel):
      Quantizer (rlfq): nq=NQ, cs=CS, cd=CD, rvq=RVQ, in=out=LAT.
      Decoder: 0 tf in LAT -> out 12; 1 patch_up p=2 (12->6);
               2 tf in6 -> out 8;     3 patch_up p=4 (8->1) -> waveform.
      Encoder mirrors (for completeness/load) but the test only decodes.

    The reference decode (ref.decode) is computed by a numpy port that mirrors
    the C++ ggml ops (dequantize -> decoder tf/patch_up stages). All stored
    arrays are rounded to 4 dp so the GGUF is byte-reproducible.
    """
    rng = np.random.default_rng(48)
    D, H, Lyr, FF = 8, 2, 2, 16          # transformer d_model / heads / layers / ff
    CS, CD, RVQ, LAT = 8, 2, 8, 8        # quantizer dims (RVQ-4 tiny stand-in for 16)
    # NQ (number of quantizers/codebooks) is a parameter: nano_codec.gguf uses the
    # default 4; the v1.5 stereo fixture overrides NQ=8 so that codec
    # num_quantizers(8) > model n_vq(4), exercising both the relaxed load-time
    # quantizer check (`<` accept vs the old `!=` reject) and the first-k
    # depth-decode path (k = nvq) in LocalTTS.
    CH, DS = 2, 8                        # channels, downsample (per channel)
    eps, base = 1e-5, 10000.0
    # --- sliding-window discrimination dims (see ctx computation below) ---------
    # The codec's per-stage causal window `context` (in frames) is the SAME bug
    # surface as the real stereo checkpoint. To make that window LOAD-BEARING in
    # this tiny fixture (so a doubled decoder window is caught at CI, not silently
    # on the 7 GB model) we deliberately pick a small SR + CTX_SECONDS so the
    # decoder transformer windows are < T at EVERY decoder transformer stage. With
    # SR=16, CH=2, patch_product=DS*CH=16: the codec latent frame-rate (encoder's
    # final fr, carried into the decoder) is SR*CH/(DS*CH) = SR/DS = 2 Hz, so the
    # first decoder transformer window is round(2*CTX_SECONDS)=2 frames; after the
    # p=2 patch_up the second decoder transformer runs at fr=4 Hz over T*2 frames
    # with window round(4*CTX_SECONDS)=4. Picking NF=10 makes BOTH clip deeply:
    #   stage 0: window 2 < T0=NF=10   (excludes 8 frames)
    #   stage 2: window 4 < T2=NF*2=20 (excludes 16 frames)
    # so a per-stage ring-KV offset/eviction bug at ANY decoder transformer stage
    # is caught here (not silently on the 7 GB model). The WRONG (per-channel)
    # decoder seed SR*CH/DS = 4 Hz would give a different mask at stage 0 -> the
    # numpy ref below (which uses the CORRECT window) diverges, failing parity. SR
    # is otherwise irrelevant to decode numerics (only feeds the context
    # computation); DS/CH still drive output length.
    # SR / CTX_SECONDS are parameters (default 16 / 1.0 == the load-bearing
    # nano_codec.gguf). The v1.5 stereo fixture reuses this emitter with
    # SR=48000 (plain-causal windows) via assert_windows=False.

    def R(a):  return np.round(np.asarray(a, np.float32), 4).astype(np.float32)
    def lin(o, i): return R(rng.standard_normal((o, i)) * 0.2)
    def vec(n):    return R(rng.standard_normal(n) * 0.1)
    # Attention QKV/out projections are scaled UP (1.0 vs 0.2 for the other
    # projections) on PURPOSE: with the 0.2 scale the Q·K scores stay tiny, so
    # softmax is near-uniform and a missing RoPE pos-offset (or a wrong ring-KV
    # eviction) barely moves the attention weights -> the PCM error damps below
    # the 1e-3 streaming-parity tol and the bug slips through. At 1.0 the scores
    # are large enough that softmax is SELECTIVE: dropping the RoPE rotation now
    # flips which key dominates, so the streaming parity test decisively catches
    # a wrong RoPE pos-offset / eviction (delta well past 1e-3). The numpy ref
    # below uses these SAME weights, so it stays self-consistent.
    def attn_lin(o, i): return R(rng.standard_normal((o, i)) * 1.0)

    # ---- decoder stage tables (multi-stage patch hierarchy) ----
    # (kind, patch, in_dim, d_model, n_heads, n_layers, d_ff, out_dim)
    # The final patch_up must collapse the feature dim to 1 (mono codec output);
    # the interleaved-stereo waveform is that mono buffer (length NF*DS*CH). With
    # two patch_up stages p=2 then p=8 the sequence grows x16 == DS*CH.
    dec_stages = [
        (1, 0, LAT, D, H, Lyr, FF, 12),  # 0 tf  latent -> 12
        (0, 2, 0,   0, 0, 0,   0,  0),   # 1 patch_up p=2 (12 -> 6, T x2)
        (1, 0, 6,   D, H, Lyr, FF, 8),   # 2 tf  6 -> 8
        (0, 8, 0,   0, 0, 0,   0,  0),   # 3 patch_up p=8 (8 -> 1, T x8) waveform
    ]
    # encoder mirror (only needed so load() succeeds; not exercised numerically)
    enc_stages = [
        (0, 8, 0,   0, 0, 0,   0,  0),   # 0 patch p=8 (1 -> 8)
        (1, 0, 8,   D, H, Lyr, FF, 6),   # 1 tf 8 -> 6
        (0, 2, 0,   0, 0, 0,   0,  0),   # 2 patch p=2 (6 -> 12)
        (1, 0, 12,  D, H, Lyr, FF, LAT), # 3 tf 12 -> latent
    ]

    # ---- weights (kept in python dicts so the numpy ref uses the SAME bytes) ----
    def make_tf(in_dim, d_model, n_layers, d_ff, out_dim):
        w = {"in_proj": lin(d_model, in_dim) if in_dim != d_model else None,
             "out_proj": lin(out_dim, d_model) if d_model != out_dim else None,
             "layers": []}
        for _ in range(n_layers):
            w["layers"].append({
                "norm1_w": vec(d_model), "norm1_b": vec(d_model),
                "norm2_w": vec(d_model), "norm2_b": vec(d_model),
                "qkv_w": attn_lin(3 * d_model, d_model), "out_w": attn_lin(d_model, d_model),
                "lin1_w": lin(d_ff, d_model), "lin2_w": lin(d_model, d_ff),
                "ls1": vec(d_model), "ls2": vec(d_model)})
        return w

    dec_tf = {i: make_tf(s[2], s[3], s[5], s[6], s[7]) for i, s in enumerate(dec_stages) if s[0] == 1}
    enc_tf = {i: make_tf(s[2], s[3], s[5], s[6], s[7]) for i, s in enumerate(enc_stages) if s[0] == 1}

    # quantizer (rlfq decode uses out_proj_i(codebook_i[code]) summed, then output_proj)
    q_out_proj_w = lin(LAT, RVQ); q_out_proj_b = vec(LAT)      # global output_proj rvq->out
    q_in_proj_w  = lin(RVQ, LAT); q_in_proj_b  = vec(RVQ)      # global input_proj (encode side)
    q_inp_w = [lin(CD, RVQ) for _ in range(NQ)]; q_inp_b = [vec(CD) for _ in range(NQ)]
    q_outp_w = [lin(RVQ, CD) for _ in range(NQ)]; q_outp_b = [vec(RVQ) for _ in range(NQ)]
    q_cb = [R(rng.standard_normal((CS, CD))) for _ in range(NQ)]

    # ---- fixed codes16 (RVQ-wide) for the reference decode ----
    # NF large enough that EVERY decoder transformer's window is strictly inside
    # its stage-rate sequence (stage 0: 2 < NF=10; stage 2: 4 < NF*2=20) -> the
    # sliding-window mask clips keys at every stage, so this case discriminates a
    # per-stage ring-KV offset/eviction bug.
    NF = 10                                                 # latent frames
    RVQ_USED = NQ                                           # decode uses all NQ codebooks
    codes = rng.integers(0, CS, size=(NF, NQ)).astype(np.int32)   # (n_frames, nq)

    # ---- numpy reference decode (mirrors C++ decode, channels==2) ----
    # dequantize: emb = sum_i out_proj_i(codebook_i[codes[:,i]]); latent = output_proj(emb)
    emb = np.zeros((NF, RVQ), np.float32)
    for i in range(RVQ_USED):
        sel = q_cb[i][codes[:, i]]                          # (NF, CD)
        emb += sel @ q_outp_w[i].T + q_outp_b[i]            # (NF, RVQ)
    x = (emb @ q_out_proj_w.T + q_out_proj_b).astype(np.float32)   # (NF, LAT) latent

    # ---- per-stage decoder window `context` (frames) -------------------------
    # Mirror the FIXED C++ (src/audio_tokenizer.cpp): the running latent
    # frame-rate is carried enc->dec (NOT re-seeded). chan_factor folds C into the
    # codec sequence, so the encoder reduces by the FULL patch product (DS*CH),
    # and the decoder resumes from the encoder's final fr and multiplies back up.
    chan_factor = CH                                              # interleave on, CH>1
    fr = float(SR) * chan_factor
    for s in enc_stages:                                          # advance fr through encoder
        if s[0] == 0:
            fr /= s[1]
    dec_ctx = {}
    for i, s in enumerate(dec_stages):
        if s[0] == 1:
            dec_ctx[i] = int(round(fr * CTX_SECONDS))            # window at this stage's INPUT rate
        else:
            fr *= s[1]
    # Every decoder transformer stage must clip (context < its stage-rate T) so a
    # per-stage ring-KV offset/eviction bug is caught by the streaming parity test.
    # (Only load-bearing for the nano_codec SR=16 fixture; the v1.5 stereo fixture
    # at SR=48000 uses plain-causal windows and disables this via assert_windows.)
    if assert_windows:
        stage_T = NF
        for i, s in enumerate(dec_stages):
            if s[0] == 1:               # transformer stage
                assert dec_ctx[i] < stage_T, ("decoder stage window not load-bearing", i, dec_ctx[i], stage_T)
            else:                        # patch_up multiplies the downstream frame count
                stage_T *= s[1]

    # decoder stages: tf takes (T, in_dim); patch_up reshapes
    for i, s in enumerate(dec_stages):
        if s[0] == 1:
            tf = dec_tf[i]
            x = _codec_transformer_np(x, tf["layers"], tf["in_proj"], tf["out_proj"],
                                      s[3], s[4], eps, base, context=dec_ctx[i])  # (T, out_dim)
        else:
            x = _patch_up_np(x, s[1])                              # (T*p, out_dim/?)
    # x is now (NF*DS*CH, D_last). Flatten in ggml buffer order (ne0=rows
    # fastest): the C++ tensor_get copies ne0 for ne1=0, then ne0 for ne1=1...
    # so the flat waveform is column-major over (rows, D_last).
    wav = x.reshape(-1, order="F").astype(np.float32)
    assert wav.shape[0] == NF * DS * CH, (wav.shape, NF * DS * CH)
    decode_ref = R(wav)

    # ---- channel interleave/de-interleave round-trip fixture ----
    Tch = 5
    planar = R(rng.standard_normal((CH, Tch)))                     # (channels, T)
    interleaved = np.empty(CH * Tch, np.float32)
    for t in range(Tch):
        for c in range(CH):
            interleaved[t * CH + c] = planar[c, t]
    interleaved = R(interleaved)

    # ---- FULL stereo ENCODE numpy reference (waveform -> codes) --------------
    # Mirrors src/audio_tokenizer.cpp encode(): an interleaved-stereo waveform of
    # length ENC_L (multiple of DS*CH) is run through the ENCODER tower
    # (patch_down + Cat transformer stages, using the SAME per-stage causal
    # windows the C++ computes) and then the quantizer residual-VQ loop. This
    # pins the previously shape-only encode path -- in particular the quantizer
    # argmax loop, the genuinely-unvalidated, most error-prone piece.
    #
    # Encoder per-stage window `context` (frames): fr = SR*chan_factor, each
    # patch_down divides fr by its ratio, each transformer uses fr at its INPUT.
    fr_e = float(SR) * chan_factor
    enc_ctx = {}
    for i, s in enumerate(enc_stages):
        if s[0] == 1:
            enc_ctx[i] = int(round(fr_e * CTX_SECONDS))
        else:
            fr_e /= s[1]
    # input length: multiple of DS*CH (=16). ENC_NF latent frames after the two
    # patch_down stages (x8 then x2 => /16). Pick ENC_NF so the tightest encoder
    # window (enc_ctx for the deepest tf) is strictly inside the sequence.
    ENC_NF = 6
    ENC_L = ENC_NF * DS * CH                                  # 96 interleaved samples
    # Deterministic, tie-free-by-construction waveform (random reals -> the
    # L2-normalized cosine sims below have no exact ties).
    enc_wav = R(rng.standard_normal(ENC_L) * 0.5)            # (ENC_L,) interleaved stereo

    # encoder tower: x starts (T, 1) patchify orientation (ne0=T, ne1=D=1).
    xe = enc_wav.reshape(ENC_L, 1).astype(np.float32)
    for i, s in enumerate(enc_stages):
        if s[0] == 0:                                         # patch_down
            xe = _patch_down_np(xe, s[1])                     # (T/p, D*p)
        else:                                                 # transformer
            tf = enc_tf[i]
            xe = _codec_transformer_np(xe, tf["layers"], tf["in_proj"], tf["out_proj"],
                                       s[3], s[4], eps, base, context=enc_ctx[i])
    # xe is the latent: (ENC_NF, LAT). (C++ keeps it ne0=LAT, ne1=T; our numpy
    # transformer carries the (T, feature) row-major form == the same values.)
    assert xe.shape == (ENC_NF, LAT), (xe.shape, ENC_NF, LAT)

    # quantizer residual-VQ argmax loop. Mirrors src/quantizer.cpp quantize():
    #   residual = input_proj(latent)                         (T, RVQ)
    #   per quantizer i:
    #     ze = in_proj_i(residual)                            (T, CD)
    #     e  = L2norm(ze); c = L2norm(codebook_i)             cosine inputs
    #     sim = e @ c.T  -> argmax over CS == code            (T,)
    #     zq = out_proj_i(codebook_i[code]); residual -= zq
    def l2norm_rows(a, eps_=1e-12):
        n = np.sqrt((a * a).sum(-1, keepdims=True))
        return a / np.maximum(n, eps_)
    residual = (xe @ q_in_proj_w.T + q_in_proj_b).astype(np.float32)   # (T, RVQ)
    enc_codes = np.empty((ENC_NF, NQ), dtype=np.int32)
    for i in range(NQ):
        ze = residual @ q_inp_w[i].T + q_inp_b[i]             # (T, CD)
        e  = l2norm_rows(ze)
        c  = l2norm_rows(q_cb[i])                             # (CS, CD)
        sim = e @ c.T                                         # (T, CS)
        # tie-free guard: no row may have two equal maxima (ggml argmax-last vs
        # numpy argmax-first only agree without ties).
        srt = np.sort(sim, axis=1)
        assert np.all(srt[:, -1] - srt[:, -2] > 1e-6), ("encode sim tie", i)
        code = np.argmax(sim, axis=1).astype(np.int32)        # (T,)
        enc_codes[:, i] = code
        sel = q_cb[i][code]                                   # (T, CD)
        zq = sel @ q_outp_w[i].T + q_outp_b[i]                # (T, RVQ)
        residual = (residual - zq).astype(np.float32)
    enc_codes = enc_codes.astype(np.int32)

    # ===================== write gguf =====================
    g = gguf.GGUFWriter(path, "moss-audio-tokenizer")
    g.add_uint32("moss.at.sample_rate", SR)
    g.add_uint32("moss.at.channels", CH)
    g.add_uint32("moss.at.channel_interleave", 1)
    g.add_uint32("moss.at.downsample", DS)
    g.add_uint32("moss.at.num_quantizers", NQ)
    g.add_uint32("moss.at.codebook_size", CS)
    g.add_uint32("moss.at.codebook_dim", CD)
    g.add_uint32("moss.at.rvq_dim", RVQ)
    g.add_float32("moss.at.context_seconds", CTX_SECONDS)

    def emit_stages(which, stages):
        g.add_uint32(f"moss.at.{which}.n_stages", len(stages))
        cols = ["kind", "patch", "in_dim", "d_model", "n_heads", "n_layers", "d_ff", "out_dim"]
        for j, name in enumerate(cols):
            g.add_array(f"moss.at.{which}.{name}", [int(s[j]) for s in stages])
    emit_stages("enc", enc_stages)
    emit_stages("dec", dec_stages)

    def emit_tf(prefix, tf):
        if tf["in_proj"]  is not None: g.add_tensor(f"{prefix}.input_proj.weight",  tf["in_proj"])
        if tf["out_proj"] is not None: g.add_tensor(f"{prefix}.output_proj.weight", tf["out_proj"])
        for l, L in enumerate(tf["layers"]):
            b = f"{prefix}.transformer.layers.{l}."
            g.add_tensor(b + "norm1.weight", L["norm1_w"]); g.add_tensor(b + "norm1.bias", L["norm1_b"])
            g.add_tensor(b + "norm2.weight", L["norm2_w"]); g.add_tensor(b + "norm2.bias", L["norm2_b"])
            g.add_tensor(b + "self_attn.in_projs.0.weight", L["qkv_w"])
            g.add_tensor(b + "self_attn.out_projs.0.weight", L["out_w"])
            g.add_tensor(b + "linear1.weight", L["lin1_w"]); g.add_tensor(b + "linear2.weight", L["lin2_w"])
            g.add_tensor(b + "layer_scale_1.scale", L["ls1"]); g.add_tensor(b + "layer_scale_2.scale", L["ls2"])
    for i, tf in enc_tf.items(): emit_tf(f"encoder.{i}", tf)
    for i, tf in dec_tf.items(): emit_tf(f"decoder.{i}", tf)

    g.add_tensor("quantizer.input_proj.weight",  q_in_proj_w);  g.add_tensor("quantizer.input_proj.bias",  q_in_proj_b)
    g.add_tensor("quantizer.output_proj.weight", q_out_proj_w); g.add_tensor("quantizer.output_proj.bias", q_out_proj_b)
    for i in range(NQ):
        b = f"quantizer.quantizers.{i}."
        g.add_tensor(b + "in_proj.weight",  q_inp_w[i]);  g.add_tensor(b + "in_proj.bias",  q_inp_b[i])
        g.add_tensor(b + "out_proj.weight", q_outp_w[i]); g.add_tensor(b + "out_proj.bias", q_outp_b[i])
        g.add_tensor(b + "codebook.weight", q_cb[i])

    # reference data for the test
    g.add_uint32("ref.rvq", RVQ_USED)
    g.add_uint32("ref.n_frames", NF)
    g.add_tensor("ref.codes", codes)             # (NF, NQ) -> ggml ne0=NQ, ne1=NF
    g.add_tensor("ref.decode", decode_ref)       # (NF*DS*CH,) interleaved stereo
    g.add_uint32("ref.interleave_T", Tch)
    g.add_tensor("ref.planar", planar)           # (CH, Tch)
    g.add_tensor("ref.interleaved", interleaved) # (CH*Tch,)
    # encode parity reference (waveform -> codes)
    g.add_uint32("ref.enc_n_frames", ENC_NF)
    g.add_tensor("ref.enc_wav", enc_wav)         # (ENC_L,) interleaved stereo input
    g.add_tensor("ref.enc_codes", enc_codes)     # (ENC_NF, NQ) -> ggml ne0=NQ, ne1=NF

    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_codec_v15_stereo(path):
    """Tiny 48 kHz STEREO codec fixture for the MossTTSLocal-v1.5 stereo test.

    Reuses the w_nano_codec tower/quantizer schema (channels=2,
    channel_interleave=1, downsample=8 per channel, the same tensor names the C++
    AudioTokenizer loader reads) but at moss.at.sample_rate=48000 and with
    num_quantizers=8 (NQ=8). The model fixture local_v15_tiny_model.gguf has
    n_vq=4, so this codec deliberately carries MORE quantizers than the model
    generates (8 > 4) -- mirroring the real v1.5 relationship (codec 32 > model
    12). That makes the stereo test genuinely exercise:
      * the RELAXED load-time quantizer check: 8 < 4 is false -> accept, whereas
        the old `!=` (8 != 4 true) would have REJECTED this load; and
      * the first-k depth-decode path: k = (num_quantizers > nvq) ? nvq : -1
        resolves to k=4, decoding only the first 4 of the 8 codebooks.
    At 48 kHz the per-stage causal windows exceed the tiny sequence length (plain
    causal), so the load-bearing window-clipping assertions are disabled
    (assert_windows=False). This fixture only needs to LOAD and
    decode-SHAPE-correctly -- interleaved stereo of length
    n_frames*downsample*channels -- for the shape-level stereo check; it is NOT a
    bit-parity fixture (that is nano_codec.gguf's job).
    """
    w_nano_codec(path, SR=48000, assert_windows=False, NQ=8)


def w_qwen3_block(path):
    """Tiny single Qwen3 transformer layer numpy reference (ground truth).

    Qwen3 vs Qwen2: NO q/k/v/o biases, and per-head RMSNorm on Q and K (over
    head_dim) BEFORE NEOX RoPE. GQA (n_kv_heads < n_heads). SwiGLU FFN.
    """
    rng = np.random.default_rng(11)
    H, NH, NKV, HD, FF, T = 8, 2, 1, 4, 16, 3; base = 10000.0; eps = 1e-6
    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    x = (rng.standard_normal((T, H)) * 1.0).astype(np.float32)
    an = (rng.standard_normal(H) * 0.5 + 1).astype(np.float32)
    fn = (rng.standard_normal(H) * 0.5 + 1).astype(np.float32)
    wq = W(NH * HD, H); wk = W(NKV * HD, H); wv = W(NKV * HD, H); wo = W(H, NH * HD)
    qn = (rng.standard_normal(HD) * 0.5 + 1).astype(np.float32)
    kn = (rng.standard_normal(HD) * 0.5 + 1).astype(np.float32)
    wg = W(FF, H); wu = W(FF, H); wd = W(H, FF)
    def rms(v, w, axis=-1):  # rms over last axis
        return (v / np.sqrt((v**2).mean(axis, keepdims=True) + eps)) * w
    def neox(v):  # v:(T,HD) -> rotate halves
        half = HD // 2; out = np.empty_like(v)
        inv = base ** (-(np.arange(half) / half))  # arange(half)/half == arange(0,hd,2)/hd
        ang = np.arange(T)[:, None] * inv[None, :]; c = np.cos(ang); s = np.sin(ang)
        x1 = v[:, :half]; x2 = v[:, half:]
        out[:, :half] = x1 * c - x2 * s; out[:, half:] = x2 * c + x1 * s; return out
    h = x.copy()
    hn = rms(h, an)
    q = (hn @ wq.T).reshape(T, NH, HD); k = (hn @ wk.T).reshape(T, NKV, HD); v = (hn @ wv.T).reshape(T, NKV, HD)
    # per-head q/k RMSNorm over HD, then NEOX rope
    q = np.stack([rms(q[:, hh, :], qn) for hh in range(NH)], axis=1)
    k = np.stack([rms(k[:, hh, :], kn) for hh in range(NKV)], axis=1)
    q = np.stack([neox(q[:, hh, :]) for hh in range(NH)], axis=1)
    k = np.stack([neox(k[:, hh, :]) for hh in range(NKV)], axis=1)
    ao = np.zeros((T, NH, HD), np.float32)
    for hh in range(NH):
        kk = k[:, hh // (NH // NKV), :]; vv = v[:, hh // (NH // NKV), :]
        sc = (q[:, hh, :] @ kk.T) / np.sqrt(HD)
        sc = sc + np.triu(np.full((T, T), -np.inf, np.float32), 1)
        sc = sc - sc.max(-1, keepdims=True); p = np.exp(sc); p /= p.sum(-1, keepdims=True)
        ao[:, hh, :] = p @ vv
    h = h + (ao.reshape(T, NH * HD) @ wo.T)
    hn = rms(h, fn)
    ff = ((1 / (1 + np.exp(-(hn @ wg.T)))) * (hn @ wg.T) * (hn @ wu.T)) @ wd.T   # silu(gate)*up
    h = h + ff
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    for k_, v_ in [("H", H), ("NH", NH), ("NKV", NKV), ("HD", HD), ("FF", FF), ("T", T)]:
        g.add_uint32(k_, v_)
    g.add_float32("base", base)
    for nm, t in [("x", x), ("an", an), ("fn", fn), ("wq", wq), ("wk", wk), ("wv", wv),
                  ("wo", wo), ("qn", qn), ("kn", kn), ("wg", wg), ("wu", wu), ("wd", wd),
                  ("out", h.astype(np.float32))]:
        g.add_tensor(nm, t)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def _qwen3_layer_np(x, lw, hp, use_rope=True):
    """Full-causal forward of ONE Qwen3 layer over x:(T,H). Ground-truth numpy.

    lw: dict of layer weights (an,fn,wq,wk,wv,wo,qn,kn,wg,wu,wd).
    hp: dict with H,NH,NKV,HD,FF,base,eps. Returns y:(T,H).
    use_rope: when False, skip NEOX RoPE on q/k (local depth transformer).
    """
    H, NH, NKV, HD = hp["H"], hp["NH"], hp["NKV"], hp["HD"]
    base, eps, T = hp["base"], hp["eps"], x.shape[0]
    def rms(v, w, axis=-1):
        return (v / np.sqrt((v**2).mean(axis, keepdims=True) + eps)) * w
    def neox(v):  # v:(T,HD) -> NEOX rotate halves
        half = HD // 2; out = np.empty_like(v)
        inv = base ** (-(np.arange(half) / half))
        ang = np.arange(T)[:, None] * inv[None, :]; c = np.cos(ang); s = np.sin(ang)
        x1 = v[:, :half]; x2 = v[:, half:]
        out[:, :half] = x1 * c - x2 * s; out[:, half:] = x2 * c + x1 * s; return out
    h = x.copy()
    hn = rms(h, lw["an"])
    q = (hn @ lw["wq"].T).reshape(T, NH, HD)
    k = (hn @ lw["wk"].T).reshape(T, NKV, HD)
    v = (hn @ lw["wv"].T).reshape(T, NKV, HD)
    q = np.stack([rms(q[:, hh, :], lw["qn"]) for hh in range(NH)], axis=1)
    k = np.stack([rms(k[:, hh, :], lw["kn"]) for hh in range(NKV)], axis=1)
    if use_rope:
        q = np.stack([neox(q[:, hh, :]) for hh in range(NH)], axis=1)
        k = np.stack([neox(k[:, hh, :]) for hh in range(NKV)], axis=1)
    ao = np.zeros((T, NH, HD), np.float32)
    for hh in range(NH):
        kk = k[:, hh // (NH // NKV), :]; vv = v[:, hh // (NH // NKV), :]
        sc = (q[:, hh, :] @ kk.T) / np.sqrt(HD)
        sc = sc + np.triu(np.full((T, T), -np.inf, np.float32), 1)
        sc = sc - sc.max(-1, keepdims=True); p = np.exp(sc); p /= p.sum(-1, keepdims=True)
        ao[:, hh, :] = p @ vv
    h = h + (ao.reshape(T, NH * HD) @ lw["wo"].T)
    hn = rms(h, lw["fn"])
    ff = ((1 / (1 + np.exp(-(hn @ lw["wg"].T)))) * (hn @ lw["wg"].T) * (hn @ lw["wu"].T)) @ lw["wd"].T
    return (h + ff).astype(np.float32)


def w_local_block(path):
    """Tiny single no-RoPE Qwen3 layer (local depth transformer) numpy reference.

    IDENTICAL to w_qwen3_block but with RoPE skipped: per-head q/k RMSNorm KEPT,
    causal GQA, SwiGLU FFN. Matches MossTTSAttentionWithoutPositionalEmbedding.
    """
    rng = np.random.default_rng(11)
    H, NH, NKV, HD, FF, T = 8, 2, 1, 4, 16, 3; base = 10000.0; eps = 1e-6
    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    x = (rng.standard_normal((T, H)) * 1.0).astype(np.float32)
    an = (rng.standard_normal(H) * 0.5 + 1).astype(np.float32)
    fn = (rng.standard_normal(H) * 0.5 + 1).astype(np.float32)
    wq = W(NH * HD, H); wk = W(NKV * HD, H); wv = W(NKV * HD, H); wo = W(H, NH * HD)
    qn = (rng.standard_normal(HD) * 0.5 + 1).astype(np.float32)
    kn = (rng.standard_normal(HD) * 0.5 + 1).astype(np.float32)
    wg = W(FF, H); wu = W(FF, H); wd = W(H, FF)
    lw = dict(an=an, fn=fn, wq=wq, wk=wk, wv=wv, wo=wo, qn=qn, kn=kn, wg=wg, wu=wu, wd=wd)
    hp = dict(H=H, NH=NH, NKV=NKV, HD=HD, FF=FF, base=base, eps=eps)
    out = _qwen3_layer_np(x, lw, hp, use_rope=False)
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    for k_, v_ in [("H", H), ("NH", NH), ("NKV", NKV), ("HD", HD), ("FF", FF), ("T", T)]:
        g.add_uint32(k_, v_)
    g.add_float32("base", base)
    for nm, t in [("x", x), ("an", an), ("fn", fn), ("wq", wq), ("wk", wk), ("wv", wv),
                  ("wo", wo), ("qn", qn), ("kn", kn), ("wg", wg), ("wu", wu), ("wd", wd),
                  ("out", out.astype(np.float32))]:
        g.add_tensor(nm, t)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_qwen3_tiny_model(path):
    """Tiny 2-layer Qwen3 backbone under the REAL qwen3.* names (ground truth).

    n_heads=4, n_kv_heads=2 so GQA head-mapping (kv = qhead // (4//2)) is
    genuinely exercised. Writes input `embeds` (S=4,H=8) and the reference
    `hidden_all` (S=4,H=8) = full-causal forward of BOTH layers + final
    output RMSNorm, for every position. The DelayBackbone test checks both
    prefill and KV-cache decode against hidden_all[3].
    """
    rng = np.random.default_rng(23)
    H, NH, NKV, HD, FF, NL, S = 8, 4, 2, 2, 16, 2, 4
    base, eps = 10000.0, 1e-6
    hp = dict(H=H, NH=NH, NKV=NKV, HD=HD, FF=FF, base=base, eps=eps)
    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)

    embeds = (rng.standard_normal((S, H)) * 1.0).astype(np.float32)
    on = Vn(H)  # final output_norm

    layers = []
    for _ in range(NL):
        layers.append(dict(
            an=Vn(H), fn=Vn(H),
            wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H), wo=W(H, NH * HD),
            qn=Vn(HD), kn=Vn(HD),
            wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))

    # Full-causal forward of both layers over the whole S sequence.
    h = embeds.copy()
    for lw in layers:
        h = _qwen3_layer_np(h, lw, hp)
    # Final output RMSNorm per position.
    hidden_all = (h / np.sqrt((h**2).mean(-1, keepdims=True) + eps)) * on
    hidden_all = hidden_all.astype(np.float32)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("qwen3.hidden", H); g.add_uint32("qwen3.n_layers", NL)
    g.add_uint32("qwen3.n_heads", NH); g.add_uint32("qwen3.n_kv_heads", NKV)
    g.add_uint32("qwen3.head_dim", HD); g.add_uint32("qwen3.intermediate", FF)
    g.add_float32("qwen3.rope_base", base); g.add_float32("qwen3.rms_eps", eps)
    g.add_uint32("qwen3.text_vocab", 10)
    for li, lw in enumerate(layers):
        b = f"qwen3.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("qwen3.output_norm.weight", on)
    g.add_tensor("embeds", embeds)
    g.add_tensor("hidden_all", hidden_all)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_local_transformer(path):
    """Tiny 2-layer no-RoPE local depth transformer under the REAL local.* names.

    USES THE DIM MISMATCH n_heads*head_dim != hidden (2*4=8 != 6) so the
    attention path is exercised with q_proj output width (8) != hidden (6):
    q_proj is (8,6), o_proj (6,8). This mirrors the real checkpoint where
    n_heads*head_dim (2048) != hidden (1536). Writes input `embeds` (t=4,H=6)
    and the reference `last_hidden` (H=6) = full-causal NO-RoPE forward of both
    layers + final output RMSNorm, taken at the LAST row (row 3).
    """
    rng = np.random.default_rng(41)
    H, NH, NKV, HD, FF, NL, T = 6, 2, 1, 4, 12, 2, 4
    assert NH * HD != H, "fixture must exercise n_heads*head_dim != hidden"
    base, eps = 10000.0, 1e-6
    hp = dict(H=H, NH=NH, NKV=NKV, HD=HD, FF=FF, base=base, eps=eps)
    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)

    embeds = (rng.standard_normal((T, H)) * 1.0).astype(np.float32)
    on = Vn(H)  # final output_norm

    layers = []
    for _ in range(NL):
        layers.append(dict(
            an=Vn(H), fn=Vn(H),
            wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H), wo=W(H, NH * HD),
            qn=Vn(HD), kn=Vn(HD),
            wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))

    # Full-causal NO-RoPE forward of both layers over the whole T sequence.
    h = embeds.copy()
    for lw in layers:
        h = _qwen3_layer_np(h, lw, hp, use_rope=False)
    # Final output RMSNorm applied to EVERY row -> per-row reference `out` (T,H).
    # By causality, row `pos` equals step(pos) over the cached prefix 0..pos.
    hidden_all = (h / np.sqrt((h**2).mean(-1, keepdims=True) + eps)) * on
    out = np.round(hidden_all, 4).astype(np.float32)  # (T,H) -> gguf ne0=H, ne1=T
    last_hidden = out[T - 1].astype(np.float32)        # last column of out

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("local.hidden", H); g.add_uint32("local.n_layers", NL)
    g.add_uint32("local.n_heads", NH); g.add_uint32("local.n_kv_heads", NKV)
    g.add_uint32("local.head_dim", HD); g.add_uint32("local.intermediate", FF)
    g.add_float32("local.rms_eps", eps)
    g.add_uint32("T", T)
    for li, lw in enumerate(layers):
        b = f"local.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("local.output_norm.weight", on)
    g.add_tensor("embeds", embeds)
    g.add_tensor("out", out)
    g.add_tensor("last_hidden", last_hidden)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_rt_local(path):
    """Tiny 2-layer RoPE depth transformer under the REAL rtl.* names.

    The depth (local) transformer of MossTTSRealtime: 4 Qwen3 layers WITH RoPE
    (here 2 for the fixture), driven ONE token per depth step over a per-frame
    KV cache. USES THE DIM MISMATCH n_heads*head_dim != hidden (2*4=8 != 6) so
    the attention path is exercised with q_proj output width (8) != hidden (6).

    Writes 4 depth-step input vectors `in` (t=4,H=6) fed at depth positions
    0,1,2,3, and the 4 per-step reference outputs `out` (4,6). The reference is
    the WITH-RoPE 2-layer full-causal forward over the GROWING sequence: at
    depth `pos`, run both layers over in[0..pos] (causal) + final output RMSNorm
    and take the LAST row. The C++ uses the KV cache and must match this
    full-recompute reference (that is the test).
    """
    rng = np.random.default_rng(43)
    H, NH, NKV, HD, FF, NL, T = 6, 2, 1, 4, 12, 2, 4
    assert NH * HD != H, "fixture must exercise n_heads*head_dim != hidden"
    base, eps = 10000.0, 1e-6
    hp = dict(H=H, NH=NH, NKV=NKV, HD=HD, FF=FF, base=base, eps=eps)
    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)

    in_vecs = (rng.standard_normal((T, H)) * 1.0).astype(np.float32)
    on = Vn(H)  # final output_norm

    layers = []
    for _ in range(NL):
        layers.append(dict(
            an=Vn(H), fn=Vn(H),
            wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H), wo=W(H, NH * HD),
            qn=Vn(HD), kn=Vn(HD),
            wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))

    # Per-step reference: at depth `pos`, full-causal WITH-RoPE forward of both
    # layers over the growing prefix in[0..pos], + final output RMSNorm, last row.
    outs = np.zeros((T, H), np.float32)
    for pos in range(T):
        h = in_vecs[:pos + 1].copy()
        for lw in layers:
            h = _qwen3_layer_np(h, lw, hp, use_rope=True)
        hn = (h / np.sqrt((h**2).mean(-1, keepdims=True) + eps)) * on
        outs[pos] = hn[pos].astype(np.float32)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("rtl.hidden", H); g.add_uint32("rtl.n_layers", NL)
    g.add_uint32("rtl.n_heads", NH); g.add_uint32("rtl.n_kv_heads", NKV)
    g.add_uint32("rtl.head_dim", HD); g.add_uint32("rtl.intermediate", FF)
    g.add_float32("rtl.rope_base", base); g.add_float32("rtl.rms_eps", eps)
    g.add_uint32("T", T)
    for li, lw in enumerate(layers):
        b = f"rtl.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("rtl.output_norm.weight", on)
    g.add_tensor("in", in_vecs)
    g.add_tensor("out", outs)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_rt_embeddings(path):
    """RtEmbeddings parity reference (tiny). 4 global tables (1 text + 3 audio)
    + 3 local tables. embed_sum[s] = Σ_c gtables_c[ids[s,c]] (text c=0 INCLUDED);
    embed_local_one(j=1, code=2) = ltables[1][2].
    """
    rng=np.random.default_rng(53); H,CH,TV,AV,S,NL=4,4,6,5,2,3
    g0=(rng.standard_normal((TV,H))).astype(np.float32)
    gaud=[(rng.standard_normal((AV,H))).astype(np.float32) for _ in range(CH-1)]
    gtables=[g0]+gaud
    ltables=[(rng.standard_normal((AV,H))).astype(np.float32) for _ in range(NL)]
    ids=np.zeros((S,CH),np.int32); ids[0]=[1,0,2,3]; ids[1]=[5,3,1,0]
    summ=np.zeros((S,H),np.float32)
    for s in range(S):
        for c in range(CH): summ[s]+=gtables[c][ids[s,c]]
    one=ltables[1][2].copy()  # j=1, code=2
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("CH",CH),("TV",TV),("AV",AV),("S",S),("NL",NL)]: g.add_uint32(k,v)
    g.add_tensor("rt.embed.0.weight",g0)
    for i in range(CH-1): g.add_tensor(f"rt.embed.{i+1}.weight",gaud[i])
    for j in range(NL): g.add_tensor(f"rtl.embed.{j}.weight",ltables[j])
    g.add_tensor("ids",ids); g.add_tensor("sum",summ); g.add_tensor("one",one)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_nano_embed(path):
    """NanoEmbeddings parity reference (tiny). 1 text table + 16 audio tables,
    summed per 17-wide row. Audio tables have AUDIO_VOCAB rows ONLY (NO pad row):
    an audio id == AUDIO_PAD (=4 here) contributes ZERO (skipped, never gathered).
      sum_ref[s] = text[rows[s,0]] + Σ_{c=0..15} audio_c[rows[s,1+c]] if !=pad
      audio_one_ref = audio[c_sample][code_sample]; text_one_ref = text[id_sample]
    Tables rounded to 4 dp so the raw ->data gathers are byte-stable.
    """
    rng=np.random.default_rng(64)
    H,TEXT,AV,PAD,NVQ,S=8,12,4,4,16,2   # AV==PAD==4 (codes 0..3, pad sentinel 4)
    text=np.round(rng.standard_normal((TEXT,H)),4).astype(np.float32)
    aud=[np.round(rng.standard_normal((AV,H)),4).astype(np.float32) for _ in range(NVQ)]
    # rows: [S, 17] -> col 0 text id (0..11); cols 1..16 audio codes (0..3) or pad 4.
    rows=np.zeros((S,1+NVQ),np.int32)
    # row 0: text id 1, audio codes 0..3 cycling, with a couple pad (4) masks.
    rows[0,0]=1
    for c in range(NVQ): rows[0,1+c]=c%AV
    rows[0,1+2]=PAD; rows[0,1+7]=PAD          # exercise pad-masking (channels 2,7)
    # row 1: text id 11, different codes, one pad.
    rows[1,0]=11
    for c in range(NVQ): rows[1,1+c]=(c+1)%AV
    rows[1,1+5]=PAD                           # exercise pad-masking (channel 5)
    sum_ref=np.zeros((S,H),np.float32)
    for s in range(S):
        sum_ref[s]=text[rows[s,0]].copy()
        for c in range(NVQ):
            code=int(rows[s,1+c])
            if code==PAD: continue            # pad -> skip (zero embedding)
            sum_ref[s]+=aud[c][code]
    c_sample,code_sample,id_sample=3,2,11
    audio_one_ref=aud[c_sample][code_sample].copy()
    text_one_ref=text[id_sample].copy()
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("S",S),("nano.audio_pad",PAD),
                ("c_sample",c_sample),("code_sample",code_sample),
                ("id_sample",id_sample)]: g.add_uint32(k,v)
    g.add_tensor("nano.embed.0.weight",text)
    for c in range(NVQ): g.add_tensor(f"nano.embed.{c+1}.weight",aud[c])
    g.add_tensor("rows",rows)
    g.add_tensor("sum_ref",sum_ref)
    g.add_tensor("audio_one_ref",audio_one_ref)
    g.add_tensor("text_one_ref",text_one_ref)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_delay_embeddings(path):
    """33-table sum-of-embeddings lookup reference (tiny). Port of
    embedding.py::_lookup: embed[s] = text[ids[s,0]] + Σ aud[i][ids[s,1+i]].
    """
    rng=np.random.default_rng(21); H,NVQ,TV,AV,S=4,3,5,4,2
    text=(rng.standard_normal((TV,H))).astype(np.float32)
    aud=[(rng.standard_normal((AV,H))).astype(np.float32) for _ in range(NVQ)]
    ids=np.zeros((S,1+NVQ),np.int32); ids[0]=[1,0,2,3]; ids[1]=[4,3,1,0]
    out=np.zeros((S,H),np.float32)
    for s in range(S):
        out[s]=text[ids[s,0]].copy()
        for i in range(NVQ): out[s]+=aud[i][ids[s,1+i]]
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("NVQ",NVQ),("TV",TV),("AV",AV),("S",S)]: g.add_uint32(k,v)
    g.add_tensor("de.embed_tokens.weight",text)
    for i in range(NVQ): g.add_tensor(f"de.emb_ext.{i}.weight",aud[i])
    g.add_tensor("ids",ids); g.add_tensor("out",out)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_local_embeddings(path):
    """embedding_list lookup reference (tiny). Channels = 1 text + 3 audio.
    embed_sum[s] = Σ_c table_c[ids[s,c]] (text c=0 INCLUDED in the sum);
    embed_one(channel=2, code=1) = aud[1][1].
    """
    rng=np.random.default_rng(46); H,CH,TV,AV,S=4,4,5,4,2
    t0=(rng.standard_normal((TV,H))).astype(np.float32)
    aud=[(rng.standard_normal((AV,H))).astype(np.float32) for _ in range(CH-1)]
    tables=[t0]+aud
    ids=np.zeros((S,CH),np.int32); ids[0]=[1,0,2,3]; ids[1]=[4,3,1,0]
    summ=np.zeros((S,H),np.float32)
    for s in range(S):
        for c in range(CH): summ[s]+=tables[c][ids[s,c]]
    one=aud[1][1].copy()  # channel=2 (aud index 1), code=1
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("CH",CH),("TV",TV),("AV",AV),("S",S)]: g.add_uint32(k,v)
    g.add_tensor("lc.embed.0.weight",t0)
    for i in range(CH-1): g.add_tensor(f"lc.embed.{i+1}.weight",aud[i])
    g.add_tensor("ids",ids); g.add_tensor("sum",summ); g.add_tensor("one",one)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_lm_heads(path):
    """Text head + N_VQ audio heads -> logits, with pad-slot masking (tiny).
    Port of lm_heads.py: text_logits = hidden@text_w.T; audio_logits[i] =
    hidden@audio_w[i].T; then mask the pad slot to -inf. AUDIO_PAD_CODE=1024
    is out of range for AV=5, so the fixture masks the LAST slot (AV-1=4),
    exercising the loader's out-of-range fallback branch.
    """
    rng=np.random.default_rng(22); H,TV,NVQ,AV=4,6,3,5
    tw=(rng.standard_normal((TV,H))).astype(np.float32)
    aw=[(rng.standard_normal((AV,H))).astype(np.float32) for _ in range(NVQ)]
    hid=(rng.standard_normal(H)).astype(np.float32)
    tl=(hid@tw.T).astype(np.float32)
    al=np.stack([hid@aw[i].T for i in range(NVQ)]).astype(np.float32)  # (NVQ,AV)
    al[:, AV-1]=-np.inf  # fixture masks last index (stands in for AUDIO_PAD_CODE)
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("TV",TV),("NVQ",NVQ),("AV",AV)]: g.add_uint32(k,v)
    g.add_tensor("de.lm_head_text.weight",tw)
    for i in range(NVQ): g.add_tensor(f"de.lm_head_audio.{i}.weight",aw[i])
    g.add_tensor("hidden",hid); g.add_tensor("text_logits",tl); g.add_tensor("audio_logits",al)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_rt_heads(path):
    """RtHeads parity: 16 per-codebook bias-free linear heads (tiny stand-in).
    logits[i] = h @ head[i].T (NO norm, NO pad mask). Reference logits1 for
    head i=1. hidden=4, n_heads=3 (stand-in for 16), audio_vocab=5.
    """
    rng=np.random.default_rng(54); H,NH,AV=4,3,5
    heads=[(rng.standard_normal((AV,H))*0.3).astype(np.float32) for _ in range(NH)]
    h=(rng.standard_normal(H)).astype(np.float32)
    logits1=(h@heads[1].T).astype(np.float32)
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("NH",NH),("AV",AV)]: g.add_uint32(k,v)
    for i in range(NH): g.add_tensor(f"rtl.head.{i}.weight",heads[i])
    g.add_tensor("h",h); g.add_tensor("logits1",logits1)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_nano_heads(path):
    """NanoHeads parity (V4 MossTTSNano): 1 text head + 16 audio heads, applied
    to the LOCAL depth transformer hidden (output_norm already applied THERE, so
    NO norm and NO pad mask here). text_logits = h @ text.T (decision token);
    audio_c_ref = h @ audio[c_sample].T for c_sample=2.
    hidden=6, text_vocab=10, n_audio=16, audio_vocab=5. Weights stored in ggml
    orientation (ne0=H, ne1=vocab): numpy arrays shaped [vocab, H], row r = data+r*H.
    """
    rng=np.random.default_rng(74); H,TV,N_VQ,AV=6,10,16,5; c_sample=2
    text=(rng.standard_normal((TV,H))*0.3).astype(np.float32)
    audio=[(rng.standard_normal((AV,H))*0.3).astype(np.float32) for _ in range(N_VQ)]
    h=(rng.standard_normal(H)).astype(np.float32)
    text_logits_ref=(h@text.T).astype(np.float32)
    audio_c_ref=(h@audio[c_sample].T).astype(np.float32)
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("TV",TV),("N_VQ",N_VQ),("AV",AV),("c_sample",c_sample)]:
        g.add_uint32(k,v)
    g.add_tensor("nano.head.text.weight",text)
    for i in range(N_VQ): g.add_tensor(f"nano.head.audio.{i}.weight",audio[i])
    g.add_tensor("h",h)
    g.add_tensor("text_logits_ref",text_logits_ref)
    g.add_tensor("audio_c_ref",audio_c_ref)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_moss_mlp(path):
    rng=np.random.default_rng(41); IN,FF,OUT,T=4,6,5,2
    gate=(rng.standard_normal((FF,IN))*0.3).astype(np.float32); up=(rng.standard_normal((FF,IN))*0.3).astype(np.float32); down=(rng.standard_normal((OUT,FF))*0.3).astype(np.float32)
    x=(rng.standard_normal((T,IN))).astype(np.float32)
    def silu(z): return z/(1+np.exp(-z))
    y=(silu(x@gate.T)*(x@up.T))@down.T
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("IN",IN),("FF",FF),("OUT",OUT),("T",T)]: g.add_uint32(k,v)
    for nm,t in [("gate",gate),("up",up),("down",down),("x",x),("y",y.astype(np.float32))]: g.add_tensor(nm,t)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_local_adapters(path):
    """LocalAdapters parity: shared in-MLP (to_local) + per-channel out-MLP ->
    RMSNorm*head_norm -> lm_head (head_logits, pad-masked for audio channels).

    Tiny: hidden=4, local_hidden=3, ff=6, channels=3 (1 text + 2 audio),
    text_vocab=5, audio_vocab=5. AUDIO_PAD_CODE=1024 >= 5 -> the loader falls
    back to masking the LAST slot (AV-1=4), the fixture's pad stand-in.
    """
    rng=np.random.default_rng(47); H,LH,FF,CH,TV,AV=4,3,6,3,5,5
    def W(o,i): return (rng.standard_normal((o,i))*0.3).astype(np.float32)
    def silu(z): return z/(1+np.exp(-z))
    def mlp(g,u,d,x): return (silu(x@g.T)*(x@u.T))@d.T
    ing=W(FF,H); inu=W(FF,H); ind=W(LH,FF)
    outg=[W(FF,LH) for _ in range(CH)]; outu=[W(FF,LH) for _ in range(CH)]; outd=[W(H,FF) for _ in range(CH)]
    hn=[(rng.standard_normal(H)*0.5+1).astype(np.float32) for _ in range(CH)]
    lmh=[W(TV if i==0 else AV, H) for i in range(CH)]
    hv=(rng.standard_normal(H)).astype(np.float32)
    local_vec=mlp(ing,inu,ind,hv[None,:])[0]   # (LH,)
    lo=(rng.standard_normal(LH)).astype(np.float32)
    ch=1
    o=mlp(outg[ch],outu[ch],outd[ch],lo[None,:])[0]   # (H,)
    o=(o/np.sqrt((o**2).mean()+1e-6))*hn[ch]
    logits1=(o@lmh[ch].T).astype(np.float32); logits1[AV-1]=-np.inf  # pad idx 4
    g=gguf.GGUFWriter(path,"moss-tts-fixture")
    for k,v in [("H",H),("LH",LH),("FF",FF),("CH",CH),("TV",TV),("AV",AV)]: g.add_uint32(k,v)
    g.add_tensor("lc.in_mlp.gate.weight",ing); g.add_tensor("lc.in_mlp.up.weight",inu); g.add_tensor("lc.in_mlp.down.weight",ind)
    for i in range(CH):
        g.add_tensor(f"lc.out_mlp.{i}.gate.weight",outg[i]); g.add_tensor(f"lc.out_mlp.{i}.up.weight",outu[i]); g.add_tensor(f"lc.out_mlp.{i}.down.weight",outd[i])
        g.add_tensor(f"lc.head_norm.{i}.weight",hn[i]); g.add_tensor(f"lc.lm_head.{i}.weight",lmh[i])
    g.add_tensor("hidden_vec",hv.astype(np.float32)); g.add_tensor("local_vec",local_vec.astype(np.float32))
    g.add_tensor("local_out",lo.astype(np.float32)); g.add_tensor("logits1",logits1.astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_local_tiny_model(path):
    """Tiny but STRUCTURALLY COMPLETE MossTTSLocal model + a numpy `_sample`
    depth-loop reference (GREEDY, 2 timesteps). This is the V2 keystone fixture:
    it exercises the GLOBAL qwen3 backbone + the LOCAL no-RoPE depth transformer
    + the embedding_list + the in/out adapters + the per-channel heads + the
    full time x depth wiring TOGETHER, on CPU, without the 1.7B checkpoint.

    Faithful transcription of modeling_moss_tts.py::_sample (lines ~393-423):
      Per timestep:
        global_hidden = qwen3(use_rope)+output_norm over the growing time
                        sequence, last row.   (full causal recompute == the
                        C++ prefill-then-decode_one)
        cur = in_mlp(global_hidden)                       # speech_embedding_to_local_mlp
        local_seq = []
        for i in 0..channels-1:
            local_seq.append(cur)
            h = local_qwen3(no_rope)+output_norm over local_seq, last row
            o = rms_norm(out_mlp[i](h)) * head_norm[i]
            logit = o @ lm_head[i].T
            if i != 0: logit[pad_idx] = -inf    # pad_idx = audio_vocab-1 (tiny)
            code = argmax(logit)                            # greedy/deterministic
            cur = in_mlp(embed[i][code])                    # re-embed feedback
        next = (code_0..code_{channels-1}); input_ids.append(next)

    Tiny dims (small but exercising the real layout incl. global/local split):
      GLOBAL qwen3: hidden=8, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=4,
                    ff=16 (n_heads*head_dim==8==hidden ok for global).
      LOCAL:        hidden=6, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=4,
                    ff=12 (n_heads*head_dim==8 != hidden==6, mirrors real model).
      channels=3 (1 text + 2 audio); text_vocab=10, audio_vocab=5.
      in_mlp:  hidden8 -> additional_mlp_ffn=6 -> local_hidden=6.
      out_mlp: local6 -> 6 -> hidden8 (per channel).
    Tiny pad handling: audio_vocab=5 -> embed/head rows 0..4; pad_code=4
    (= audio_vocab-1). The prompt's audio channels use pad_code=4 (a valid embed
    row). head_logits masks slot audio_vocab-1 to -inf for audio channels (the
    same fallback the C++ LocalAdapters takes when AUDIO_PAD_CODE >= audio_vocab),
    so generated audio codes land in [0, audio_vocab-1).
    """
    rng = np.random.default_rng(53)
    # --- global qwen3 backbone ---
    GH, GNH, GNKV, GHD, GFF, GNL = 8, 2, 1, 4, 16, 2
    base, eps = 10000.0, 1e-6
    ghp = dict(H=GH, NH=GNH, NKV=GNKV, HD=GHD, FF=GFF, base=base, eps=eps)
    # --- local depth transformer ---
    LH, LNH, LNKV, LHD, LFF, LNL = 6, 2, 1, 4, 12, 2
    assert LNH * LHD != LH, "local fixture must exercise n_heads*head_dim != hidden"
    lhp = dict(H=LH, NH=LNH, NKV=LNKV, HD=LHD, FF=LFF, base=base, eps=eps)
    # --- channels / vocab / adapters ---
    CH, TV, AV = 3, 10, 5
    ADD_FF = 6                 # in_mlp intermediate (additional_mlp_ffn)
    OUT_FF = 6                 # out_mlp intermediate
    pad_code = AV - 1          # tiny pad stand-in (= 4)

    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)
    def silu(z): return z / (1 + np.exp(-z))
    def mlp(gw, uw, dw, x):     # SwiGLU: (silu(x@g.T)*(x@u.T))@d.T ; x:(...,in)
        return (silu(x @ gw.T) * (x @ uw.T)) @ dw.T
    def rms_vec(v, w):         # rms_norm over last axis * weight, for a 1-D vec
        return (v / np.sqrt((v ** 2).mean() + eps)) * w

    def make_layers(hp, n):
        H, NH, NKV, HD, FF = hp["H"], hp["NH"], hp["NKV"], hp["HD"], hp["FF"]
        ls = []
        for _ in range(n):
            ls.append(dict(
                an=Vn(H), fn=Vn(H),
                wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H),
                wo=W(H, NH * HD), qn=Vn(HD), kn=Vn(HD),
                wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))
        return ls

    glayers = make_layers(ghp, GNL)
    gon = Vn(GH)                                  # global output_norm
    llayers = make_layers(lhp, LNL)
    lon = Vn(LH)                                  # local output_norm

    # embedding_list: text (TV,GH) + audio (AV,GH) x (CH-1)
    embed = [W(TV, GH)] + [W(AV, GH) for _ in range(CH - 1)]
    # in_mlp (shared): GH -> ADD_FF -> LH
    ing, inu, ind = W(ADD_FF, GH), W(ADD_FF, GH), W(LH, ADD_FF)
    # out_mlp per channel: LH -> OUT_FF -> GH
    outg = [W(OUT_FF, LH) for _ in range(CH)]
    outu = [W(OUT_FF, LH) for _ in range(CH)]
    outd = [W(GH, OUT_FF) for _ in range(CH)]
    head_norm = [Vn(GH) for _ in range(CH)]
    lm_head = [W(TV if i == 0 else AV, GH) for i in range(CH)]

    def to_local(vec):                            # GH -> LH (1-D)
        return mlp(ing, inu, ind, vec[None, :])[0]

    def head_logits(i, h_local):                  # h_local:(LH,) -> logits
        o = mlp(outg[i], outu[i], outd[i], h_local[None, :])[0]   # (GH,)
        o = rms_vec(o, head_norm[i])
        logit = (o @ lm_head[i].T).astype(np.float32)             # (V,)
        if i != 0:
            logit = logit.copy(); logit[pad_code] = -np.inf
        return logit

    def global_forward(ids):                      # ids:(S,CH) -> last hidden (GH,)
        S = ids.shape[0]
        emb = np.zeros((S, GH), np.float32)
        for s in range(S):
            for c in range(CH):
                emb[s] += embed[c][ids[s, c]]
        h = emb
        for lw in glayers:
            h = _qwen3_layer_np(h, lw, ghp, use_rope=True)
        h = (h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)) * gon
        return h[-1].astype(np.float32)

    def local_forward_last(local_seq):            # list of (LH,) -> last hidden
        h = np.stack(local_seq, axis=0)           # (t, LH)
        for lw in llayers:
            h = _qwen3_layer_np(h, lw, lhp, use_rope=False)
        h = (h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)) * lon
        return h[-1].astype(np.float32)

    # --- fixed prompt: S=3, channels=3. text in [0,TV); audio channels = pad. ---
    S = 3
    input_ids = np.zeros((S, CH), np.int32)
    input_ids[:, 0] = [2, 7, 1]                   # text ids
    input_ids[:, 1] = pad_code
    input_ids[:, 2] = pad_code

    # --- the depth loop, GREEDY, 2 timesteps ---
    cur_ids = input_ids.copy()
    expected_codes = np.zeros((2, CH), np.int32)
    t0_logits = [None] * CH
    for ts in range(2):
        gh = global_forward(cur_ids)
        cur = to_local(gh)
        local_seq = []
        codes = np.zeros(CH, np.int32)
        for i in range(CH):
            local_seq.append(cur)
            h = local_forward_last(local_seq)
            logit = head_logits(i, h)
            if ts == 0:
                t0_logits[i] = logit.astype(np.float32)
            code = int(np.argmax(logit))
            codes[i] = code
            cur = to_local(embed[i][code])
        expected_codes[ts] = codes
        cur_ids = np.concatenate([cur_ids, codes[None, :]], axis=0)

    # --- dump ---
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    # global qwen3 metadata
    g.add_uint32("qwen3.hidden", GH); g.add_uint32("qwen3.n_layers", GNL)
    g.add_uint32("qwen3.n_heads", GNH); g.add_uint32("qwen3.n_kv_heads", GNKV)
    g.add_uint32("qwen3.head_dim", GHD); g.add_uint32("qwen3.intermediate", GFF)
    g.add_float32("qwen3.rope_base", base); g.add_float32("qwen3.rms_eps", eps)
    g.add_uint32("qwen3.text_vocab", TV)
    # local metadata
    g.add_uint32("local.hidden", LH); g.add_uint32("local.n_layers", LNL)
    g.add_uint32("local.n_heads", LNH); g.add_uint32("local.n_kv_heads", LNKV)
    g.add_uint32("local.head_dim", LHD); g.add_uint32("local.intermediate", LFF)
    g.add_float32("local.rms_eps", eps)
    # lc metadata
    g.add_uint32("lc.n_vq", CH - 1); g.add_uint32("lc.audio_vocab", AV)
    g.add_uint32("lc.additional_mlp_ffn", ADD_FF); g.add_uint32("lc.sample_rate", 24000)
    g.add_uint32("S", S)

    for li, lw in enumerate(glayers):
        b = f"qwen3.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("qwen3.output_norm.weight", gon)

    for li, lw in enumerate(llayers):
        b = f"local.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("local.output_norm.weight", lon)

    for i in range(CH):
        g.add_tensor(f"lc.embed.{i}.weight", embed[i])
    g.add_tensor("lc.in_mlp.gate.weight", ing)
    g.add_tensor("lc.in_mlp.up.weight",   inu)
    g.add_tensor("lc.in_mlp.down.weight", ind)
    for i in range(CH):
        g.add_tensor(f"lc.out_mlp.{i}.gate.weight", outg[i])
        g.add_tensor(f"lc.out_mlp.{i}.up.weight",   outu[i])
        g.add_tensor(f"lc.out_mlp.{i}.down.weight", outd[i])
        g.add_tensor(f"lc.head_norm.{i}.weight",    head_norm[i])
        g.add_tensor(f"lc.lm_head.{i}.weight",      lm_head[i])

    g.add_tensor("input_ids", input_ids)                      # (S, CH) i32
    g.add_tensor("expected_codes", expected_codes)            # (2, CH) i32
    for i in range(CH):
        # Round reference logits to 4 dp for bit-reproducibility: BLAS matmul
        # accumulation-order noise (~1e-7) flips low float bits across regens.
        # ±5e-5 quantization is far under the test's 1e-3 tol. -inf pad slots
        # are preserved exactly by np.round.
        g.add_tensor(f"t0_logit.{i}", np.round(t0_logits[i], 4).astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_local_v15_tiny_model(path):
    """Tiny but STRUCTURALLY COMPLETE MossTTSLocal-**v1.5** model fixture.

    This DEFINES the v1.5 GGUF schema (the contract the C++ v1.5 tests bind to).
    It is the SAME MossTTSLocal layout as w_local_tiny_model -- global qwen3
    backbone + no-RoPE local depth transformer + embedding_list + shared in-MLP
    + per-channel out-MLPs / head-norms / lm-heads -- PLUS the two v1.5 additions:

      * metadata flags  lc.local_text_head_mode=1  (binary channel-0 decision
        head) and  lc.stereo=1  (48 kHz stereo output), plus the metadata-driven
        900-series special-token ids, lc.sample_rate=48000 and lc.audio_pad_code=5.
      * NEW tensor  lc.local_text_head.weight  (ne0=local_hidden=16, ne1=2): a
        direct 2-wide Linear(local_hidden, 2) decision head applied to the local
        hidden (NO out_mlp/head_norm), mirroring the Nano decision-token head.

    Tiny dims (small but exercising the real global/local split + v1.5 flags):
      GLOBAL qwen3: hidden=32, 2 layers, n_heads=4, n_kv_heads=2, head_dim=8,
                    intermediate=64, text_vocab=64, rope_base=1e6, rms_eps=1e-6.
      LOCAL:        hidden=16, 1 layer, n_heads=2, n_kv_heads=2, head_dim=8,
                    intermediate=32.
      n_vq=4 -> channels=5 (1 text + 4 audio); audio_vocab=6 (5 codes + pad 5).

    Shape conventions (identical to w_local_tiny_model, W(o,i) -> ggml ne0=i,ne1=o):
      lc.embed.0.weight   : (text_vocab=64, hidden=32) -> ggml ne0=32, ne1=64
      lc.embed.{1..4}.weight : (audio_vocab=6, hidden=32) -> ggml ne0=32, ne1=6
      lc.lm_head.0.weight : (text_vocab=64, hidden=32)  (full text head; present
                            but unused by the C++ in binary mode)
      lc.lm_head.{1..4}.weight : (audio_vocab=6, hidden=32)
      lc.local_text_head.weight : (2, local_hidden=16) -> ggml ne0=16, ne1=2

    Byte-exact reference anchors (correct-by-construction; no forward needed --
    they exercise ONLY the adapter/head weights so they carry no ambiguous
    multi-timestep depth-loop feedback semantics):
      probe.local_hidden        [local_hidden=16]  a known local-hidden vector
      probe.local_text_logits   [2]  = probe @ local_text_head.T (the NEW head)
      probe.head_logits.0       [text_vocab=64]  full text head(probe) via the
                                out_mlp/head_norm/lm_head path
      probe.head_logits.{1..4}  [audio_vocab=6]  audio head(probe) with the pad
                                slot (audio_vocab-1) masked to -inf -- mirroring
                                w_local_tiny_model.head_logits.
    input_ids [S=3, channels=5] is a valid tiny prompt (text ids < text_vocab;
    audio channels = pad_code) so the C++ decode loop can be driven.
    """
    rng = np.random.default_rng(215)
    # --- global qwen3 backbone ---
    GH, GNH, GNKV, GHD, GFF, GNL = 32, 4, 2, 8, 64, 2
    base, eps = 1e6, 1e-6
    # --- local depth transformer (1 layer) ---
    LH, LNH, LNKV, LHD, LFF, LNL = 16, 2, 2, 8, 32, 1
    # --- channels / vocab / adapters ---
    CH, TV, AV = 5, 64, 6
    ADD_FF = 24                # in_mlp intermediate (additional_mlp_ffn)
    OUT_FF = 24                # out_mlp intermediate
    pad_code = AV - 1          # 5 (= audio_vocab-1)

    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)
    def silu(z): return z / (1 + np.exp(-z))
    def mlp(gw, uw, dw, x):     # SwiGLU: (silu(x@g.T)*(x@u.T))@d.T ; x:(...,in)
        return (silu(x @ gw.T) * (x @ uw.T)) @ dw.T
    def rms_vec(v, w):         # rms_norm over last axis * weight, for a 1-D vec
        return (v / np.sqrt((v ** 2).mean() + eps)) * w

    def make_layers(hp, n):
        H, NH, NKV, HD, FF = hp["H"], hp["NH"], hp["NKV"], hp["HD"], hp["FF"]
        ls = []
        for _ in range(n):
            ls.append(dict(
                an=Vn(H), fn=Vn(H),
                wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H),
                wo=W(H, NH * HD), qn=Vn(HD), kn=Vn(HD),
                wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))
        return ls

    ghp = dict(H=GH, NH=GNH, NKV=GNKV, HD=GHD, FF=GFF, base=base, eps=eps)
    lhp = dict(H=LH, NH=LNH, NKV=LNKV, HD=LHD, FF=LFF, base=base, eps=eps)
    glayers = make_layers(ghp, GNL); gon = Vn(GH)     # global output_norm
    llayers = make_layers(lhp, LNL); lon = Vn(LH)     # local output_norm

    # embedding_list: text (TV,GH) + audio (AV,GH) x (CH-1)
    embed = [W(TV, GH)] + [W(AV, GH) for _ in range(CH - 1)]
    # in_mlp (shared): GH -> ADD_FF -> LH
    ing, inu, ind = W(ADD_FF, GH), W(ADD_FF, GH), W(LH, ADD_FF)
    # out_mlp per channel: LH -> OUT_FF -> GH
    outg = [W(OUT_FF, LH) for _ in range(CH)]
    outu = [W(OUT_FF, LH) for _ in range(CH)]
    outd = [W(GH, OUT_FF) for _ in range(CH)]
    head_norm = [Vn(GH) for _ in range(CH)]
    lm_head = [W(TV if i == 0 else AV, GH) for i in range(CH)]
    # NEW v1.5 tensor: direct 2-wide decision head on the local hidden.
    local_text_head = W(2, LH)                    # numpy (2,16) -> ggml ne0=16, ne1=2

    def head_logits(i, h_local):                  # h_local:(LH,) -> logits
        o = mlp(outg[i], outu[i], outd[i], h_local[None, :])[0]   # (GH,)
        o = rms_vec(o, head_norm[i])
        logit = (o @ lm_head[i].T).astype(np.float32)             # (V,)
        if i != 0:
            logit = logit.copy(); logit[pad_code] = -np.inf
        return logit

    # --- byte-exact reference anchors (rounded 4 dp for reproducibility) ---
    probe = (rng.standard_normal(LH) * 0.5).astype(np.float32)             # (LH,)
    probe_lt_logits = np.round(probe @ local_text_head.T, 4).astype(np.float32)  # (2,)
    probe_head = [np.round(head_logits(i, probe), 4).astype(np.float32) for i in range(CH)]

    # --- fixed prompt: S=3, channels=5. text in [0,TV); audio channels = pad. ---
    S = 3
    input_ids = np.zeros((S, CH), np.int32)
    input_ids[:, 0] = [2, 7, 1]                   # text ids (< text_vocab)
    for c in range(1, CH):
        input_ids[:, c] = pad_code

    # --- dump ---
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    # global qwen3 metadata
    g.add_uint32("qwen3.hidden", GH); g.add_uint32("qwen3.n_layers", GNL)
    g.add_uint32("qwen3.n_heads", GNH); g.add_uint32("qwen3.n_kv_heads", GNKV)
    g.add_uint32("qwen3.head_dim", GHD); g.add_uint32("qwen3.intermediate", GFF)
    g.add_float32("qwen3.rope_base", base); g.add_float32("qwen3.rms_eps", eps)
    g.add_uint32("qwen3.text_vocab", TV)
    # local metadata
    g.add_uint32("local.hidden", LH); g.add_uint32("local.n_layers", LNL)
    g.add_uint32("local.n_heads", LNH); g.add_uint32("local.n_kv_heads", LNKV)
    g.add_uint32("local.head_dim", LHD); g.add_uint32("local.intermediate", LFF)
    g.add_float32("local.rms_eps", eps)
    # lc metadata (v1.5)
    g.add_uint32("lc.n_vq", CH - 1); g.add_uint32("lc.audio_vocab", AV)
    g.add_uint32("lc.additional_mlp_ffn", ADD_FF)
    g.add_uint32("lc.sample_rate", 48000)
    g.add_uint32("lc.audio_pad_code", pad_code)
    g.add_uint32("lc.audio_start_token_id", 900)
    g.add_uint32("lc.audio_end_token_id", 901)
    g.add_uint32("lc.audio_user_slot_token_id", 902)
    g.add_uint32("lc.audio_assistant_gen_slot_token_id", 903)
    g.add_uint32("lc.im_start_token_id", 904)
    g.add_uint32("lc.im_end_token_id", 905)
    g.add_uint32("lc.pad_token_id", 906)
    g.add_uint32("lc.local_text_head_mode", 1)    # NEW: binary channel-0 head
    g.add_uint32("lc.stereo", 1)                  # NEW: 48 kHz stereo output
    g.add_uint32("S", S)

    for li, lw in enumerate(glayers):
        b = f"qwen3.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("qwen3.output_norm.weight", gon)

    for li, lw in enumerate(llayers):
        b = f"local.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("local.output_norm.weight", lon)

    for i in range(CH):
        g.add_tensor(f"lc.embed.{i}.weight", embed[i])
    g.add_tensor("lc.in_mlp.gate.weight", ing)
    g.add_tensor("lc.in_mlp.up.weight",   inu)
    g.add_tensor("lc.in_mlp.down.weight", ind)
    for i in range(CH):
        g.add_tensor(f"lc.out_mlp.{i}.gate.weight", outg[i])
        g.add_tensor(f"lc.out_mlp.{i}.up.weight",   outu[i])
        g.add_tensor(f"lc.out_mlp.{i}.down.weight", outd[i])
        g.add_tensor(f"lc.head_norm.{i}.weight",    head_norm[i])
        g.add_tensor(f"lc.lm_head.{i}.weight",      lm_head[i])
    # NEW v1.5 tensor: 2-wide binary decision head (ne0=local_hidden=16, ne1=2).
    g.add_tensor("lc.local_text_head.weight", local_text_head)

    g.add_tensor("input_ids", input_ids)                      # (S, CH) i32
    g.add_tensor("probe.local_hidden", probe)                 # (LH,)
    g.add_tensor("probe.local_text_logits", probe_lt_logits)  # (2,)
    for i in range(CH):
        g.add_tensor(f"probe.head_logits.{i}", probe_head[i])
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_rt_tiny_model(path):
    """Tiny but STRUCTURALLY COMPLETE MossTTSRealtime model + a numpy `_sample`
    depth-loop reference (GREEDY, 2 timesteps). This is the V3 keystone fixture:
    it exercises the GLOBAL qwen3 backbone + the LOCAL RoPE depth transformer
    (rtl) + the 17-channel(here 4) embed-sum + the per-codebook rtl.embed
    re-embed + the per-codebook rtl.head + the full time x depth wiring TOGETHER,
    on CPU, without the 1.7B checkpoint.

    Faithful transcription of inferencer.py::generate_local_transformer
    (~354-409) + modeling_mossttsrealtime_local.py::forward. UNLIKE the V2 local
    model there are NO in/out adapter MLPs and NO head norm / pad mask: the depth
    transformer's post-final-norm hidden feeds the per-codebook linear head
    directly, and depth 0's input IS the global hidden (requires
    global_hidden == local_hidden).

      Per timestep:
        global_hidden = qwen3(use_rope=True)+output_norm over the growing time
                        sequence, last row.  (full causal recompute == the C++
                        prefill-then-decode_one)
        rtl.reset(); in = global_hidden               # depth-0 input, NO projection
        local_seq = []
        for i in 0..rvq-1:
            local_seq.append(in)
            h = rtl_qwen3(use_rope=True)+rtl.output_norm over local_seq, last row
            logit = h @ rtl.head[i].T                  # NO norm, NO pad mask
            code = argmax(logit)                       # greedy/deterministic
            if i+1 < rvq:
                in = rtl.embed[i][code]                # re-embed; table idx = i
        next = (code_0..code_{rvq-1})
        next global input row = [next_text[ts], code_0, code_1, code_2]  # 4 channels

    Tiny dims (rvq=3, channels=4):
      GLOBAL qwen3: hidden=8, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=4,
                    ff=16.
      LOCAL  rtl:   hidden=8 (== global hidden, REQUIRED for the depth-0
                    injection), n_layers=2, n_heads=2, n_kv_heads=1, head_dim=4,
                    ff=12. (n_heads*head_dim==8==hidden here; the mismatch path is
                    covered by test_rt_local.)
      channels=4 (1 text + 3 audio); text_vocab=10, audio_vocab=6.
    Tiny pad/bos/eos: audio_vocab=6 -> rows 0..5 = codes 0..3 + bos 4 + eos 5.
    AUDIO_PAD=3 is a valid embed row used for the prompt's audio channels (a real
    code slot, not a frozen-zero pad — keeps the tiny model's embed-sum
    non-trivial). Generated codes are argmax over the full 6-wide head (no
    masking), matching the RT depth loop which samples bos/eos/codes freely.
    """
    rng = np.random.default_rng(73)
    base, eps = 10000.0, 1e-6
    # --- global qwen3 backbone ---
    GH, GNH, GNKV, GHD, GFF, GNL = 8, 2, 1, 4, 16, 2
    ghp = dict(H=GH, NH=GNH, NKV=GNKV, HD=GHD, FF=GFF, base=base, eps=eps)
    # --- local depth transformer (rtl): hidden MUST equal global hidden ---
    LH, LNH, LNKV, LHD, LFF, LNL = 8, 2, 1, 4, 12, 2
    assert LH == GH, "rt depth-0 injection requires local hidden == global hidden"
    lhp = dict(H=LH, NH=LNH, NKV=LNKV, HD=LHD, FF=LFF, base=base, eps=eps)
    # --- channels / vocab ---
    RVQ = 3
    CH = 1 + RVQ               # 4 (1 text + 3 audio)
    TV, AV = 10, 6             # text_vocab, audio_vocab (codes 0..3 + bos4 + eos5)
    AUDIO_PAD = 3              # a valid embed row used for the prompt audio channels

    def W(o, i): return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)
    def Vn(n):   return (rng.standard_normal(n) * 0.5 + 1).astype(np.float32)

    def make_layers(hp, n):
        H, NH, NKV, HD, FF = hp["H"], hp["NH"], hp["NKV"], hp["HD"], hp["FF"]
        ls = []
        for _ in range(n):
            ls.append(dict(
                an=Vn(H), fn=Vn(H),
                wq=W(NH * HD, H), wk=W(NKV * HD, H), wv=W(NKV * HD, H),
                wo=W(H, NH * HD), qn=Vn(HD), kn=Vn(HD),
                wg=W(FF, H), wu=W(FF, H), wd=W(H, FF)))
        return ls

    glayers = make_layers(ghp, GNL)
    gon = Vn(GH)                                  # global output_norm
    llayers = make_layers(lhp, LNL)
    lon = Vn(LH)                                  # rtl output_norm

    # rt.embed: channel 0 = text (TV, GH); channels 1..RVQ = audio (AV, GH).
    rt_embed = [W(TV, GH)] + [W(AV, GH) for _ in range(RVQ)]
    # rtl.embed: RVQ-1 tables (AV, GH); table i feeds depth i+1.
    rtl_embed = [W(AV, GH) for _ in range(RVQ - 1)]
    # rtl.head: RVQ heads (AV, GH).
    rtl_head = [W(AV, GH) for _ in range(RVQ)]

    def global_forward(ids):                      # ids:(S,CH) -> last hidden (GH,)
        S = ids.shape[0]
        emb = np.zeros((S, GH), np.float32)
        for s in range(S):
            for c in range(CH):
                emb[s] += rt_embed[c][ids[s, c]]
        h = emb
        for lw in glayers:
            h = _qwen3_layer_np(h, lw, ghp, use_rope=True)
        h = (h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)) * gon
        return h[-1].astype(np.float32)

    def local_forward_last(local_seq):            # list of (LH,) -> last hidden
        h = np.stack(local_seq, axis=0)           # (t, LH)
        for lw in llayers:
            h = _qwen3_layer_np(h, lw, lhp, use_rope=True)   # rtl uses RoPE
        h = (h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)) * lon
        return h[-1].astype(np.float32)

    # --- fixed prompt: S=3, channels=4. text in [0,TV); audio channels = AUDIO_PAD. ---
    S = 3
    input_ids = np.full((S, CH), AUDIO_PAD, dtype=np.int32)
    input_ids[:, 0] = [2, 7, 1]                   # text ids
    # the text token fed at the 2 generated timesteps (text_pad stand-in: any
    # valid text id < TV). Kept distinct per step to exercise the global step.
    next_text = np.array([5, 8], dtype=np.int32)

    # --- the depth loop, GREEDY, 2 timesteps ---
    cur_ids = input_ids.copy()
    expected_codes = np.zeros((2, RVQ), np.int32)
    t0_logits = [None] * RVQ
    for ts in range(2):
        gh = global_forward(cur_ids)
        in_vec = gh                               # depth-0 input = global hidden
        local_seq = []
        codes = np.zeros(RVQ, np.int32)
        for i in range(RVQ):
            local_seq.append(in_vec)
            h = local_forward_last(local_seq)
            logit = (h @ rtl_head[i].T).astype(np.float32)   # NO norm, NO mask
            if ts == 0:
                t0_logits[i] = logit.astype(np.float32)
            code = int(np.argmax(logit))                     # greedy
            codes[i] = code
            if i + 1 < RVQ:
                in_vec = rtl_embed[i][code]                  # re-embed; table idx = i
        expected_codes[ts] = codes
        next_row = np.concatenate([[next_text[ts]], codes]).astype(np.int32)
        cur_ids = np.concatenate([cur_ids, next_row[None, :]], axis=0)

    # --- dump ---
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    # global qwen3 metadata
    g.add_uint32("qwen3.hidden", GH); g.add_uint32("qwen3.n_layers", GNL)
    g.add_uint32("qwen3.n_heads", GNH); g.add_uint32("qwen3.n_kv_heads", GNKV)
    g.add_uint32("qwen3.head_dim", GHD); g.add_uint32("qwen3.intermediate", GFF)
    g.add_float32("qwen3.rope_base", base); g.add_float32("qwen3.rms_eps", eps)
    g.add_uint32("qwen3.text_vocab", TV)
    # rtl (local depth transformer) metadata
    g.add_uint32("rtl.hidden", LH); g.add_uint32("rtl.n_layers", LNL)
    g.add_uint32("rtl.n_heads", LNH); g.add_uint32("rtl.n_kv_heads", LNKV)
    g.add_uint32("rtl.head_dim", LHD); g.add_uint32("rtl.intermediate", LFF)
    g.add_float32("rtl.rope_base", base); g.add_float32("rtl.rms_eps", eps)
    # rt metadata
    g.add_uint32("rt.rvq", RVQ); g.add_uint32("rt.audio_vocab", AV)
    g.add_uint32("rt.channels", CH); g.add_uint32("rt.text_vocab", TV)
    g.add_uint32("rt.audio_pad", AUDIO_PAD)
    # plain keys read by the test (rvq / channels)
    g.add_uint32("rvq", RVQ); g.add_uint32("channels", CH)
    g.add_uint32("audio_vocab", AV); g.add_uint32("hidden", GH); g.add_uint32("S", S)

    for li, lw in enumerate(glayers):
        b = f"qwen3.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("qwen3.output_norm.weight", gon)

    for li, lw in enumerate(llayers):
        b = f"rtl.blk.{li}."
        g.add_tensor(b + "attn_norm.weight",   lw["an"])
        g.add_tensor(b + "attn_q.weight",      lw["wq"])
        g.add_tensor(b + "attn_k.weight",      lw["wk"])
        g.add_tensor(b + "attn_v.weight",      lw["wv"])
        g.add_tensor(b + "attn_o.weight",      lw["wo"])
        g.add_tensor(b + "attn_q_norm.weight", lw["qn"])
        g.add_tensor(b + "attn_k_norm.weight", lw["kn"])
        g.add_tensor(b + "ffn_norm.weight",    lw["fn"])
        g.add_tensor(b + "ffn_gate.weight",    lw["wg"])
        g.add_tensor(b + "ffn_up.weight",      lw["wu"])
        g.add_tensor(b + "ffn_down.weight",    lw["wd"])
    g.add_tensor("rtl.output_norm.weight", lon)

    for c in range(CH):
        g.add_tensor(f"rt.embed.{c}.weight", rt_embed[c])
    for j in range(RVQ - 1):
        g.add_tensor(f"rtl.embed.{j}.weight", rtl_embed[j])
    for i in range(RVQ):
        g.add_tensor(f"rtl.head.{i}.weight", rtl_head[i])

    g.add_tensor("input_ids", input_ids)                      # (S, CH) i32
    g.add_tensor("next_text", next_text)                      # (2,) i32
    g.add_tensor("expected_codes", expected_codes)            # (2, RVQ) i32
    for i in range(RVQ):
        # Round reference logits to 4 dp for bit-reproducibility: BLAS matmul
        # accumulation-order noise (~1e-7) flips low float bits across regens.
        # +-5e-5 quantization is far under the test's 1e-3 tol.
        g.add_tensor(f"t0_logit.{i}", np.round(t0_logits[i], 4).astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_nano_tiny_model(path):
    """Tiny but STRUCTURALLY COMPLETE MossTTSNano LLM + a numpy `_sample`
    time x depth generation reference (GREEDY). This is the V4 KEYSTONE fixture:
    it exercises the GLOBAL gpt2 backbone + the LOCAL gpt2 depth transformer
    (gptl) + the (1+rvq)-channel embed-sum + the per-codebook audio re-embed +
    the TEXT-table decision feed + the text + per-codebook audio heads + the
    full time x depth wiring INCLUDING THE STOP PATH, on CPU, without the real
    checkpoint.

    THE GENERATION WIRING (T10-gate-confirmed; T16 lifts this same loop):
      Global: embed_sum(input_rows) -> prefill -> global_hidden (last row).
      Per timestep (frame):
        local.reset(); in = global_hidden            # depth 0, NO projection
        depth 0: h = local.step(in, 0); decision = argmax(text_logits(h))
        STOP if decision != AUDIO_ASSISTANT_SLOT (e.g. AUDIO_END)
        else: in = embed_text_one(decision)          # TEXT table -> depth 1
        for c in 0..rvq-1:
          h = local.step(in, c+1); code[c] = argmax(audio_logits(c, h))
          in = embed_audio_one(c, code[c])            # audio table c -> depth c+2
        next global row = [AUDIO_ASSISTANT_SLOT, code0..code_{rvq-1}]
        embed_sum(next_row, 1) -> e; global.decode_one(e) -> global_hidden

    Both the global and local forward use the SHARED _gpt2_block_np helper over a
    growing causal sequence (causal => the full-recompute reference == the C++
    prefill-then-decode_one / per-frame depth cache). Heads are TIED to the
    embeddings (text head == nano.embed.0, audio head c == nano.embed.{c+1}),
    matching the real model's weight tying.

    Tiny dims (rvq=3, channels=4):
      GLOBAL gpt2: hidden=8, n_layers=2, n_head=2, head_dim=4, d_ff=16.
      LOCAL  gptl: hidden=8 (== global hidden, REQUIRED for the depth-0
                   injection), n_layers=1, n_head=2, head_dim=4, d_ff=16.
      text_vocab=12 (ids 0..11 incl AUDIO_END=7, AUDIO_ASSISTANT_SLOT=9),
      audio_vocab=4 (codes 0..3), audio_pad=4 (masked -> zero embedding).

    The RNG seed is searched so the natural greedy decision sequence is
    [continue, continue, STOP]: decision == 9 at ts 0 and 1, and != 9 at ts 2
    (it lands on some non-assistant-slot token != AUDIO_ASSISTANT_SLOT; the stop
    semantics only require != 9). expected_stop_step=2; expected_codes holds
    the 2 continue frames' codes (exact); t0_decision_logit + t0_logit.{c} are
    the ts0 text + per-codebook audio logits (rounded 4 dp, tol 1e-3).
    """
    base, eps = 10000.0, 1e-5
    # --- global gpt2 backbone ---
    GH, GNH, GHD, GFF, GNL = 8, 2, 4, 16, 2
    ghp = dict(H=GH, NH=GNH, HD=GHD, FF=GFF, base=base, eps=eps)
    # --- local depth transformer (gptl): hidden MUST equal global hidden ---
    LH, LNH, LHD, LFF, LNL = 8, 2, 4, 16, 1
    assert LH == GH, "nano depth-0 injection requires local hidden == global hidden"
    lhp = dict(H=LH, NH=LNH, HD=LHD, FF=LFF, base=base, eps=eps)
    # --- channels / vocab ---
    RVQ = 3
    CH = 1 + RVQ               # 4 (1 text + 3 audio)
    TV, AV = 12, 4             # text_vocab (incl 7,9), audio_vocab (codes 0..3)
    AUDIO_PAD = 4              # masked audio id -> zero embedding (== AV)
    ASSIST = 9                 # AUDIO_ASSISTANT_SLOT (continue decision)
    N_STEPS = 6                # cap the search loop; stop must occur < this

    def R(a):  return np.round(a, 4).astype(np.float32)

    def make_layers(rng, hp, n):
        H, NH, HD, FF = hp["H"], hp["NH"], hp["HD"], hp["FF"]
        def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
        def Vn(k):   return R(rng.standard_normal(k) * 0.5 + 1)
        def Bn(k):   return R(rng.standard_normal(k) * 0.1)
        ls = []
        for _ in range(n):
            ls.append(dict(
                ln1_w=Vn(H), ln1_b=Bn(H),
                cattn_w=W(3 * H, H), cattn_b=Bn(3 * H),
                cproj_w=W(H, H),     cproj_b=Bn(H),
                ln2_w=Vn(H), ln2_b=Bn(H),
                cfc_w=W(FF, H),      cfc_b=Bn(FF),
                mlp_cproj_w=W(H, FF), mlp_cproj_b=Bn(H)))
        return ls

    def build(seed):
        rng = np.random.default_rng(seed)
        def W(o, i): return R(rng.standard_normal((o, i)) * 0.2)
        def Vn(k):   return R(rng.standard_normal(k) * 0.5 + 1)
        def Bn(k):   return R(rng.standard_normal(k) * 0.1)
        glayers = make_layers(rng, ghp, GNL)
        gon_w, gon_b = Vn(GH), Bn(GH)                 # global output_norm (LayerNorm)
        llayers = make_layers(rng, lhp, LNL)
        lon_w, lon_b = Vn(LH), Bn(LH)                 # gptl output_norm (LayerNorm)
        # embeddings: text table (TV, GH) + RVQ audio tables (AV, GH), no pad row.
        text_emb  = W(TV, GH)
        audio_emb = [W(AV, GH) for _ in range(RVQ)]
        return dict(glayers=glayers, gon_w=gon_w, gon_b=gon_b,
                    llayers=llayers, lon_w=lon_w, lon_b=lon_b,
                    text_emb=text_emb, audio_emb=audio_emb)

    # fixed prompt: S=3, channels=4. text in [0,TV); audio channels = AUDIO_PAD
    # (masked -> zero contribution), so only the text channel drives the prompt.
    S = 3
    input_ids = np.full((S, CH), AUDIO_PAD, dtype=np.int32)
    input_ids[:, 0] = [2, 7, 1]                        # text ids

    def embed_sum_row(mw, ids_row):                   # (CH,) -> (GH,)
        e = np.zeros(GH, np.float32)
        tid = int(ids_row[0])
        if 0 <= tid < TV:
            e += mw["text_emb"][tid]
        for c in range(RVQ):
            code = int(ids_row[1 + c])
            if code == AUDIO_PAD:        # masked -> zero
                continue
            if 0 <= code < AV:
                e += mw["audio_emb"][c][code]
        return e

    def global_forward(mw, ids):                      # ids:(T,CH) -> last hidden (GH,)
        T = ids.shape[0]
        emb = np.stack([embed_sum_row(mw, ids[t]) for t in range(T)], axis=0)
        h = emb
        for lw in mw["glayers"]:
            h = _gpt2_block_np(h, lw, ghp)
        h = _layernorm_np(h, mw["gon_w"], mw["gon_b"], eps)
        return h[-1].astype(np.float32)

    def local_forward_last(mw, local_seq):            # list of (LH,) -> last hidden
        h = np.stack(local_seq, axis=0)               # (t, LH)
        for lw in mw["llayers"]:
            h = _gpt2_block_np(h, lw, lhp)
        h = _layernorm_np(h, mw["lon_w"], mw["lon_b"], eps)
        return h[-1].astype(np.float32)

    def run(mw):
        """Full greedy time x depth loop. Returns
        (decisions, codes_per_step, t0_dec_logit, t0_audio_logits, stop_step)."""
        cur_ids = input_ids.copy()
        decisions, codes_steps = [], []
        t0_dec_logit = None; t0_audio = [None] * RVQ
        stop_step = None
        for ts in range(N_STEPS):
            gh = global_forward(mw, cur_ids)
            # depth 0: decision via the TEXT head (tied to text_emb).
            h0 = local_forward_last(mw, [gh])
            dec_logit = (h0 @ mw["text_emb"].T).astype(np.float32)
            decision = int(np.argmax(dec_logit))
            decisions.append(decision)
            if ts == 0:
                t0_dec_logit = dec_logit.astype(np.float32)
            if decision != ASSIST:
                stop_step = ts
                break
            # continue: feed decision via the TEXT table -> depth 1.
            in_vec = mw["text_emb"][decision]
            local_seq = [gh, in_vec]
            codes = np.zeros(RVQ, np.int32)
            for c in range(RVQ):
                h = local_forward_last(mw, local_seq)
                # audio head c tied to audio_emb[c].
                logit = (h @ mw["audio_emb"][c].T).astype(np.float32)
                if ts == 0:
                    t0_audio[c] = logit.astype(np.float32)
                code = int(np.argmax(logit))
                codes[c] = code
                local_seq.append(mw["audio_emb"][c][code])   # re-embed -> depth c+2
            codes_steps.append(codes)
            next_row = np.concatenate([[ASSIST], codes]).astype(np.int32)
            cur_ids = np.concatenate([cur_ids, next_row[None, :]], axis=0)
        return decisions, codes_steps, t0_dec_logit, t0_audio, stop_step

    # Search a seed so the greedy decision sequence is [9, 9, non-9]: continue at
    # ts 0 and 1, STOP at ts 2. This pins the exact stop step into the fixture.
    chosen = None
    for seed in range(10000):
        mw = build(seed)
        decisions, codes_steps, t0_dec_logit, t0_audio, stop_step = run(mw)
        if stop_step == 2 and decisions[0] == ASSIST and decisions[1] == ASSIST \
           and decisions[2] != ASSIST:
            chosen = (seed, mw, decisions, codes_steps, t0_dec_logit, t0_audio, stop_step)
            break
    if chosen is None:
        raise RuntimeError("no seed produced the [continue,continue,STOP] pattern")
    seed, mw, decisions, codes_steps, t0_dec_logit, t0_audio, stop_step = chosen
    expected_codes = np.stack(codes_steps, axis=0).astype(np.int32)  # (stop_step, RVQ)

    # --- dump ---
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    # global gpt2 metadata
    g.add_uint32("gpt2.hidden", GH);   g.add_uint32("gpt2.n_head", GNH)
    g.add_uint32("gpt2.head_dim", GHD); g.add_uint32("gpt2.d_ff", GFF)
    g.add_uint32("gpt2.n_layers", GNL)
    g.add_float32("gpt2.rope_base", base); g.add_float32("gpt2.ln_eps", eps)
    # local gptl metadata
    g.add_uint32("gptl.hidden", LH);   g.add_uint32("gptl.n_head", LNH)
    g.add_uint32("gptl.head_dim", LHD); g.add_uint32("gptl.d_ff", LFF)
    g.add_uint32("gptl.n_layers", LNL)
    g.add_float32("gptl.rope_base", base); g.add_float32("gptl.ln_eps", eps)
    # nano metadata + plain keys read by the test
    g.add_uint32("rvq", RVQ); g.add_uint32("channels", CH)
    g.add_uint32("nano.audio_pad", AUDIO_PAD)
    g.add_uint32("text_vocab", TV); g.add_uint32("audio_vocab", AV)
    g.add_uint32("S", S); g.add_uint32("expected_stop_step", int(stop_step))

    for li, lw in enumerate(mw["glayers"]):
        b = f"gpt2.blk.{li}."
        g.add_tensor(b + "ln1.weight",       lw["ln1_w"]); g.add_tensor(b + "ln1.bias", lw["ln1_b"])
        g.add_tensor(b + "cattn.weight",     lw["cattn_w"]); g.add_tensor(b + "cattn.bias", lw["cattn_b"])
        g.add_tensor(b + "cproj.weight",     lw["cproj_w"]); g.add_tensor(b + "cproj.bias", lw["cproj_b"])
        g.add_tensor(b + "ln2.weight",       lw["ln2_w"]); g.add_tensor(b + "ln2.bias", lw["ln2_b"])
        g.add_tensor(b + "cfc.weight",       lw["cfc_w"]); g.add_tensor(b + "cfc.bias", lw["cfc_b"])
        g.add_tensor(b + "mlp_cproj.weight", lw["mlp_cproj_w"]); g.add_tensor(b + "mlp_cproj.bias", lw["mlp_cproj_b"])
    g.add_tensor("gpt2.output_norm.weight", mw["gon_w"])
    g.add_tensor("gpt2.output_norm.bias",   mw["gon_b"])

    for li, lw in enumerate(mw["llayers"]):
        b = f"gptl.blk.{li}."
        g.add_tensor(b + "ln1.weight",       lw["ln1_w"]); g.add_tensor(b + "ln1.bias", lw["ln1_b"])
        g.add_tensor(b + "cattn.weight",     lw["cattn_w"]); g.add_tensor(b + "cattn.bias", lw["cattn_b"])
        g.add_tensor(b + "cproj.weight",     lw["cproj_w"]); g.add_tensor(b + "cproj.bias", lw["cproj_b"])
        g.add_tensor(b + "ln2.weight",       lw["ln2_w"]); g.add_tensor(b + "ln2.bias", lw["ln2_b"])
        g.add_tensor(b + "cfc.weight",       lw["cfc_w"]); g.add_tensor(b + "cfc.bias", lw["cfc_b"])
        g.add_tensor(b + "mlp_cproj.weight", lw["mlp_cproj_w"]); g.add_tensor(b + "mlp_cproj.bias", lw["mlp_cproj_b"])
    g.add_tensor("gptl.output_norm.weight", mw["lon_w"])
    g.add_tensor("gptl.output_norm.bias",   mw["lon_b"])

    # embeddings: text (nano.embed.0) + RVQ audio (nano.embed.{1..RVQ}).
    g.add_tensor("nano.embed.0.weight", mw["text_emb"])
    for c in range(RVQ):
        g.add_tensor(f"nano.embed.{1 + c}.weight", mw["audio_emb"][c])
    # heads TIED to the embeddings (faithful to the real model's weight tying).
    g.add_tensor("nano.head.text.weight", mw["text_emb"])
    for c in range(RVQ):
        g.add_tensor(f"nano.head.audio.{c}.weight", mw["audio_emb"][c])

    g.add_tensor("input_ids", input_ids)                       # (S, CH) i32
    g.add_tensor("expected_codes", expected_codes)             # (stop_step, RVQ) i32
    # ts0 reference logits, rounded 4 dp (BLAS accum-order noise ~1e-7 is far
    # under the test's 1e-3 tol).
    g.add_tensor("t0_decision_logit", R(t0_dec_logit))         # (TV,)
    for c in range(RVQ):
        g.add_tensor(f"t0_logit.{c}", R(t0_audio[c]))          # (AV,)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_sampling(path):
    """Deterministic parity pins for sampling.cpp (RNG parity is OUT OF SCOPE;
    we use our own std::mt19937_64). Pins: argmax, the top-k=3 survivor mask,
    the top-p=0.8 survivor mask (full-vector apply_top_p replication), and the
    repetition-penalty result with prev=[argmax], penalty=2.0.
    """
    import numpy as np
    rng = np.random.default_rng(33)
    logits = (rng.standard_normal(10) * 2).astype(np.float32)
    # argmax
    argmax = int(np.argmax(logits))
    # top_k=3 survivors (indices of 3 largest) as a 0/1 mask over 10
    k = 3
    idx = np.argpartition(logits, -k)[-k:]
    topk_mask = np.zeros(10, np.int32); topk_mask[idx] = 1
    # top_p=0.8 survivors over the FULL vector: replicate apply_top_p
    mx = logits.max(); p = np.exp(logits - mx); p /= p.sum()
    order = np.argsort(-p); cum = np.cumsum(p[order]); rem = cum > 0.8
    rem[1:] = rem[:-1].copy(); rem[0] = False
    topp_mask = np.ones(10, np.int32)
    for j, o in enumerate(order):
        if rem[j]: topp_mask[o] = 0
    # rep-penalty: apply to logits with prev=[argmax], penalty=2.0
    prev = np.array([argmax]); penalty = 2.0; repl = logits.copy()
    for t in np.unique(prev):
        repl[t] = repl[t] / penalty if repl[t] > 0 else repl[t] * penalty
    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("V", 10); g.add_int32("argmax", argmax)
    g.add_uint32("topk", k); g.add_float32("topp", 0.8); g.add_float32("penalty", penalty)
    g.add_tensor("logits", logits)
    g.add_tensor("topk_mask", topk_mask); g.add_tensor("topp_mask", topp_mask)
    g.add_tensor("repl", repl.astype(np.float32))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def w_sp_tiny(path):
    """Tiny self-contained SentencePiece-unigram vocab + INDEPENDENT python Viterbi.

    No `sentencepiece` lib needed: we hand-build the unigram pieces, scores
    (log-probs), and types, then run a small Viterbi over the normalized byte
    string to PIN the expected id sequence (`ids_ref`) the C++ SpTokenizer must
    reproduce. `▁` is U+2581 (UTF-8 0xE2 0x96 0x81). Normalization for the test:
    prepend a leading space and replace each space with `▁`, so "hello world"
    normalizes to "▁hello▁world".

    Scores are chosen so the multi-char pieces (▁he+llo+▁wor+ld) CLEARLY beat
    char-by-char segmentation — the Viterbi answer is unambiguous.
    """
    U = "▁"  # ▁
    # (piece, score, type)  type: 0=normal, 2=control, 6=byte
    UNK = "<unk>"
    pieces_scores = [
        (UNK,        -100.0, 0),   # id 0 = unk
        (U,            -6.0, 0),   # lone underscore-space
        (U + "he",     -2.0, 0),
        ("llo",        -2.0, 0),
        (U + "wor",    -2.0, 0),
        ("ld",         -2.0, 0),
        ("h",          -7.0, 0),
        ("e",          -7.0, 0),
        ("l",          -7.0, 0),
        ("o",          -7.0, 0),
        ("w",          -7.0, 0),
        ("r",          -7.0, 0),
        ("d",          -7.0, 0),
    ]
    # Full ASCII byte-fallback set <0x00>..<0x7F> plus two UTF-8 cont bytes so any
    # ASCII text (e.g. the real MOSS-TTS-Nano prompt template) tokenizes via
    # byte-fallback. Scores (-50) stay well below the multi-char pieces (-2), so
    # "hello world" still segments as ▁he+llo+▁wor+ld (the hello-world test holds).
    for b in list(range(0x00, 0x80)) + [0xC3, 0xA9]:
        pieces_scores.append((f"<0x{b:02X}>", -50.0, 6))

    pieces = [p for (p, _, _) in pieces_scores]
    scores = np.array([s for (_, s, _) in pieces_scores], dtype=np.float32)
    types  = np.array([t for (_, _, t) in pieces_scores], dtype=np.int32)
    unk_id = 0

    # piece -> id (first wins; pieces are unique here)
    pid = {}
    for i, p in enumerate(pieces):
        pid.setdefault(p, i)

    def normalize(text):
        # collapse whitespace runs to single space, prepend leading space,
        # replace each ' ' with ▁ (matches the C++ normalize()).
        out = []
        prev_space = False
        for ch in text.strip():
            if ch.isspace():
                if not prev_space:
                    out.append(" ")
                prev_space = True
            else:
                out.append(ch); prev_space = False
        s = "".join(out)
        return (U + s.replace(" ", U)) if s else U

    def viterbi(norm):
        b = norm.encode("utf-8")
        n = len(b)
        NEG = -1e30
        best = [NEG] * (n + 1); best[0] = 0.0
        back = [(-1, -1)] * (n + 1)   # (start_index, piece_id)
        maxlen = max(len(p.encode("utf-8")) for p in pieces)
        # log-prob of using unk for an unknown single byte
        unk_score = float(scores[unk_id])
        for i in range(1, n + 1):
            # try matching a known piece ending at byte i
            lo = max(0, i - maxlen)
            for j in range(lo, i):
                sub = b[j:i].decode("utf-8", errors="strict") if _safe_utf8(b[j:i]) else None
                if sub is None:
                    continue
                k = pid.get(sub)
                if k is None:
                    continue
                cand = best[j] + float(scores[k])
                if cand > best[i]:
                    best[i] = cand; back[i] = (j, k)
            # byte-fallback / unk single-byte step (covers gaps)
            j = i - 1
            byte_piece = f"<0x{b[j]:02X}>"
            if byte_piece in pid:
                k = pid[byte_piece]; sc = float(scores[k])
            else:
                k = unk_id; sc = unk_score
            cand = best[j] + sc
            if cand > best[i]:
                best[i] = cand; back[i] = (j, k)
        # reconstruct
        ids = []
        i = n
        while i > 0:
            j, k = back[i]
            if j < 0:
                break
            ids.append(k); i = j
        ids.reverse()
        return ids

    text = "hello world"
    norm = normalize(text)
    ids_ref = np.array(viterbi(norm), dtype=np.int32)

    g = gguf.GGUFWriter(path, "moss-tokenizer")
    g.add_string("tokenizer.model", "sp-unigram")
    g.add_int32("tokenizer.unk_id", unk_id)
    g.add_array("tokenizer.tokens", pieces)
    g.add_array("tokenizer.scores", [float(x) for x in scores])
    g.add_array("tokenizer.token_type", [int(x) for x in types])
    # references for the C++ test
    g.add_string("ref.text", text)
    g.add_string("ref.norm", norm)
    g.add_tensor("ids_ref", ids_ref)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def _sp_tiny_encode(text):
    """Re-derive the tiny SpTokenizer encode for `text` (same vocab + normalize +
    unigram Viterbi as w_sp_tiny). Returns the list of token ids the C++
    SpTokenizer (sp_tiny.gguf) produces, so the prompt_nano fixture rows match
    the C++ build_generation_prompt_nano EXACTLY for the same text."""
    U = "▁"
    UNK = "<unk>"
    pieces_scores = [
        (UNK,        -100.0, 0),
        (U,            -6.0, 0),
        (U + "he",     -2.0, 0),
        ("llo",        -2.0, 0),
        (U + "wor",    -2.0, 0),
        ("ld",         -2.0, 0),
        ("h",          -7.0, 0),
        ("e",          -7.0, 0),
        ("l",          -7.0, 0),
        ("o",          -7.0, 0),
        ("w",          -7.0, 0),
        ("r",          -7.0, 0),
        ("d",          -7.0, 0),
    ]
    for b in list(range(0x00, 0x80)) + [0xC3, 0xA9]:
        pieces_scores.append((f"<0x{b:02X}>", -50.0, 6))
    pieces = [p for (p, _, _) in pieces_scores]
    scores = np.array([s for (_, s, _) in pieces_scores], dtype=np.float32)
    unk_id = 0
    pid = {}
    for i, p in enumerate(pieces):
        pid.setdefault(p, i)

    def normalize(t):
        out = []
        prev_space = False
        for ch in t.strip():
            if ch.isspace():
                if not prev_space:
                    out.append(" ")
                prev_space = True
            else:
                out.append(ch); prev_space = False
        s = "".join(out)
        return (U + s.replace(" ", U)) if s else U

    def viterbi(norm):
        b = norm.encode("utf-8")
        n = len(b)
        NEG = -1e30
        best = [NEG] * (n + 1); best[0] = 0.0
        back = [(-1, -1)] * (n + 1)
        maxlen = max(len(p.encode("utf-8")) for p in pieces)
        unk_score = float(scores[unk_id])
        for i in range(1, n + 1):
            lo = max(0, i - maxlen)
            for j in range(lo, i):
                sub = b[j:i].decode("utf-8", errors="strict") if _safe_utf8(b[j:i]) else None
                if sub is None:
                    continue
                k = pid.get(sub)
                if k is None:
                    continue
                cand = best[j] + float(scores[k])
                if cand > best[i]:
                    best[i] = cand; back[i] = (j, k)
            j = i - 1
            byte_piece = f"<0x{b[j]:02X}>"
            if byte_piece in pid:
                k = pid[byte_piece]; sc = float(scores[k])
            else:
                k = unk_id; sc = unk_score
            cand = best[j] + sc
            if cand > best[i]:
                best[i] = cand; back[i] = (j, k)
        ids = []
        i = n
        while i > 0:
            j, k = back[i]
            if j < 0:
                break
            ids.append(k); i = j
        ids.reverse()
        return ids

    return viterbi(normalize(text))


def w_prompt_nano(path):
    """Expected prompt_nano rows (prefill_ids + S + remaining_text) for a known
    (text, reference-codes) input, derived by a numpy/python port of upstream's
    build_voice_clone_request_rows (/tmp/moss-nano-inspect/ort_cpu_runtime.py)
    using the REAL MOSS-TTS-Nano prompt template (verbatim from upstream
    prompting.py / finetuning/dataset.py), tokenized through the tiny SP vocab.

    The three manifest prompt-template token arrays the ort runtime consumes are
    built by tokenizing the literal template TEXT (the same text the C++
    build_generation_prompt_nano tokenizes via tok.encode), so parity is exact
    and the fixture discriminates real template text (not structural placeholders):
      user_prompt_prefix      = [IM_START] + enc("user\\n") + enc("<user_inst>\\n- Reference(s):\\n")
      after_reference         = enc("\\n- Instruction:\\nNone\\n- Tokens:\\nNone\\n- Quality:\\n"
                                    "None\\n- Sound Event:\\nNone\\n- Ambient Sound:\\nNone\\n"
                                    "- Language:\\nNone\\n- Text:\\n")
      assistant_prompt_prefix = enc("\\n</user_inst>") + [IM_END] + enc("\\n") + [IM_START] + enc("assistant\\n")

    Upstream row sequence:
      clone (build_voice_clone_request_rows):
        prefix = [*user_prompt_prefix, AUDIO_START]
        suffix = [AUDIO_END, *after_reference, *text, *assistant_prompt_prefix, AUDIO_START]
        rows   = text_rows(prefix) + audio_prefix_rows(ref) + text_rows(suffix)
      no-clone (build_prompt_token_ids / prompting.py build_prompt_prefix):
        rows   = text_rows([*user_prompt_prefix, *enc("None"), *after_reference,
                            *text, *assistant_prompt_prefix, AUDIO_START])
        (no AUDIO_START after prefix and no AUDIO_END: those only frame a reference;
         the no-reference branch substitutes the literal "None" instead.)
      text_rows(ids):       row = [id,  AUDIO_PAD x16]
      audio_prefix_rows(c): row = [AUDIO_USER_SLOT, c[0..15]]
    remaining_text is EMPTY for both cases: the Nano decode loop streams audio
    frames (assistant-slot rows), never target-text tokens, so the whole target
    text is prefilled (no DELAY-style split).
    """
    N_VQ = 16
    CHANNELS = 17
    AUDIO_PAD = 1024
    IM_START = 4
    IM_END = 5
    AUDIO_START = 6
    AUDIO_END = 7
    AUDIO_USER_SLOT = 8

    # Real MOSS-TTS-Nano prompt template TEXT (verbatim from upstream prompting.py
    # / finetuning/dataset.py), tokenized via the tiny SP vocab (byte-fallback).
    # Must match the C++ tok.encode(...) sequences in src/prompt_nano.cpp EXACTLY.
    USER_ROLE_PREFIX = "user\n"
    USER_TEMPLATE_REFERENCE_PREFIX = "<user_inst>\n- Reference(s):\n"
    USER_TEMPLATE_AFTER_REFERENCE = (
        "\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n"
        "- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\nNone\n- Text:\n"
    )
    USER_TEMPLATE_SUFFIX = "\n</user_inst>"
    ASSISTANT_TURN_PREFIX = "\n"
    ASSISTANT_ROLE_PREFIX = "assistant\n"

    USER_PROMPT_PREFIX = ([IM_START]
                          + _sp_tiny_encode(USER_ROLE_PREFIX)
                          + _sp_tiny_encode(USER_TEMPLATE_REFERENCE_PREFIX))
    AFTER_REFERENCE = _sp_tiny_encode(USER_TEMPLATE_AFTER_REFERENCE)
    ASSISTANT_PROMPT_PREFIX = (_sp_tiny_encode(USER_TEMPLATE_SUFFIX)
                               + [IM_END]
                               + _sp_tiny_encode(ASSISTANT_TURN_PREFIX)
                               + [IM_START]
                               + _sp_tiny_encode(ASSISTANT_ROLE_PREFIX))
    NONE_IDS = _sp_tiny_encode("None")

    text = "hello world"
    text_ids = _sp_tiny_encode(text)

    # T_ref=2 reference frames, 16 codes each (frame-major, deterministic).
    T_ref = 2
    ref = np.array([[t * 16 + c for c in range(N_VQ)] for t in range(T_ref)], dtype=np.int32)

    def text_row(tid):
        row = [AUDIO_PAD] * CHANNELS
        row[0] = int(tid)
        return row

    def audio_row(codes):
        row = [AUDIO_PAD] * CHANNELS
        row[0] = AUDIO_USER_SLOT
        for c in range(min(len(codes), N_VQ)):
            row[c + 1] = int(codes[c])
        return row

    def build(clone):
        if clone:
            prefix = [*USER_PROMPT_PREFIX, AUDIO_START]
            suffix = [AUDIO_END, *AFTER_REFERENCE, *text_ids,
                      *ASSISTANT_PROMPT_PREFIX, AUDIO_START]
            rows = [text_row(t) for t in prefix]
            rows += [audio_row(ref[t]) for t in range(T_ref)]
            rows += [text_row(t) for t in suffix]
        else:
            # no reference (build_prompt_prefix): the literal "None" + after_reference
            # replaces the AUDIO_START/reference/AUDIO_END framing of the clone path.
            flat = [*USER_PROMPT_PREFIX, *NONE_IDS, *AFTER_REFERENCE, *text_ids,
                    *ASSISTANT_PROMPT_PREFIX, AUDIO_START]
            rows = [text_row(t) for t in flat]
        return rows

    rows_clone = build(True)
    rows_noclone = build(False)
    prefill_clone = np.array(rows_clone, dtype=np.int32).reshape(-1)
    prefill_noclone = np.array(rows_noclone, dtype=np.int32).reshape(-1)
    S_clone = len(rows_clone)
    S_noclone = len(rows_noclone)

    # remaining_text empty for both (whole text prefilled). 1-element placeholder
    # tensor (the test resizes via rem_*_len).
    remaining_clone = np.zeros((1,), dtype=np.int32)
    remaining_noclone = np.zeros((1,), dtype=np.int32)

    g = gguf.GGUFWriter(path, "moss-tts-fixture")
    g.add_uint32("channels", CHANNELS)
    g.add_uint32("T_ref", T_ref)
    g.add_string("text", text)
    g.add_uint32("S_clone", S_clone)
    g.add_uint32("S_noclone", S_noclone)
    g.add_uint32("rem_clone_len", 0)
    g.add_uint32("rem_noclone_len", 0)
    g.add_tensor("prefill_ids_clone", prefill_clone)
    g.add_tensor("prefill_ids_noclone", prefill_noclone)
    g.add_tensor("reference_codes", np.ascontiguousarray(ref.reshape(-1)))
    g.add_tensor("remaining_clone", remaining_clone)
    g.add_tensor("remaining_noclone", remaining_noclone)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def _safe_utf8(bs):
    try:
        bs.decode("utf-8", errors="strict"); return True
    except UnicodeDecodeError:
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tiny")
    sub.add_parser("patchify")
    sub.add_parser("lngelu")
    sub.add_parser("rope")
    sub.add_parser("gpt2_block")
    sub.add_parser("gpt2_block_silu")
    sub.add_parser("nano_backbone")
    sub.add_parser("nano_local")
    sub.add_parser("local_v15")
    sub.add_parser("transformer")
    sub.add_parser("transformer_masked")
    sub.add_parser("quantizer")
    sub.add_parser("partial_decode")
    sub.add_parser("audio_tokenizer_mini")
    sub.add_parser("nano_codec")
    sub.add_parser("codec_v2_block")
    sub.add_parser("codec_v15_stereo")
    sub.add_parser("qwen3_block")
    sub.add_parser("local_block")
    sub.add_parser("qwen3_tiny_model")
    sub.add_parser("local_transformer")
    sub.add_parser("rt_local")
    sub.add_parser("rt_embeddings")
    sub.add_parser("nano_embed")
    sub.add_parser("delay_embeddings")
    sub.add_parser("local_embeddings")
    sub.add_parser("lm_heads")
    sub.add_parser("rt_heads")
    sub.add_parser("nano_heads")
    sub.add_parser("moss_mlp")
    sub.add_parser("local_adapters")
    sub.add_parser("local_tiny_model")
    sub.add_parser("local_v15_tiny_model")
    sub.add_parser("rt_tiny_model")
    sub.add_parser("nano_tiny_model")
    sub.add_parser("sampling")
    sub.add_parser("sp_tiny")
    sub.add_parser("prompt_nano")
    args = p.parse_args()
    out = {"tiny": ("tests/fixtures/tiny.gguf", w_tiny),
           "patchify": ("tests/fixtures/patchify.gguf", w_patchify),
           "lngelu": ("tests/fixtures/lngelu.gguf", w_lngelu),
           "rope": ("tests/fixtures/rope.gguf", w_rope),
           "gpt2_block": ("tests/fixtures/gpt2_block.gguf", w_gpt2_block),
           "gpt2_block_silu": ("tests/fixtures/gpt2_block_silu.gguf", w_gpt2_block_silu),
           "nano_backbone": ("tests/fixtures/nano_backbone.gguf", w_nano_backbone),
           "nano_local": ("tests/fixtures/nano_local.gguf", w_nano_local),
           "local_v15": ("tests/fixtures/local_v15.gguf", w_local_v15),
           "transformer": ("tests/fixtures/transformer.gguf", w_transformer),
           "transformer_masked": ("tests/fixtures/transformer_masked.gguf", w_transformer_masked),
           "quantizer": ("tests/fixtures/quantizer.gguf", w_quantizer),
           "partial_decode": ("tests/fixtures/partial_decode.gguf", w_partial_decode),
           "audio_tokenizer_mini": ("tests/fixtures/audio_tokenizer_mini.gguf",
                                     w_audio_tokenizer_mini),
           "nano_codec": ("tests/fixtures/nano_codec.gguf", w_nano_codec),
           "codec_v2_block": ("tests/fixtures/codec_v2_block.gguf", w_codec_v2_block),
           "codec_v15_stereo": ("tests/fixtures/codec_v15_stereo_tiny.gguf",
                                w_codec_v15_stereo),
           "qwen3_block": ("tests/fixtures/qwen3_block.gguf", w_qwen3_block),
           "local_block": ("tests/fixtures/local_block.gguf", w_local_block),
           "qwen3_tiny_model": ("tests/fixtures/qwen3_tiny_model.gguf",
                                w_qwen3_tiny_model),
           "local_transformer": ("tests/fixtures/local_transformer.gguf",
                                 w_local_transformer),
           "rt_local": ("tests/fixtures/rt_local.gguf", w_rt_local),
           "rt_embeddings": ("tests/fixtures/rt_embeddings.gguf", w_rt_embeddings),
           "nano_embed": ("tests/fixtures/nano_embed.gguf", w_nano_embed),
           "delay_embeddings": ("tests/fixtures/delay_embeddings.gguf",
                                w_delay_embeddings),
           "local_embeddings": ("tests/fixtures/local_embeddings.gguf",
                                w_local_embeddings),
           "lm_heads": ("tests/fixtures/lm_heads.gguf", w_lm_heads),
           "rt_heads": ("tests/fixtures/rt_heads.gguf", w_rt_heads),
           "nano_heads": ("tests/fixtures/nano_heads.gguf", w_nano_heads),
           "moss_mlp": ("tests/fixtures/moss_mlp.gguf", w_moss_mlp),
           "local_adapters": ("tests/fixtures/local_adapters.gguf", w_local_adapters),
           "local_tiny_model": ("tests/fixtures/local_tiny_model.gguf",
                                w_local_tiny_model),
           "local_v15_tiny_model": ("tests/fixtures/local_v15_tiny_model.gguf",
                                    w_local_v15_tiny_model),
           "rt_tiny_model": ("tests/fixtures/rt_tiny_model.gguf",
                             w_rt_tiny_model),
           "nano_tiny_model": ("tests/fixtures/nano_tiny_model.gguf",
                               w_nano_tiny_model),
           "sampling": ("tests/fixtures/sampling.gguf", w_sampling),
           "sp_tiny": ("tests/fixtures/sp_tiny.gguf", w_sp_tiny),
           "prompt_nano": ("tests/fixtures/prompt_nano.gguf", w_prompt_nano)}[args.cmd]
    import os; os.makedirs("tests/fixtures", exist_ok=True)
    out[1](out[0]); print("wrote", out[0])
