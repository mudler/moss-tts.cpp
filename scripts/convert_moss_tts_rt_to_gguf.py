#!/usr/bin/env python3
"""Convert OpenMOSS-Team/MOSS-TTS-Realtime (MossTTSRealtime) safetensors -> GGUF.

Emits the global Qwen3 backbone, the 17 global sum-embeddings (1 text + 16
audio), the local depth Qwen3 transformer, the 15 local input embeddings, and
the 16 local LM heads, plus all dims / special-token ids, under the names the
V3 (MossTTSRealtime) C++ loaders read.

Source key names (verified against OpenMOSS-Team/MOSS-TTS-Realtime
model.safetensors header — 403 tensors, single shard, 0 unmapped):
  GLOBAL backbone (Qwen3, prefixed `language_model.`):
    language_model.embed_tokens.weight   (frozen/unused — SKIPPED; input embeds
                                           come from the top-level embed_tokens)
    language_model.norm.weight
    language_model.layers.{i}.input_layernorm.weight
    language_model.layers.{i}.post_attention_layernorm.weight
    language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    language_model.layers.{i}.self_attn.{q,k}_norm.weight
    language_model.layers.{i}.mlp.{gate,up,down}_proj.weight
  GLOBAL sum-embeddings (17, top-level ModuleList):
    embed_tokens.{0..16}.weight
      ([0] = 151936x2048 text, [1..16] = 1027x2048 audio)
  LOCAL depth transformer (Qwen3, prefixed `local_transformer.model.`):
    local_transformer.model.norm.weight
    local_transformer.model.layers.{i}.input_layernorm.weight
    local_transformer.model.layers.{i}.post_attention_layernorm.weight
    local_transformer.model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    local_transformer.model.layers.{i}.self_attn.{q,k}_norm.weight
    local_transformer.model.layers.{i}.mlp.{gate,up,down}_proj.weight
  LOCAL input embeds (15):
    local_transformer.model.embed_tokens.{0..14}.weight   (1027x2048)
  LOCAL heads (16, bias-free):
    local_transformer.local_lm_heads.{0..15}.weight       (1027x2048)

Output names (read by the later C++ loaders):
  GLOBAL backbone -> qwen3.*  (llama.cpp-style):
    qwen3.output_norm.weight
    qwen3.blk.{i}.attn_norm.weight  attn_q.weight  attn_k.weight  attn_v.weight
    qwen3.blk.{i}.attn_o.weight  attn_q_norm.weight  attn_k_norm.weight
    qwen3.blk.{i}.ffn_norm.weight  ffn_gate.weight  ffn_up.weight  ffn_down.weight
  GLOBAL sum-embeddings (17) -> rt.embed.{0..16}.weight
  LOCAL backbone -> rtl.*  (identical per-layer layout):
    rtl.output_norm.weight
    rtl.blk.{i}.attn_norm.weight  attn_q.weight  attn_k.weight  attn_v.weight
    rtl.blk.{i}.attn_o.weight  attn_q_norm.weight  attn_k_norm.weight
    rtl.blk.{i}.ffn_norm.weight  ffn_gate.weight  ffn_up.weight  ffn_down.weight
  LOCAL input embeds (15) -> rtl.embed.{0..14}.weight
  LOCAL heads (16)         -> rtl.head.{0..15}.weight

The global `language_model.embed_tokens.weight` is frozen/unused in this
checkpoint and is NOT emitted (no qwen3.token_embd) — the global input path
uses the summed top-level rt.embed.* instead (rt.embed.0 is the text path).

Metadata: global Qwen3 dims from config["language_config"]; local dims from
config["local_config"] (hidden=2048, n_layers=4, intermediate=6144,
rope_theta=1e6, rms_eps=1e-6) plus the local head_dim / n_heads / n_kv_heads
DERIVED FROM THE REAL local q/k_proj tensor shapes (q_proj rows / head_dim =
n_heads; k_proj rows / head_dim = n_kv_heads; head_dim = q_norm length). For
this checkpoint those are head_dim=128, n_heads=16, n_kv_heads=8.

Usage:
  python scripts/convert_moss_tts_rt_to_gguf.py \
      --model OpenMOSS-Team/MOSS-TTS-Realtime \
      --out models/moss-tts-rt-f32.gguf [--strict]
"""
import argparse, json, os, re, numpy as np, gguf
from safetensors import safe_open

# Fallback rt.* scalars / special-token ids (only used when absent from config).
DEFAULTS = {
    "rvq": 16,
    "audio_vocab_size": 1027,
    "audio_pad_token": 1024,
    "bos_audio": 1025,
    "eos_audio": 1026,
    "reference_audio_pad": 151654,
    "text_pad": 151655,
    "delay_tokens": 12,
    "sample_rate": 24000,
    "pad_token_id": 151643,
    "im_start_token_id": 151644,
    "im_end_token_id": 151645,
}

# Per-layer Qwen3 source-suffix -> output-suffix map (relative to the
# `...layers.{i}.` source prefix and the `{ns}.blk.{i}.` output prefix).
LAYER_MAP = {
    "input_layernorm.weight":          "attn_norm.weight",
    "self_attn.q_proj.weight":         "attn_q.weight",
    "self_attn.k_proj.weight":         "attn_k.weight",
    "self_attn.v_proj.weight":         "attn_v.weight",
    "self_attn.o_proj.weight":         "attn_o.weight",
    "self_attn.q_norm.weight":         "attn_q_norm.weight",
    "self_attn.k_norm.weight":         "attn_k_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate_proj.weight":            "ffn_gate.weight",
    "mlp.up_proj.weight":              "ffn_up.weight",
    "mlp.down_proj.weight":            "ffn_down.weight",
}

_GLOBAL_LAYER_RE = re.compile(r"^language_model\.layers\.(\d+)\.(.+)$")
_LOCAL_LAYER_RE  = re.compile(r"^local_transformer\.model\.layers\.(\d+)\.(.+)$")
_GLOBAL_EMB_RE   = re.compile(r"^embed_tokens\.(\d+)\.weight$")
_LOCAL_EMB_RE    = re.compile(r"^local_transformer\.model\.embed_tokens\.(\d+)\.weight$")
_LOCAL_HEAD_RE   = re.compile(r"^local_transformer\.local_lm_heads\.(\d+)\.weight$")


def remap(src):
    """Map a checkpoint key to its output GGUF name, or None if unmapped.

    Returns ("__SKIP__",) to *drop* a key only for the frozen global
    embed_tokens; any other unmapped key is a real miss and is reported (and
    fails --strict).
    """
    # Frozen/unused global text embedding — intentionally skipped (input embeds
    # come from the summed top-level embed_tokens -> rt.embed.*).
    if src == "language_model.embed_tokens.weight":
        return ("__SKIP__",)
    if src == "language_model.norm.weight":
        return ("qwen3.output_norm.weight",)
    if src == "local_transformer.model.norm.weight":
        return ("rtl.output_norm.weight",)
    m = _GLOBAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"qwen3.blk.{i}.{out}",) if out else None
    m = _LOCAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"rtl.blk.{i}.{out}",) if out else None
    m = _GLOBAL_EMB_RE.match(src)
    if m:
        return (f"rt.embed.{int(m.group(1))}.weight",)
    m = _LOCAL_EMB_RE.match(src)
    if m:
        return (f"rtl.embed.{int(m.group(1))}.weight",)
    m = _LOCAL_HEAD_RE.match(src)
    if m:
        return (f"rtl.head.{int(m.group(1))}.weight",)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id or local dir")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--strict", action="store_true", help="fail on unmapped source keys")
    a = ap.parse_args()

    if os.path.isdir(a.model):
        d = a.model
    else:
        from huggingface_hub import snapshot_download
        d = snapshot_download(a.model)

    cfg = json.load(open(os.path.join(d, "config.json")))
    lc = cfg.get("language_config", {})
    loc = cfg.get("local_config", {})

    shards = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    if not shards:
        raise SystemExit(f"no .safetensors in {d}")

    # Lazily load every shard into a flat dict (np-framed).
    tensors = {}
    for s in shards:
        with safe_open(os.path.join(d, s), framework="np") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-tts-rt")

    # ---- GLOBAL Qwen3 backbone metadata (from language_config) ----
    g_head_dim = int(lc.get("head_dim", lc["hidden_size"] // lc["num_attention_heads"]))
    w.add_uint32("qwen3.hidden",       int(lc["hidden_size"]))
    w.add_uint32("qwen3.n_layers",     int(lc["num_hidden_layers"]))
    w.add_uint32("qwen3.n_heads",      int(lc["num_attention_heads"]))
    w.add_uint32("qwen3.n_kv_heads",   int(lc["num_key_value_heads"]))
    w.add_uint32("qwen3.head_dim",     g_head_dim)
    w.add_uint32("qwen3.intermediate", int(lc["intermediate_size"]))
    w.add_float32("qwen3.rope_base",   float(lc["rope_theta"]))
    w.add_float32("qwen3.rms_eps",     float(lc["rms_norm_eps"]))
    w.add_uint32("qwen3.text_vocab",   int(lc["vocab_size"]))

    # ---- LOCAL depth transformer metadata ----
    # hidden / n_layers / intermediate / rope / rms come from local_config; the
    # head_dim / n_heads / n_kv_heads are DERIVED FROM THE REAL local q/k_proj
    # tensor shapes (the local config head_dim may be deepcopied from the
    # language_config, so we must not assume hidden/head_dim divides evenly).
    local_hidden = int(loc.get("hidden_size", 2048))
    local_layers = int(loc.get("num_hidden_layers", 4))
    local_ffn    = int(loc.get("intermediate_size", 6144))
    local_rope   = float(loc.get("rope_theta", lc.get("rope_theta", 1e6)))
    local_rms    = float(loc.get("rms_norm_eps", lc.get("rms_norm_eps", 1e-6)))

    q_norm = tensors.get("local_transformer.model.layers.0.self_attn.q_norm.weight")
    q_proj = tensors["local_transformer.model.layers.0.self_attn.q_proj.weight"]
    k_proj = tensors["local_transformer.model.layers.0.self_attn.k_proj.weight"]
    cfg_head_dim = int(loc.get("head_dim",
                               lc.get("head_dim",
                                      local_hidden // int(loc.get("num_attention_heads", 16)))))
    # q_norm length is the per-head dim; fall back to config head_dim if absent.
    local_head_dim = int(q_norm.shape[0]) if q_norm is not None else cfg_head_dim
    if local_head_dim <= 0 or (q_proj.shape[0] % local_head_dim) != 0:
        # Defensive: head_dim must divide the q_proj row count.
        local_head_dim = cfg_head_dim
    local_n_heads    = int(q_proj.shape[0]) // local_head_dim
    local_n_kv_heads = int(k_proj.shape[0]) // local_head_dim

    w.add_uint32("rtl.hidden",       local_hidden)
    w.add_uint32("rtl.n_layers",     local_layers)
    w.add_uint32("rtl.n_heads",      local_n_heads)
    w.add_uint32("rtl.n_kv_heads",   local_n_kv_heads)
    w.add_uint32("rtl.head_dim",     local_head_dim)
    w.add_uint32("rtl.intermediate", local_ffn)
    w.add_float32("rtl.rope_base",   local_rope)
    w.add_float32("rtl.rms_eps",     local_rms)

    # ---- MossTTSRealtime (rt.*) metadata ----
    def rt(name):
        return int(cfg.get(name, DEFAULTS[name]))

    w.add_uint32("rt.rvq",            rt("rvq"))
    w.add_uint32("rt.audio_vocab",    rt("audio_vocab_size"))
    w.add_uint32("rt.audio_pad",      rt("audio_pad_token"))
    w.add_uint32("rt.bos_audio",      rt("bos_audio"))
    w.add_uint32("rt.eos_audio",      rt("eos_audio"))
    w.add_uint32("rt.ref_audio_pad",  rt("reference_audio_pad"))
    w.add_uint32("rt.text_pad",       rt("text_pad"))
    w.add_uint32("rt.delay_tokens",   rt("delay_tokens"))
    w.add_uint32("rt.sample_rate",
                 int(cfg.get("sampling_rate",
                             cfg.get("sample_rate", DEFAULTS["sample_rate"]))))

    # chat / special token ids (read from language_config, then top-level, then
    # defaults).
    def chat_id(name):
        return int(lc.get(name, cfg.get(name, DEFAULTS[name])))

    w.add_uint32("rt.pad_token_id",      chat_id("pad_token_id"))
    w.add_uint32("rt.im_start_token_id", chat_id("im_start_token_id"))
    w.add_uint32("rt.im_end_token_id",   chat_id("im_end_token_id"))

    # ---- tensors ----
    emitted = {}   # out_name -> src_key (dup guard)
    unmapped = []
    skipped = 0

    def emit(out_name, arr):
        w.add_tensor(out_name, np.ascontiguousarray(arr.astype(np.float32)))

    for k in sorted(tensors.keys()):
        outs = remap(k)
        if outs is None:
            unmapped.append(k)
            continue
        if outs == ("__SKIP__",):
            skipped += 1
            continue
        arr = tensors[k]
        for out_name in outs:
            if out_name in emitted:
                raise SystemExit(
                    f"duplicate output tensor {out_name} from {k} "
                    f"(already from {emitted[out_name]})")
            emitted[out_name] = k
            emit(out_name, arr)

    if unmapped:
        print(f"WARNING: {len(unmapped)} unmapped source keys, e.g. {unmapped[:10]}")
        if a.strict:
            raise SystemExit(f"strict: {len(unmapped)} unmapped keys")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {len(tensors)} source keys, "
          f"{len(emitted)} output tensors, {skipped} skipped (frozen), "
          f"{len(unmapped)} unmapped")
    print(f"  global: hidden={int(lc['hidden_size'])} n_layers={int(lc['num_hidden_layers'])} "
          f"n_heads={int(lc['num_attention_heads'])} n_kv_heads={int(lc['num_key_value_heads'])} "
          f"head_dim={g_head_dim} intermediate={int(lc['intermediate_size'])}")
    print(f"  local: hidden={local_hidden} n_layers={local_layers} "
          f"n_heads={local_n_heads} n_kv_heads={local_n_kv_heads} "
          f"head_dim={local_head_dim} intermediate={local_ffn}")


if __name__ == "__main__":
    main()
