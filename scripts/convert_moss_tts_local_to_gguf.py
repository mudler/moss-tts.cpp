#!/usr/bin/env python3
"""Convert OpenMOSS-Team/MOSS-TTS-Local-Transformer (MossTTSLocal) safetensors -> GGUF.

Two checkpoint families are supported, selected by config shape:
  * v1.0 / "Delay"  (config has `language_config` + flat `local_hidden_size`):
    Qwen3 global backbone + Qwen3 local depth transformer + in/out MLP adapters
    + pre-head RMSNorms + per-channel LM heads. Described in detail below.
  * v1.5 / "MossTTSLocal / GPT-J local" (config has `gpt2_config`): Qwen3 global
    backbone (`transformer.*`) + a GPT-J local depth transformer + BARE tied
    heads (no adapters/head-norms). Summarized in the "v1.5" section further down.

--- v1.0 / Delay ---
Emits the global Qwen3 backbone, the local depth Qwen3 transformer, the 33
codebook input embeddings (1 text + 32 audio), the shared speech->local input
MLP, the 33 per-channel local->speech output MLPs, the 33 pre-head RMSNorms,
and the 33 LM heads, plus all dims / special-token ids, under the names the V2
(MossTTSLocal) C++ loaders read.

Source key names (verified against
OpenMOSS-Team/MOSS-TTS-Local-Transformer model.safetensors.index.json — 556
tensors, 0 unmapped):
  GLOBAL backbone (Qwen3, prefixed `model.language_model.`):
    model.language_model.embed_tokens.weight   (frozen/unused — SKIPPED)
    model.language_model.norm.weight
    model.language_model.layers.{i}.input_layernorm.weight
    model.language_model.layers.{i}.post_attention_layernorm.weight
    model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    model.language_model.layers.{i}.self_attn.{q,k}_norm.weight
    model.language_model.layers.{i}.mlp.{gate,up,down}_proj.weight
  LOCAL depth transformer (Qwen3, prefixed `local_transformer.`):
    local_transformer.norm.weight
    local_transformer.layers.{i}.input_layernorm.weight
    local_transformer.layers.{i}.post_attention_layernorm.weight
    local_transformer.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    local_transformer.layers.{i}.self_attn.{q,k}_norm.weight
    local_transformer.layers.{i}.mlp.{gate,up,down}_proj.weight
  EMBEDDINGS:   model.embedding_list.{0..32}.weight
                ([0] = 155648x2048 text, [1..32] = 1025x2048 audio)
  ADAPTERS:     speech_embedding_to_local_mlp.{gate,up,down}_proj.weight  (shared)
                local_to_speech_embedding_mlps.{0..32}.{gate,up,down}_proj.weight
  PRE-HEAD NORMS: layer_norm_before_lm_heads.{0..32}.weight
  LM HEADS:     lm_heads.{0..32}.weight  ([0] = text 155648, [1..32] = audio 1025)

Output names (read by the later C++ loaders):
  GLOBAL backbone -> qwen3.*  (llama.cpp-style):
    qwen3.output_norm.weight
    qwen3.blk.{i}.attn_norm.weight  attn_q.weight  attn_k.weight  attn_v.weight
    qwen3.blk.{i}.attn_o.weight  attn_q_norm.weight  attn_k_norm.weight
    qwen3.blk.{i}.ffn_norm.weight  ffn_gate.weight  ffn_up.weight  ffn_down.weight
  LOCAL backbone -> local.*  (identical per-layer layout):
    local.output_norm.weight
    local.blk.{i}.attn_norm.weight  attn_q.weight  attn_k.weight  attn_v.weight
    local.blk.{i}.attn_o.weight  attn_q_norm.weight  attn_k_norm.weight
    local.blk.{i}.ffn_norm.weight  ffn_gate.weight  ffn_up.weight  ffn_down.weight
  embeddings / adapters / norms / heads -> lc.*:
    lc.embed.{0..32}.weight                 (= model.embedding_list.{i}.weight)
    lc.in_mlp.{gate,up,down}.weight         (= speech_embedding_to_local_mlp.*)
    lc.out_mlp.{0..32}.{gate,up,down}.weight(= local_to_speech_embedding_mlps.*)
    lc.head_norm.{0..32}.weight             (= layer_norm_before_lm_heads.{i})
    lc.lm_head.{0..32}.weight               (= lm_heads.{i}.weight)

The global `embed_tokens` is frozen/unused in this checkpoint and is NOT emitted
(no qwen3.token_embd) — the text path uses lc.embed.0 instead.

Metadata (v1.0/Delay only): global Qwen3 dims from config["language_config"];
local dims from the top-level config (hidden=local_hidden_size,
n_layers=local_num_layers, intermediate=local_ffn_hidden_size,
rms_eps=language_config.rms_norm_eps) plus the local head_dim / n_heads /
n_kv_heads DERIVED FROM THE REAL local q/k_proj tensor shapes (q_proj rows /
head_dim = n_heads; k_proj rows / head_dim = n_kv_heads; head_dim = q_norm
length). For this checkpoint those are head_dim=128, n_heads=16, n_kv_heads=8
(local_hidden=1536). The special-token ids and lc.* scalars are read from config
(with fallbacks below). The Delay local backbone is stamped `local.arch="qwen3"`.

--- v1.5 / MossTTSLocal (GPT-J local) ---
Detected by `"gpt2_config" in cfg` (see remap_v15). Differences from Delay:
  GLOBAL backbone (Qwen3, prefixed `transformer.*`, dims from config["qwen3_config"]):
    transformer.norm.weight                    -> qwen3.output_norm.weight
    transformer.layers.{i}.*                    -> qwen3.blk.{i}.* (same LAYER_MAP)
    transformer.embed_tokens.weight             -> lc.embed.0.weight (text input embed)
  LOCAL depth transformer (GPT-J, prefixed `local_transformer.h.{i}.`, dims from
  config["gpt2_config"]; metadata `local.arch="gptj"`, silu activation, rope_base
  1e6, ln_eps 1e-6):
    local_transformer.h.{i}.ln_1/ln_2.{w,b}      -> local.blk.{i}.ln1/ln2.{weight,bias}
    local_transformer.h.{i}.attn.c_attn/c_proj.{w,b} -> local.blk.{i}.cattn/cproj.{weight,bias}
    local_transformer.h.{i}.mlp.fc_in/fc_out.{w,b}   -> local.blk.{i}.cfc/mlp_cproj.{weight,bias}
    local_transformer.ln_f.{weight,bias}         -> local.output_norm.{weight,bias}
  BARE tied heads (no in/out MLP, no pre-head norm; audio vocab = 1024, NO +1;
  metadata `lc.bare_heads=1`, `lc.local_text_head_mode=1`, `lc.stereo=1`):
    audio_embeddings.{c}.weight                  -> lc.embed.{c+1}.weight
    audio_lm_heads.{c}.weight                    -> lc.lm_head.{c+1}.weight
    local_text_lm_head.weight [2,H]              -> lc.local_text_head.weight
    text_lm_head.weight                          -> SKIPPED (tied to embed_tokens; 1.5 GB dup)

Usage:
  python scripts/convert_moss_tts_local_to_gguf.py \
      --model OpenMOSS-Team/MOSS-TTS-Local-Transformer \
      --out models/moss-tts-local-f32.gguf [--strict]
"""
import argparse, json, os, re, numpy as np, gguf
from safetensors import safe_open

# Fallback special-token ids (only used when absent from config.json).
DEFAULTS = {
    "pad_token_id": 151643,
    "im_start_token_id": 151644,
    "im_end_token_id": 151645,
    "audio_start_token_id": 151652,
    "audio_end_token_id": 151653,
    "audio_user_slot_token_id": 151654,
    "audio_assistant_gen_slot_token_id": 151656,
    "audio_assistant_delay_slot_token_id": 151662,
    "audio_pad_code": 1024,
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

# Shared MLP proj suffix -> output suffix (gate/up/down).
MLP_MAP = {
    "gate_proj.weight": "gate.weight",
    "up_proj.weight":   "up.weight",
    "down_proj.weight": "down.weight",
}

_GLOBAL_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_LOCAL_LAYER_RE  = re.compile(r"^local_transformer\.layers\.(\d+)\.(.+)$")
_EMB_RE          = re.compile(r"^model\.embedding_list\.(\d+)\.weight$")
_IN_MLP_RE       = re.compile(r"^speech_embedding_to_local_mlp\.(\w+\.weight)$")
_OUT_MLP_RE      = re.compile(r"^local_to_speech_embedding_mlps\.(\d+)\.(\w+\.weight)$")
_HEAD_NORM_RE    = re.compile(r"^layer_norm_before_lm_heads\.(\d+)\.weight$")
_HEAD_RE         = re.compile(r"^lm_heads\.(\d+)\.weight$")

# --- Real MOSS-TTS-Local-Transformer-v1.5 (MossTTSLocal / GPT-J local) source keys ---
# Detected by `"gpt2_config" in cfg`. The v1.5 backbone is prefixed `transformer.*`
# (Qwen3, 36L hidden 2560), the local depth transformer is a GPT-J block prefixed
# `local_transformer.h.{i}.`, and the heads/embeddings are BARE tied tables
# (audio_embeddings/audio_lm_heads [1024,2560], local_text_lm_head [2,2560]).
# `text_lm_head` is tied to embed_tokens (1.5 GB dup) -> SKIPPED.
# Audio channel c -> slot c+1 (index 0 is the text channel: lc.embed.0 / lc.lm_head.0).
_V15_BACKBONE_NORM = "transformer.norm.weight"
_V15_BACKBONE_LAYER_RE = re.compile(r"^transformer\.layers\.(\d+)\.(.+)$")
_V15_TEXT_EMB = "transformer.embed_tokens.weight"          # -> lc.embed.0 (text input embed)
_V15_AUDIO_EMB_RE  = re.compile(r"^audio_embeddings\.(\d+)\.weight$")   # -> lc.embed.{c+1}
_V15_AUDIO_HEAD_RE = re.compile(r"^audio_lm_heads\.(\d+)\.weight$")     # -> lc.lm_head.{c+1}
_V15_LOCAL_TEXT_HEAD = "local_text_lm_head.weight"          # -> lc.local_text_head
_V15_GPTJ_LAYER_RE = re.compile(r"^local_transformer\.h\.(\d+)\.(.+)$")
_V15_GPTJ_LNF_RE   = re.compile(r"^local_transformer\.ln_f\.(weight|bias)$")
# tied/unused in this checkpoint (skip to avoid a 1.5 GB duplicate of embed_tokens):
_V15_SKIP = {"text_lm_head.weight"}
# GPT-J per-layer suffix -> gpt2.cpp expected suffix (under local.blk.{i}.)
_GPTJ_LAYER_MAP = {
    "ln_1.weight": "ln1.weight", "ln_1.bias": "ln1.bias",
    "attn.c_attn.weight": "cattn.weight", "attn.c_attn.bias": "cattn.bias",
    "attn.c_proj.weight": "cproj.weight", "attn.c_proj.bias": "cproj.bias",
    "ln_2.weight": "ln2.weight", "ln_2.bias": "ln2.bias",
    "mlp.fc_in.weight": "cfc.weight", "mlp.fc_in.bias": "cfc.bias",
    "mlp.fc_out.weight": "mlp_cproj.weight", "mlp.fc_out.bias": "mlp_cproj.bias",
}


def remap_v15(src):
    """Map a real-v1.5 (GPT-J local) checkpoint key to its output GGUF name."""
    if src in _V15_SKIP:
        return ("__SKIP__",)
    if src == _V15_BACKBONE_NORM:
        return ("qwen3.output_norm.weight",)
    m = _V15_BACKBONE_LAYER_RE.match(src)
    if m:
        out = LAYER_MAP.get(m.group(2))
        return (f"qwen3.blk.{m.group(1)}.{out}",) if out else None
    if src == _V15_TEXT_EMB:
        return ("lc.embed.0.weight",)
    m = _V15_AUDIO_EMB_RE.match(src)
    if m:
        return (f"lc.embed.{int(m.group(1)) + 1}.weight",)
    m = _V15_AUDIO_HEAD_RE.match(src)
    if m:
        return (f"lc.lm_head.{int(m.group(1)) + 1}.weight",)
    if src == _V15_LOCAL_TEXT_HEAD:
        return ("lc.local_text_head.weight",)
    m = _V15_GPTJ_LNF_RE.match(src)
    if m:
        return (f"local.output_norm.{m.group(1)}",)
    m = _V15_GPTJ_LAYER_RE.match(src)
    if m:
        out = _GPTJ_LAYER_MAP.get(m.group(2))
        return (f"local.blk.{m.group(1)}.{out}",) if out else None
    return None


def remap(src):
    """Map a checkpoint key to its output GGUF name, or None if unmapped.

    Returns None to *drop* a key only for the frozen global embed_tokens; any
    other unmapped key is a real miss and is reported (and fails --strict).
    """
    # Frozen/unused global text embedding — intentionally skipped.
    if src == "model.language_model.embed_tokens.weight":
        return ("__SKIP__",)
    if src == "model.language_model.norm.weight":
        return ("qwen3.output_norm.weight",)
    if src == "local_transformer.norm.weight":
        return ("local.output_norm.weight",)
    m = _GLOBAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"qwen3.blk.{i}.{out}",) if out else None
    m = _LOCAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"local.blk.{i}.{out}",) if out else None
    m = _EMB_RE.match(src)
    if m:
        return (f"lc.embed.{int(m.group(1))}.weight",)
    m = _IN_MLP_RE.match(src)
    if m:
        out = MLP_MAP.get(m.group(1))
        return (f"lc.in_mlp.{out}",) if out else None
    m = _OUT_MLP_RE.match(src)
    if m:
        out = MLP_MAP.get(m.group(2))
        return (f"lc.out_mlp.{int(m.group(1))}.{out}",) if out else None
    m = _HEAD_NORM_RE.match(src)
    if m:
        return (f"lc.head_norm.{int(m.group(1))}.weight",)
    m = _HEAD_RE.match(src)
    if m:
        return (f"lc.lm_head.{int(m.group(1))}.weight",)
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
    is_v15 = "gpt2_config" in cfg  # MossTTSLocal (GPT-J local). Else: Delay (Qwen3 local).

    shards = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    if not shards:
        raise SystemExit(f"no .safetensors in {d}")

    # Load every shard into a flat dict. Try the numpy frame first (torch-free);
    # v1.0 checkpoints are f32 and load directly. v1.5 ships bfloat16, which numpy
    # cannot represent -> fall back to the torch frame and cast bf16 -> f32 (the
    # GGUF is written f32 anyway; quantization happens later via quantize_gguf.py).
    tensors = {}
    for s in shards:
        path = os.path.join(d, s)
        try:
            with safe_open(path, framework="np") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
        except (TypeError, ValueError):
            import torch  # only needed for bf16 checkpoints (real v1.5)
            with safe_open(path, framework="pt") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k).to(torch.float32).cpu().numpy()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-tts-local")

    if not is_v15:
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
        # hidden / n_layers / intermediate come from the top-level config; rms_eps is
        # shared with the language_config. head_dim / n_heads / n_kv_heads are DERIVED
        # FROM THE REAL local q/k_proj tensor shapes (the local config deepcopies
        # head_dim from language_config, so we must not assume hidden/head_dim).
        local_hidden = int(cfg["local_hidden_size"])
        local_layers = int(cfg["local_num_layers"])
        local_ffn    = int(cfg["local_ffn_hidden_size"])

        q_norm = tensors.get("local_transformer.layers.0.self_attn.q_norm.weight")
        q_proj = tensors["local_transformer.layers.0.self_attn.q_proj.weight"]
        k_proj = tensors["local_transformer.layers.0.self_attn.k_proj.weight"]
        # q_norm length is per-head dim; fall back to global head_dim if absent.
        local_head_dim = int(q_norm.shape[0]) if q_norm is not None else g_head_dim
        if local_head_dim <= 0 or (q_proj.shape[0] % local_head_dim) != 0:
            # Defensive: head_dim must divide the q_proj row count.
            local_head_dim = g_head_dim
        local_n_heads    = int(q_proj.shape[0]) // local_head_dim
        local_n_kv_heads = int(k_proj.shape[0]) // local_head_dim

        w.add_string("local.arch", "qwen3")   # Delay local backbone is Qwen3
        w.add_uint32("local.hidden",       local_hidden)
        w.add_uint32("local.n_layers",     local_layers)
        w.add_uint32("local.n_heads",      local_n_heads)
        w.add_uint32("local.n_kv_heads",   local_n_kv_heads)
        w.add_uint32("local.head_dim",     local_head_dim)
        w.add_uint32("local.intermediate", local_ffn)
        w.add_float32("local.rms_eps",     float(lc["rms_norm_eps"]))

        # ---- MossTTSLocal (lc.*) metadata ----
        n_vq = int(cfg.get("n_vq", 32))
        # config stores audio_vocab_size as the number of real codes (1024); the
        # loader's audio vocab is +1 (audio pad/EOS code) — matches the real 1025
        # embedding_list/lm_head rows.
        audio_vocab = int(cfg.get("audio_vocab_size", 1024)) + 1
        w.add_uint32("lc.n_vq",        n_vq)
        w.add_uint32("lc.audio_vocab", audio_vocab)
        w.add_uint32("lc.additional_mlp_ffn",
                     int(cfg.get("additional_mlp_ffn_hidden_size", 2048)))
        w.add_uint32("lc.sample_rate",
                     int(cfg.get("sampling_rate", cfg.get("sample_rate", 24000))))

        # ---- v1.5 flags (default to 0 for v1.0 checkpoints; ADDITIVE) ----
        # local_text_head_mode: 1 = binary (v1.5's 2-wide local_text_lm_head), else 0.
        mode = 1 if str(cfg.get("local_text_head_mode", "")).lower() == "binary" else 0
        w.add_uint32("lc.local_text_head_mode", mode)
        # stereo: 1 when the model has 2 audio channels, else 0 (mono, incl. v1.0).
        nch = int(cfg.get("audio_number_channels", cfg.get("number_audio_channels",
                  cfg.get("number_channels", 1))))
        w.add_uint32("lc.stereo", 1 if nch == 2 else 0)

        def special(name):
            return int(cfg.get(name, DEFAULTS[name]))

        w.add_uint32("lc.pad_token_id",                     special("pad_token_id"))
        w.add_uint32("lc.im_start_token_id",                special("im_start_token_id"))
        w.add_uint32("lc.im_end_token_id",                  special("im_end_token_id"))
        w.add_uint32("lc.audio_start_token_id",             special("audio_start_token_id"))
        w.add_uint32("lc.audio_end_token_id",               special("audio_end_token_id"))
        w.add_uint32("lc.audio_user_slot_token_id",         special("audio_user_slot_token_id"))
        w.add_uint32("lc.audio_assistant_gen_slot_token_id",
                     special("audio_assistant_gen_slot_token_id"))
        w.add_uint32("lc.audio_assistant_delay_slot_token_id",
                     special("audio_assistant_delay_slot_token_id"))
        w.add_uint32("lc.audio_pad_code",                   special("audio_pad_code"))
    else:
        # ---- Real v1.5 (MossTTSLocal / GPT-J local) metadata ----
        qc = cfg["qwen3_config"]; gc = cfg["gpt2_config"]
        g_head_dim = int(qc.get("head_dim", qc["hidden_size"] // qc["num_attention_heads"]))
        w.add_uint32("qwen3.hidden",       int(qc["hidden_size"]))
        w.add_uint32("qwen3.n_layers",     int(qc["num_hidden_layers"]))
        w.add_uint32("qwen3.n_heads",      int(qc["num_attention_heads"]))
        w.add_uint32("qwen3.n_kv_heads",   int(qc["num_key_value_heads"]))
        w.add_uint32("qwen3.head_dim",     g_head_dim)
        w.add_uint32("qwen3.intermediate", int(qc["intermediate_size"]))
        w.add_float32("qwen3.rope_base",   float(qc["rope_theta"]))
        w.add_float32("qwen3.rms_eps",     float(qc["rms_norm_eps"]))
        w.add_uint32("qwen3.text_vocab",   int(qc["vocab_size"]))

        # ---- LOCAL depth transformer metadata (GPT-J) ----
        n_embd = int(gc["n_embd"]); n_head = int(gc["n_head"])
        local_hidden     = n_embd
        local_layers     = int(gc["n_layer"])
        local_n_heads    = n_head
        local_n_kv_heads = n_head
        local_head_dim   = n_embd // n_head
        local_ffn        = int(gc["n_inner"])
        w.add_string("local.arch", "gptj")
        w.add_uint32("local.hidden",    local_hidden)
        w.add_uint32("local.n_layers",  local_layers)
        w.add_uint32("local.n_head",    n_head)
        w.add_uint32("local.head_dim",  local_head_dim)
        w.add_uint32("local.d_ff",      local_ffn)
        w.add_float32("local.rope_base", float(gc["rope_base"]))
        w.add_float32("local.ln_eps",   float(gc["layer_norm_epsilon"]))
        w.add_string("local.activation", str(gc.get("activation_function", "silu")))

        # ---- lc.* head/embed metadata (bare tied heads) ----
        n_vq = int(cfg["n_vq"])
        w.add_uint32("lc.n_vq",        n_vq)
        w.add_uint32("lc.audio_vocab", int(cfg["audio_vocab_size"]))   # 1024, NO +1
        w.add_uint32("lc.bare_heads",  1)
        w.add_uint32("lc.local_text_head_mode", 1)
        w.add_uint32("lc.stereo",      1)
        w.add_uint32("lc.sample_rate", int(cfg.get("sampling_rate", 48000)))

        def sp(name, default):
            return int(cfg.get(name, default))

        w.add_uint32("lc.pad_token_id",            sp("pad_token_id", 151643))
        w.add_uint32("lc.im_start_token_id",       sp("im_start_token_id", 151644))
        w.add_uint32("lc.im_end_token_id",         sp("im_end_token_id", 151645))
        w.add_uint32("lc.audio_start_token_id",    sp("audio_start_token_id", 151669))
        w.add_uint32("lc.audio_end_token_id",      sp("audio_end_token_id", 151670))
        w.add_uint32("lc.audio_user_slot_token_id", sp("audio_user_slot_token_id", 151654))
        w.add_uint32("lc.audio_assistant_gen_slot_token_id",
                     sp("audio_assistant_gen_slot_token_id", 151656))
        w.add_uint32("lc.audio_pad_code",          sp("audio_pad_token_id", 1024))

    # ---- tensors ----
    emitted = {}   # out_name -> src_key (dup guard)
    unmapped = []
    skipped = 0

    def emit(out_name, arr):
        w.add_tensor(out_name, np.ascontiguousarray(arr.astype(np.float32)))

    remap_fn = remap_v15 if is_v15 else remap
    for k in sorted(tensors.keys()):
        outs = remap_fn(k)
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
    print(f"  local: hidden={local_hidden} n_layers={local_layers} "
          f"n_heads={local_n_heads} n_kv_heads={local_n_kv_heads} "
          f"head_dim={local_head_dim} intermediate={local_ffn}")


if __name__ == "__main__":
    main()
