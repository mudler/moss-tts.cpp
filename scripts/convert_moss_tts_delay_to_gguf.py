#!/usr/bin/env python3
"""Convert OpenMOSS-Team/MOSS-TTS (MossTTSDelay) safetensors -> GGUF.

Emits the Qwen3 backbone, the 32 audio-codebook input embeddings, and the
33 LM heads (1 text + 32 audio) under the names the V1 (MossTTSDelay) C++
loaders read, plus all backbone dims / special-token ids read straight from
config.json.

Source key names (verified against OpenMOSS-Team/MOSS-TTS
model.safetensors.index.json — 463 tensors, 0 unmapped):
  backbone (Qwen3ForCausalLM, prefixed `language_model.`):
    language_model.embed_tokens.weight
    language_model.norm.weight
    language_model.layers.{i}.input_layernorm.weight
    language_model.layers.{i}.post_attention_layernorm.weight
    language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    language_model.layers.{i}.self_attn.{q,k}_norm.weight
    language_model.layers.{i}.mlp.{gate,up,down}_proj.weight
  audio input embeddings:  emb_ext.{0..31}.weight
  LM heads:                lm_heads.{0..32}.weight  (0 = text, 1..32 = audio)

Output names (read by the later C++ loaders):
  backbone -> qwen3.*  (llama.cpp-style):
    qwen3.output_norm.weight
    qwen3.blk.{i}.attn_norm.weight  attn_q.weight  attn_k.weight  attn_v.weight
    qwen3.blk.{i}.attn_o.weight  attn_q_norm.weight  attn_k_norm.weight
    qwen3.blk.{i}.ffn_norm.weight  ffn_gate.weight  ffn_up.weight  ffn_down.weight
  embeddings / heads -> de.*:
    de.embed_tokens.weight                 (= language_model.embed_tokens.weight)
    de.emb_ext.{0..31}.weight              (= emb_ext.{i}.weight)
    de.lm_head_text.weight                 (= lm_heads.0.weight)
    de.lm_head_audio.{0..31}.weight        (= lm_heads.{i+1}.weight)

Metadata read from config.json["language_config"] (Qwen3 dims) and the
MossTTSDelay top-level fields (special-token ids, n_vq, audio vocab, sample rate).

Usage:
  python scripts/convert_moss_tts_delay_to_gguf.py \
      --model OpenMOSS-Team/MOSS-TTS \
      --out models/moss-tts-delay-f32.gguf [--strict]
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

# Per-layer Qwen3 source-suffix -> output-suffix map (relative to
# language_model.layers.{i}. and qwen3.blk.{i}. respectively).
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

_LAYER_RE = re.compile(r"^language_model\.layers\.(\d+)\.(.+)$")
_EMB_RE   = re.compile(r"^emb_ext\.(\d+)\.weight$")
_HEAD_RE  = re.compile(r"^lm_heads\.(\d+)\.weight$")


def remap(src):
    """Map a checkpoint key to its output GGUF name, or None if unmapped."""
    if src == "language_model.embed_tokens.weight":
        return ("de.embed_tokens.weight",)
    if src == "language_model.norm.weight":
        return ("qwen3.output_norm.weight",)
    m = _LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        if out is None:
            return None
        return (f"qwen3.blk.{i}.{out}",)
    m = _EMB_RE.match(src)
    if m:
        return (f"de.emb_ext.{int(m.group(1))}.weight",)
    m = _HEAD_RE.match(src)
    if m:
        h = int(m.group(1))
        if h == 0:
            return ("de.lm_head_text.weight",)
        return (f"de.lm_head_audio.{h - 1}.weight",)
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
    w = gguf.GGUFWriter(a.out, "moss-tts-delay")

    # ---- Qwen3 backbone metadata (read from config; hardcode nothing) ----
    head_dim = lc.get("head_dim",
                       lc["hidden_size"] // lc["num_attention_heads"])
    w.add_uint32("qwen3.hidden",       int(lc["hidden_size"]))
    w.add_uint32("qwen3.n_layers",     int(lc["num_hidden_layers"]))
    w.add_uint32("qwen3.n_heads",      int(lc["num_attention_heads"]))
    w.add_uint32("qwen3.n_kv_heads",   int(lc["num_key_value_heads"]))
    w.add_uint32("qwen3.head_dim",     int(head_dim))
    w.add_uint32("qwen3.intermediate", int(lc["intermediate_size"]))
    w.add_float32("qwen3.rope_base",   float(lc["rope_theta"]))
    w.add_float32("qwen3.rms_eps",     float(lc["rms_norm_eps"]))
    w.add_uint32("qwen3.text_vocab",   int(lc["vocab_size"]))

    # ---- MossTTSDelay metadata ----
    n_vq = int(cfg.get("n_vq", 32))
    # audio codebook size + 1 (audio pad/EOS code). config stores audio_vocab_size
    # as the number of real codes (1024); the loader's audio vocab is +1.
    audio_vocab = int(cfg.get("audio_vocab_size", 1024)) + 1
    w.add_uint32("moss.de.n_vq",        n_vq)
    w.add_uint32("moss.de.audio_vocab", audio_vocab)
    w.add_uint32("moss.de.sample_rate",
                 int(cfg.get("sampling_rate", cfg.get("sample_rate", 24000))))

    def special(name):
        return int(cfg.get(name, DEFAULTS[name]))

    w.add_uint32("moss.de.pad_token_id",                    special("pad_token_id"))
    w.add_uint32("moss.de.im_start_token_id",               special("im_start_token_id"))
    w.add_uint32("moss.de.im_end_token_id",                 special("im_end_token_id"))
    w.add_uint32("moss.de.audio_start_token_id",            special("audio_start_token_id"))
    w.add_uint32("moss.de.audio_end_token_id",              special("audio_end_token_id"))
    w.add_uint32("moss.de.audio_user_slot_token_id",        special("audio_user_slot_token_id"))
    w.add_uint32("moss.de.audio_assistant_gen_slot_token_id",
                 special("audio_assistant_gen_slot_token_id"))
    w.add_uint32("moss.de.audio_assistant_delay_slot_token_id",
                 special("audio_assistant_delay_slot_token_id"))
    w.add_uint32("moss.de.audio_pad_code",                  special("audio_pad_code"))

    # ---- tensors ----
    emitted = {}   # out_name -> src_key (dup guard)
    unmapped = []

    def emit(out_name, arr):
        w.add_tensor(out_name, np.ascontiguousarray(arr.astype(np.float32)))

    for k in sorted(tensors.keys()):
        outs = remap(k)
        if outs is None:
            unmapped.append(k)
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
          f"{len(emitted)} output tensors, {len(unmapped)} unmapped")


if __name__ == "__main__":
    main()
