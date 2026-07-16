#!/usr/bin/env python3
"""Convert OpenMOSS-Team/MOSS-TTS-Nano-100M (MossTTSNanoForCausalLM) -> GGUF.

Emits the global 12-layer GPT-2 backbone, the 1-layer local depth GPT-2
transformer, the 17 input embeddings (1 text + 16 audio), and the 17 LM heads
(1 text + 16 audio), plus all dims / special-token ids, under the names the
V4 (MossTTSNano) C++ loaders (gpt2.cpp + the T4..T7 backbone/local/embeds/heads)
read.

Source key names (verified against the published HF modeling code
modeling_moss_tts_nano.py + gpt2_decoder.py for
OpenMOSS-Team/MOSS-TTS-Nano-100M):

  GLOBAL backbone (GPT-2, `transformer.`):
    transformer.wte.weight                         (16384 x 768 text embedding)
    transformer.ln_f.{weight,bias}
    transformer.h.{i}.ln_1.{weight,bias}
    transformer.h.{i}.attn.c_attn.{weight,bias}    (nn.Linear, [3H, H])
    transformer.h.{i}.attn.c_proj.{weight,bias}    (nn.Linear, [H, H])
    transformer.h.{i}.ln_2.{weight,bias}
    transformer.h.{i}.mlp.fc_in.{weight,bias}      (nn.Linear, [d_ff, H])
    transformer.h.{i}.mlp.fc_out.{weight,bias}     (nn.Linear, [H, d_ff])
  AUDIO input embeddings (16):
    audio_embeddings.{0..15}.weight                (1024 x 768, NO pad row)
  LM heads (tied -> usually absent from the saved state-dict; emitted from the
  tied source when missing):
    text_lm_head.weight        <- tied to transformer.wte.weight
    audio_lm_heads.{0..15}.weight  <- tied to audio_embeddings.{i}.weight
  LOCAL depth transformer (GPT-2, `local_transformer.`, n_layer=1, wte=Identity):
    local_transformer.ln_f.{weight,bias}
    local_transformer.h.0.ln_1.{weight,bias}
    local_transformer.h.0.attn.c_attn.{weight,bias}
    local_transformer.h.0.attn.c_proj.{weight,bias}
    local_transformer.h.0.ln_2.{weight,bias}
    local_transformer.h.0.mlp.fc_in.{weight,bias}
    local_transformer.h.0.mlp.fc_out.{weight,bias}
    local_transformer.wte.weight  (frozen nn.Identity placeholder; SKIPPED)

DEVIATIONS from the original task guesses (driven by the REAL checkpoint):
  * This is NOT an HF GPT-2 `Conv1D` model. Every projection (c_attn, c_proj,
    fc_in, fc_out) is a plain `nn.Linear`, so weights are already stored
    `[out, in]` — the ggml orientation the C++ gpt2 layer expects. NO Conv1D
    transpose is performed (it would be wrong here). `emit()` writes weights
    as-is; only the f32 cast / contiguity normalisation is applied. The
    orientation was verified against the w_gpt2_block fixture: cattn [3H,H],
    cfc (fc_in) [d_ff,H], mlp_cproj (fc_out) [H,d_ff], cproj [H,H].
  * The MLP projections are named `mlp.fc_in` / `mlp.fc_out` (GPT-J style), NOT
    `mlp.c_fc` / `mlp.c_proj`. They map to output `cfc` / `mlp_cproj`.
  * The local transformer block prefix is `local_transformer.h.{i}` (a bare
    GPT2Model), NOT `local_transformer.model.layers.{i}`.
  * Audio embeddings are size 1024 (codebook size), NOT 1025 — there is no pad
    row. The model masks audio_pad_token_id (1024) to a zero embedding in
    `_build_inputs_embeds`, so the pad token never indexes a row. Emitted
    as-is at 1024x768.
  * Text head + audio heads are TIED to wte / audio_embeddings. The saved
    state-dict typically omits the head tensors; the converter emits
    nano.head.text / nano.head.audio.{i} from the tied embedding source when
    the explicit head key is absent, and SKIPs an explicit (redundant) head
    key if it is present.

Output names (read by the later C++ loaders):
  GLOBAL backbone -> gpt2.* :
    gpt2.output_norm.{weight,bias}
    gpt2.blk.{i}.ln1.{weight,bias}  cattn.{weight,bias}  cproj.{weight,bias}
    gpt2.blk.{i}.ln2.{weight,bias}  cfc.{weight,bias}    mlp_cproj.{weight,bias}
  LOCAL backbone -> gptl.* (identical per-layer layout, 1 layer):
    gptl.output_norm.{weight,bias}
    gptl.blk.0.ln1.* cattn.* cproj.* ln2.* cfc.* mlp_cproj.*
  EMBEDDINGS (17) -> nano.embed.{0..16}.weight
    nano.embed.0      = transformer.wte         (16384 x 768 text)
    nano.embed.{1..16}= audio_embeddings.{0..15}(1024 x 768 audio)
  HEADS (17):
    nano.head.text.weight        (16384 x 768, tied to wte)
    nano.head.audio.{0..15}.weight (1024 x 768, tied to audio_embeddings.{i})

Metadata: global GPT-2 dims from config["gpt2_config"]; local dims derived from
the same gpt2_config with n_layers overridden to local_transformer_layers (and
head_dim / n_head derived from the real local c_attn tensor shape, mirroring the
RT converter's shape-derivation discipline).

Usage:
  python scripts/convert_moss_tts_nano_to_gguf.py \
      --model OpenMOSS-Team/MOSS-TTS-Nano-100M \
      --out models/moss-tts-nano-f32.gguf [--strict]
"""
import argparse, json, os, re, numpy as np, gguf
from safetensors import safe_open

# Fallback nano.* scalars / special-token ids (only used when absent from config).
DEFAULTS = {
    "n_vq": 16,
    "audio_vocab_size": 1024,
    "audio_pad_token_id": 1024,
    "pad_token_id": 3,
    "im_start_token_id": 4,
    "im_end_token_id": 5,
    "audio_start_token_id": 6,
    "audio_end_token_id": 7,
    "audio_user_slot_token_id": 8,
    "audio_assistant_slot_token_id": 9,
    "sample_rate": 48000,
}

# Per-GPT-2-block source-suffix -> output-suffix map (relative to the
# `...h.{i}.` source prefix and the `{ns}.blk.{i}.` output prefix). The MLP is
# the GPT-J `fc_in`/`fc_out` naming -> our `cfc`/`mlp_cproj`.
LAYER_MAP = {
    "ln_1.weight":          "ln1.weight",
    "ln_1.bias":            "ln1.bias",
    "attn.c_attn.weight":   "cattn.weight",
    "attn.c_attn.bias":     "cattn.bias",
    "attn.c_proj.weight":   "cproj.weight",
    "attn.c_proj.bias":     "cproj.bias",
    "ln_2.weight":          "ln2.weight",
    "ln_2.bias":            "ln2.bias",
    "mlp.fc_in.weight":     "cfc.weight",
    "mlp.fc_in.bias":       "cfc.bias",
    "mlp.fc_out.weight":    "mlp_cproj.weight",
    "mlp.fc_out.bias":      "mlp_cproj.bias",
}

_GLOBAL_LAYER_RE = re.compile(r"^transformer\.h\.(\d+)\.(.+)$")
_LOCAL_LAYER_RE  = re.compile(r"^local_transformer\.h\.(\d+)\.(.+)$")
_AUDIO_EMB_RE    = re.compile(r"^audio_embeddings\.(\d+)\.weight$")
_AUDIO_HEAD_RE   = re.compile(r"^audio_lm_heads\.(\d+)\.weight$")


def remap(src):
    """Map a checkpoint key to its output GGUF name(s), or None if unmapped.

    Returns ("__SKIP__",) to *drop* a key (frozen/unused placeholders and the
    redundant tied head tensors, which we re-emit from their tied embedding
    source). Any other unmapped key is a real miss and is reported (and fails
    --strict).
    """
    # Frozen nn.Identity placeholder for the local transformer's input embedding
    # (ignored on load by the HF model itself).
    if src == "local_transformer.wte.weight":
        return ("__SKIP__",)
    # GLOBAL text embedding -> nano.embed.0 AND the tied text head.
    if src == "transformer.wte.weight":
        return ("nano.embed.0.weight", "nano.head.text.weight")
    if src == "transformer.ln_f.weight":
        return ("gpt2.output_norm.weight",)
    if src == "transformer.ln_f.bias":
        return ("gpt2.output_norm.bias",)
    if src == "local_transformer.ln_f.weight":
        return ("gptl.output_norm.weight",)
    if src == "local_transformer.ln_f.bias":
        return ("gptl.output_norm.bias",)
    # Tied heads are normally absent from the state-dict (we synthesise them from
    # the embeddings). If present, drop them to avoid a duplicate emit.
    if src == "text_lm_head.weight":
        return ("__SKIP__",)
    m = _AUDIO_HEAD_RE.match(src)
    if m:
        return ("__SKIP__",)
    m = _GLOBAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"gpt2.blk.{i}.{out}",) if out else None
    m = _LOCAL_LAYER_RE.match(src)
    if m:
        i, suf = m.group(1), m.group(2)
        out = LAYER_MAP.get(suf)
        return (f"gptl.blk.{i}.{out}",) if out else None
    # Audio embedding c -> nano.embed.{c+1} AND the tied audio head c.
    m = _AUDIO_EMB_RE.match(src)
    if m:
        c = int(m.group(1))
        return (f"nano.embed.{c + 1}.weight", f"nano.head.audio.{c}.weight")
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
    gc = cfg.get("gpt2_config", {})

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
    w = gguf.GGUFWriter(a.out, "moss-tts-nano")

    # ---- GLOBAL GPT-2 backbone metadata (from gpt2_config) ----
    g_hidden   = int(gc.get("n_embd", cfg.get("hidden_size", 768)))
    g_n_head   = int(gc.get("n_head", 12))
    g_head_dim = g_hidden // g_n_head
    g_d_ff     = int(gc.get("n_inner") or 4 * g_hidden)
    g_n_layers = int(gc.get("n_layer", 12))
    g_rope     = float(gc.get("rope_base", 10000.0))
    g_ln_eps   = float(gc.get("layer_norm_epsilon", 1e-5))
    g_vocab    = int(gc.get("vocab_size", cfg.get("vocab_size", 16384)))

    w.add_uint32("gpt2.hidden",     g_hidden)
    w.add_uint32("gpt2.n_head",     g_n_head)
    w.add_uint32("gpt2.head_dim",   g_head_dim)
    w.add_uint32("gpt2.d_ff",       g_d_ff)
    w.add_uint32("gpt2.n_layers",   g_n_layers)
    w.add_float32("gpt2.rope_base", g_rope)
    w.add_float32("gpt2.ln_eps",    g_ln_eps)
    w.add_uint32("gpt2.text_vocab", g_vocab)

    # ---- LOCAL depth GPT-2 transformer metadata ----
    # The local transformer is the same gpt2_config with n_layer overridden to
    # local_transformer_layers; hidden / d_ff / rope / eps are inherited. The
    # n_head / head_dim are DERIVED FROM THE REAL local c_attn tensor shape
    # (c_attn rows = 3*hidden) to mirror the RT converter's shape discipline and
    # stay robust to any per-local override.
    l_n_layers = int(cfg.get("local_transformer_layers", 1))
    l_c_attn = tensors.get("local_transformer.h.0.attn.c_attn.weight")
    if l_c_attn is not None:
        l_hidden = int(l_c_attn.shape[0]) // 3        # rows = 3*hidden
    else:
        l_hidden = g_hidden
    l_n_head   = g_n_head if (l_hidden % g_head_dim == 0 and l_hidden // g_head_dim == g_n_head) \
                 else max(1, l_hidden // g_head_dim)
    l_head_dim = l_hidden // l_n_head
    l_fc_in = tensors.get("local_transformer.h.0.mlp.fc_in.weight")
    l_d_ff  = int(l_fc_in.shape[0]) if l_fc_in is not None else g_d_ff

    w.add_uint32("gptl.hidden",     l_hidden)
    w.add_uint32("gptl.n_head",     l_n_head)
    w.add_uint32("gptl.head_dim",   l_head_dim)
    w.add_uint32("gptl.d_ff",       l_d_ff)
    w.add_uint32("gptl.n_layers",   l_n_layers)
    w.add_float32("gptl.rope_base", g_rope)
    w.add_float32("gptl.ln_eps",    g_ln_eps)

    # ---- MossTTSNano (nano.*) metadata ----
    def nano(name):
        return int(cfg.get(name, DEFAULTS[name]))

    w.add_uint32("nano.n_vq",        nano("n_vq"))
    w.add_uint32("nano.audio_vocab", nano("audio_vocab_size"))
    w.add_uint32("nano.audio_pad",   nano("audio_pad_token_id"))
    w.add_uint32("nano.pad",                  nano("pad_token_id"))
    w.add_uint32("nano.im_start",             nano("im_start_token_id"))
    w.add_uint32("nano.im_end",               nano("im_end_token_id"))
    w.add_uint32("nano.audio_start",          nano("audio_start_token_id"))
    w.add_uint32("nano.audio_end",            nano("audio_end_token_id"))
    w.add_uint32("nano.audio_user_slot",      nano("audio_user_slot_token_id"))
    w.add_uint32("nano.audio_assistant_slot", nano("audio_assistant_slot_token_id"))
    w.add_uint32("nano.sample_rate",
                 int(cfg.get("audio_tokenizer_sample_rate",
                             cfg.get("sample_rate", DEFAULTS["sample_rate"]))))

    # ---- tensors ----
    emitted = {}   # out_name -> src_key (dup guard)
    unmapped = []
    skipped = 0

    def emit(out_name, arr):
        # All weights are plain nn.Linear / nn.Embedding / LayerNorm — already in
        # [out, in] / [rows, hidden] (ggml) orientation. No Conv1D transpose.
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
          f"{len(emitted)} output tensors, {skipped} skipped (frozen/tied), "
          f"{len(unmapped)} unmapped")
    print(f"  global: hidden={g_hidden} n_head={g_n_head} head_dim={g_head_dim} "
          f"d_ff={g_d_ff} n_layers={g_n_layers} rope={g_rope} vocab={g_vocab}")
    print(f"  local:  hidden={l_hidden} n_head={l_n_head} head_dim={l_head_dim} "
          f"d_ff={l_d_ff} n_layers={l_n_layers}")


if __name__ == "__main__":
    main()
