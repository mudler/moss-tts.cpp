#!/usr/bin/env python3
"""Convert OpenMOSS-Team/MOSS-Audio-Tokenizer safetensors -> GGUF.

Fuses weight-normalized 1x1 convs into dense linears and emits the
encoder/quantizer/decoder tensors under their original PyTorch names, plus
metadata (dims, ratios, sample rate) the C++ loader builds the towers from.

The upstream checkpoint stores the encoder/decoder/quantizer projection convs
as weight-normalized parametrizations:
    <name>.parametrizations.weight.original0   # g, shape (out, 1, 1)
    <name>.parametrizations.weight.original1   # v, shape (out, in, 1)
    <name>.bias
These are fused into a dense (out, in) `<name>.weight` (see fuse_wn). All other
tensors (transformer norm/attn/linear/layer_scale, codebooks, biases) pass
through verbatim. Identity projections (in == d_model == out) are absent in the
checkpoint and are simply not emitted; the C++ loader treats a missing
input_proj/output_proj as identity.

Upstream key names were verified against model.safetensors.index.json and match
the C++ loader's expectations EXACTLY (encoder./decoder./quantizer. prefixes,
no extra `model.` prefix), so the pass-through is verbatim. See docs/conversion.md.

Usage:
  python scripts/convert_audio_tokenizer_to_gguf.py \
      --model OpenMOSS-Team/MOSS-Audio-Tokenizer \
      --out models/moss-audio-tokenizer-f32.gguf [--strict]
"""
import argparse, json, os, numpy as np, gguf
from safetensors import safe_open


def fuse_wn(g, v):
    """Reconstruct a torch weight_norm(dim=0) 1x1 conv as a dense (out, in) linear.

    g: (out, 1, 1)  v: (out, in, 1) -> (out, in) f32.
    torch reconstructs W = g * v / ||v|| with the norm taken over every dim
    except dim 0, i.e. over (in, kernel) per output channel. For a 1x1 conv the
    kernel dim is 1, so after squeezing it the norm is over axis=1 (in).
    """
    v2 = v.reshape(v.shape[0], v.shape[1])
    norm = np.sqrt((v2 ** 2).sum(1, keepdims=True))
    return (g.reshape(-1, 1) * v2 / norm).astype(np.float32)


# Explicit, self-describing stage tables for the encoder/decoder towers. The
# C++ loader builds the towers generically from these arrays instead of a
# hardcoded table, so the same code drives both the real model and the tiny
# e2e fixture. Each stage i is one of:
#   kind=0 (patch): patch[i] = patch size, all other dims 0. For the encoder
#                   these are patch_down (frame-rate /= patch); for the decoder
#                   patch_up (frame-rate *= patch).
#   kind=1 (transformer): in_dim/d_model/n_heads/n_layers/d_ff/out_dim set,
#                   patch=0. The transformer weight prefix is implicit:
#                   "encoder.{i}" / "decoder.{i}" (matches load_transformer).
#
# Columns: (kind, patch, in_dim, d_model, n_heads, n_layers, d_ff, out_dim)
ENCODER_STAGES = [
    (0, 240, 0,    0,    0,  0,  0,    0),
    (1, 0,   240,  768,  12, 12, 3072, 384),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   768,  768,  12, 12, 3072, 384),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   768,  768,  12, 12, 3072, 640),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   1280, 1280, 20, 32, 5120, 768),
]
DECODER_STAGES = [
    (1, 0,   768,  1280, 20, 32, 5120, 1280),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   640,  768,  12, 12, 3072, 768),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   384,  768,  12, 12, 3072, 768),
    (0, 2,   0,    0,    0,  0,  0,    0),
    (1, 0,   384,  768,  12, 12, 3072, 240),
    (0, 240, 0,    0,    0,  0,  0,    0),
]


def emit_stage_table(w, which, stages):
    """Write one tower's stage table as int32[] arrays under moss.at.{which}.*."""
    n = len(stages)
    w.add_uint32(f"moss.at.{which}.n_stages", n)
    cols = ["kind", "patch", "in_dim", "d_model", "n_heads", "n_layers", "d_ff", "out_dim"]
    for j, name in enumerate(cols):
        w.add_array(f"moss.at.{which}.{name}", [int(s[j]) for s in stages])


def emit_stage_tables(w):
    emit_stage_table(w, "enc", ENCODER_STAGES)
    emit_stage_table(w, "dec", DECODER_STAGES)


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
    shards = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    if not shards:
        raise SystemExit(f"no .safetensors in {d}")

    tensors = {}
    for s in shards:
        with safe_open(os.path.join(d, s), framework="np") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-audio-tokenizer")

    qk = cfg["quantizer_kwargs"]
    w.add_uint32("moss.at.sample_rate", cfg.get("sample_rate", 24000))
    w.add_uint32("moss.at.downsample", cfg.get("downsample_rate", 1920))
    w.add_uint32("moss.at.num_quantizers", qk["num_quantizers"])
    w.add_uint32("moss.at.codebook_size", qk["codebook_size"])
    w.add_uint32("moss.at.codebook_dim", qk["codebook_dim"])
    w.add_uint32("moss.at.rvq_dim", qk["rvq_dim"])
    w.add_float32("moss.at.context_seconds",
                  float(cfg.get("causal_transformer_context_duration", 10)))
    w.add_string("moss.at.encoder_kwargs", json.dumps(cfg["encoder_kwargs"]))
    w.add_string("moss.at.decoder_kwargs", json.dumps(cfg["decoder_kwargs"]))

    emit_stage_tables(w)

    seen = set()
    unmapped = []

    def emit(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
        seen.add(name)

    for k in list(tensors.keys()):
        if ".parametrizations.weight.original0" in k:
            base = k.replace(".parametrizations.weight.original0", "")
            g = tensors[k]
            v = tensors[base + ".parametrizations.weight.original1"]
            emit(base + ".weight", fuse_wn(g, v))
            seen.add(k)
            seen.add(base + ".parametrizations.weight.original1")
        elif ".parametrizations.weight.original1" in k:
            seen.add(k)  # handled alongside original0
        elif (k.endswith(".bias") or k.endswith(".weight")
              or k.endswith(".scale") or k.endswith("codebook.weight")):
            emit(k, tensors[k])
        else:
            unmapped.append(k)

    if unmapped:
        print(f"WARNING: {len(unmapped)} unmapped keys, e.g. {unmapped[:10]}")
        if a.strict:
            raise SystemExit(f"strict: {len(unmapped)} unmapped keys")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {len(seen)} source keys consumed, {len(unmapped)} unmapped")


if __name__ == "__main__":
    main()
