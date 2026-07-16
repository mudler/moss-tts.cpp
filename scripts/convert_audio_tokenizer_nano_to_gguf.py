#!/usr/bin/env python3
"""Convert an OpenMOSS "Cat" ResidualLFQ audio tokenizer safetensors -> GGUF.

Handles BOTH OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano (48 kHz stereo, RVQ-16)
AND OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 (48 kHz stereo, 32 quantizers,
ResidualLFQ) — they are the SAME architecture family and this converter is
fully config-driven, so it adapts to either without a fork. Everything that
differs between the two (num_quantizers, codebook_size/dim, rvq_dim, the number
of enc/dec stages and each stage's d_model/n_heads/n_layers/d_ff, sample_rate,
downsample, number_channels, channel_interleave) is read from the model's
config.json at conversion time — nothing is hardcoded to Nano's counts.

The "Cat" codec is the SAME architectural family as the 24 kHz Foundation
codec (PatchedPretransform reshapes + causal ProjectedTransformer stages with
LayerScale + RoPE + ResidualLFQ), but it is 48 kHz, STEREO (number_channels=2,
enable_channel_interleave -> the 2 channels are folded into the codec sequence,
factor 2), multi-stage, RVQ-16, code_dim=768. It is a SEPARATE model/file from
the 24 kHz codec, so this emits a DISTINCT gguf with the same `moss.at.*`
metadata schema the C++ AudioTokenizer reads, plus the new stereo keys:
    moss.at.channels            (2)
    moss.at.channel_interleave  (1 when enable_channel_interleave else 0)

Architecture mapping (verified against the HF config + modeling
/tmp/nano_codec_modeling.py):
  - encoder_kwargs / decoder_kwargs are ordered lists of either
      {module_type: PatchedPretransform, patch_size: P}        -> kind=0, patch=P
      {module_type: Transformer, input_dimension, d_model,
       num_heads, num_layers, dim_feedforward, output_dimension} -> kind=1
    The C++ loader builds the towers generically from the emitted int32[] stage
    tables (moss.at.{enc|dec}.{kind,patch,in_dim,d_model,n_heads,n_layers,
    d_ff,out_dim}); the transformer weight prefix is "encoder.{i}"/"decoder.{i}".
  - ProjectedTransformer projections (input_proj/output_proj) are PLAIN
    nn.Linear(bias=False) -> pass through verbatim (NO weight-norm fusion).
  - Transformer layer tensors (norm1/2, self_attn.{in,out}_proj, ffn.0/ffn.2,
    layer_scale_1/2.scale) pass through verbatim. The real v2 checkpoint uses
    the FUSED-QKV names self_attn.in_proj.weight / self_attn.out_proj.weight
    and ffn.0.weight (d_model->d_ff) / ffn.2.weight (d_ff->d_model); the older
    Foundation codec + nano fixture use the legacy self_attn.in_projs.0 /
    out_projs.0 / linear1 / linear2 instead. The C++ loader
    (src/transformer.cpp::load_transformer) is name-tolerant: it PREFERS the v2
    names and FALLS BACK to the legacy Foundation names, so both convert and
    load without a fork.
  - Quantizer is ResidualLFQ. Its global input_proj/output_proj AND each
    quantizer's in_proj/out_proj are WNConv1d (input_dim != codebook_dim and
    rvq_dim != output_dim) stored as weight-norm parametrizations -> these ARE
    fused into dense (out,in) linears via fuse_wn (same fusion as the Foundation
    converter). codebook.weight passes through. The C++ decode uses only
    out_proj_i(codebook_i[code]) summed + the global output_proj, matching
    MossAudioTokenizerResidualLFQ.decode_codes.

Usage (Nano):
  python scripts/convert_audio_tokenizer_nano_to_gguf.py \
      --model OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano \
      --out models/moss-audio-tokenizer-nano-f32.gguf [--strict]

Usage (v2, e.g. for MOSS-TTS-Local-v1.5):
  python scripts/convert_audio_tokenizer_nano_to_gguf.py \
      --model OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 \
      --out models/moss-audio-tokenizer-v2-f32.gguf [--strict]
"""
import argparse, json, os, numpy as np, gguf
from safetensors import safe_open


def fuse_wn(g, v):
    """Reconstruct a torch weight_norm(dim=0) 1x1 conv as a dense (out, in) linear.

    g: (out, 1, 1)  v: (out, in, 1) -> (out, in) f32. Identical to the Foundation
    converter: W = g * v / ||v|| with the norm over (in, kernel) per out channel;
    for a 1x1 conv the kernel dim is 1 so after squeezing it the norm is over the
    in axis.
    """
    v2 = v.reshape(v.shape[0], v.shape[1])
    norm = np.sqrt((v2 ** 2).sum(1, keepdims=True))
    return (g.reshape(-1, 1) * v2 / norm).astype(np.float32)


def build_stage_table(kwlist):
    """encoder_kwargs/decoder_kwargs -> list of
    (kind, patch, in_dim, d_model, n_heads, n_layers, d_ff, out_dim).
    """
    rows = []
    for m in kwlist:
        if m["module_type"] == "PatchedPretransform":
            rows.append((0, int(m["patch_size"]), 0, 0, 0, 0, 0, 0))
        elif m["module_type"] == "Transformer":
            rows.append((
                1, 0,
                int(m["input_dimension"]), int(m["d_model"]), int(m["num_heads"]),
                int(m["num_layers"]), int(m["dim_feedforward"]), int(m["output_dimension"]),
            ))
        else:
            raise SystemExit(f"unknown module_type {m['module_type']!r}")
    return rows


def emit_stage_table(w, which, stages):
    w.add_uint32(f"moss.at.{which}.n_stages", len(stages))
    cols = ["kind", "patch", "in_dim", "d_model", "n_heads", "n_layers", "d_ff", "out_dim"]
    for j, name in enumerate(cols):
        w.add_array(f"moss.at.{which}.{name}", [int(s[j]) for s in stages])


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
    w = gguf.GGUFWriter(a.out, "moss-audio-tokenizer-nano")

    qk = cfg["quantizer_kwargs"]
    interleave = bool(cfg.get("enable_channel_interleave", False)) and int(cfg.get("number_channels", 1)) > 1
    w.add_uint32("moss.at.sample_rate", cfg.get("sample_rate", cfg.get("sampling_rate", 48000)))
    w.add_uint32("moss.at.channels", int(cfg.get("number_channels", 1)))
    w.add_uint32("moss.at.channel_interleave", 1 if interleave else 0)
    w.add_uint32("moss.at.downsample", cfg.get("downsample_rate", 3840))
    w.add_uint32("moss.at.num_quantizers", qk["num_quantizers"])
    w.add_uint32("moss.at.codebook_size", qk["codebook_size"])
    w.add_uint32("moss.at.codebook_dim", qk["codebook_dim"])
    w.add_uint32("moss.at.rvq_dim", qk["rvq_dim"])
    w.add_uint32("moss.at.code_dim", int(cfg.get("code_dim", qk.get("output_dim", 768))))
    w.add_float32("moss.at.context_seconds",
                  float(cfg.get("causal_transformer_context_duration", 10)))
    w.add_string("moss.at.encoder_kwargs", json.dumps(cfg["encoder_kwargs"]))
    w.add_string("moss.at.decoder_kwargs", json.dumps(cfg["decoder_kwargs"]))

    emit_stage_table(w, "enc", build_stage_table(cfg["encoder_kwargs"]))
    emit_stage_table(w, "dec", build_stage_table(cfg["decoder_kwargs"]))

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
