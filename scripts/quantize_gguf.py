#!/usr/bin/env python3
"""Quantize a moss-tts.cpp GGUF in place (selective, by tensor-name allowlist).

Walks the source GGUF and rewrites it with a new dtype for the heavy LM
matmul weights only. Everything else (norms/scales, embeddings, LM heads,
scalars) is preserved as its source dtype so the rest of the orchestrator
keeps working unchanged.

Two kinds are supported (auto-detected from the tensor names, or forced with
``--kind``):

  delay  — the V1 MossTTSDelay backbone GGUF emitted by
           scripts/convert_moss_tts_delay_to_gguf.py, the V2 MossTTSLocal GGUF
           emitted by scripts/convert_moss_tts_local_to_gguf.py, AND the V3
           MossTTSRealtime GGUF emitted by
           scripts/convert_moss_tts_rt_to_gguf.py (presence of ``qwen3.*`` /
           ``local.*`` / ``rtl.*`` / ``rt.*`` tensors). Quantizes ONLY the
           Qwen3 backbone matmuls of the global AND local transformers:

             qwen3.blk.{i}.attn_q.weight   attn_k.weight   attn_v.weight
             qwen3.blk.{i}.attn_o.weight
             qwen3.blk.{i}.ffn_gate.weight ffn_up.weight   ffn_down.weight
             local.blk.{i}.attn_q.weight   attn_k.weight   attn_v.weight     (V2)
             local.blk.{i}.attn_o.weight
             local.blk.{i}.ffn_gate.weight ffn_up.weight   ffn_down.weight
             rtl.blk.{i}.attn_q.weight     attn_k.weight   attn_v.weight     (V3)
             rtl.blk.{i}.attn_o.weight
             rtl.blk.{i}.ffn_gate.weight   ffn_up.weight   ffn_down.weight

           These are read only by ggml_mul_mat in qwen3.cpp, which dequantizes
           the Q*_K / Q8_0 row formats natively.

  codec  — the Foundation codec GGUF (lm/tlm transformer matmuls). Kept for
           parity with the Foundation quantize_gguf.py.

CRITICAL — the #1 footgun for the `delay` kind (do NOT quantize these):

  * All ``de.*`` tensors (V1 MossTTSDelay):
        de.embed_tokens.weight, de.emb_ext.{0..31}.weight,
        de.lm_head_text.weight, de.lm_head_audio.{0..31}.weight
    These are read as RAW float32 via ``->data`` by DelayEmbeddings (CPU table
    gather) and the LM heads (CPU dot products). They are NOT routed through
    ggml_mul_mat, so quantizing them would corrupt the reads. They MUST stay
    f32.
  * All ``lc.*`` tensors (V2 MossTTSLocal):
        lc.embed.{0..32}.weight, lc.in_mlp.{gate,up,down}.weight,
        lc.out_mlp.{0..32}.{gate,up,down}.weight, lc.head_norm.{0..32}.weight,
        lc.lm_head.{0..32}.weight
    Same footgun: these are read raw via CPU gather / dot in the MossTTSLocal
    adapters, embeddings and heads — NOT through ggml_mul_mat. They MUST stay
    f32. (Only the local.blk.* / qwen3.blk.* attention/FFN matmuls go through
    ggml_mul_mat and are quantizable.)
  * All ``rt.*`` tensors and the V3 local embeds/heads (V3 MossTTSRealtime):
        rt.embed.{0..16}.weight (17 global sum-embeddings),
        rtl.embed.{0..14}.weight (15 local input embeds),
        rtl.head.{0..15}.weight  (16 local LM heads)
    Same footgun: these are read raw via CPU gather / dot in the MossTTSRealtime
    embeddings and heads — NOT through ggml_mul_mat. They MUST stay f32. (Only
    the rtl.blk.* / qwen3.blk.* attention/FFN matmuls go through ggml_mul_mat
    and are quantizable.)
  * All norm/scale vectors (small; must stay full precision):
        qwen3.blk.{i}.attn_norm.weight, attn_q_norm.weight, attn_k_norm.weight,
        ffn_norm.weight, qwen3.output_norm.weight, and the matching
        local.blk.{i}.*_norm.weight / local.output_norm.weight /
        rtl.blk.{i}.*_norm.weight / rtl.output_norm.weight

Everything not on the quantize allowlist is rewritten unchanged. All KV
metadata is copied verbatim.

Output dtype options: Q8_0 (~50% smaller, near-lossless; the default), Q4_0
(~75% smaller), Q5_K (~70%), Q4_K (~75%, slight quality loss; mirrors
upstream's ~5 GB 8B backbone), Q6_K, F16.

NOTE on K-quants: pure-python K-quant *encoding* (Q4_K/Q5_K/Q6_K) is only
available in newer gguf-py releases. If ``gguf.quants.quantize`` raises
NotImplementedError for the requested ``--type`` on your installed gguf, fall
back to ``--type q8_0`` (or q4_0), or use llama.cpp's ``llama-quantize`` on the
resulting GGUF. The selective allowlist below is identical regardless of type.

Example (quantize the V1 8B Delay backbone):

  scripts/quantize_gguf.py \\
      --src models/moss-tts-delay-f32.gguf \\
      --out models/moss-tts-delay-q8_0.gguf \\
      --type q8_0

After quantizing, the CPU paths (DelayEmbeddings / LM heads) still read the
de.* tensors as f32; only ggml_mul_mat sees the quantized qwen3.* weights.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import gguf
import numpy as np

# Newer gguf-py raises gguf.quants.QuantError for unsupported K-quant encoders,
# older releases raise NotImplementedError. Alias to NotImplementedError when the
# symbol is absent so the except below stays valid either way.
try:
    from gguf.quants import QuantError
except Exception:
    QuantError = NotImplementedError

QUANT_MAP = {
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
    "q4_k": gguf.GGMLQuantizationType.Q4_K,
    "q5_k": gguf.GGMLQuantizationType.Q5_K,
    "q6_k": gguf.GGMLQuantizationType.Q6_K,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "f16":  gguf.GGMLQuantizationType.F16,
}

# --- Allowlists: tensor names that should be quantized when --type is set. ---
# Everything else keeps its source dtype.

# V1 MossTTSDelay backbone + V2 MossTTSLocal + V3 MossTTSRealtime (global +
# local depth transformer): ONLY the Qwen3 matmul weights. The de.* / lc.* /
# rt.* / rtl.embed.* / rtl.head.* tensors and all *_norm.weight vectors are
# deliberately excluded (see module docstring).
DELAY_QUANTIZABLE = [
    re.compile(r"^qwen3\.blk\.\d+\.attn_[qkvo]\.weight$"),
    re.compile(r"^qwen3\.blk\.\d+\.ffn_(gate|up|down)\.weight$"),
    re.compile(r"^local\.blk\.\d+\.attn_[qkvo]\.weight$"),
    re.compile(r"^local\.blk\.\d+\.ffn_(gate|up|down)\.weight$"),
    re.compile(r"^rtl\.blk\.\d+\.attn_[qkvo]\.weight$"),
    re.compile(r"^rtl\.blk\.\d+\.ffn_(gate|up|down)\.weight$"),
    # V4 MossTTSNano global + local GPT-2 backbone matmuls (fused cattn, cproj,
    # cfc, mlp_cproj). These are the ONLY tensors routed through ggml_mul_mat in
    # gpt2.cpp. The nano.embed.* / nano.head.* tables and ALL *.bias /
    # *output_norm.* vectors are deliberately excluded: nano embeddings/heads are
    # read raw via ->data (CPU gather / dot), and LayerNorm weight+bias and the
    # attention/MLP biases are small and read raw too — quantizing any of them
    # would corrupt those reads. They MUST stay f32. Confirmed: none of
    # nano.embed.*, nano.head.*, *.bias, *output_norm.* matches these regexes
    # (the regexes only match gpt2./gptl.blk.{i}.{cattn,cproj,cfc,mlp_cproj}.weight).
    re.compile(r"^gpt2\.blk\.\d+\.(cattn|cproj|cfc|mlp_cproj)\.weight$"),
    re.compile(r"^gptl\.blk\.\d+\.(cattn|cproj|cfc|mlp_cproj)\.weight$"),
]

# Foundation codec: lm/tlm transformer matmuls (mirrors the Foundation script).
CODEC_QUANTIZABLE = [
    re.compile(r"^(lm|tlm)\.blk\.\d+\.attn_[qkvo]\.weight$"),
    re.compile(r"^(lm|tlm)\.blk\.\d+\.ffn_(gate|up|down)\.weight$"),
    re.compile(r"^lm_head\.weight$"),
]

ALLOWLISTS = {"delay": DELAY_QUANTIZABLE, "codec": CODEC_QUANTIZABLE}


def detect_kind(names) -> str:
    """Pick an allowlist from the tensor names present in the GGUF."""
    if any(n.startswith("qwen3.") or n.startswith("de.")
           or n.startswith("local.") or n.startswith("lc.")
           or n.startswith("rtl.") or n.startswith("rt.")
           or n.startswith("gpt2.") or n.startswith("gptl.")
           or n.startswith("nano.") for n in names):
        return "delay"
    return "codec"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--src", required=True, type=Path,
                    help="source gguf (any dtype)")
    ap.add_argument("--out", required=True, type=Path,
                    help="destination gguf (will be overwritten)")
    ap.add_argument("--type", default="q8_0", choices=sorted(QUANT_MAP),
                    help="quantization for matmul weights (default: q8_0). "
                         "K-quants (q4_k/q5_k/q6_k) require a gguf-py with "
                         "python K-quant encoders; if unavailable, use q8_0/q4_0 "
                         "or llama.cpp's llama-quantize.")
    ap.add_argument("--kind", choices=sorted(ALLOWLISTS), default=None,
                    help="which allowlist to use (default: auto-detect; "
                         "'delay' for a qwen3.* backbone, 'codec' otherwise)")
    args = ap.parse_args()

    if not args.src.exists():
        print(f"error: {args.src} not found", file=sys.stderr)
        return 1

    target_qt = QUANT_MAP[args.type]

    reader = gguf.GGUFReader(str(args.src))

    arch = "moss-tts-delay"
    for f in reader.fields.values():
        if f.name == "general.architecture":
            try:
                arch = f.contents()
            except Exception:
                pass
            break

    names = [t.name for t in reader.tensors]
    kind = args.kind or detect_kind(names)
    allowlist = ALLOWLISTS[kind]

    def should_quantize(name: str) -> bool:
        return any(p.match(name) for p in allowlist)

    writer = gguf.GGUFWriter(str(args.out), arch=arch)

    # ---- copy KV metadata verbatim -----------------------------------------
    for f in reader.fields.values():
        if f.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count",
                      "general.architecture"):
            continue  # written by GGUFWriter (architecture set in its ctor)
        try:
            value = f.contents()
        except Exception:
            continue
        if value is None:
            continue
        ft = f.types[0] if f.types else None
        if ft is None:
            continue
        gv = gguf.GGUFValueType
        try:
            if   ft == gv.STRING:  writer.add_string(f.name, value)
            elif ft == gv.UINT8:   writer.add_uint8(f.name, int(value))
            elif ft == gv.INT8:    writer.add_int8(f.name, int(value))
            elif ft == gv.UINT16:  writer.add_uint16(f.name, int(value))
            elif ft == gv.INT16:   writer.add_int16(f.name, int(value))
            elif ft == gv.UINT32:  writer.add_uint32(f.name, int(value))
            elif ft == gv.INT32:   writer.add_int32(f.name, int(value))
            elif ft == gv.UINT64:  writer.add_uint64(f.name, int(value))
            elif ft == gv.INT64:   writer.add_int64(f.name, int(value))
            elif ft == gv.FLOAT32: writer.add_float32(f.name, float(value))
            elif ft == gv.FLOAT64: writer.add_float64(f.name, float(value))
            elif ft == gv.BOOL:    writer.add_bool(f.name, bool(value))
            elif ft == gv.ARRAY:   writer.add_array(f.name, list(value))
            else: pass
        except Exception as e:
            print(f"warning: could not copy KV {f.name} ({ft}): {e}",
                  file=sys.stderr)

    # ---- rewrite tensors ----------------------------------------------------
    n_quantized = 0
    bytes_in = 0
    bytes_out = 0
    for t in reader.tensors:
        src_dtype = t.tensor_type
        # gguf-py stores tensor data row-major; t.data is a 1-D view. Reshape
        # to logical shape (t.shape is fastest-varying-first → reverse for np).
        np_shape = list(reversed([int(d) for d in t.shape]))
        if should_quantize(t.name):
            arr = gguf.quants.dequantize(t.data, src_dtype).astype(np.float32)
            arr = arr.reshape(np_shape)
            try:
                qbytes = gguf.quants.quantize(arr, target_qt)
            except (NotImplementedError, QuantError):
                writer.close()
                # Clean up the partially-written output so a failed K-quant run
                # never leaves a truncated GGUF on disk.
                out_path = str(args.out)
                if os.path.exists(out_path):
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
                print(f"error: installed gguf-py cannot python-encode "
                      f"{args.type.upper()} (K-quant encoders unavailable). "
                      f"Use --type q8_0 or q4_0, or run llama.cpp's "
                      f"llama-quantize on the f32 GGUF.", file=sys.stderr)
                return 2
            writer.add_tensor(t.name, qbytes, raw_dtype=target_qt)
            n_quantized += 1
            bytes_in  += t.data.nbytes
            bytes_out += qbytes.nbytes
        else:
            writer.add_tensor(t.name, np.asarray(t.data), raw_dtype=src_dtype)
            bytes_in  += t.data.nbytes
            bytes_out += t.data.nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    saved = (bytes_in - bytes_out) / 1024**3
    pct = 100 * (1 - bytes_out / bytes_in) if bytes_in else 0.0
    print(f"wrote {args.out}: kind={kind}, quantized {n_quantized} tensors "
          f"→ {args.type.upper()}, saved {saved:.2f} GB ({pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
