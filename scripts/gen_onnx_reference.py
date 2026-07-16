#!/usr/bin/env python3
"""Run the upstream MOSS-Audio-Tokenizer ONNX encoder+decoder on a wav to
produce the reconstruction-parity reference for tests/test_reconstruct_parity.cpp.

Usage:
  python scripts/gen_onnx_reference.py --onnx-dir DIR --in IN.wav --out-dir OUT \
      [--n-quantizers 32]
Writes OUT/ref_recon.wav (24kHz) and OUT/ref_codes.npy.
Requires: onnxruntime, soundfile, numpy (install: pip install onnxruntime soundfile).

ONNX I/O signature (verified against OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX,
encoder.onnx + decoder.onnx, via `onnx.load(..., load_external_data=False)`):

  encoder.onnx
    inputs : input_values  FLOAT [1, 1, seq_len]
             n_quantizers   INT64 scalar  (use first k of 32 codebooks)
    outputs: <codes>        INT64 [32, 1, floor(seq_len/1920)]
             <len>          INT64 [1]     (frame count, ignored here)
  decoder.onnx
    inputs : audio_codes    INT64 [32, 1, code_len]
             n_quantizers   INT64 scalar
    outputs: <waveform>     FLOAT [1, 1, 1920*code_len]
             <len>          INT64 [1]

Note: the .onnx files reference external weights in encoder.data / decoder.data,
so keep all four files together in --onnx-dir (the HF repo layout). Output
tensor names are mangled (stack_136 / view_616 ...); we index outputs by
position, not name, so they are robust to a re-export. Inputs are addressed by
name (stable: input_values / n_quantizers / audio_codes).
"""
import argparse, os, numpy as np
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx-dir", required=True, help="dir with encoder.onnx + decoder.onnx (+ .data)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-quantizers", type=int, default=32,
                    help="number of RVQ codebooks to use (1..32; default 32 = 4kbps)")
    a = ap.parse_args()
    import onnxruntime as ort, soundfile as sf
    wav, sr = sf.read(a.inp, dtype="float32")
    if wav.ndim > 1: wav = wav.mean(1)
    if sr != 24000:
        # simple linear resample to 24k to match the C++ path (audio_io::resample_linear)
        n = int(len(wav) * 24000 / sr)
        wav = np.interp(np.arange(n) * sr / 24000.0, np.arange(len(wav)), wav).astype(np.float32)
    # pad to multiple of 1920 (the encoder requires it; matches the C++ pad)
    pad = (-len(wav)) % 1920
    if pad: wav = np.concatenate([wav, np.zeros(pad, np.float32)])
    enc = ort.InferenceSession(os.path.join(a.onnx_dir, "encoder.onnx"),
                               providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(os.path.join(a.onnx_dir, "decoder.onnx"),
                               providers=["CPUExecutionProvider"])
    nq = np.asarray(a.n_quantizers, dtype=np.int64)
    # encoder: input_values (1,1,T) f32 + n_quantizers scalar i64 -> codes (32,1,L) i64
    x = wav[None, None, :].astype(np.float32)
    codes = enc.run(None, {"input_values": x, "n_quantizers": nq})[0]
    codes = np.asarray(codes).astype(np.int64)  # (32, 1, L)
    # decoder: audio_codes (32,1,L) i64 + n_quantizers -> waveform (1,1,1920*L) f32
    recon = dec.run(None, {"audio_codes": codes, "n_quantizers": nq})[0]
    recon = np.asarray(recon).reshape(-1).astype(np.float32)
    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, "ref_codes.npy"), codes)
    sf.write(os.path.join(a.out_dir, "ref_recon.wav"), recon, 24000)
    print(f"wrote {a.out_dir}/ref_recon.wav ({len(recon)} samples) and ref_codes.npy "
          f"(codes shape {codes.shape}, n_quantizers={a.n_quantizers})")
if __name__ == "__main__":
    main()
