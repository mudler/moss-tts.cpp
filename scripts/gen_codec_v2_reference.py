#!/usr/bin/env python3
"""Reference dumper for the MOSS-Audio-Tokenizer-v2 DECODE path — the AUTHORITATIVE
per-stage decode parity gate for tests/test_codec_v2_parity.cpp. Runs the REAL
upstream MossAudioTokenizerModel decode on a set of FIXED, seeded codes for ONE
frame and dumps the dequantized latent, every decoder-stage output, and BOTH the
flat interleaved waveform (what the C++ `decode` returns) and the final planar
stereo waveform.

REQUIRES the MOSS-Audio-Tokenizer-v2 checkpoint (config.json +
modeling_moss_audio_tokenizer.py + *.safetensors) + torch + transformers~=4.57
with trust_remote_code (AutoModel via auto_map). This is a PHASE-2 tool run on the
USER'S hardware; CI only exercises `--help` / `ast.parse` (proving the lazy imports
below), never the real dump. The numeric C++ gate SKIPs (77) without the ref gguf.

Usage:
  python scripts/gen_codec_v2_reference.py \\
      --weights OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 \\
      --out ref_codec_v2.gguf [--n-frames 8] [--nq 32]

--weights / --hf-model (interchangeable aliases) is a local checkpoint dir
(config.json + *.safetensors + the modeling *.py) OR an HF repo id. Required for a
real run; --help / AST parse work without torch/transformers/gguf installed.

============================== upstream wiring ===============================
The dumper replays MossAudioTokenizerModel._decode_frame (the non-streaming,
single-frame decode entry) on FIXED codes, forcing pure fp32 numerics:

  model = AutoModel.from_pretrained(<weights>, trust_remote_code=True).float().eval()
  model.set_codec_weight_dtype("fp32")   # encoder/decoder/quantizer all fp32
  model.set_compute_dtype("fp32")        # compute_dtype=None -> NO bf16 autocast
                                         #   (config default is bf16; on CPU the
                                         #    codec autocast would otherwise run bf16)
  model.set_attention_implementation("sdpa")  # deterministic; avoids flash-attn

  codes = randint(0, 1024, (nq, B=1, T=n_frames), generator=manual_seed(1234))  # long
  # _decode_frame body (reproduced so we hold every intermediate):
  dequant = model.quantizer.decode_codes(codes).float()          # (1, code_dim=768, T)
  audio, lengths = dequant, codes_lengths
  for k, decoder_module in enumerate(model.decoder):             # 12 modules
      audio, lengths = decoder_module(audio, lengths)            # dec_stage.{k} = audio
  # `audio` here is the FLAT interleaved buffer BEFORE _restore_channels_from_codec:
  #   shape (1, 1, L) with L = T * prod(upsample ratios) = T * 7680; the codec runs
  #   on the L,R-interleaved stream so this is exactly what the C++ decode returns.
  audio_flat = audio.squeeze()                                  # (L,)  1-D interleaved
  audio_stereo, _ = model._restore_channels_from_codec(audio, lengths)
  #   _restore does: squeeze(1).view(B, -1, C=2).transpose(1,2) -> (1, 2, L/2)
  #   with L/2 = T * downsample_rate(3840) per channel.

decode_codes (MossAudioTokenizerResidualLFQ.decode_codes) sums each codebook's
decode_code(codes[i]) into an rvq_dim buffer then applies output_proj -> code_dim.
The 12 decoder modules are 6 ProjectedTransformer stages interleaved with 6
PatchedPretransform up-samplers (patch sizes 2,2,2,2,2,240); each forward returns
(tensor, lengths), so the per-stage hook captures output[0].

Stored tensors (gguf, all f32 unless noted):
  ref.codes          (nq, 1, T)   i32 — the exact seeded codes fed to decode
  ref.dequant        (code_dim, T)     — quantizer.decode_codes output (batch squeezed)
  ref.dec_stage.{k}  (C_k, T_k)        for k in 0..11 — each decoder module's output
  ref.audio_flat     (L,)              — flat interleaved waveform (C++ decode target)
  ref.audio_stereo   (2, L/2)          — final planar stereo waveform
  ref.enc_wav_flat   (2*N,)            — seeded stereo waveform, interleaved L,R
  ref.enc_codes      (nq, T_enc)  i32  — model.batch_encode codes for it (fp32)
                                         (omitted with --enc-seconds 0)
Metadata (u32): ref.nq, ref.n_frames, ref.downsample (3840), ref.channels (2),
  ref.code_dim (dequant feature dim), ref.audio_flat_len (L), ref.stereo_len (L/2).

The C++ gate compares tok.dequantize(codes) vs ref.dequant and tok.decode(...) vs
ref.audio_flat (maxerr + SNR). The upstream wiring above is read from the published
modeling_moss_audio_tokenizer.py; the real run is where it is numerically confirmed.
"""
from __future__ import annotations

import argparse
import os
import sys

# Deterministic seed for the fixed codes (NOT time/global-random — the harness runs
# headless and the C++ gate must compare against a byte-stable reference).
CODES_SEED = 1234
DOWNSAMPLE_DEFAULT = 3840
CHANNELS_DEFAULT = 2
NQ_DEFAULT = 32
# 40 frames = 3.2 s: longer than the shortest per-module attention windows
# (1 s / 2 s), so a wrong window shows up in the gate. 8 frames (0.64 s) did not.
N_FRAMES_DEFAULT = 40
ENC_SECONDS_DEFAULT = 3.0
ENC_SEED = 4321
CODEBOOK_SIZE = 1024  # codes in [0, 1023]


def run(a) -> int:
    weights = a.weights  # --hf-model is an argparse alias writing the same dest
    if not weights:
        print("[gen_codec_v2_reference] --weights/--hf-model is required (the "
              "MOSS-Audio-Tokenizer-v2 checkpoint dir or HF repo id)",
              file=sys.stderr)
        return 2

    try:
        import torch
    except Exception as exc:  # pragma: no cover - needs torch on user box
        print(f"[gen_codec_v2_reference] torch unavailable: {exc}", file=sys.stderr)
        return 2

    try:
        from transformers import AutoModel
    except Exception as exc:  # pragma: no cover - needs transformers on user box
        print(f"[gen_codec_v2_reference] transformers unavailable: {exc}",
              file=sys.stderr)
        return 2

    import gguf
    import numpy as np

    # Resolve a local dir from an HF repo id if needed.
    model_dir = weights
    if not os.path.isdir(model_dir):
        try:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(weights)
        except Exception as exc:
            print(f"[gen_codec_v2_reference] cannot resolve checkpoint {weights!r}: "
                  f"{exc}", file=sys.stderr)
            return 2

    nq = int(a.nq)
    n_frames = int(a.n_frames)

    # ---- load the real model, forcing pure fp32 + deterministic attention ----
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, torch_dtype=torch.float32,
    )
    model.eval()
    model.float()
    # fp32 weights everywhere and compute_dtype=None so the codec autocast is a
    # no-op on CPU (config default compute_dtype is bf16, which would otherwise
    # autocast the decoder to bf16 and break fp32 parity vs the C++ decode).
    if hasattr(model, "set_codec_weight_dtype"):
        model.set_codec_weight_dtype("fp32")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("fp32")
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("sdpa")

    cfg = model.config
    downsample = int(getattr(cfg, "downsample_rate", DOWNSAMPLE_DEFAULT))
    channels = int(getattr(cfg, "number_channels", CHANNELS_DEFAULT))

    device = next(model.parameters()).device

    # ---- FIXED, seeded codes shaped (nq, B=1, T) — matches decode_codes /
    #      _decode_frame which unpack `nq, B, T = codes.shape`. ----
    gen = torch.Generator(device="cpu").manual_seed(CODES_SEED)
    codes = torch.randint(
        0, CODEBOOK_SIZE, (nq, 1, n_frames), generator=gen, dtype=torch.long
    ).to(device)
    codes_lengths = torch.full((1,), n_frames, device=device, dtype=torch.long)

    print(f"[gen_codec_v2_reference] weights={model_dir} nq={nq} n_frames={n_frames} "
          f"downsample={downsample} channels={channels}", file=sys.stderr)

    # ---- per-stage hooks on the 12 decoder modules (output is (tensor, lengths)) ----
    decoder = model.decoder
    n_dec = len(decoder)
    stage_out: list = [None] * n_dec
    handles = []

    def _make_hook(idx):
        def _hook(_module, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            stage_out[idx] = t.detach().float().cpu()
        return _hook

    for k in range(n_dec):
        handles.append(decoder[k].register_forward_hook(_make_hook(k)))

    try:
        with torch.no_grad():
            # dequant: quantizer.decode_codes -> (1, code_dim, T)
            dequant = model.quantizer.decode_codes(codes).float()

            # run the real decode entry; the hooks capture every stage, and the
            # last hook holds the flat interleaved buffer BEFORE channel restore.
            dec_out = model._decode_frame(codes, codes_lengths)
            audio_stereo = dec_out.audio.detach().float().cpu()  # (1, C, L/C)
    finally:
        for h in handles:
            h.remove()

    if any(s is None for s in stage_out):
        missing = [k for k, s in enumerate(stage_out) if s is None]
        print(f"[gen_codec_v2_reference] decoder stage hooks did not fire for "
              f"{missing}", file=sys.stderr)
        return 2

    # The flat interleaved buffer is the last decoder module's output (1, 1, L).
    audio_flat_t = stage_out[n_dec - 1]
    audio_flat = np.ascontiguousarray(
        audio_flat_t.reshape(-1).numpy(), dtype=np.float32)  # (L,)

    dequant_np = np.ascontiguousarray(
        dequant[0].float().cpu().numpy(), dtype=np.float32)   # (code_dim, T)
    code_dim = int(dequant_np.shape[0])

    audio_stereo_np = np.ascontiguousarray(
        audio_stereo[0].numpy(), dtype=np.float32)            # (C, L/C)

    codes_np = np.ascontiguousarray(
        codes.detach().cpu().numpy().astype(np.int32))        # (nq, 1, T)

    stage_np = [np.ascontiguousarray(stage_out[k][0].numpy(), dtype=np.float32)
                for k in range(n_dec)]                        # each (C_k, T_k)

    L = int(audio_flat.shape[0])
    stereo_len = int(audio_stereo_np.shape[-1])
    print(f"[gen_codec_v2_reference] dequant={tuple(dequant_np.shape)} "
          f"stages={[tuple(s.shape) for s in stage_np]} "
          f"audio_flat=({L},) audio_stereo={tuple(audio_stereo_np.shape)}",
          file=sys.stderr)

    # ---- ENCODE reference: a fixed, seeded stereo waveform -> codes ----
    # Deterministic voiced-like signal (harmonics with vibrato, different L/R
    # pitch, light seeded noise) so the encoder sees speech-like structure.
    enc_codes_np = None
    enc_wav_flat = None
    enc_seconds = float(a.enc_seconds)
    if enc_seconds > 0:
        sr = int(getattr(model, "sampling_rate", 48000))
        n = int(round(enc_seconds * sr))
        n -= n % int(downsample)  # whole frames
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(ENC_SEED)
        chans = []
        for f0 in (140.0, 175.0):
            ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))) / sr
            x = sum(np.sin(k * ph) / k for k in range(1, 12))
            env = 0.5 * (1 + np.sin(2 * np.pi * 3.1 * t))
            chans.append(0.15 * env * x + 0.01 * rng.standard_normal(n))
        wav = torch.from_numpy(np.stack(chans).astype(np.float32))  # (2, n)
        with torch.no_grad():
            enc = model.batch_encode([wav], num_quantizers=nq)
        T_enc = int(enc.audio_codes_lengths[0])
        enc_codes_np = np.ascontiguousarray(
            enc.audio_codes[:, 0, :T_enc].cpu().numpy().astype(np.int32))  # (nq, T)
        enc_wav_flat = np.ascontiguousarray(
            wav.numpy().T.reshape(-1), dtype=np.float32)  # interleaved L,R
        print(f"[gen_codec_v2_reference] encode: {n} samples/ch -> codes "
              f"{tuple(enc_codes_np.shape)}", file=sys.stderr)

    # ---- write the reference gguf ----
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-codec-v2-ref")
    w.add_uint32("ref.nq", int(nq))
    w.add_uint32("ref.n_frames", int(n_frames))
    w.add_uint32("ref.downsample", int(downsample))
    w.add_uint32("ref.channels", int(channels))
    w.add_uint32("ref.code_dim", int(code_dim))
    w.add_uint32("ref.n_stages", int(n_dec))
    w.add_uint32("ref.audio_flat_len", int(L))
    w.add_uint32("ref.stereo_len", int(stereo_len))
    w.add_tensor("ref.codes", codes_np)
    w.add_tensor("ref.dequant", dequant_np)
    for k in range(n_dec):
        w.add_tensor(f"ref.dec_stage.{k}", stage_np[k])
    w.add_tensor("ref.audio_flat", audio_flat)
    w.add_tensor("ref.audio_stereo", audio_stereo_np)
    if enc_codes_np is not None:
        w.add_uint32("ref.enc_n_frames", int(enc_codes_np.shape[1]))
        w.add_tensor("ref.enc_wav_flat", enc_wav_flat)
        w.add_tensor("ref.enc_codes", enc_codes_np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_codec_v2_reference] wrote {a.out} ({os.path.getsize(a.out)} bytes)",
          file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--weights", "--hf-model", dest="weights", default="",
                    help="MOSS-Audio-Tokenizer-v2 checkpoint dir or HF repo id "
                         "(e.g. OpenMOSS-Team/MOSS-Audio-Tokenizer-v2); "
                         "--hf-model is an alias")
    ap.add_argument("--out", required=True, help="output reference .gguf path")
    ap.add_argument("--n-frames", type=int, default=N_FRAMES_DEFAULT,
                    help=f"number of code frames T (default {N_FRAMES_DEFAULT})")
    ap.add_argument("--nq", type=int, default=NQ_DEFAULT,
                    help=f"number of quantizers / codebooks (default {NQ_DEFAULT})")
    ap.add_argument("--enc-seconds", type=float, default=ENC_SECONDS_DEFAULT,
                    help="seconds of seeded stereo audio for the ENCODE reference "
                         f"(default {ENC_SECONDS_DEFAULT}; 0 disables)")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
