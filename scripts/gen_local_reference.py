#!/usr/bin/env python3
"""Reference dumper for the MossTTSLocal (1.7B) LM core — global+local logit
parity. Runs the UPSTREAM deterministic forward on a FIXED prompt for ONE
timestep and dumps the per-channel depth logits + chosen codes for
tests/test_local_parity.cpp.

REQUIRES the 1.7B MossTTSLocal checkpoint + torch + the upstream
`moss_tts_local` package; runs on the USER'S hardware (not exercised in CI
beyond --help / AST parse). The numeric C++ gate SKIPs (77) without the model.

Usage:
  python scripts/gen_local_reference.py --weights DIR_OR_REPO --out OUT.gguf \\
      [--hf-model OpenMOSS-Team/MOSS-TTS-Local] [--text-ids ...] [--n-vq 32]

--weights / --hf-model are interchangeable aliases for the checkpoint location
(a local dir with config.json + *.safetensors, or an HF repo id). One is
required for a real run; --help and AST parsing work without either.

================================ what we dump =================================
We replay the upstream depth loop in MossTTSDelayModel._sample (lines ~390-423
of moss_tts_local/modeling_moss_tts.py), GREEDILY (argmax), for the FIRST
generated timestep only:

  # global forward (MosiTTSModel.forward -> language_model(inputs_embeds=...)):
  inputs_embeds = model.model._prepare_multi_modal_inputs(input_ids)   # sum over channels
  outputs = model.model.language_model(inputs_embeds=inputs_embeds,
                                       output_hidden_states=True)
  global_hidden = outputs.hidden_states[-1][:, -1, :]                  # (B, D) last position

  # depth loop:
  cur = model.speech_embedding_to_local_mlp(global_hidden)            # (B, D_local)
  local_seq = zeros(B, 0, D_local)
  for i in range(channels):                                          # channels = 1 + n_vq
      local_seq = cat([local_seq, cur[:, None, :]], dim=1)           # (B, t, D_local)
      lout = model.local_transformer(inputs_embeds=local_seq)[0]     # (B, t, D_local)
      h    = model.layer_norm_before_lm_heads[i](
                 model.local_to_speech_embedding_mlps[i](lout))      # (B, t, D)
      logit = model.lm_heads[i](h[:, -1, :])                         # (B, V_i)
      if i != 0: logit[:, audio_pad_code] = -inf                     # pad mask
      code = argmax(logit)                                           # greedy
      cur  = model.speech_embedding_to_local_mlp(
                 model.model.embedding_list[i](code))                # re-embed -> to_local

Channel 0 is the text head (V0 = vocab_size, e.g. 155648); channels 1..n_vq are
the audio heads (V = audio_vocab_size + 1 = 1025, pad slot masked to -inf).

Stored tensors (gguf):
  input_ids        (S, 1+n_vq) i32   — the fixed multi-channel prompt
  global_hidden    (hidden,)   f32   — last-position global hidden
  depth_logits.0   (text_vocab,) f32 — channel-0 logits
  depth_logits.{i} (audio_vocab,) f32 for i in 1..n_vq — per-channel audio logits
  codes            (1+n_vq,)   i32   — greedily chosen code per channel
Metadata: S, channels, hidden, audio_vocab (all uint32).

Per-channel logits are stored as SEPARATE tensors because channel 0 is
text-vocab-wide and channels 1..n_vq are audio-vocab-wide (a ragged set); one
tensor per channel keeps each its native width with no padding.

The C++ gate tolerance (TOL=5e-2, see tests/test_local_parity.cpp) is a first
guess for a 1.7B f32 forward; the test prints the actual maxerrs so it can be
tuned on the first real run. The exact upstream module wiring above is the
documented assumption to confirm on that run.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# AUDIO_PAD_CODE for the local model (mirrors src/delay_constants.hpp). Audio
# channels of a text-only prompt row are PAD; the upstream nn.Embedding has
# padding_idx=audio_pad_code so that row is a frozen-zero vector — summing it
# contributes nothing, which the C++ embed_sum reproduces by gathering the
# (zero) pad row.
AUDIO_PAD_CODE = 1024
N_VQ_DEFAULT = 32

# A fixed, deterministic text-channel prompt (arbitrary but stable token ids in
# the Qwen3 vocab range). Audio channels are all AUDIO_PAD_CODE. Chosen short so
# the reference forward is cheap; long enough to exercise multi-position attn.
DEFAULT_TEXT_IDS = [151644, 872, 198, 9707, 11, 1879, 0, 151645]


def build_input_ids(text_ids: list[int], n_vq: int) -> np.ndarray:
    """Build the fixed (S, 1+n_vq) int32 multi-channel prompt.

    Column 0 is the text channel; columns 1..n_vq are audio, all AUDIO_PAD_CODE.
    Row-major memory is ids[s*(1+n_vq) + c] — exactly what the C++ embed_sum
    expects (ne0 = 1+n_vq, ne1 = S after gguf dim-reversal).
    """
    s = len(text_ids)
    ids = np.full((s, 1 + n_vq), AUDIO_PAD_CODE, dtype=np.int32)
    ids[:, 0] = np.asarray(text_ids, dtype=np.int32)
    return ids


def run(a) -> int:
    weights = a.weights or a.hf_model
    if not weights:
        print("[gen_local_reference] one of --weights / --hf-model is required "
              "(the MossTTSLocal checkpoint dir or HF repo id)", file=sys.stderr)
        return 2

    text_ids = (
        [int(x) for x in a.text_ids.split(",") if x.strip() != ""]
        if a.text_ids else list(DEFAULT_TEXT_IDS)
    )

    try:
        import torch
    except Exception as exc:  # pragma: no cover - needs torch on user box
        print(f"[gen_local_reference] torch unavailable: {exc}", file=sys.stderr)
        return 2

    # The upstream package; the user installs it (or it lives under
    # /tmp/moss-inspect during development).
    sys.path.insert(0, "/tmp/moss-inspect")
    try:
        from moss_tts_local.modeling_moss_tts import MossTTSDelayModel
    except Exception as exc:  # pragma: no cover - needs upstream on user box
        print(f"[gen_local_reference] cannot import upstream model: {exc}\n"
              f"  install the moss_tts_local package (or put it under "
              f"/tmp/moss-inspect).", file=sys.stderr)
        return 2

    import gguf

    # Resolve a local dir from an HF repo id if needed.
    model_dir = weights
    if not os.path.isdir(model_dir):
        try:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(weights)
        except Exception as exc:
            print(f"[gen_local_reference] cannot resolve checkpoint {weights!r}: "
                  f"{exc}", file=sys.stderr)
            return 2

    torch.manual_seed(0)
    model = MossTTSDelayModel.from_pretrained(
        model_dir, torch_dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    channels = model.channels                  # 1 + n_vq
    n_vq = channels - 1
    audio_pad = int(model.config.audio_pad_code)
    audio_vocab = int(model.config.audio_vocab_size) + 1   # 1025
    hidden = int(model.config.hidden_size)
    text_vocab = int(model.config.vocab_size)

    input_ids = build_input_ids(text_ids, n_vq)
    S = input_ids.shape[0]
    ids_t = torch.from_numpy(input_ids).to(torch.long).unsqueeze(0)  # (1, S, 1+n_vq)

    print(f"[gen_local_reference] prompt S={S} channels={channels} hidden={hidden} "
          f"text_vocab={text_vocab} audio_vocab={audio_vocab} text_ids={text_ids}",
          file=sys.stderr)

    with torch.inference_mode():
        # ---- global forward (matches MosiTTSModel.forward) ----
        inputs_embeds = model.model._prepare_multi_modal_inputs(ids_t)  # (1, S, D)
        gout = model.model.language_model(
            input_ids=None, inputs_embeds=inputs_embeds,
            use_cache=False, output_hidden_states=True, return_dict=True,
        )
        global_hidden = gout.hidden_states[-1][:, -1, :]               # (1, D)

        # ---- depth loop (greedy), one timestep ----
        dtype = global_hidden.dtype
        cur = model.speech_embedding_to_local_mlp(global_hidden)       # (1, D_local)
        local_seq = torch.zeros(1, 0, cur.shape[-1], dtype=dtype)

        depth_logits = []   # per channel: 1-D numpy logit vector
        codes = []
        for i in range(channels):
            local_seq = torch.cat([local_seq, cur.unsqueeze(1)], dim=1)  # (1, t, D_local)
            lout = model.local_transformer(
                input_ids=None, attention_mask=None, inputs_embeds=local_seq,
            )[0]                                                        # (1, t, D_local)
            h = model.layer_norm_before_lm_heads[i](
                model.local_to_speech_embedding_mlps[i](lout)
            )                                                          # (1, t, D)
            logit = model.lm_heads[i](h[:, -1, :])                     # (1, V_i)
            if i != 0:
                logit[:, audio_pad] = float("-inf")
            code = int(torch.argmax(logit, dim=-1).item())            # greedy
            depth_logits.append(
                np.ascontiguousarray(logit[0].float().cpu().numpy(), dtype=np.float32)
            )
            codes.append(code)
            cur = model.speech_embedding_to_local_mlp(
                model.model.embedding_list[i](
                    torch.tensor([code], dtype=torch.long)
                )
            )                                                          # (1, D_local)

    global_hidden_np = np.ascontiguousarray(
        global_hidden[0].float().cpu().numpy(), dtype=np.float32
    )
    codes_np = np.asarray(codes, dtype=np.int32)

    print(f"[gen_local_reference] global_hidden={global_hidden_np.shape} "
          f"codes={codes_np.tolist()}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-local-ref")
    w.add_uint32("S", int(S))
    w.add_uint32("channels", int(channels))
    w.add_uint32("hidden", int(hidden))
    w.add_uint32("audio_vocab", int(audio_vocab))
    w.add_tensor("input_ids", np.ascontiguousarray(input_ids, dtype=np.int32))
    w.add_tensor("global_hidden", global_hidden_np)
    for i in range(channels):
        w.add_tensor(f"depth_logits.{i}", depth_logits[i])
    w.add_tensor("codes", codes_np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_local_reference] wrote {a.out} ({os.path.getsize(a.out)} bytes)",
          file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--weights", default="",
                    help="MossTTSLocal checkpoint dir or HF repo id "
                         "(alias of --hf-model)")
    ap.add_argument("--hf-model", default="",
                    help="MossTTSLocal checkpoint dir or HF repo id "
                         "(alias of --weights)")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--text-ids", default="",
                    help="comma-separated text-channel token ids (default: a "
                         "fixed short prompt)")
    ap.add_argument("--n-vq", type=int, default=N_VQ_DEFAULT,
                    help="number of audio VQ channels (default 32; the real "
                         "channel count comes from the model config)")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
