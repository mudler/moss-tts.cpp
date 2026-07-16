#!/usr/bin/env python3
"""Reference dumper for the MossTTSRealtime (1.7B) LM core — global+local logit
parity. Runs the UPSTREAM deterministic forward on a FIXED prompt for ONE
timestep and dumps the per-codebook depth logits + chosen codes for
tests/test_rt_parity.cpp.

REQUIRES the 1.7B MossTTSRealtime checkpoint + torch + the upstream
`mossttsrealtime` package (the modeling_mossttsrealtime{,_local}.py modules);
runs on the USER'S hardware (not exercised in CI beyond --help / AST parse).
The numeric C++ gate SKIPs (77) without the model.

Usage:
  python scripts/gen_rt_reference.py --weights DIR_OR_REPO --out OUT.gguf \\
      [--hf-model OpenMOSS-Team/MOSS-TTS-Realtime] [--text-ids ...]

--weights / --hf-model are interchangeable aliases for the checkpoint location
(a local dir with config.json + *.safetensors, or an HF repo id). One is
required for a real run; --help and AST parsing work without either.

================================ what we dump =================================
We replay the upstream RT forward, GREEDILY (argmax), for the FIRST generated
timestep only. The global stack is MossTTSRealtime.get_input_embeddings (sum
over 17 channels) -> language_model (Qwen3, post-final-norm). The depth loop is
the inferencer's generate_local_transformer (moss_tts_realtime/inferencer.py
~lines 354-409) driving the per-frame StaticCache local transformer
(mossttsrealtime/modeling_mossttsrealtime_local.py::forward):

  # global forward (MossTTSRealtime.forward -> language_model(inputs_embeds=...)):
  inputs_embeds  = model.get_input_embeddings(input_ids)   # sum over 17 channels
  gout           = model.language_model(inputs_embeds=inputs_embeds,
                                        output_hidden_states=True)
  global_hidden  = gout.last_hidden_state[:, -1, :]         # (B, D) last position
                                                            #   (= hidden_states[-1])

  # depth loop (generate_local_transformer), GREEDY, rvq=16 iterations:
  local_inputs = global_hidden.reshape(-1, 1, local_hidden)   # depth-0 input_embeds
  local_token  = None
  cache = StaticCache(max_cache_len=rvq)                       # per-frame, fresh
  for i in range(rvq):                                        # i = depth = codebook
      out  = local_transformer(input_ids=local_token,         # None at i=0
                               inputs_embeds=local_inputs,     # the gh at i=0 only
                               past_key_values=cache,
                               cache_position=[i],             # RoPE pos = i
                               codebook_idx=i,                 # head + embed select
                               use_cache=True, logits_to_keep=1)
      logit = out.logits[:, -1, :]                            # local_lm_heads[i]
      code  = argmax(logit)                                   # greedy
      local_token = code                                      # input_ids for i+1
      if i == 0: local_inputs = None                          # gh consumed once

THE OFF-BY-ONE (confirm vs the C++ test): at depth i>=1 the local transformer
embeds `local_token` (= code[i-1]) with `codebook_idx=i`, i.e. table
`embed_tokens[codebook_idx - 1] = embed_tokens[i-1]`. Equivalently: after
producing code[i], the input for depth i+1 is `embed_tokens[i](code[i])`. So
the local table index for re-embedding code[i] is exactly i (= the codebook
just produced). The C++ side calls `embed_local_one(i, code)` to append the
NEXT input. There are rvq-1 = 15 local embed tables (i in 0..14 used to feed
depths 1..15); depth 0's input is the backbone hidden, not a table lookup.

Each head's logits are `audio_vocab_size = 1027` wide (1024 codes + bos 1025 +
eos 1026); no pad mask is applied in the RT depth loop (unlike V2 local).

Stored tensors (gguf):
  input_ids        (S, 17)        i32 — the fixed multi-channel prompt
  global_hidden    (hidden,)      f32 — last-position global hidden
  depth_logits.{i} (audio_vocab,) f32 for i in 0..rvq-1 — per-codebook logits
  codes            (rvq,)         i32 — greedily chosen code per depth
Metadata: S, channels, rvq, hidden, audio_vocab (all uint32).

Per-codebook logits are stored as SEPARATE tensors (depth_logits.{i}) to mirror
the V2 dumper's layout and keep the C++ size-guarded compare loop uniform; here
all 16 are the same 1027 width, but the per-tensor layout is kept for parity
with tests/test_local_parity.cpp / gen_local_reference.py.

The C++ gate tolerance (TOL=5e-2, see tests/test_rt_parity.cpp) is a first guess
for a 1.7B f32 forward; the test prints the actual maxerrs so it can be tuned on
the first real run. The exact upstream module wiring above is the documented
assumption to confirm on that run (see the cache_position / codebook_idx /
get_input_embeddings notes — these were read from the upstream source, not run).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Audio channels of a text-only prompt row are PAD. The upstream nn.Embedding
# uses padding_idx=audio_pad_token so that row is a frozen-zero vector — summing
# it contributes nothing, which the C++ embed_sum reproduces by gathering the
# (zero) pad row.
AUDIO_PAD_CODE = 1024
RVQ_DEFAULT = 16
CHANNELS_DEFAULT = 1 + RVQ_DEFAULT  # 17 (text + 16 audio)

# A fixed, deterministic text-channel prompt (arbitrary but stable token ids in
# the Qwen3 vocab range). Audio channels are all AUDIO_PAD_CODE. Chosen short so
# the reference forward is cheap; long enough to exercise multi-position attn.
DEFAULT_TEXT_IDS = [151644, 872, 198, 9707, 11, 1879, 0, 151645]


def build_input_ids(text_ids: list[int], channels: int) -> np.ndarray:
    """Build the fixed (S, channels) int32 multi-channel prompt.

    Column 0 is the text channel; columns 1..rvq are audio, all AUDIO_PAD_CODE.
    Row-major memory is ids[s*channels + c] — exactly what the C++ embed_sum
    expects (ne0 = channels, ne1 = S after gguf dim-reversal).
    """
    s = len(text_ids)
    ids = np.full((s, channels), AUDIO_PAD_CODE, dtype=np.int32)
    ids[:, 0] = np.asarray(text_ids, dtype=np.int32)
    return ids


def run(a) -> int:
    weights = a.weights or a.hf_model
    if not weights:
        print("[gen_rt_reference] one of --weights / --hf-model is required "
              "(the MossTTSRealtime checkpoint dir or HF repo id)", file=sys.stderr)
        return 2

    text_ids = (
        [int(x) for x in a.text_ids.split(",") if x.strip() != ""]
        if a.text_ids else list(DEFAULT_TEXT_IDS)
    )

    try:
        import torch
    except Exception as exc:  # pragma: no cover - needs torch on user box
        print(f"[gen_rt_reference] torch unavailable: {exc}", file=sys.stderr)
        return 2

    # The upstream package; the user installs it (or it lives under
    # /tmp/moss-inspect during development).
    sys.path.insert(0, "/tmp/moss-inspect")
    sys.path.insert(0, "/tmp/moss-inspect/moss_tts_realtime")
    try:
        from mossttsrealtime.modeling_mossttsrealtime import MossTTSRealtime
        from transformers.cache_utils import StaticCache
    except Exception as exc:  # pragma: no cover - needs upstream on user box
        print(f"[gen_rt_reference] cannot import upstream model: {exc}\n"
              f"  install the mossttsrealtime package (or put the "
              f"moss_tts_realtime tree under /tmp/moss-inspect).", file=sys.stderr)
        return 2

    import gguf

    # Resolve a local dir from an HF repo id if needed.
    model_dir = weights
    if not os.path.isdir(model_dir):
        try:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(weights)
        except Exception as exc:
            print(f"[gen_rt_reference] cannot resolve checkpoint {weights!r}: "
                  f"{exc}", file=sys.stderr)
            return 2

    torch.manual_seed(0)
    model = MossTTSRealtime.from_pretrained(
        model_dir, torch_dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    rvq = int(model.config.rvq)                                  # 16
    channels = 1 + rvq                                           # 17
    audio_vocab = int(model.config.audio_vocab_size)            # 1027
    hidden = int(model.config.language_config.hidden_size)
    local_hidden = int(model.config.local_config.hidden_size)

    input_ids = build_input_ids(text_ids, channels)
    S = input_ids.shape[0]
    ids_t = torch.from_numpy(input_ids).to(torch.long).unsqueeze(0)  # (1, S, 17)

    print(f"[gen_rt_reference] prompt S={S} channels={channels} rvq={rvq} "
          f"hidden={hidden} local_hidden={local_hidden} audio_vocab={audio_vocab} "
          f"text_ids={text_ids}", file=sys.stderr)

    with torch.inference_mode():
        # ---- global forward (MossTTSRealtime: embed-sum -> Qwen3 language_model) ----
        inputs_embeds = model.get_input_embeddings(ids_t)                # (1, S, D)
        gout = model.language_model(
            input_ids=None, inputs_embeds=inputs_embeds,
            use_cache=False, output_hidden_states=True, return_dict=True,
        )
        # last_hidden_state is post-final-norm; equals hidden_states[-1].
        global_hidden = gout.last_hidden_state[:, -1, :]                 # (1, D)

        # ---- depth loop (generate_local_transformer), greedy, one timestep ----
        local = model.local_transformer
        local_inputs = global_hidden.reshape(-1, 1, local_hidden)        # depth-0 embeds
        local_token = None
        cache = StaticCache(
            config=local.config, max_cache_len=rvq, device=global_hidden.device,
            dtype=global_hidden.dtype,
        )
        cache_pos = torch.zeros(1, dtype=torch.long, device=global_hidden.device)

        depth_logits = []   # per depth: 1-D numpy logit vector (audio_vocab)
        codes = []
        for i in range(rvq):
            cache_pos.fill_(i)
            out = local(
                input_ids=local_token,            # None at i=0; code[i-1] for i>=1
                inputs_embeds=local_inputs,       # global_hidden at i=0 only
                past_key_values=cache,
                cache_position=cache_pos,         # RoPE position = depth i
                codebook_idx=i,                   # selects head i + embed[i-1]
                use_cache=True,
                logits_to_keep=1,
            )
            logit = out.logits[:, -1, :]          # (1, audio_vocab) = local_lm_heads[i]
            code = int(torch.argmax(logit, dim=-1).item())              # greedy
            depth_logits.append(
                np.ascontiguousarray(logit[0].float().cpu().numpy(), dtype=np.float32)
            )
            codes.append(code)

            # the produced code becomes the input_ids for depth i+1 (embedded via
            # embed_tokens[(i+1)-1] = embed_tokens[i] inside the local forward).
            local_token = torch.tensor([[code]], dtype=torch.long,
                                       device=global_hidden.device)
            if i == 0:
                local_inputs = None               # backbone hidden consumed once

    global_hidden_np = np.ascontiguousarray(
        global_hidden[0].float().cpu().numpy(), dtype=np.float32
    )
    codes_np = np.asarray(codes, dtype=np.int32)

    print(f"[gen_rt_reference] global_hidden={global_hidden_np.shape} "
          f"codes={codes_np.tolist()}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-rt-ref")
    w.add_uint32("S", int(S))
    w.add_uint32("channels", int(channels))
    w.add_uint32("rvq", int(rvq))
    w.add_uint32("hidden", int(hidden))
    w.add_uint32("audio_vocab", int(audio_vocab))
    w.add_tensor("input_ids", np.ascontiguousarray(input_ids, dtype=np.int32))
    w.add_tensor("global_hidden", global_hidden_np)
    for i in range(rvq):
        w.add_tensor(f"depth_logits.{i}", depth_logits[i])
    w.add_tensor("codes", codes_np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_rt_reference] wrote {a.out} ({os.path.getsize(a.out)} bytes)",
          file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--weights", default="",
                    help="MossTTSRealtime checkpoint dir or HF repo id "
                         "(alias of --hf-model)")
    ap.add_argument("--hf-model", default="",
                    help="MossTTSRealtime checkpoint dir or HF repo id "
                         "(alias of --weights)")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--text-ids", default="",
                    help="comma-separated text-channel token ids (default: a "
                         "fixed short prompt)")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
