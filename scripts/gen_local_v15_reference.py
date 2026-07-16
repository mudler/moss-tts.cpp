#!/usr/bin/env python3
"""Reference dumper for the REAL MOSS-TTS-Local-Transformer-v1.5 LM core — global
hidden + per-channel depth logit parity. Runs the UPSTREAM deterministic forward
on a FIXED prompt for ONE timestep and dumps the binary channel-0 logits, the
12 audio-head logits and the greedily chosen codes for tests/test_local_v15_parity.cpp.

REQUIRES the v1.5 checkpoint + torch + transformers (trust_remote_code loads the
in-repo modeling_moss_tts.py); runs on the USER'S hardware (not exercised in CI
beyond --help / AST parse). The numeric C++ gate SKIPs without the model.

Usage:
  python scripts/gen_local_v15_reference.py --weights DIR_OR_REPO --out OUT.gguf \\
      [--hf-model OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5] [--text-ids ...]

--weights / --hf-model are interchangeable aliases for the checkpoint location
(a local dir with config.json + *.safetensors + modeling_moss_tts.py, or an HF
repo id). One is required for a real run; --help and AST parsing work without
either (torch/transformers are imported lazily inside run()).

============================ Real v1.5 architecture ============================
The v1.5 model (`MossTTSLocalModel`, model_type `moss_tts_local`) is:

  * GLOBAL backbone: `model.transformer` == MossQwen3Model (36L, hidden 2560,
    source prefix `transformer.*`, `transformer.embed_tokens` used as the text
    input embed). Post-final-norm `last_hidden_state` is the global hidden.
  * embed-sum input: `model._build_inputs_embeds(input_ids)` =
    embed_tokens(text) + Σ_c audio_embeddings[c](audio_c) with the audio PAD code
    (== audio_pad_token_id, 1024) masked to a ZERO contribution (audio tables
    have exactly 1024 rows; pad is out of range). Matches C++ LocalEmbeddings::embed_sum.
  * global -> local: `_global_hidden_to_local` is the IDENTITY — there is NO
    speech_embedding_to_local_mlp / in-MLP. The global hidden is fed DIRECTLY as
    the depth-0 local input. Matches C++ LocalAdapters::to_local (identity in
    bare-heads mode).
  * LOCAL depth transformer: `model.local_transformer` == MossTTSNanoGPT2Model —
    a GPT-J block (n_embd 2560, n_head 32, head_dim 80, 1 layer, silu MLP,
    interleaved RoPE base 1e6). Matches C++ LocalTransformer gptj path.
  * HEADS are BARE tied linears applied DIRECTLY to the local hidden (no out-MLP,
    no head_norm):
      - channel 0: `local_text_lm_head(local_hidden)` -> (1, 2) binary logits
        {continue, stop}; candidate ids [audio_assistant_slot_token_id,
        audio_end_token_id] -> idx0 == continue (slot), idx1 == stop (end).
      - channels 1..n_vq: `audio_lm_heads[c-1](local_hidden)` -> (1, 1024) audio
        logits, ALL 1024 codes valid (NO pad slot, NO -inf mask).
    Matches C++ LocalAdapters::local_text_head_logits / head_logits (bare mode).
  * FEEDBACK tables (bare): the chosen channel-0 slot token feeds the GLOBAL
    backbone's NEXT-frame input row via `transformer.embed_tokens(slot_id)`; within
    a frame the LOCAL transformer is fed audio only, `audio_embeddings[c-1](code)`
    (there is NO text/slot feed to local). No in-MLP on either.

  input_ids shape is [B, S, n_vq+1] == [B, S, 13]; n_vq=12, channels=13,
  audio_vocab_size=1024.

=========================== Replayed depth recipe =============================
This dumper mirrors the REAL `MossTTSLocalModel.generate()` inner loop
(modeling_moss_tts.py ~525-590) EXACTLY, so the per-stage maxerr gate compares the
FIXED C++ engine (src/moss_tts_local.cpp + tests/test_local_v15_parity.cpp) to the
true model. The defining property: the local transformer is run on the global
hidden at position 0 -> h0, and the binary text head AND audio codebook 0 BOTH
read h0 (no step, no token feed between them). The ONLY inputs ever fed to the
local transformer are the global hidden (pos 0) then audio_embeddings of the
previously chosen audio code -- there is NO text/slot feedback to local. Audio
codebook ac reads local position ac -> 12 local positions (0..11) per frame.
GREEDY, first generated timestep only:

  inputs_embeds = model._build_inputs_embeds(input_ids)        # embed-sum (B,S,D)
  gout          = model.transformer(inputs_embeds=inputs_embeds, ...)
  global_hidden = gout.last_hidden_state[:, -1, :]             # (B, D)

  local_seq = global_hidden[:, None, :]                        # identity global->local, pos 0
  h0        = model._decode_local_last_hidden_state(local_seq) # (B, D) position-0 hidden

  bin_logits = model.local_text_lm_head(h0)                    # (1, 2) {continue, stop}
  code0      = end_id if argmax(bin_logits) == 1 else slot_id  # binary decision token

  local_hidden = h0
  for ac in range(n_vq):                                       # audio codebooks 0..n_vq-1
      alog = model.audio_lm_heads[ac](local_hidden)            # (1, 1024) — no pad mask
      code = argmax(alog)                                      # greedy
      if ac + 1 < n_vq:                                        # advance to local position ac+1
          feed         = model.audio_embeddings[ac](tensor([code]))
          local_seq    = cat([local_seq, feed[:, None, :]], dim=1)
          local_hidden = model._decode_local_last_hidden_state(local_seq)

codes = [code0, code_0, ..., code_{n_vq-1}]  (13 ints)  — binary decision + 12 codes.

Stored tensors (gguf):
  input_ids          (S, 1+n_vq) i32   — the fixed multi-channel prompt (13 cols)
  global_hidden      (hidden,)    f32   — last-position global hidden (post-norm)
  local_text_logits  (2,)         f32   — channel-0 binary head logits
  audio_logits.{c}   (audio_vocab,) f32 for c in 0..n_vq-1 — per-codebook logits (1024)
  codes              (1+n_vq,)    i32   — greedily chosen code per channel (13)
Metadata (uint32): S, channels (=1+n_vq=13), hidden, audio_vocab (=1024), n_vq (=12).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# The v1.5 audio PAD code (== config.audio_pad_token_id). Audio channels of a
# text-only prompt row carry this code; _build_inputs_embeds masks it to a zero
# contribution (the audio tables have exactly audio_vocab_size == 1024 rows, so
# the pad code 1024 is out of range and never embedded). The C++ embed_sum
# reproduces this by skipping the out-of-range pad channel. The real value comes
# from config.audio_pad_token_id at run time; this is the documented default.
AUDIO_PAD_CODE = 1024
N_VQ_DEFAULT = 12   # v1.5 uses 12 audio codebooks (channels = 13)

# A fixed, deterministic text-channel prompt (arbitrary but stable token ids in
# the Qwen3 vocab range). Audio channels are all AUDIO_PAD_CODE. Chosen short so
# the reference forward is cheap; long enough to exercise multi-position attn.
DEFAULT_TEXT_IDS = [151644, 872, 198, 9707, 11, 1879, 0, 151645]


def build_input_ids(text_ids: list[int], n_vq: int, pad_code: int) -> np.ndarray:
    """Build the fixed (S, 1+n_vq) int32 multi-channel prompt.

    Column 0 is the text channel; columns 1..n_vq are audio, all pad_code.
    Row-major memory is ids[s*(1+n_vq) + c] — exactly what the C++ embed_sum
    expects (ne0 = 1+n_vq, ne1 = S after gguf dim-reversal).
    """
    s = len(text_ids)
    ids = np.full((s, 1 + n_vq), pad_code, dtype=np.int32)
    ids[:, 0] = np.asarray(text_ids, dtype=np.int32)
    return ids


def _require(obj, names, hint):
    """Return the first present attribute in `names`, else SystemExit with a
    clear message so the first real run reports the exact renamed attr."""
    if isinstance(names, str):
        names = [names]
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    raise SystemExit(
        f"v1.5 model missing attr {names[0]!r} — real modeling may name it {hint}"
    )


def _cfg_int(cfg, names, default=None):
    """First present int-valued config attribute; falls back to nested
    qwen3_config, then `default` (SystemExit if none and no default)."""
    if isinstance(names, str):
        names = [names]
    for n in names:
        v = getattr(cfg, n, None)
        if v is not None:
            return int(v)
    qc = getattr(cfg, "qwen3_config", None)
    if qc is not None:
        for n in names:
            v = getattr(qc, n, None)
            if v is not None:
                return int(v)
    if default is not None:
        return int(default)
    raise SystemExit(f"v1.5 config missing {names[0]!r}")


def run(a) -> int:
    weights = a.weights or a.hf_model
    if not weights:
        print("[gen_local_v15_reference] one of --weights / --hf-model is required "
              "(the v1.5 MOSS-TTS-Local checkpoint dir or HF repo id)",
              file=sys.stderr)
        return 2

    text_ids = (
        [int(x) for x in a.text_ids.split(",") if x.strip() != ""]
        if a.text_ids else list(DEFAULT_TEXT_IDS)
    )

    try:
        import torch
    except Exception as exc:  # pragma: no cover - needs torch on user box
        print(f"[gen_local_v15_reference] torch unavailable: {exc}", file=sys.stderr)
        return 2

    try:
        from transformers import AutoModel
    except Exception as exc:  # pragma: no cover - needs transformers on user box
        print(f"[gen_local_v15_reference] transformers unavailable: {exc}\n"
              f"  install transformers~=4.57 (5.x may break trust_remote_code).",
              file=sys.stderr)
        return 2

    import gguf

    # Resolve a local dir from an HF repo id if needed.
    model_dir = weights
    if not os.path.isdir(model_dir):
        try:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(weights)
        except Exception as exc:
            print(f"[gen_local_v15_reference] cannot resolve checkpoint {weights!r}: "
                  f"{exc}", file=sys.stderr)
            return 2

    torch.manual_seed(0)
    # trust_remote_code loads the in-repo modeling_moss_tts.MossTTSLocalModel.
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    )
    model.eval()

    cfg = model.config
    n_vq = _cfg_int(cfg, "n_vq", N_VQ_DEFAULT)
    channels = n_vq + 1
    audio_pad = _cfg_int(cfg, "audio_pad_token_id", AUDIO_PAD_CODE)
    audio_vocab = _cfg_int(cfg, "audio_vocab_size", 1024)   # 1024, NO +1 (bare heads)
    hidden = _cfg_int(cfg, "hidden_size")

    # v1.5 binary channel-0 candidate ids: [slot(continue), end(stop)] — mirror
    # the C++ our_codes[0] convention (idx1 -> end, idx0 -> slot).
    slot_id = _cfg_int(cfg, ["audio_assistant_slot_token_id",
                             "audio_assistant_gen_slot_token_id"], 151656)
    end_id = _cfg_int(cfg, "audio_end_token_id", 151670)

    # Required upstream modules (clear SystemExit if v1.5 renamed one).
    backbone = _require(model, "transformer", "global Qwen3 backbone")
    text_emb = _require(backbone, "embed_tokens", "transformer.embed_tokens")
    local_text_head = _require(model, "local_text_lm_head",
                               "binary_head / text_decision_head")
    audio_heads = _require(model, "audio_lm_heads", "lm_heads")
    audio_embs = _require(model, "audio_embeddings", "embedding_list (audio)")
    build_embeds = _require(model, ["_build_inputs_embeds",
                                    "_prepare_multi_modal_inputs"],
                            "_build_inputs_embeds")
    decode_local = _require(model, "_decode_local_last_hidden_state",
                            "local depth decode")

    input_ids = build_input_ids(text_ids, n_vq, audio_pad)
    S = input_ids.shape[0]
    ids_t = torch.from_numpy(input_ids).to(torch.long).unsqueeze(0)  # (1, S, 1+n_vq)

    print(f"[gen_local_v15_reference] prompt S={S} channels={channels} n_vq={n_vq} "
          f"hidden={hidden} audio_vocab={audio_vocab} slot={slot_id} end={end_id} "
          f"pad={audio_pad} text_ids={text_ids}", file=sys.stderr)

    with torch.inference_mode():
        # ---- global forward: embed-sum -> Qwen3 backbone -> last-position hidden.
        inputs_embeds = build_embeds(ids_t)                            # (1, S, D)
        gout = backbone(
            input_ids=None, inputs_embeds=inputs_embeds,
            use_cache=False, output_hidden_states=False, return_dict=True,
        )
        global_hidden = gout.last_hidden_state[:, -1, :]               # (1, D)

        # ---- depth loop (greedy), one timestep. Mirrors the REAL generate() inner
        #      loop: identity global->local, run local ONCE at pos 0 -> h0, binary
        #      head + audio-0 BOTH read h0, then feed audio_embeddings only (no
        #      text/slot feed). 12 local positions (0..11); codebook ac reads pos ac.
        dtype = global_hidden.dtype
        local_seq = global_hidden.unsqueeze(1)                         # (1, 1, D) pos 0
        h0 = decode_local(local_seq)                                   # (1, D) position-0 hidden

        # BINARY channel-0 head reads h0: (1, 2) {continue, stop} logits.
        bin_logits = local_text_head(h0)                              # (1, 2)
        local_text_logits = np.ascontiguousarray(
            bin_logits[0].float().cpu().numpy(), dtype=np.float32
        )
        idx = int(torch.argmax(bin_logits, dim=-1).item())
        code0 = end_id if idx == 1 else slot_id
        codes = [int(code0)]

        audio_logits = []              # per audio channel: 1-D numpy logit vector
        local_hidden = h0                                            # audio-0 reuses h0
        for ac in range(n_vq):
            # AUDIO head ac: (1, audio_vocab) — bare, ALL codes valid, NO mask.
            alog = audio_heads[ac](local_hidden)                     # (1, 1024)
            code = int(torch.argmax(alog, dim=-1).item())            # greedy
            audio_logits.append(
                np.ascontiguousarray(alog[0].float().cpu().numpy(),
                                     dtype=np.float32)
            )
            codes.append(code)
            if ac + 1 < n_vq:
                # Feed the chosen code via audio_embeddings[ac] to advance to local
                # position ac+1 (matches C++ emb.embed_one(ac+1, code) + identity).
                feed = audio_embs[ac](torch.tensor([code], dtype=torch.long))  # (1, D)
                local_seq = torch.cat([local_seq, feed.unsqueeze(1)], dim=1)
                local_hidden = decode_local(local_seq)               # (1, D) position ac+1

    global_hidden_np = np.ascontiguousarray(
        global_hidden[0].float().cpu().numpy(), dtype=np.float32
    )
    codes_np = np.asarray(codes, dtype=np.int32)

    print(f"[gen_local_v15_reference] global_hidden={global_hidden_np.shape} "
          f"local_text_logits={local_text_logits.tolist()} "
          f"codes={codes_np.tolist()}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-local-v15-ref")
    w.add_uint32("S", int(S))
    w.add_uint32("channels", int(channels))
    w.add_uint32("hidden", int(hidden))
    w.add_uint32("audio_vocab", int(audio_vocab))
    w.add_uint32("n_vq", int(n_vq))
    w.add_tensor("input_ids", np.ascontiguousarray(input_ids, dtype=np.int32))
    w.add_tensor("global_hidden", global_hidden_np)
    w.add_tensor("local_text_logits", local_text_logits)
    for c in range(n_vq):
        w.add_tensor(f"audio_logits.{c}", audio_logits[c])
    w.add_tensor("codes", codes_np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_local_v15_reference] wrote {a.out} "
          f"({os.path.getsize(a.out)} bytes)", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--weights", default="",
                    help="v1.5 MOSS-TTS-Local checkpoint dir or HF repo id "
                         "(alias of --hf-model)")
    ap.add_argument("--hf-model", default="",
                    help="v1.5 MOSS-TTS-Local checkpoint dir or HF repo id "
                         "(alias of --weights)")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--text-ids", default="",
                    help="comma-separated text-channel token ids (default: a "
                         "fixed short prompt)")
    ap.add_argument("--n-vq", type=int, default=N_VQ_DEFAULT,
                    help="number of audio VQ channels (default 12; the real "
                         "channel count comes from the model config)")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
