#!/usr/bin/env python3
"""Reference dumper for the MOSS-TTS-Nano-100M (MossTTSNanoForCausalLM) LM core —
the AUTHORITATIVE global+local logit-parity gate. Runs the UPSTREAM deterministic
forward on a FIXED 17-wide prompt for ONE frame and dumps the global hidden, the
depth-0 text-decision logits, every depth's local hidden, and the 16 per-codebook
audio logits for tests/test_nano_parity.cpp.

REQUIRES the 100M MOSS-TTS-Nano checkpoint + torch + transformers with
trust_remote_code (the published modeling_moss_tts_nano.py / gpt2_decoder.py
loaded via AutoModelForCausalLM). Runs on the USER'S hardware (not exercised in
CI beyond --help / AST parse). The numeric C++ gate SKIPs (77) without the model.

This gate is the AUTHORITATIVE upstream numeric check for the whole V4 LLM stack:
  (a) the GPT-2 layer's interleaved-RoPE mode (T2/T3 — already strongly confirmed
      from the modeling code; this is the on-real-weights numeric confirmation of
      `apply_rotary_pos_emb` over `rotate_half(even=[::2],odd=[1::2])`),
  (b) the 12-layer global backbone + persistent KV (T4),
  (c) the 1-layer local depth transformer over a growing per-frame sequence (T5),
  (d) the 17 input embeddings + the text/audio summing (T6),
  (e) the 1 text + 16 audio tied heads (T7),
  (f) the depth-loop decision-token wiring (T12 pins it on a tiny model; this
      confirms it on the real one).
It does NOT exercise the SentencePiece tokenizer (T8) — the gate drives PRE-BUILT
integer input_rows so it isolates the LLM stack from text tokenization.

Usage:
  python scripts/gen_nano_reference.py \\
      --model OpenMOSS-Team/MOSS-TTS-Nano-100M \\
      --out tests/fixtures/nano_ref.gguf [--text-ids 4,8,5,...]

--model is a local checkpoint dir (config.json + *.safetensors + the modeling
*.py) or an HF repo id. Required for a real run; --help / AST parse work without.

============================== upstream wiring ===============================
Replays the upstream Nano forward GREEDILY (argmax) for the FIRST frame only.

GLOBAL forward (MossTTSNano._build_inputs_embeds -> self.transformer):
  inputs_embeds = _build_inputs_embeds(input_ids)   # sum text[col0] + 16 audio cols
                                                    #   (audio_pad cols -> zero embed)
  gout          = transformer(inputs_embeds=inputs_embeds, output_hidden_states=...)
  global_hidden = gout.last_hidden_state[:, -1, :]  # (B, D) last position, post ln_f

LOCAL depth loop (the per-frame depth transformer, growing-sequence recompute):
  local_seq      = [global_hidden]                       # depth-0 input (pos 0)
  h0             = local_transformer(local_seq)[:, -1]   # depth-0 local hidden
  text_logits    = text_lm_head(h0)                      # decision logits (TEXT head)
  decision       = argmax over {audio_assistant_slot, audio_end}  # restricted vocab
  cur            = transformer.wte(decision)             # text-table embed of decision
  for c in range(n_vq):                                  # c = audio codebook 0..15
      local_seq  = local_seq + [cur]                     # append at pos c+1
      h          = local_transformer(local_seq)[:, -1]   # depth (c+1) local hidden
      code[c]    = argmax(audio_lm_heads[c](h))          # codebook-c head
      cur        = audio_embeddings[c](code[c])          # embed for the NEXT depth

The growing-sequence recompute (upstream) is numerically identical to the C++
NanoLocal per-frame KV cache stepped at positions 0,1,2,... (causal attention over
depths 0..d). The local transformer uses RoPE positions = absolute depth index
(position_ids = arange(seq_len)); wte is nn.Identity so inputs_embeds feed directly.

THE DEPTH INDEXING the C++ gate mirrors (confirm on the real run):
  depth 0 : in = global_hidden            -> local_h.0  ; TEXT head -> text_logits
  depth 1 : in = wte(decision)            -> local_h.1  ; audio head[0] -> audio_logits.0
  depth c+1 (c>=1): in = audio_emb[c-1](code[c-1]) -> local_h.{c+1};
                    audio head[c] -> audio_logits.{c}
So local_h has n_vq+1 = 17 entries (0..16); audio_logits has n_vq = 16 (0..15).
The decision token is embedded via the TEXT table (transformer.wte == nano.embed.0),
NOT an audio table — this is the one wiring subtlety the gate confirms.

Stored tensors (gguf):
  ref.input_rows     (S, 17)        i32 — the fixed multi-channel prompt rows
  ref.global_hidden  (hidden,)      f32 — last-position global hidden (post ln_f)
  ref.text_logits    (text_vocab,)  f32 — depth-0 decision logits (full text head)
  ref.local_h.{d}    (hidden,)      f32 for d in 0..n_vq    — per-depth local hidden
  ref.audio_logits.{c}(audio_vocab,)f32 for c in 0..n_vq-1  — per-codebook logits
  ref.codes          (n_vq,)        i32 — greedily chosen code per codebook
Metadata: S, channels, n_vq, hidden, text_vocab, audio_vocab, decision (all u32).

The C++ gate tolerance (TOL=5e-2, see tests/test_nano_parity.cpp) matches the RT
gate's first guess for an f32 forward; the test prints the actual maxerrs so it can
be tuned on the first real run. The exact upstream module wiring above was read from
the published modeling code (modeling_moss_tts_nano.py / gpt2_decoder.py); the real
run is where it is numerically confirmed end-to-end.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Audio channels of a text-only prompt row are PAD. The upstream _build_inputs_embeds
# masks audio_pad_token_id to a ZERO embedding (the C++ embed_sum reproduces this by
# skipping pad cols), so the pad code contributes nothing to the summed input.
AUDIO_PAD_CODE = 1024
N_VQ_DEFAULT = 16
CHANNELS_DEFAULT = 1 + N_VQ_DEFAULT  # 17 (text + 16 audio)

# A fixed, deterministic text-channel prompt (stable token ids in the Nano text
# vocab range, using the special control ids from nano_constants). Short so the
# reference forward is cheap; long enough to exercise multi-position attention.
#   im_start(4) audio_start(6) <some text ids> audio_assistant_slot(9) im_end(5)
DEFAULT_TEXT_IDS = [4, 6, 100, 200, 300, 9, 5]


def build_input_rows(text_ids: list[int], channels: int) -> np.ndarray:
    """Build the fixed (S, channels) int32 multi-channel prompt.

    Column 0 is the text channel; columns 1..n_vq are audio, all AUDIO_PAD_CODE.
    Row-major memory is rows[s*channels + c] — exactly what the C++ embed_sum
    expects (ne0 = channels, ne1 = S after the gguf dim-reversal).
    """
    s = len(text_ids)
    rows = np.full((s, channels), AUDIO_PAD_CODE, dtype=np.int32)
    rows[:, 0] = np.asarray(text_ids, dtype=np.int32)
    return rows


def run(a) -> int:
    weights = a.model
    if not weights:
        print("[gen_nano_reference] --model is required (the MOSS-TTS-Nano "
              "checkpoint dir or HF repo id)", file=sys.stderr)
        return 2

    text_ids = (
        [int(x) for x in a.text_ids.split(",") if x.strip() != ""]
        if a.text_ids else list(DEFAULT_TEXT_IDS)
    )

    try:
        import torch
    except Exception as exc:  # pragma: no cover - needs torch on user box
        print(f"[gen_nano_reference] torch unavailable: {exc}", file=sys.stderr)
        return 2

    try:
        from transformers import AutoModelForCausalLM
    except Exception as exc:  # pragma: no cover - needs transformers on user box
        print(f"[gen_nano_reference] transformers unavailable: {exc}",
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
            print(f"[gen_nano_reference] cannot resolve checkpoint {weights!r}: "
                  f"{exc}", file=sys.stderr)
            return 2

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    )
    model.eval()
    cfg = model.config

    n_vq = int(getattr(cfg, "n_vq", N_VQ_DEFAULT))
    channels = 1 + n_vq
    audio_assistant_slot = int(getattr(cfg, "audio_assistant_slot_token_id", 9))
    audio_end = int(getattr(cfg, "audio_end_token_id", 7))

    rows = build_input_rows(text_ids, channels)
    S = rows.shape[0]
    # input_ids shape upstream: (B, S, n_vq+1) — text col 0, audio cols 1..n_vq.
    ids_t = torch.from_numpy(rows).to(torch.long).unsqueeze(0)  # (1, S, 17)

    print(f"[gen_nano_reference] prompt S={S} channels={channels} n_vq={n_vq} "
          f"assistant_slot={audio_assistant_slot} end={audio_end} "
          f"text_ids={text_ids}", file=sys.stderr)

    text_head = model.text_lm_head
    audio_heads = model.audio_lm_heads
    audio_embs = model.audio_embeddings
    wte = model.transformer.wte
    local = model.local_transformer

    def local_last_hidden(seq_embeds):
        """Run the local depth transformer over the growing sequence and return the
        LAST position's hidden (post local ln_f) — mirrors
        _decode_local_last_hidden_state."""
        attn = torch.ones(seq_embeds.shape[:2], dtype=torch.bool,
                          device=seq_embeds.device)
        out = local(
            input_ids=None, attention_mask=attn, position_ids=None,
            inputs_embeds=seq_embeds, use_cache=False,
            output_attentions=False, output_hidden_states=False,
            return_dict=True,
        )
        return out.last_hidden_state[:, -1, :]

    with torch.inference_mode():
        # ---- global forward: build summed inputs_embeds -> transformer ----
        inputs_embeds = model._build_inputs_embeds(ids_t)                # (1, S, D)
        gout = model.transformer(
            input_ids=None, inputs_embeds=inputs_embeds,
            use_cache=False, output_hidden_states=True, return_dict=True,
        )
        global_hidden = gout.last_hidden_state[:, -1, :]                 # (1, D)
        hidden = int(global_hidden.shape[-1])

        # ---- local depth loop, greedy, one frame ----
        # depth-0 input is the global hidden (a 1-position local sequence).
        local_seq = global_hidden.unsqueeze(1)                          # (1, 1, D)
        local_hiddens = []   # per depth d: 1-D numpy hidden vector

        h0 = local_last_hidden(local_seq)                               # depth-0 hidden
        local_hiddens.append(h0[0])

        text_logits = text_head(h0)                                     # (1, text_vocab)
        text_vocab = int(text_logits.shape[-1])
        # decision restricted to {assistant_slot (continue), end (stop)}.
        cand = torch.tensor([audio_assistant_slot, audio_end],
                            dtype=torch.long, device=global_hidden.device)
        cand_logits = text_logits.index_select(dim=-1, index=cand)
        decision = int(cand[int(torch.argmax(cand_logits, dim=-1).item())].item())

        # the decision token is embedded via the TEXT table (transformer.wte).
        cur = wte(torch.tensor([[decision]], dtype=torch.long,
                               device=global_hidden.device)).to(global_hidden.dtype)
        cur = cur[:, -1, :]                                             # (1, D)

        audio_logits = []   # per codebook c: 1-D numpy logit vector
        codes = []
        audio_vocab = 0
        for c in range(n_vq):
            # append the previous-step embedding at depth c+1 (pos c+1).
            local_seq = torch.cat([local_seq, cur.unsqueeze(1)], dim=1)
            h = local_last_hidden(local_seq)                           # depth (c+1) hidden
            local_hiddens.append(h[0])

            clog = audio_heads[c](h)                                   # (1, audio_vocab)
            audio_vocab = int(clog.shape[-1])
            code = int(torch.argmax(clog, dim=-1).item())              # greedy
            audio_logits.append(
                np.ascontiguousarray(clog[0].float().cpu().numpy(), dtype=np.float32)
            )
            codes.append(code)

            # embed code[c] via audio table c -> input for the next depth.
            cur = audio_embs[c](
                torch.tensor([[code]], dtype=torch.long, device=global_hidden.device)
            ).to(global_hidden.dtype)
            cur = cur[:, -1, :]

    global_hidden_np = np.ascontiguousarray(
        global_hidden[0].float().cpu().numpy(), dtype=np.float32)
    text_logits_np = np.ascontiguousarray(
        text_logits[0].float().cpu().numpy(), dtype=np.float32)
    local_h_np = [np.ascontiguousarray(h.float().cpu().numpy(), dtype=np.float32)
                  for h in local_hiddens]
    codes_np = np.asarray(codes, dtype=np.int32)

    print(f"[gen_nano_reference] hidden={hidden} text_vocab={text_vocab} "
          f"audio_vocab={audio_vocab} decision={decision} "
          f"({'continue' if decision == audio_assistant_slot else 'stop'}) "
          f"codes={codes_np.tolist()}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-nano-ref")
    w.add_uint32("S", int(S))
    w.add_uint32("channels", int(channels))
    w.add_uint32("n_vq", int(n_vq))
    w.add_uint32("hidden", int(hidden))
    w.add_uint32("text_vocab", int(text_vocab))
    w.add_uint32("audio_vocab", int(audio_vocab))
    w.add_uint32("decision", int(decision))
    w.add_tensor("ref.input_rows", np.ascontiguousarray(rows, dtype=np.int32))
    w.add_tensor("ref.global_hidden", global_hidden_np)
    w.add_tensor("ref.text_logits", text_logits_np)
    for d in range(n_vq + 1):
        w.add_tensor(f"ref.local_h.{d}", local_h_np[d])
    for c in range(n_vq):
        w.add_tensor(f"ref.audio_logits.{c}", audio_logits[c])
    w.add_tensor("ref.codes", codes_np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_nano_reference] wrote {a.out} ({os.path.getsize(a.out)} bytes)",
          file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", default="",
                    help="MOSS-TTS-Nano checkpoint dir or HF repo id "
                         "(e.g. OpenMOSS-Team/MOSS-TTS-Nano-100M)")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--text-ids", default="",
                    help="comma-separated text-channel token ids (default: a "
                         "fixed short prompt of special control ids)")
    a = ap.parse_args()
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
