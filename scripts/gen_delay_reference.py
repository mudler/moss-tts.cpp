#!/usr/bin/env python3
"""Reference dumper for the delay model. Two modes:

  backbone     — full embedding -> Qwen3 backbone -> LM heads forward on a FIXED
                 prompt, deterministic (no sampling). Writes ref_dump.gguf for
                 tests/test_backbone_parity.cpp. REQUIRES the 8B checkpoint +
                 upstream package + compiled bridge; runs on the USER'S hardware
                 (not exercised in CI beyond --help / AST parse).

  delay-state  — drive the upstream delay-pattern state machine
                 (moss_tts_delay/llama_cpp/delay_state.py) on a FIXED prompt with
                 FIXED per-step (text_logits, audio_logits), all temperatures = 0
                 (greedy / argmax -> deterministic), and dump the per-step inputs
                 + expected (33,) token outputs for tests/test_delay_state.cpp.
                 NO model needed — pure NumPy state machine. The produced
                 tests/fixtures/delay_state.gguf is COMMITTED.

Usage:
  python scripts/gen_delay_reference.py backbone --weights DIR --out OUT.gguf \\
      [--model BACKBONE.gguf] [--text-ids ...] [--n-vq 32]
  python scripts/gen_delay_reference.py delay-state --out tests/fixtures/delay_state.gguf

Back-compat: if the first positional is not a known mode (e.g. starts with '-'),
the script defaults to `backbone` so old invocations keep working.

--- delay-state vocab-size note (READ before editing the fixture) ---
The text-token masks reference the REAL special ids (151643..151662), so the
text logits vector must be sized text_vocab = 151663 to index them. A dense dump
of 44 steps x 151663 floats is ~26 MB — too big to commit. SOLUTION: store the
text logits SPARSELY — per step only the few (id, value) pairs that are not the
background -1e30. BOTH this dumper and the C++ test reconstruct a full
`np.full(text_vocab, -1e30)` vector and scatter the pairs in before calling step.
This keeps the committed fixture tiny while using the genuine special ids. The
audio vocab is small (1025) so audio logits are stored DENSELY:
44 x 32 x 1025 x 4 B ~= 5.7 MB, which is acceptable for a committed fixture.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# AUDIO_PAD_CODE for the delay model (see moss_tts_delay/llama_cpp/_constants.py
# and src/delay_constants.hpp). Audio channels of a text-only prompt row are PAD.
AUDIO_PAD_CODE = 1024
N_VQ_DEFAULT = 32

# A fixed, deterministic text-channel prompt (arbitrary but stable token ids in
# the Qwen3 vocab range). Audio channels are all AUDIO_PAD_CODE. Chosen short so
# the reference forward is cheap; long enough to exercise multi-position attn.
DEFAULT_TEXT_IDS = [151644, 872, 198, 9707, 11, 1879, 0, 151645]


def build_input_ids(text_ids: list[int], n_vq: int) -> np.ndarray:
    """Build the fixed (S, 1+n_vq) int32 multi-channel prompt.

    Column 0 is the text channel; columns 1..n_vq are audio, all AUDIO_PAD_CODE.
    Row-major memory is ids[s*(1+n_vq) + c] — exactly what the C++ embed expects.
    """
    s = len(text_ids)
    ids = np.full((s, 1 + n_vq), AUDIO_PAD_CODE, dtype=np.int32)
    ids[:, 0] = np.asarray(text_ids, dtype=np.int32)
    return ids


# ===================== mode: backbone (unchanged behavior) =====================
def run_backbone(a) -> int:
    if not a.model:
        print("[gen_delay_reference] --model (or env MOSS_TTS_DELAY) is required: "
              "the backbone .gguf", file=sys.stderr)
        return 2

    text_ids = (
        [int(x) for x in a.text_ids.split(",") if x.strip() != ""]
        if a.text_ids else list(DEFAULT_TEXT_IDS)
    )
    input_ids = build_input_ids(text_ids, a.n_vq)
    s = input_ids.shape[0]
    print(f"[gen_delay_reference] prompt: S={s}, n_vq={a.n_vq}, "
          f"text_ids={text_ids}", file=sys.stderr)

    try:
        from moss_tts_delay.llama_cpp.embedding import EmbeddingLookup
        from moss_tts_delay.llama_cpp.lm_heads import NumpyLMHeads
        from moss_tts_delay.llama_cpp.backbone import LlamaCppBackbone
    except Exception as exc:  # pragma: no cover - needs upstream on user box
        print(f"[gen_delay_reference] cannot import upstream pipeline: {exc}\n"
              f"  install the moss_tts_delay package and build the bridge "
              f"(see moss_tts_delay/llama_cpp/build_bridge.sh).", file=sys.stderr)
        return 2

    import gguf

    embedder = EmbeddingLookup(a.weights)
    embeds = embedder(input_ids[np.newaxis, :, :])[0].astype(np.float32)

    backbone = LlamaCppBackbone(a.model)
    backbone.clear_kv()
    backbone.decode_batch(embeds, pos_start=0, output_last=True)
    hidden = np.ascontiguousarray(backbone.get_hidden_state(-1), dtype=np.float32)
    backbone.close()

    heads = NumpyLMHeads(a.weights)
    text_logits, audio_logits = heads(hidden)
    text_logits = np.ascontiguousarray(text_logits, dtype=np.float32)
    audio_logits = np.ascontiguousarray(audio_logits, dtype=np.float32)  # (n_vq, V)

    print(f"[gen_delay_reference] hidden={hidden.shape} "
          f"text_logits={text_logits.shape} audio_logits={audio_logits.shape}",
          file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-de-ref")
    w.add_uint32("S", int(s))
    w.add_uint32("n_vq", int(a.n_vq))
    w.add_tensor("input_ids", np.ascontiguousarray(input_ids, dtype=np.int32))
    w.add_tensor("hidden", hidden)
    w.add_tensor("text_logits", text_logits)
    w.add_tensor("audio_logits", audio_logits)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_delay_reference] wrote {a.out}", file=sys.stderr)
    return 0


# ===================== mode: delay-state (new) =====================
def run_delay_state(a) -> int:
    sys.path.insert(0, "/tmp/moss-inspect")
    try:
        from moss_tts_delay.llama_cpp.delay_state import (
            init_delay_state, step, SamplingConfig,
        )
        from moss_tts_delay.llama_cpp import _constants as C
    except Exception as exc:
        print(f"[gen_delay_reference] cannot import upstream delay_state: {exc}\n"
              f"  expected the package under /tmp/moss-inspect "
              f"(sys.path.insert).", file=sys.stderr)
        return 2

    import gguf

    n_vq = C.N_VQ
    GEN = C.AUDIO_ASSISTANT_GEN_SLOT_TOKEN_ID
    DELAY = C.AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID
    IM_END = C.IM_END_TOKEN_ID
    # text_vocab must index the largest special id (DELAY_SLOT). audio_vocab
    # covers codes 0..1023 + pad 1024.
    text_vocab = C.AUDIO_ASSISTANT_DELAY_SLOT_TOKEN_ID + 1     # 151663
    audio_vocab = C.AUDIO_PAD_CODE + 1                         # 1025
    BG = -1e30  # background (sentinel "-inf") for the sparse text logits.

    # FIXED prompt: [IM_START, <a text id>, AUDIO_START] on the text channel,
    # audio channels all PAD. The trailing AUDIO_START marks a continuation, so
    # init_delay_state sets is_audio=True, audio_length=1.
    text_ids = [C.IM_START_TOKEN_ID, 100, C.AUDIO_START_TOKEN_ID]
    S = len(text_ids)
    input_ids = np.full((S, 1 + n_vq), C.AUDIO_PAD_CODE, dtype=np.int32)
    input_ids[:, 0] = np.asarray(text_ids, dtype=np.int32)

    cfg = SamplingConfig(
        text_temperature=0.0, text_top_p=1.0, text_top_k=0,
        audio_temperature=0.0, audio_top_p=1.0, audio_top_k=0,
        audio_repetition_penalty=1.0,
    )

    st = init_delay_state(input_ids)

    def text_pairs(step_i: int):
        """Return the few (id, value) sparse pairs for this step's text logits.

        Staircase script: emit GEN_SLOT for the first 10 audio steps, then start
        the delay drain (DELAY_SLOT) until AUDIO_END flips is_audio off, then
        emit IM_END to stop. Note that while is_audio, only {GEN,DELAY} survive
        the mask anyway; we favor whichever we want and rely on the mask for the
        rest. We always put a finite value on the special ids of interest.
        """
        if step_i < 10:
            favor = GEN
        else:
            favor = IM_END if not st.is_audio else DELAY
        return [(favor, 10.0)]

    # Audio logits are also stored SPARSELY: per (step, channel) exactly one
    # favored code holds AUDIO_FAV_VAL, every other slot is BG. The C++ test (and
    # this dumper) reconstruct the dense (n_vq, audio_vocab) array the same way.
    AUDIO_FAV_VAL = 10.0

    def audio_fav(step_i: int) -> np.ndarray:
        """(n_vq,) favored code per channel."""
        return np.array([(step_i * 7 + c * 13) % 1024 for c in range(n_vq)],
                        dtype=np.int32)

    def audio_dense(fav: np.ndarray) -> np.ndarray:
        al = np.full((n_vq, audio_vocab), BG, dtype=np.float32)
        for c in range(n_vq):
            al[c, int(fav[c])] = AUDIO_FAV_VAL
        return al

    MAX_STEPS = 64
    text_sparse_ids = []   # per step: list[int]
    text_sparse_vals = []  # per step: list[float]
    audio_fav_rows = []    # per step: (n_vq,) favored code per channel
    expected = []          # per step: (1+n_vq,)

    for i in range(MAX_STEPS):
        pairs = text_pairs(i)
        tl = np.full(text_vocab, BG, dtype=np.float32)
        for (tid, tval) in pairs:
            tl[tid] = tval
        fav = audio_fav(i)
        al = audio_dense(fav)

        out = step(st, tl.copy(), al.copy(), cfg)  # step may mutate in place
        expected.append(np.asarray(out, dtype=np.int32))
        text_sparse_ids.append([int(p[0]) for p in pairs])
        text_sparse_vals.append([float(p[1]) for p in pairs])
        audio_fav_rows.append(fav)

        if st.is_stopping:
            break

    steps = len(expected)
    # Flatten the sparse text logits into a CSR-like layout:
    #   text_offsets (steps+1,) i32 — prefix sums into the flat id/val arrays
    #   text_ids_flat (NNZ,) i32, text_vals_flat (NNZ,) f32
    offsets = np.zeros(steps + 1, dtype=np.int32)
    for i in range(steps):
        offsets[i + 1] = offsets[i] + len(text_sparse_ids[i])
    nnz = int(offsets[-1])
    ids_flat = np.zeros(nnz, dtype=np.int32)
    vals_flat = np.zeros(nnz, dtype=np.float32)
    k = 0
    for i in range(steps):
        for j in range(len(text_sparse_ids[i])):
            ids_flat[k] = text_sparse_ids[i][j]
            vals_flat[k] = text_sparse_vals[i][j]
            k += 1

    audio_fav_stack = np.ascontiguousarray(
        np.stack(audio_fav_rows, axis=0), dtype=np.int32)   # (steps, n_vq)
    expected_stack = np.ascontiguousarray(
        np.stack(expected, axis=0), dtype=np.int32)      # (steps, 1+n_vq)

    # --- de-delay / extract_audio_segments reference on the generated audio ---
    from moss_tts_delay.llama_cpp.delay_state import (
        apply_de_delay_pattern, extract_audio_segments,
    )
    gen_audio = expected_stack[:, 1:].astype(np.int32)   # (steps, n_vq)
    dedelay = apply_de_delay_pattern(gen_audio).astype(np.int32)  # (steps-n_vq+1, n_vq)
    segs = extract_audio_segments(gen_audio)
    seg_rows = np.array([int(s.shape[0]) for s in segs], dtype=np.int32)
    seg_flat = (np.concatenate([s.reshape(-1) for s in segs]).astype(np.int32)
                if segs else np.zeros(0, dtype=np.int32))

    print(f"[gen_delay_reference] delay-state: steps={steps} text_vocab={text_vocab} "
          f"audio_vocab={audio_vocab} n_vq={n_vq} nnz={nnz} "
          f"dedelay_rows={dedelay.shape[0]} n_segs={len(segs)}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-delay-state-ref")
    w.add_uint32("S", int(S))
    w.add_uint32("steps", int(steps))
    w.add_uint32("text_vocab", int(text_vocab))
    w.add_uint32("audio_vocab", int(audio_vocab))
    w.add_uint32("n_vq", int(n_vq))
    w.add_uint32("dedelay_rows", int(dedelay.shape[0]))
    w.add_uint32("n_segs", int(len(segs)))
    w.add_float32("bg", float(BG))                  # sparse background ("-inf")
    w.add_float32("audio_fav_val", float(AUDIO_FAV_VAL))
    w.add_tensor("input_ids", np.ascontiguousarray(input_ids, dtype=np.int32))
    w.add_tensor("text_offsets", offsets)
    w.add_tensor("text_ids", ids_flat)
    w.add_tensor("text_vals", vals_flat)
    w.add_tensor("audio_fav", audio_fav_stack)     # (steps, n_vq) favored code/ch
    w.add_tensor("expected", expected_stack)       # (steps, 1+n_vq)
    w.add_tensor("dedelay", np.ascontiguousarray(dedelay, dtype=np.int32))
    w.add_tensor("seg_rows", seg_rows if seg_rows.size else np.zeros(1, np.int32))
    w.add_tensor("seg_flat", seg_flat if seg_flat.size else np.zeros(1, np.int32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_delay_reference] wrote {a.out} "
          f"({os.path.getsize(a.out)} bytes)", file=sys.stderr)
    return 0


# ===================== mode: prompt (new) =====================
def run_prompt(a) -> int:
    """Dump build_generation_prompt input_ids for two cases (no-ref / ref).

    Ground truth: the UPSTREAM processor.build_generation_prompt
    (/tmp/moss-inspect), driven by the SAME tokenizer the C++ fixture uses
    (OpenMOSS-Team/MOSS-TTS/tokenizer.json — the tokenizer.gguf fixture was
    converted from it). We point the upstream processor.Tokenizer at a dir
    containing that tokenizer.json.

    Exact upstream call matched (kwargs use the processor.py defaults of
    None, which the f-strings render as the literal "None"):

        build_generation_prompt(
            tokenizer, text, reference_codes=ref_or_None,
            instruction=None, tokens=None, quality=None, language=None,
            sound_event=None, ambient_sound=None,
        )

    The C++ PromptOpts defaults ("None" strings) reproduce the same template.
    """
    sys.path.insert(0, "/tmp/moss-inspect")
    try:
        from moss_tts_delay.llama_cpp import processor as P
    except Exception as exc:
        print(f"[gen_delay_reference] cannot import upstream processor: {exc}\n"
              f"  expected the package under /tmp/moss-inspect.", file=sys.stderr)
        return 2

    import gguf

    # Obtain tokenizer.json (the same one the .gguf fixture came from) and put
    # it in a dir for processor.Tokenizer (which loads <dir>/tokenizer.json).
    tok_dir = a.tokenizer_dir
    if not tok_dir:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            print(f"[gen_delay_reference] huggingface_hub unavailable ({exc}); "
                  f"pass --tokenizer-dir DIR with tokenizer.json", file=sys.stderr)
            return 2
        tok_json = hf_hub_download("OpenMOSS-Team/MOSS-TTS", "tokenizer.json")
        tok_dir = os.path.dirname(tok_json)

    tokenizer = P.Tokenizer(tok_dir)

    n_vq = 32

    text = a.text or "Hello, world! This is a parity test."

    # Case (a): no reference.
    ids_a = np.ascontiguousarray(
        P.build_generation_prompt(tokenizer, text, reference_codes=None),
        dtype=np.int32,
    )

    # Case (b): small fake reference codes (T_ref=3, n_vq=32).
    rng = np.random.default_rng(1234)
    T_ref = 3
    ref = rng.integers(0, 1024, size=(T_ref, n_vq)).astype(np.int32)
    ids_b = np.ascontiguousarray(
        P.build_generation_prompt(tokenizer, text, reference_codes=ref),
        dtype=np.int32,
    )

    Sa = int(ids_a.shape[0])
    Sb = int(ids_b.shape[0])
    print(f"[gen_delay_reference] prompt: Sa={Sa} Sb={Sb} n_vq={n_vq} "
          f"T_ref={T_ref} text={text!r}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-prompt-ref")
    w.add_uint32("n_vq", int(n_vq))
    w.add_string("text", text)
    w.add_uint32("S_a", Sa)
    w.add_uint32("S_b", Sb)
    w.add_uint32("T_ref", int(T_ref))
    w.add_tensor("input_ids_a", ids_a)             # (Sa, 1+n_vq)
    w.add_tensor("input_ids_b", ids_b)             # (Sb, 1+n_vq)
    w.add_tensor("reference_codes", np.ascontiguousarray(ref, dtype=np.int32))  # (T_ref, n_vq)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_delay_reference] wrote {a.out} "
          f"({os.path.getsize(a.out)} bytes)", file=sys.stderr)
    return 0


# ===================== mode: prompt-local (new) =====================
def run_prompt_local(a) -> int:
    """Dump MossTTSLocal build_generation_prompt input_ids (no-ref / ref).

    Ground truth: moss_tts_local/processing_moss_tts.py. The upstream Local
    processor (MossTTSDelayProcessor in that file) is a transformers
    ProcessorMixin whose module imports torch + torchaudio at top level, and is
    instantiated via from_pretrained (needs the model config + the codec model).
    That is far too heavy / unavailable here, so per the plan we REPLICATE THE
    MINIMAL CALL PATH in pure NumPy, mirroring EXACTLY:

      - UserMessage.__post_init__ template (lines 65-110): the <user_inst>
        f-string with field order Reference / Instruction / Tokens / Quality /
        Sound Event / Ambient Sound / Language / Text. Defaults are None, which
        f"{None}" renders as the literal "None".
      - __call__ assembly: apply_chat_template(user, add_generation_prompt=True)
        for a single user message yields
        f"{im_start}user\n{content}{im_end}\n{im_start}assistant\n".
      - _replace_audio_placeholders (LOCAL, line 477-485): for length>0,
        step_tokens = gen_slot * length (NO `+ delay_slot*(n_vq-1)` staircase).
        For the user reference, gen_slot == user_slot_token.
      - _get_unified_codes (LOCAL, line 563-661): channel 0 = text ids; audio
        channels = audio_pad_code everywhere when no reference. With a reference,
        the codes are spliced RAW (`delay_audio_codes = audio_codes # not delay`,
        line 631): pad_before = (start_idx - prefix_idx + 1) rows, then T_ref raw
        rows, then pad_after = (len(text_ids) - last_end) rows.
      - generation trigger (line 371-375): a single row appended with text
        channel = tokenizer.encode(audio_start_token)[0] and audio = audio_pad.

    Token ids come from src/delay_constants.hpp == the Local config defaults
    (configuration_moss_tts.py: 151644/151645/151652/151653/151654, pad 1024).
    The tokenizer is the SAME tokenizer.json the de_tokenizer.gguf fixture came
    from (OpenMOSS-Team/MOSS-TTS/tokenizer.json).
    """
    N_VQ = 32
    AUDIO_START_TOKEN_ID = 151652
    AUDIO_END_TOKEN_ID = 151653
    AUDIO_USER_SLOT_TOKEN_ID = 151654
    IM_START_TOKEN_ID = 151644
    IM_END_TOKEN_ID = 151645
    PAD = AUDIO_PAD_CODE  # 1024
    AUDIO_PLACEHOLDER = "<|audio|>"

    tok_dir = a.tokenizer_dir
    if not tok_dir:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            print(f"[gen_delay_reference] huggingface_hub unavailable ({exc}); "
                  f"pass --tokenizer-dir DIR with tokenizer.json", file=sys.stderr)
            return 2
        tok_json = hf_hub_download("OpenMOSS-Team/MOSS-TTS", "tokenizer.json")
        tok_dir = os.path.dirname(tok_json)

    from tokenizers import Tokenizer as HFTokenizer
    tok_path = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"[gen_delay_reference] tokenizer.json not found in {tok_dir}",
              file=sys.stderr)
        return 2
    hf = HFTokenizer.from_file(tok_path)

    def encode(text: str) -> np.ndarray:
        return np.asarray(hf.encode(text).ids, dtype=np.int32)

    def id_to_token(tid: int) -> str:
        s = hf.id_to_token(tid)
        if s is None:
            raise ValueError(f"Token id {tid} not in vocabulary")
        return s

    audio_start_tok = id_to_token(AUDIO_START_TOKEN_ID)
    audio_end_tok = id_to_token(AUDIO_END_TOKEN_ID)
    user_slot_tok = id_to_token(AUDIO_USER_SLOT_TOKEN_ID)
    im_start = id_to_token(IM_START_TOKEN_ID)
    im_end = id_to_token(IM_END_TOKEN_ID)

    def replace_audio_placeholders(content: str, lengths: list[int]) -> str:
        # LOCAL: step_tokens = gen_slot * length (no delay-slot staircase).
        import re
        it = iter(lengths)

        def block(length: int) -> str:
            if length == 0:
                return f"{audio_start_tok}{audio_end_tok}"
            step = user_slot_tok * length
            return f"{audio_start_tok}{step}{audio_end_tok}"

        return re.sub(re.escape(AUDIO_PLACEHOLDER),
                      lambda m: block(next(it)), content)

    def build(text: str, reference_codes):
        has_ref = reference_codes is not None and reference_codes.shape[0] > 0
        ref_str = f"[S1]:\n{AUDIO_PLACEHOLDER}" if has_ref else "None"
        # Defaults are None -> rendered "None" (matches f"{None}").
        none = "None"
        user_content = (
            f"<user_inst>\n"
            f"- Reference(s):\n{ref_str}\n"
            f"- Instruction:\n{none}\n"
            f"- Tokens:\n{none}\n"
            f"- Quality:\n{none}\n"
            f"- Sound Event:\n{none}\n"
            f"- Ambient Sound:\n{none}\n"
            f"- Language:\n{none}\n"
            f"- Text:\n{text}\n"
            f"</user_inst>"
        )
        ref_lengths = [int(reference_codes.shape[0])] if has_ref else []
        user_content = replace_audio_placeholders(user_content, ref_lengths)

        full_text = f"{im_start}user\n{user_content}{im_end}\n{im_start}assistant\n"
        text_ids = encode(full_text)

        if not has_ref:
            audio = np.full((len(text_ids), N_VQ), PAD, dtype=np.int32)
        else:
            start_idx_arr = np.where(text_ids == AUDIO_START_TOKEN_ID)[0]
            end_idx_arr = np.where(text_ids == AUDIO_END_TOKEN_ID)[0]
            parts = []
            prefix_idx = 0
            for s_i, e_i in zip(start_idx_arr, end_idx_arr):
                s_i = int(s_i); e_i = int(e_i)
                pad_before = np.full((s_i - prefix_idx + 1, N_VQ), PAD, dtype=np.int32)
                # LOCAL: raw codes, not delay-patterned.
                parts.extend([pad_before, reference_codes.astype(np.int32)])
                prefix_idx = e_i
            last_end = int(end_idx_arr[-1])
            pad_after = np.full((len(text_ids) - last_end, N_VQ), PAD, dtype=np.int32)
            parts.append(pad_after)
            audio = np.concatenate(parts, axis=0)
            if len(text_ids) != audio.shape[0]:
                text_ids = text_ids[: audio.shape[0]]

        unified = np.concatenate([text_ids[:, None], audio], axis=1)  # (T, 1+N_VQ)

        # Generation trigger: single audio_start row.
        gen_row = np.full((1, 1 + N_VQ), PAD, dtype=np.int32)
        gen_row[0, 0] = int(encode(audio_start_tok)[0])
        return np.concatenate([unified, gen_row], axis=0).astype(np.int32)

    import gguf

    text = a.text or "Hello, world! This is a parity test."

    # Case (a): no reference.
    ids_a = np.ascontiguousarray(build(text, None), dtype=np.int32)

    # Case (b): small fake reference codes (T_ref=3, n_vq=32, ints in [0,1024)).
    rng = np.random.default_rng(1234)
    T_ref = 3
    ref = rng.integers(0, 1024, size=(T_ref, N_VQ)).astype(np.int32)
    ids_b = np.ascontiguousarray(build(text, ref), dtype=np.int32)

    Sa = int(ids_a.shape[0]); Sb = int(ids_b.shape[0])
    print(f"[gen_delay_reference] prompt-local: Sa={Sa} Sb={Sb} n_vq={N_VQ} "
          f"T_ref={T_ref} text={text!r}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-prompt-local-ref")
    w.add_uint32("n_vq", int(N_VQ))
    w.add_string("text", text)
    w.add_uint32("S_a", Sa)
    w.add_uint32("S_b", Sb)
    w.add_uint32("T_ref", int(T_ref))
    w.add_tensor("input_ids_a", ids_a)             # (Sa, 1+n_vq)
    w.add_tensor("input_ids_b", ids_b)             # (Sb, 1+n_vq)
    w.add_tensor("reference_codes", np.ascontiguousarray(ref, dtype=np.int32))  # (T_ref, n_vq)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_delay_reference] wrote {a.out} "
          f"({os.path.getsize(a.out)} bytes)", file=sys.stderr)
    return 0


# ===================== mode: prompt-rt (new) =====================
def run_prompt_rt(a) -> int:
    """Dump MossTTSRealtime hierarchical prefill_ids + remaining_text (no-ref/ref).

    Ground truth: moss_tts_realtime/inferencer.py, the OFFLINE prompt path
    (MossTTSRealtimeProcessor.make_ensemble + MossTTSRealtimeInference.
    _build_prefill_batch + _next_text_tokens). The upstream inferencer imports
    torch + torchaudio + the MossTTSRealtime model at top level and runs the real
    codec, which is far too heavy / unavailable here, so per the plan we
    REPLICATE THE MINIMAL PROMPT PATH in pure NumPy, mirroring EXACTLY:

      - ttsbase_system_prompt (inferencer.py:22-24): the triple-quoted
        "<|im_start|>system\\n...capabilities, allowing...assistant.<|im_end|>\\n"
        string (note the trailing space after "Mosi Intelligence." and before
        the newline; the final \\n is an escape -> newline).
      - make_voice_clone_prompt (inferencer.py:29-32): with a reference,
        "<|im_start|>context\\nThe assistant section should be synthesized using
        the following voice timbre:" + "<|audio_pad|>"*N + "<|im_end|>\\n".
      - make_ensemble (inferencer.py:34-59): system_prompt_tokens ->
        (len,17) filled 1024, channel 0 = tokens; the reference codes
        (prompt_audio_tokens[:16,:].T == (N,16)) overwrite channels 1..16 of the
        rows where the text channel == 151654 (REF_AUDIO_PAD), between the first
        and last such row inclusive; then encode("<|im_start|>assistant\\n") rows
        (channel 0 = ids, audio channels 1024) are appended.
      - _build_prefill_batch (inferencer.py:145-182): seg = (cur_len, 17) filled
        1024 with cur_len = min(text_len, 12); seg[:,0] = text_ids[:cur_len];
        seg[cur_len-1, 1] = bos_audio_id (1025). Appended to the ensemble.
      - _next_text_tokens (inferencer.py:184-193): the streamed text is
        text_ids[cur_len:] (the tokens beyond the 12 prefilled).

    Token ids come from src/rt_constants.hpp == the Realtime config defaults
    (REF_AUDIO_PAD 151654, AUDIO_PAD 1024, BOS_AUDIO 1025, DELAY_TOKENS 12). The
    tokenizer is the SAME tokenizer.json the de_tokenizer.gguf fixture came from
    (OpenMOSS-Team/MOSS-TTS/tokenizer.json).

    This is a NUMPY RE-DERIVATION of inferencer.py (no torch on this box). It is
    line-for-line faithful to the offline make_ensemble + _build_prefill_batch
    path quoted above; cross-check against the real torch inferencer on a GPU box
    later (same follow-up flagged for the V2 prompt-local dump).
    """
    RVQ = 16
    CHANNELS = RVQ + 1                  # 17
    AUDIO_PAD = 1024
    BOS_AUDIO = 1025
    REF_AUDIO_PAD = 151654
    DELAY_TOKENS = 12

    SYSTEM_PROMPT = (
        "<|im_start|>system\n"
        "You are a highly expressive text-to-speech (TTS) engine developed by "
        "Mosi Intelligence. \n"
        "You possess natural language understanding, emotional modeling, and "
        "multi-style speech generation capabilities, allowing you to generate the "
        "corresponding speech based on the text given in the assistant.<|im_end|>\n"
    )

    tok_dir = a.tokenizer_dir
    if not tok_dir:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            print(f"[gen_delay_reference] huggingface_hub unavailable ({exc}); "
                  f"pass --tokenizer-dir DIR with tokenizer.json", file=sys.stderr)
            return 2
        tok_json = hf_hub_download("OpenMOSS-Team/MOSS-TTS", "tokenizer.json")
        tok_dir = os.path.dirname(tok_json)

    from tokenizers import Tokenizer as HFTokenizer
    tok_path = os.path.join(tok_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"[gen_delay_reference] tokenizer.json not found in {tok_dir}",
              file=sys.stderr)
        return 2
    hf = HFTokenizer.from_file(tok_path)

    def encode(text: str) -> np.ndarray:
        return np.asarray(hf.encode(text).ids, dtype=np.int32)

    # The upstream Realtime processor's tokenizer (tts_processor dir) names id
    # 151654 "<|audio_pad|>". The MOSS-TTS base tokenizer.json (== the
    # de_tokenizer.gguf fixture) names the SAME id "<|audio_user_slot|>". The
    # id is what make_ensemble keys on (151654 == REF_AUDIO_PAD), so we emit the
    # pad token by its id-string in THIS tokenizer to stay in lockstep with the
    # C++ side (which uses tok.token(REF_AUDIO_PAD)).
    audio_pad_tok = hf.id_to_token(REF_AUDIO_PAD)
    if audio_pad_tok is None:
        print(f"[gen_delay_reference] REF_AUDIO_PAD {REF_AUDIO_PAD} not in vocab",
              file=sys.stderr)
        return 2

    def make_ensemble(reference_codes):
        """Numpy port of make_ensemble. reference_codes is (T_ref, 16) or None."""
        has_ref = reference_codes is not None and reference_codes.shape[0] > 0
        if has_ref:
            n = int(reference_codes.shape[0])
            voice_clone = (
                "<|im_start|>context\n"
                "The assistant section should be synthesized using the following "
                "voice timbre:" + (audio_pad_tok * n) + "<|im_end|>\n"
            )
            system_prompt_text = SYSTEM_PROMPT + voice_clone
        else:
            system_prompt_text = SYSTEM_PROMPT

        system_prompt_tokens = encode(system_prompt_text)
        full = np.full((len(system_prompt_tokens), CHANNELS), AUDIO_PAD, dtype=np.int32)
        full[:, 0] = system_prompt_tokens

        if has_ref:
            indices = np.where(system_prompt_tokens == REF_AUDIO_PAD)[0]
            assert indices.size > 0
            start_pos, end_pos = int(indices[0]), int(indices[-1])
            # reference_codes is already (N,16) == prompt_audio_tokens[:16,:].T.
            full[start_pos:end_pos + 1, 1:] = reference_codes.astype(np.int32)

        begin_of_response = encode("<|im_start|>assistant\n")
        bor_full = np.full((len(begin_of_response), CHANNELS), AUDIO_PAD, dtype=np.int32)
        bor_full[:, 0] = begin_of_response

        return np.concatenate([full, bor_full], axis=0).astype(np.int32)

    def build(text: str, reference_codes):
        input_ids = make_ensemble(reference_codes)        # (L, 17)
        text_ids = encode(text)
        text_len = int(text_ids.shape[0])
        cur_len = min(text_len, DELAY_TOKENS)

        seg = np.full((cur_len, CHANNELS), AUDIO_PAD, dtype=np.int32)
        seg[:, 0] = text_ids[:cur_len]
        if cur_len > 0:
            seg[cur_len - 1, 1] = BOS_AUDIO

        prefill = np.concatenate([input_ids, seg], axis=0).astype(np.int32)
        remaining_text = text_ids[cur_len:].astype(np.int32)  # _next_text_tokens stream
        return prefill, remaining_text

    import gguf

    text = a.text or "Hello, world! This is a parity test."

    # Case (a): no reference.
    prefill_a, rem_a = build(text, None)

    # Case (b): small fake reference codes (T_ref=3, 16 channels, ints in [0,1024)).
    rng = np.random.default_rng(1234)
    T_ref = 3
    ref = rng.integers(0, 1024, size=(T_ref, RVQ)).astype(np.int32)
    prefill_b, rem_b = build(text, ref)

    Sa = int(prefill_a.shape[0]); Sb = int(prefill_b.shape[0])
    print(f"[gen_delay_reference] prompt-rt: Sa={Sa} Sb={Sb} channels={CHANNELS} "
          f"T_ref={T_ref} rem_a={rem_a.shape[0]} rem_b={rem_b.shape[0]} "
          f"text={text!r}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    w = gguf.GGUFWriter(a.out, "moss-prompt-rt-ref")
    w.add_uint32("channels", int(CHANNELS))
    w.add_uint32("rvq", int(RVQ))
    w.add_string("text", text)
    w.add_uint32("S_a", Sa)
    w.add_uint32("S_b", Sb)
    w.add_uint32("T_ref", int(T_ref))
    w.add_uint32("rem_a_len", int(rem_a.shape[0]))
    w.add_uint32("rem_b_len", int(rem_b.shape[0]))
    w.add_tensor("prefill_ids_a", np.ascontiguousarray(prefill_a, dtype=np.int32))  # (Sa,17)
    w.add_tensor("prefill_ids_b", np.ascontiguousarray(prefill_b, dtype=np.int32))  # (Sb,17)
    w.add_tensor("remaining_text_a",
                 rem_a if rem_a.size else np.zeros(1, np.int32))
    w.add_tensor("remaining_text_b",
                 rem_b if rem_b.size else np.zeros(1, np.int32))
    w.add_tensor("reference_codes", np.ascontiguousarray(ref, dtype=np.int32))  # (T_ref,16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gen_delay_reference] wrote {a.out} "
          f"({os.path.getsize(a.out)} bytes)", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("mode", nargs="?", default="backbone",
                    choices=["backbone", "delay-state", "prompt", "prompt-local",
                             "prompt-rt"],
                    help="which reference to dump (default: backbone)")
    ap.add_argument("--tokenizer-dir", default="",
                    help="[prompt] dir containing tokenizer.json (default: "
                         "download OpenMOSS-Team/MOSS-TTS/tokenizer.json)")
    ap.add_argument("--text", default="",
                    help="[prompt] text to synthesize (default: a fixed string)")
    ap.add_argument("--weights", default="",
                    help="[backbone] dir with embed_tokens.npy, emb_ext_NN.npy, "
                         "lm_head_text.npy, lm_head_audio_NN.npy")
    ap.add_argument("--model", default=os.environ.get("MOSS_TTS_DELAY", ""),
                    help="[backbone] backbone .gguf (default: $MOSS_TTS_DELAY)")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--text-ids", default="",
                    help="[backbone] comma-separated text-channel token ids")
    ap.add_argument("--n-vq", type=int, default=N_VQ_DEFAULT,
                    help="number of audio VQ channels (default 32)")
    a = ap.parse_args()

    if a.mode == "delay-state":
        return run_delay_state(a)
    if a.mode == "prompt":
        return run_prompt(a)
    if a.mode == "prompt-local":
        return run_prompt_local(a)
    if a.mode == "prompt-rt":
        return run_prompt_rt(a)
    # backbone mode
    if not a.weights:
        ap.error("--weights is required for backbone mode")
    return run_backbone(a)


if __name__ == "__main__":
    raise SystemExit(main())
