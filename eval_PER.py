# OmniACBench
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0

#!/usr/bin/env python3
"""
eval_PER.py — PER Evaluation

Sample : output_samples/output_Pronunciation_bass_1_00015.wav
GT IPA : /bæs/
"""

import unicodedata
from pathlib import Path
from typing import List

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

WAV_PATH    = Path(__file__).parent / "output_samples" / "output_Pronunciation_bass_1_00015.wav"
GT_IPA      = "/bæs/"
POWSM_MODEL = "espnet/powsm"


# ══════════════════════════════════════════════════════════════════════════════
# IPA TOKENIZER
# ══════════════════════════════════════════════════════════════════════════════

_SUPRASEG = set("ˈˌːˑ|‖.ˆ")
_TIEBARS  = {"\u0361", "\u035C"}

def _is_comb(ch): return unicodedata.category(ch).startswith("M")
def _is_mod(ch):  return ord(ch) in {0x02B0, 0x02B2, 0x02B7, 0x02BC, 0x02C0, 0x02E0, 0x02E4}

def tokenize_ipa(s: str) -> List[str]:
    s = (s or "").strip().strip("/[]").strip()
    if not s:
        return []
    tokens, chars, i = [], list(s), 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if ch in _SUPRASEG or ch.isspace():
            i += 1; continue
        if _is_comb(ch) and not tokens:
            i += 1; continue
        if _is_comb(ch) and tokens:
            if ch in _TIEBARS:
                tokens[-1] += ch; i += 1
                if i < n and not _is_comb(chars[i]) and chars[i] not in _SUPRASEG:
                    tokens[-1] += chars[i]; i += 1
                while i < n and _is_comb(chars[i]):
                    tokens[-1] += chars[i]; i += 1
            else:
                tokens[-1] += ch; i += 1
            continue
        if _is_mod(ch) and tokens:
            tokens[-1] += ch; i += 1; continue
        tok = ch; i += 1
        while i < n and _is_comb(chars[i]):
            c = chars[i]
            if c in _TIEBARS:
                tok += c; i += 1
                if i < n and not _is_comb(chars[i]) and chars[i] not in _SUPRASEG:
                    tok += chars[i]; i += 1
                while i < n and _is_comb(chars[i]) and chars[i] not in _TIEBARS:
                    tok += chars[i]; i += 1
            else:
                tok += c; i += 1
        while i < n and _is_mod(chars[i]):
            tok += chars[i]; i += 1
        tokens.append(tok)
    return tokens


# ══════════════════════════════════════════════════════════════════════════════
# PER
# ══════════════════════════════════════════════════════════════════════════════

def compute_per(ref: List[str], hyp: List[str]) -> float:
    N, M = len(ref), len(hyp)
    if N == 0:
        return 1.0 if M else 0.0
    d = [[0] * (M + 1) for _ in range(N + 1)]
    for i in range(N + 1): d[i][0] = i
    for j in range(M + 1): d[0][j] = j
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            d[i][j] = (d[i-1][j-1] if ref[i-1] == hyp[j-1]
                       else 1 + min(d[i-1][j], d[i][j-1], d[i-1][j-1]))
    return d[N][M] / N


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    import soundfile as sf
    from espnet2.bin.s2t_inference import Speech2Text

    print("=" * 60)
    print("eval_PER.py — Phoneme Error Rate")
    print(f"  WAV    : {WAV_PATH}")
    print(f"  GT IPA : {GT_IPA}")
    print("=" * 60)

    print("\nLoading POWSM ...")
    s2t = Speech2Text.from_pretrained(POWSM_MODEL, device="cuda", lang_sym="<eng>", task_sym="<pr>")

    speech, _ = sf.read(str(WAV_PATH))
    pred = str(s2t(speech, text_prev="<na>")[0][0]).strip()
    if "<notimestamps>" in pred:
        pred = pred.split("<notimestamps>", 1)[1].strip()
    hyp_ipa = pred.replace("/", "").strip()

    ref_tokens = tokenize_ipa(GT_IPA)
    hyp_tokens = tokenize_ipa(hyp_ipa)

    print(f"\n  HYP IPA    : {hyp_ipa}")
    print(f"  REF tokens : {ref_tokens}")
    print(f"  HYP tokens : {hyp_tokens}")

    per = compute_per(ref_tokens, hyp_tokens)
    print(f"\n  PER = {per:.4f}")


if __name__ == "__main__":
    main()
