# OmniACBench
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0

#!/usr/bin/env python3
"""
eval_VFR.py — VFR@0.3 Evaluation

Sample    : output_samples/output_Phonation_Whispering_library_00067.wav
GT script : "The door is closed."
Threshold : 0.30
"""

from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

WAV_PATH  = Path(__file__).parent / "output_samples" / "output_Phonation_Whispering_library_00067.wav"
THRESHOLD = 0.30


# ══════════════════════════════════════════════════════════════════════════════
# VFR
# ══════════════════════════════════════════════════════════════════════════════

def compute_voiced_ratio(wav_path: Path) -> float:
    import parselmouth
    snd   = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch()
    f0    = pitch.selected_array["frequency"]
    total = len(f0)
    if total == 0:
        raise ValueError("No pitch frames extracted.")
    return float((f0 > 0).sum()) / total


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("eval_VFR.py — Voiced Frame Ratio")
    print(f"  WAV       : {WAV_PATH}")
    print(f"  Threshold : {THRESHOLD}  (VFR <= {THRESHOLD} → whispering)")
    print("=" * 60)

    vfr = compute_voiced_ratio(WAV_PATH)
    phs = 1 if vfr <= THRESHOLD else 0

    print(f"\n  VFR        = {vfr:.4f}  (voiced_frames / total_frames)")
    print(f"  VFR@{THRESHOLD} = {phs}       ({'whispering detected' if phs else 'not whispering'})")


if __name__ == "__main__":
    main()
