# OmniACBench
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0

#!/usr/bin/env python3
"""
eval_WPM.py — ∆WPM Evaluation

Samples:
    output_samples/output_SpeechRate_fast_brick_00087.wav  → "The meeting is scheduled for tomorrow at noon."
    output_samples/output_SpeechRate_slow_elder_00177.wav  → "The meeting is scheduled for three o'clock."
"""

import re
import wave
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_DIR    = Path(__file__).parent / "output_samples"
WAV_FAST      = SAMPLE_DIR / "output_SpeechRate_fast_brick_00087.wav"
WAV_SLOW      = SAMPLE_DIR / "output_SpeechRate_slow_elder_00177.wav"

WHISPER_MODEL  = "openai/whisper-large-v3"
FORCE_LANGUAGE = "english"
CHUNK_LENGTH_S = 30


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def normalize_spelled_letters(text: str) -> str:
    pattern = r'(?<![A-Za-z])[A-Za-z](?:-[A-Za-z])+'
    return re.sub(pattern, lambda m: m.group(0).replace('-', ' '), text)

def wav_duration(wav_path: Path) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(wav_path))
        return info.frames / info.samplerate if info.samplerate > 0 else 0.0
    except Exception:
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / wf.getframerate()

def compute_wpm(text: str, dur_s: float) -> float:
    if dur_s <= 0:
        return 0.0
    text  = normalize_spelled_letters(text)
    words = text.strip().split()
    return len(words) / (dur_s / 60.0)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    print("=" * 60)
    print("eval_WPM.py — ∆WPM")
    print(f"  Fast WAV : {WAV_FAST.name}")
    print(f"  Slow WAV : {WAV_SLOW.name}")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"\nLoading Whisper ({device}) ...")
    model     = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    ).to(device)
    processor = AutoProcessor.from_pretrained(WHISPER_MODEL)
    pipe      = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=0 if device == "cuda" else -1,
        chunk_length_s=CHUNK_LENGTH_S,
    )
    gen_kw = {"task": "transcribe", "language": FORCE_LANGUAGE}

    results = {}
    for label, wav_path in [("fast", WAV_FAST), ("slow", WAV_SLOW)]:
        result   = pipe(str(wav_path), generate_kwargs=gen_kw)
        asr_text = (result.get("text", "") if isinstance(result, dict) else "").strip()
        dur_s    = wav_duration(wav_path)
        wpm      = compute_wpm(asr_text, dur_s)
        results[label] = wpm
        print(f"\n  [{label.upper()}]  {wav_path.name}")
        print(f"    ASR : {asr_text}")
        print(f"    Dur : {dur_s:.2f}s")
        print(f"    WPM : {wpm:.2f}")

    delta = results["fast"] - results["slow"]
    print(f"\n  {'─'*40}")
    print(f"  WPM_fast = {results['fast']:.2f}")
    print(f"  WPM_slow = {results['slow']:.2f}")
    print(f"  ΔWPM      = {delta:.2f}")


if __name__ == "__main__":
    main()
