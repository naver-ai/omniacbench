# OmniACBench
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0

#!/usr/bin/env python3
"""
eval_GA_Acc.py — Global Accent Classification Accuracy

Sample : output_samples/output_GlobalAccent_India_tajmahal_00001.wav
GT     : India
"""

import numpy as np
import torch
import torch.nn as nn
import librosa
from pathlib import Path
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

WAV_PATH   = Path(__file__).parent / "output_samples" / "output_GlobalAccent_India_tajmahal_00001.wav"
GT_LABEL   = "India"
HF_REPO    = "SeungHeeKim/GA_Acc"
MODEL_NAME = "microsoft/wavlm-large"
SR         = 16_000
MAX_SEC    = 10.0


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

class WavLMClassifier(nn.Module):
    def __init__(self, n_class, head_arch, head_hidden=512, head_drop=0.1):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(MODEL_NAME)
        d = self.wavlm.config.hidden_size
        if head_arch == "shallow":
            self.classifier = nn.Sequential(
                nn.Linear(d, head_hidden), nn.GELU(), nn.LayerNorm(head_hidden),
                nn.Dropout(head_drop), nn.Linear(head_hidden, n_class),
            )
        else:  # deep
            self.classifier = nn.Sequential(
                nn.Linear(d, head_hidden), nn.GELU(), nn.LayerNorm(head_hidden),
                nn.Dropout(head_drop), nn.Linear(head_hidden, 128),
                nn.GELU(), nn.LayerNorm(128), nn.Dropout(head_drop),
                nn.Linear(128, n_class),
            )

    def forward(self, input_values, attention_mask):
        input_lengths = self.wavlm._get_feat_extract_output_lengths(attention_mask.sum(-1))
        hs = self.wavlm(input_values, attention_mask=attention_mask).last_hidden_state
        T  = hs.shape[1]
        pooled = torch.stack([
            hs[i, :min(int(l.item()), T), :].mean(0)
            for i, l in enumerate(input_lengths)
        ])
        return self.classifier(pooled)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("eval_GA_Acc.py — Global Accent Classification Accuracy")
    print(f"  WAV      : {WAV_PATH}")
    print(f"  GT label : {GT_LABEL}")
    print(f"  HF repo  : {HF_REPO}")
    print("=" * 60)

    # Download checkpoint from HF Hub
    print(f"\nDownloading checkpoint from {HF_REPO} ...")
    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename="best.pt")
    print(f"  Cached at: {ckpt_path}")

    ckpt     = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg      = ckpt["cfg"]
    id2label = {int(k): v for k, v in ckpt["id2label"].items()}
    n_class  = len(ckpt["label2id"])

    print(f"  Classes  : {sorted(ckpt['label2id'].keys())}")


    model = WavLMClassifier(n_class, cfg["HEAD_ARCH"],
                            cfg.get("HEAD_HIDDEN", 512), cfg.get("HEAD_DROP", 0.1))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    # Load audio
    feat_ext = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    wav, _   = librosa.load(str(WAV_PATH), sr=SR, mono=True)
    wav      = wav[:int(MAX_SEC * SR)].astype(np.float32)

    inp = feat_ext([wav], sampling_rate=SR, return_tensors="pt",
                   padding=True, return_attention_mask=True)
    iv  = inp["input_values"].to(device)
    am  = inp["attention_mask"].to(device)

    # Inference
    with torch.no_grad():
        logits     = model(iv, am)
        probs      = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()
        pred_idx   = logits.argmax(dim=-1).item()
        pred_label = id2label[pred_idx]

    correct = int(pred_label == GT_LABEL)

    print(f"\n  Predicted : {pred_label}")
    print(f"  GT        : {GT_LABEL}")
    print(f"\n  Top scores:")
    for idx, p in sorted(enumerate(probs), key=lambda x: -x[1]):
        marker = " ←" if id2label[idx] == GT_LABEL else ""
        print(f"    {id2label[idx]:<20} {p*100:6.2f}%{marker}")

    print(f"\n  {'─'*40}")
    print(f"  Accuracy = {correct}  ({'✓ correct' if correct else '✗ wrong'})")


if __name__ == "__main__":
    main()
