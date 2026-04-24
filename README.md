# OmniACBench: A Benchmark for Evaluating Context-Grounded Acoustic Control in Omni-Modal Models

This repository provides evaluation code for **OmniACBench**, covering six acoustic features:

**Speech Rate · Phonation · Pronunciation · Emotion · Global Accent · Timbre**


Each evaluation script assesses a speech sample in the `output_samples/` directory.

**Dataset**: [SeungHeeKim/OmniACBench](https://huggingface.co/datasets/SeungHeeKim/OmniACBench)

---

## Environment Setup

```bash
conda create -n omniacbench python=3.12 -y
conda activate omniacbench

pip install "transformers==4.51.0" accelerate "torch>=2.3.0,<=2.8.0" "torchaudio<=2.8.0"
pip install librosa Pillow
pip install numpy pandas decord scikit-learn datasets matplotlib
pip install setuptools==68.2.2
pip install espnet espnet_model_zoo soundfile
pip install -U praat-parselmouth
```

---

## Evaluation

| Acoustic Feature | Script | Metric |
|-----------------|--------|--------|
| Speech Rate | `python eval_WPM.py` | ∆WPM |
| Phonation | `python eval_VFR.py` | VFR@0.3 |
| Pronunciation | `python eval_PER.py` | PER |
| Emotion | `python eval_Emo_Acc.py` | Classification Accuracy |
| Global Accent | `python eval_GA_Acc.py` | Classification Accuracy |
| Timbre | `python eval_Tim_Acc.py` | Classification Accuracy |

---

## License

```
OmniACBench
Copyright (c) 2026-present NAVER Cloud Corp.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
