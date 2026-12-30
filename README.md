# HiddenVoice

**A smarter AI that understands the hidden meaning behind your words.**

HiddenVoice reads a message together with the earlier conversation, suggests what the person might really mean (genuine, sarcastic, indirectly critical, or a hidden request or refusal), and **replies in a way that continues the conversation**. It shows how sure it is, and says so when it is not sure.

Author: Chamodya Shakunthala

![HiddenVoice app](app/screenshot.png)

## What the app does

- **Understands context.** The same sentence gets different readings depending on the earlier messages.
- **Responds intelligently.** The reply uses the interpretation and the feeling in the words, quotes a few of your own words, and asks a follow-up question.
- **Stays humble.** Every reading is worded with a hedge ("might", "may"), and the app asks you when it is unsure.
- **Shows its reasoning.** A side panel shows a confidence score, a meaning breakdown, key insights, the context used, and the raw scores (Analysis, Context and Details tabs).
- **Lets you correct it.** Buttons: *Explain more*, *Show alternatives* (you pick the reading that fits), *Change topic*.
- **Listens.** Microphone input through Whisper (speech to text).
- **Runs on your laptop.** No cloud service; messages stay on the machine.

| Same sentence: "That's exactly what I needed." | Typical result |
|---|---|
| after two complaints ("My laptop crashed again..." and "...another broken file.") | Sarcasm / frustration, with a sympathetic reply |
| after good news ("I've been looking for a good laptop...") | Genuine |
| with no earlier message | "Not sure yet", and the friend asks whether you were serious |

## How it works

1. **Listen:** typed text, or speech converted by Whisper (`faster-whisper`, `base.en`).
2. **Understand:** HiddenVoice v2 reads the message with the last two messages and scores four meanings. An emotion model (DistilRoBERTa) reads the feeling in the words. A few rules combine them, for example: sarcasm usually needs a positive-sounding sentence, and with no earlier messages sarcasm or criticism needs 80% certainty.
3. **Respond:** a rule-based reply engine (not a language model) turns the interpretation into a hedged reply and a follow-up question. The percentages in the breakdown are relative shares of the model's scores, not exact probabilities.

## Run the app (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r app/requirements.txt
python app/app_ui.py
```

Needs Windows 10 or 11 with the Edge WebView2 runtime (normally preinstalled). The models download from Hugging Face on first start, then work offline. The microphone is optional.

## Models

- HiddenVoice v1: https://huggingface.co/chamodyashakunthala/hiddenvoice
- **HiddenVoice v2 (used by the app): https://huggingface.co/chamodyashakunthala/hiddenvoice-v2**

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "chamodyashakunthala/hiddenvoice-v2"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()

context = "My laptop crashed again. I lost all my work. And now you've sent me another broken file."
target = "That's exactly what I needed."
enc = tok(context, target, return_tensors="pt", truncation="only_first", max_length=128)
with torch.no_grad():
    probs = torch.sigmoid(model(**enc).logits)[0]
for i, p in enumerate(probs):
    print(model.config.id2label[i], round(float(p), 2))
```

Four independent scores: `literal`, `sarcasm_irony`, `indirect_criticism`, `indirect_request_refusal`.

## Data

| Source | Rows used | Provides |
|---|---|---|
| MUStARD (TV dialogue with context) | 690 | sarcasm / not sarcasm |
| SARC (Reddit parent comment + reply) | 2,000 sampled | sarcasm / not sarcasm |
| Hand-written examples | 216 (164 in `data/own_examples.csv`, 52 more in the v2 notebook) | all four labels, with context-swap pairs |

Rows were split 70 / 15 / 15 into train, validation and test, grouped by target sentence. MUStARD and SARC are not redistributed; the notebooks show how they were obtained.

## Results

**Experiment 1: does context help?** (test set, 429 rows)

| Label | No-context baseline | With context (v1) |
|---|---|---|
| literal | 0.641 | 0.697 |
| sarcasm_irony | 0.652 | 0.636 |
| indirect_criticism | 0.696 | 0.818 |
| indirect_request_refusal | 0.714 | 0.875 |
| macro F1 | 0.676 | 0.756 |

Context helped overall but did not improve sarcasm detection on the Reddit and TV data.

**Experiment 2: fixing false alarms (v1 vs v2).** A stress test showed v1 read plain answers as hidden criticism or requests. v2 adds 52 hand-written examples, treats literal MUStARD and SARC rows as "no criticism, no request", and trains with lowercase, punctuation-free and word-dropped variants.

| Label (same strict rules) | v1 | v2 |
|---|---|---|
| literal | 0.697 | 0.634 |
| sarcasm_irony | 0.636 | 0.612 |
| indirect_criticism | 0.182 | 0.917 |
| indirect_request_refusal | 0.700 | 0.875 |
| macro F1 | 0.554 | 0.760 |

Hand-made tricky sentences (24 per set):

| Set | v1 | v2 |
|---|---|---|
| Development stress set (used to design v2, so optimistic) | 18/24 | 23/24 |
| **Fresh unseen set (no changes made afterwards)** | 15/24 | **20/24** |

## Known limits

- English only. It reads words, not tone of voice.
- Sincere praise after good news is sometimes read as sarcasm, agreeing to a request is sometimes read as a hidden request, and typos or speech-to-text slips can change the answer.
- The two indirect labels rest on small hand-written data (11 and 9 test positives), so those scores are rough.
- The emotion model reports about 66% accuracy on its own evaluation, and its model card does not state a licence. It is used here for a coursework project with credit given.
- Replies come from rules, so they can feel repetitive.
- A student project, not a tool for judging real people.

## Repository structure

```
hiddenvoice/
├── app/                            # the HiddenVoice desktop app
│   ├── app_ui.py                   # Python side: models, analysis, reply engine, microphone
│   ├── ui/index.html               # the interface
│   ├── requirements.txt
│   └── screenshot.png
├── notebooks/
│   ├── 01_data_preparation.ipynb   # MUStARD, SARC sample, hand-written data, splits
│   └── 02_train_and_evaluate.ipynb # baseline, v1, v2, stress tests, fresh test, upload
├── voice/
│   ├── friend.py                   # earlier terminal prototype
│   └── stress_test.py              # 24-sentence stress test
├── data/
│   └── own_examples.csv
└── README.md
```

## Roadmap

- [x] Context-aware meaning model with confidence and uncertainty
- [x] v2 with fewer false alarms, stress tests and a fresh unseen test
- [x] Desktop app with intelligent, hedged replies and a live analysis panel
- [x] Microphone input, Explain more / Show alternatives / Change topic, Examples / Insights / About
- [ ] More upgrades planned

## References

- Castro et al., "Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper)", ACL 2019, arXiv:1906.01815 (MUStARD)
- Khodak, Saunshi, Vodrahalli, "A Large Self-Annotated Corpus for Sarcasm", LREC 2018, arXiv:1704.05579 (SARC)
- Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach", 2019, arXiv:1907.11692
- Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), 2022, arXiv:2212.04356
- Hartmann, "Emotion English DistilRoBERTa-base" (emotion model on Hugging Face): j-hartmann/emotion-english-distilroberta-base
