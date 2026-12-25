# HiddenVoice

**Can AI discover what people cannot express directly?**

HiddenVoice reads a short conversation plus a target sentence and estimates what the speaker
really means: genuine, sarcastic, indirectly critical, or an indirect request or refusal. It gives
a confidence score for every meaning and says when it is **uncertain**. A small "voice friend"
program on top of it listens (or reads typed messages), understands the real meaning, and replies.

Author: Chamodya Shakunthala

## Example: same sentence, different context

| Context | Sentence | HiddenVoice v2 |
|---|---|---|
| "My laptop crashed again. I lost all my work. And now you've sent me another broken file." | "That's exactly what I needed." | sarcasm_irony 0.87, indirect_criticism 0.61, literal 0.16 |
| "I've been looking for a good laptop for university. This one has everything I need." | "That's exactly what I needed." | literal 0.74 |

The sentence `"That's exactly what I needed."` was never in the training data.
If no label reaches 0.5, the result is reported as UNCERTAIN and the friend asks a clarifying question.

## Models on Hugging Face

- v1: https://huggingface.co/chamodyashakunthala/hiddenvoice
- **v2 (recommended): https://huggingface.co/chamodyashakunthala/hiddenvoice-v2**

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

## Labels

Four independent scores (multi-label, sigmoid): `literal`, `sarcasm_irony`, `indirect_criticism`,
`indirect_request_refusal`. A score of 0.5 or higher counts as a likely meaning.

## Data

| Source | Rows used | Provides |
|---|---|---|
| MUStARD (TV dialogue with context) | 690 | sarcasm / not sarcasm |
| SARC (Reddit parent comment + reply) | 2,000 sampled | sarcasm / not sarcasm |
| Hand-written examples | 216 (164 in `data/own_examples.csv`, 52 more added in the v2 notebook) | all four labels, with context-swap pairs |

Rows were split 70 / 15 / 15 into train, validation and test, grouped by target sentence.
MUStARD and SARC are not redistributed here; the notebooks show how they were obtained.

## Experiment 1: does context help? (v1 vs a no-context baseline)

Test set, 429 rows. Same settings, but the baseline sees only the target sentence.

| Label | No-context baseline | With context (v1) |
|---|---|---|
| literal | 0.641 | 0.697 |
| sarcasm_irony | 0.652 | 0.636 |
| indirect_criticism | 0.696 | 0.818 |
| indirect_request_refusal | 0.714 | 0.875 |
| macro F1 | 0.676 | 0.756 |

Context helped overall, but did not improve sarcasm detection on the Reddit and TV data.

## Experiment 2: fixing false alarms (v1 vs v2)

A stress test showed that v1 raised false alarms on ordinary sentences (it read plain answers as
hidden criticism or requests). v2 changes:

- 52 new hand-written examples: normal answers to the same kinds of questions, plus matched pairs
  where the same sentence changes meaning with context.
- Literal rows from MUStARD and SARC now count as "no criticism, no request" (v1 ignored them).
- Training augmentation: random lowercase, removed punctuation, occasional dropped word
  (to cope with speech-to-text slips).

Both models scored under the same rules on the 429-row test set (the two indirect labels are scored
on 234 rows, with 11 and 9 positives):

| Label | v1 | v2 |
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

v2 trades a small drop on `literal` and `sarcasm_irony` for far fewer false alarms.

## Voice friend

`voice/friend.py` runs on a normal laptop CPU (Windows):

1. Type a message, or press Enter on an empty line to speak (a beep marks when recording starts).
2. Whisper (`faster-whisper`, `base.en`) turns speech into text.
3. HiddenVoice v2 reads the last three things you said as context and finds the meaning.
4. The friend replies with a template chosen by the meaning. If the model is uncertain, it asks you
   to clarify instead of guessing.
5. Optional: set `SPEAK = True` to hear replies (Piper neural voice, with a Windows voice as backup).

```
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers sounddevice numpy scipy faster-whisper pyttsx3 piper-tts
python voice/friend.py
```

Spoken replies also need a Piper voice file (for example `en_US-amy-medium.onnx` and its `.json`)
placed in a `voices` folder next to `friend.py`. `voice/stress_test.py` re-runs the 24-sentence stress test.

## Known weak spots

- Sincere praise after good news ("Great, that's exactly what I was hoping for.") is still read as sarcasm.
- Simply agreeing to a request ("Sure, it's a bit warm in here.") is sometimes read as a hidden request.
- Typos and speech-to-text slips can still change the answer.
- Replies are templates, so they can feel repetitive.
- English only. It reads words, not tone of voice.
- The indirect labels rest on small hand-written data (11 and 9 test positives), so those scores are rough.
- Student project, not a tool for judging real people.

## Repository structure

```
hiddenvoice/
├── notebooks/
│   ├── 01_data_preparation.ipynb   # MUStARD, SARC sample, hand-written data, splits
│   └── 02_train_and_evaluate.ipynb # baseline, v1, v2, stress tests, fresh test, upload
├── voice/
│   ├── friend.py                   # voice/text friend
│   └── stress_test.py              # 24-sentence stress test
├── data/
│   └── own_examples.csv            # 164 hand-written examples with 4 labels
└── README.md
```

## Roadmap

- [x] Context-aware indirect meaning model with confidence and uncertainty
- [x] Baseline comparison and held-out test evaluation
- [x] v2 with fewer false alarms, stress tests and a fresh unseen test
- [x] Voice friend (speech in, meaning detection, reply)
- [ ] Desktop app interface
- [ ] More natural replies
- [ ] More hand-written data for the remaining weak spots

## References

- Castro et al., "Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper)", ACL 2019, arXiv:1906.01815 (MUStARD)
- Khodak, Saunshi, Vodrahalli, "A Large Self-Annotated Corpus for Sarcasm", LREC 2018, arXiv:1704.05579 (SARC)
- Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach", 2019, arXiv:1907.11692
