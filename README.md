# HiddenVoice

**Can AI discover what people cannot express directly?**

HiddenVoice is a context-aware NLP model that reads a short conversation plus a target
sentence and estimates what the speaker really means: genuine, sarcastic, indirectly
critical, or an indirect request or refusal. It returns a confidence score for every
meaning and says when it is **uncertain**.

Author: Chamodya Shakunthala

## Example: same sentence, different context

| Context | Sentence | Model output |
|---|---|---|
| "I've been looking for a good laptop for university. This one has everything I need." | "That's exactly what I needed." | literal 0.80 |
| "My laptop crashed again. I lost all my work. And now you've sent me another broken file." | "That's exactly what I needed." | indirect_criticism 0.74, sarcasm_irony 0.69 |
| (no context) | "That's exactly what I needed." | UNCERTAIN: criticism 0.49, sarcasm 0.44, literal 0.43 |

The sentence `"That's exactly what I needed."` was never in the training data.

## Labels

Each input gets four independent scores (multi-label, sigmoid):

| Label | Meaning |
|---|---|
| `literal` | Means what it says |
| `sarcasm_irony` | Says the opposite of what it means |
| `indirect_criticism` | Dissatisfaction expressed indirectly |
| `indirect_request_refusal` | A request or refusal that is not stated directly |

A score of 0.5 or higher counts as a likely meaning. If no label reaches 0.5, the result is reported as UNCERTAIN.

## Use the model

The trained model is on Hugging Face: https://huggingface.co/chamodyashakunthala/hiddenvoice

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "chamodyashakunthala/hiddenvoice"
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

## How it works

- Base model: `roberta-base`, fine-tuned with a 4-label classification head.
- Input: `<s> context </s></s> target </s>` (context and target read together, max 128 tokens).
- Training: 4 epochs, learning rate 2e-5, batch size 16. The best epoch was chosen on a validation set.
- Hand-written examples are repeated 3 times in training because there are few of them.
- MUStARD and SARC only provide sarcasm labels, so the criticism and request/refusal labels are masked out of the loss for those rows. Only the hand-written examples teach those two labels.
- A baseline with the same settings but **no context** (target sentence only) is used for comparison.

## Data

| Source | Rows used | Provides |
|---|---|---|
| MUStARD (TV dialogue with context) | 690 | sarcasm / not sarcasm |
| SARC (Reddit parent comment + reply) | 2,000 sampled | sarcasm / not sarcasm |
| Hand-written examples (this repo, `data/own_examples.csv`) | 164 | all four labels, including context-swap pairs |

Rows were split 70 / 15 / 15 into train, validation and test, grouped by target sentence so that
context-swap pairs never appear in two sets. MUStARD and SARC are not redistributed here; the
data preparation notebook shows how they were obtained.

## Results (test set, 429 rows)

| Label | No-context baseline | HiddenVoice (with context) | Positives in test |
|---|---|---|---|
| literal | 0.641 | 0.697 | 215 |
| sarcasm_irony | 0.652 | 0.636 | 201 |
| indirect_criticism | 0.696 | 0.818 | 11 |
| indirect_request_refusal | 0.714 | 0.875 | 9 |
| **macro F1** | 0.676 | **0.756** | |

On the 25 hand-written test rows alone, macro F1 was 0.713 (baseline) and 0.859 (with context).

## Limitations

- English text only. The model reads words, not tone of voice.
- Context clearly helped the `literal` label and the two indirect labels, but **did not improve sarcasm detection** on the Reddit and TV data.
- The two indirect labels are trained and tested on small hand-written sets (11 and 9 test positives), so those scores are rough indications, not precise measurements.
- The hand-written data was written by one person and does not cover all styles of speech.
- This is a student project and should not be used to judge real people.

## Repository structure

```
hiddenvoice/
├── notebooks/
│   ├── 01_data_preparation.ipynb   # MUStARD, SARC sample, hand-written data, splits
│   └── 02_train_and_evaluate.ipynb # baseline, context model, test results, demo, upload
├── data/
│   └── own_examples.csv            # 164 hand-written examples with 4 labels
└── README.md
```

## Reproduce

1. Run `01_data_preparation.ipynb` (Google Colab, CPU is enough) to build `train.csv`, `val.csv` and `test.csv`.
2. Upload those files to Kaggle and run `02_train_and_evaluate.ipynb` on a GPU (T4).

## Roadmap

- [x] Context-aware indirect meaning model with confidence and uncertainty
- [x] Baseline comparison and held-out test evaluation
- [x] Model published on Hugging Face
- [ ] Voice demo: speech to text, meaning detection, reply writer, text to speech
- [ ] More hand-written data and more demo scenarios

## References

- Castro et al., "Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper)", ACL 2019, arXiv:1906.01815 (MUStARD)
- Khodak, Saunshi, Vodrahalli, "A Large Self-Annotated Corpus for Sarcasm", LREC 2018, arXiv:1704.05579 (SARC)
- Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach", 2019, arXiv:1907.11692
