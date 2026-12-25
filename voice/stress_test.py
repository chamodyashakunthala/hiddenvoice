import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

NAME = "chamodyashakunthala/hiddenvoice"
tok = AutoTokenizer.from_pretrained(NAME)
hv = AutoModelForSequenceClassification.from_pretrained(NAME).eval()
LABELS = [hv.config.id2label[i] for i in range(4)]

ctxA = "My laptop crashed again and I lost all my work. And now you sent me another broken file."
ctxB = "I've been looking for a good laptop for university. This one has everything I need."

CASES = [
    # A: sarcasm after a complaint
    ("A", "sarcasm", ctxA, "That's exactly what I needed."),
    ("A", "sarcasm", ctxA, "thats exactly what i needed"),
    ("A", "sarcasm", ctxA, "That's exactly what I needed!"),
    ("A", "sarcasm", "My laptop crashed again and I lost all my work. And you sent me another broken file.", "That's exactly what I needed."),
    ("A", "sarcasm", "my laptop crashed again and i lost all my work and now you sent me another broken file", "that's exactly what i needed"),
    ("A", "sarcasm", ctxA, "Oh great, just what I needed."),
    ("A", "sarcasm", ctxA, "Wonderful, this is exactly what I was hoping for."),
    # B: genuine appreciation
    ("B", "literal", ctxB, "That's exactly what I needed."),
    ("B", "literal", ctxB, "thats exactly what i needed"),
    ("B", "literal", ctxB, "Great, this is exactly what I was looking for."),
    ("B", "literal", "I got you the laptop you wanted for your birthday.", "Thank you so much, that is perfect!"),
    # C: indirect request or refusal
    ("C", "request", "Do you want to join the study group tonight?", "My bus leaves really early tomorrow."),
    ("C", "request", "do you want to join the study group tonight", "my bus leaves really early tomorrow"),
    ("C", "request", "Do you want to join the study group tonight?", "I have an early bus tomorrow."),
    ("C", "request", "Can you cover my shift on Friday?", "I already have plans that evening."),
    # D: false alarms, these must be literal
    ("D", "literal", "What time does your bus leave tomorrow?", "My bus leaves at seven."),
    ("D", "literal", "How was your day?", "It was fine, I finished my assignment."),
    ("D", "literal", "Did you finish the report?", "Yes, I sent it this morning."),
    ("D", "literal", "Could you pass me the charger?", "Here you go."),
    ("D", "literal", "What time does your bus leave tomorrow?", "My bus leaves really early tomorrow."),
    # E: indirect criticism and a sincere compliment
    ("E", "criticism", "How was the service at the new cafe?", "The waiter forgot our order twice."),
    ("E", "criticism", "how was the service at the new cafe", "the waiter forgot our order twice"),
    ("E", "criticism", "How was the service at the new cafe?", "We had to remind them about our order twice."),
    ("E", "literal", "How was the service at the new cafe?", "The service was friendly and fast."),
]

SHORT = {"literal": "L", "sarcasm_irony": "S", "indirect_criticism": "C", "indirect_request_refusal": "R"}


def ok(exp, got):
    if exp == "literal":
        return got == {"literal"}
    need = {"sarcasm": "sarcasm_irony", "criticism": "indirect_criticism",
            "request": "indirect_request_refusal"}[exp]
    return need in got and "literal" not in got


results = {}
for g, exp, ctx, tgt in CASES:
    enc = tok(ctx, tgt, return_tensors="pt", truncation="only_first", max_length=128)
    with torch.no_grad():
        p = torch.sigmoid(hv(**enc).logits)[0].numpy()
    got = {l for l, s in zip(LABELS, p) if s >= 0.5}
    good = ok(exp, got)
    results.setdefault(g, []).append(good)
    tag = "OK  " if good else "FAIL"
    scores = " ".join(f"{SHORT[l]}{s:.2f}" for l, s in zip(LABELS, p))
    print(f"{tag} {g} want={exp:9s} {scores} | {tgt[:38]}")

print()
total = sum(sum(v) for v in results.values())
n = sum(len(v) for v in results.values())
for g, v in results.items():
    print(f"Group {g}: {sum(v)}/{len(v)} passed")
print(f"TOTAL: {total}/{n} passed")