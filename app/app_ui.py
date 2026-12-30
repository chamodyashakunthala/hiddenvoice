import os
os.environ["HF_HUB_OFFLINE"] = "1"
import random
import re
import threading

import webview

BASE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(BASE, "ui", "index.html")

MODEL_NAME = "chamodyashakunthala/hiddenvoice-v2"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
THR = 0.5
MAX_LEN = 128
NEG = {"sadness", "anger", "fear", "disgust"}
EMO_EMOJI = {"joy": "😄", "sadness": "😢", "anger": "😠", "fear": "😨",
             "disgust": "🤢", "surprise": "😲", "neutral": "🙂"}
EMO_WORD = {"joy": "joyful", "sadness": "sad", "anger": "angry", "fear": "worried",
            "disgust": "unpleasant", "surprise": "surprised", "neutral": "calm"}
KEY_OF = {"literal": "literal", "sarcasm_irony": "sarcasm",
          "indirect_criticism": "criticism", "indirect_request_refusal": "request"}
MEANING = {
    "literal": {"title": "Genuine (means what it says)", "color": "#3b82f6", "emoji": "👍",
                "text": "You might actually mean this just as you said it."},
    "sarcasm": {"title": "Sarcasm", "color": "#ec4899", "emoji": "😏",
                "text": "A sarcastic remark about the situation."},
    "criticism": {"title": "Frustration / Indirect Criticism", "color": "#ff4d8d", "emoji": "😕",
                  "text": "Something may be bothering you without being said directly."},
    "request": {"title": "Hidden Request or Refusal", "color": "#22d3ee", "emoji": "🙏",
                "text": "A hint at something you'd like, or a polite no."},
}
BD_NAME = {"literal": "Genuine / literal", "sarcasm": "Sarcasm",
           "criticism": "Frustration / Indirect Criticism", "request": "Hidden Request / Refusal"}

REPLY = {
    "sarcasm_criticism": [
        "When you say \"{q}\", I wonder if that's really how you feel. It might be that you're frustrated. Do you want to tell me what happened?",
        "I might be reading this wrong, but \"{q}\" sounds like it could mean the opposite. Did something go wrong?",
        "Hmm, \"{q}\" could be a way of saying you've had enough. What's been going on?",
    ],
    "sarcasm": [
        "I may be wrong, but \"{q}\" sounds a little sarcastic. What's really on your mind?",
        "That might be a joke, or a sigh. How do you actually feel about it?",
    ],
    "criticism": [
        "It sounds like something may not be right, even if it wasn't said out loud. Is that fair? What would have made it better?",
        "I could be misreading this, but it seems something is bothering you. Do you want to talk about it?",
        "That sounds like it didn't go the way you hoped. What would you change?",
    ],
    "request": [
        "I could be wrong, but it sounds like you might be hinting at something. Is there something you'd like from me, or are you saying no?",
        "Is \"{q}\" a polite way of asking for something, or of saying no? Tell me straight, I don't mind.",
    ],
    "uncertain": [
        "I'm not sure how you mean \"{q}\". Were you being serious, or is there something behind it?",
        "I can't quite tell what you mean by \"{q}\". Can you tell me a bit more?",
    ],
    "joy": [
        "That's lovely to hear! What was the best part?",
        "Wonderful, I'm happy for you. How did it go?",
        "Aww, that sounds great! Tell me more.",
    ],
    "sadness": [
        "I'm sorry, that sounds hard. Do you want to tell me more about what happened?",
        "That sounds really tough. I'm here. What's weighing on you most?",
        "Oh no, I'm sorry you're dealing with that. What can I do to help?",
    ],
    "anger": [
        "That sounds really frustrating. What happened?",
        "I can see why that would be annoying. What do you wish had gone differently?",
        "Ugh, that doesn't sound fair. Want to tell me more?",
    ],
    "fear": [
        "That sounds worrying. What's on your mind the most?",
        "That sounds scary. Do you want to talk it through?",
    ],
    "disgust": [
        "Yikes, that sounds unpleasant. What happened?",
        "Ew, that doesn't sound nice. Tell me more.",
    ],
    "surprise": [
        "Wow, I didn't expect that! Tell me more.",
        "Whoa, really? What happened?",
    ],
    "neutral": [
        "Okay, I see. Tell me more.",
        "Thanks for telling me. What happened next?",
        "Got it. How are you feeling about it?",
    ],
}
CLOSERS = ["If you'd like, we can think about what to do next.",
           "Would it help to work out a next step together?"]


def snippet(text, n=9):
    words = re.sub(r"\s+", " ", text.strip()).split(" ")
    s = " ".join(words[:n]).strip(" .!?,;:\"'")
    return s + ("..." if len(words) > n else "")


def pick(options, last):
    fresh = [o for o in options if o != last] or options
    return random.choice(fresh)


class Engine:
    def __init__(self):
        self.ready = False
        self.error = None

    def _get(self, cls, name):
        try:
            return cls.from_pretrained(name, local_files_only=True)
        except Exception:
            return cls.from_pretrained(name)

    def load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = self._get(AutoTokenizer, MODEL_NAME)
        self.model = self._get(AutoModelForSequenceClassification, MODEL_NAME).eval()
        self.labels = [self.model.config.id2label[i] for i in range(4)]
        self.etok = self._get(AutoTokenizer, EMOTION_MODEL)
        self.emodel = self._get(AutoModelForSequenceClassification, EMOTION_MODEL).eval()
        self.ready = True

    def understand(self, history, text):
        context = " ".join(history[-2:])
        if context:
            enc = self.tok(context, text, return_tensors="pt", truncation="only_first", max_length=MAX_LEN)
        else:
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        with self.torch.no_grad():
            return self.torch.sigmoid(self.model(**enc).logits)[0].numpy()

    def emotion(self, text):
        enc = self.etok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.emodel(**enc).logits, dim=-1)[0].numpy()
        i = int(probs.argmax())
        return self.emodel.config.id2label[i], float(probs[i])


def analyze(engine, history, text, last_plain):
    p = engine.understand(history, text)
    emo, emo_p = engine.emotion(text)
    no_context = len(history) == 0
    sc = {KEY_OF[l]: float(s) for l, s in zip(engine.labels, p)}

    found = set()
    for k, s in sc.items():
        thr = 0.8 if (no_context and k in ("sarcasm", "criticism")) else THR
        if s >= thr:
            found.add(k)
    strong_neg = emo in NEG and emo_p >= 0.6
    if "sarcasm" in found and strong_neg:      # sarcasm needs a positive-looking sentence
        found.discard("sarcasm")
        if not found:
            found = {"literal"}

    if {"sarcasm", "criticism"} <= found:
        kind = "sarcasm_criticism"
    elif "sarcasm" in found:
        kind = "sarcasm"
    elif "request" in found:
        kind = "request"
    elif "criticism" in found:
        kind = "criticism"
    elif "literal" in found:
        kind = "literal"
    elif emo != "neutral" and emo_p >= 0.6:
        kind = "literal"
    else:
        kind = "uncertain"

    total = sum(sc.values()) or 1.0
    share = {k: int(round(100 * v / total)) for k, v in sc.items()}
    order = sorted(sc, key=lambda k: -sc[k])
    main = {"sarcasm_criticism": {"sarcasm", "criticism"}, "sarcasm": {"sarcasm"},
            "criticism": {"criticism"}, "request": {"request"}, "literal": {"literal"},
            "uncertain": set()}[kind]
    others = [k for k in order if k not in main][:2]

    if kind == "sarcasm_criticism":
        likely = {"emoji": "🎭", "title": "Sarcasm / Frustration",
                  "text": "You may be frustrated and saying the opposite of what you feel."}
    elif kind == "sarcasm":
        likely = {"emoji": "😏", "title": "Sarcasm",
                  "text": "You may be saying the opposite of what you actually mean."}
    elif kind == "criticism":
        likely = {"emoji": EMO_EMOJI[emo] if strong_neg else "😕", "title": "Frustration / Indirect Criticism",
                  "text": "You may feel something wasn't right, without saying it directly."}
    elif kind == "request":
        likely = {"emoji": "🙏", "title": "Hidden Request or Refusal",
                  "text": "You might be hinting at something you'd like, or politely saying no."}
    elif kind == "literal":
        likely = {"emoji": EMO_EMOJI[emo], "title": "Genuine (means what it says)",
                  "text": f"The words sound {EMO_WORD[emo]}, and you may simply mean them as they are."}
    else:
        likely = {"emoji": "🤔", "title": "Not sure yet",
                  "text": "I can't tell how you mean this. A little more context would help."}

    if kind == "sarcasm_criticism":
        conf = (sc["sarcasm"] + sc["criticism"]) / 2 * 100
    elif kind in ("sarcasm", "criticism", "request"):
        conf = sc[kind] * 100
    elif kind == "literal":
        conf = sc["literal"] * 100 if "literal" in found else emo_p * 80
    else:
        conf = min(max(sc.values()) * 100, 54)
    conf = int(round(conf))
    if conf >= 80:
        clabel, ccolor = "High Confidence", "#22d3a0"
        ctext = "The model is fairly sure about this reading, based on your words and the earlier messages."
    elif conf >= 55:
        clabel, ccolor = "Moderate Confidence", "#fbbf24"
        ctext = "The model leans this way, but other readings are possible."
    else:
        clabel, ccolor = "Low Confidence", "#f87171"
        ctext = "I'm not sure. Please treat this as a guess and tell me if I'm wrong."
    if no_context and conf < 80:
        ctext += " There are no earlier messages yet, so I have less to go on."

    ins = []
    if kind in ("sarcasm", "sarcasm_criticism"):
        ins.append("Detected a possible sarcastic tone")
    if kind in ("criticism", "sarcasm_criticism"):
        ins.append("Detected an indirect criticism tone")
    if kind == "request":
        ins.append("Detected a possible hidden request or refusal")
    if kind == "literal":
        ins.append("The wording looks genuine and straightforward")
    if kind == "uncertain":
        ins.append("No clear hidden meaning found")
    ins.append(f"The words themselves sound {EMO_WORD[emo]} ({int(round(emo_p * 100))}%)")
    ins.append("Read together with your earlier messages" if history
               else "No earlier messages, so there is less context to go on")
    if kind != "uncertain" and others and share[others[0]] >= 25:
        ins.append("Multiple meanings are plausible")
    ins = ins[:4]

    q = snippet(text)
    key = kind
    if kind == "criticism":
        key = emo if strong_neg else "criticism"
    elif kind == "literal":
        key = emo
    elif kind == "sarcasm_criticism" and strong_neg:
        key = "sarcasm_criticism"
    opts = [o.format(q=q) for o in REPLY[key]]
    plain = pick(opts, last_plain)
    if len(history) >= 2 and (kind in ("criticism", "sarcasm_criticism") or strong_neg) and random.random() < 0.5:
        plain += " " + random.choice(CLOSERS)
    face = {"sarcasm_criticism": "😔", "sarcasm": "🤨", "request": "🤔", "uncertain": "🤔"}.get(
        kind, (EMO_EMOJI[emo] if (kind == "literal" or strong_neg) else "😕"))

    if kind == "uncertain":
        intro = "I'm not sure how to read this one. Here is what I can see:"
    elif history:
        intro = "I understand. Based on the context, this might be:"
    else:
        intro = "Based on this message alone, this might be:"
    n = min(len(history), 2)
    note = (f"This interpretation uses your last {n} message{'s' if n != 1 else ''}, and it may be wrong." if history
            else "This interpretation uses this message only, so it may be less reliable.")

    return {
        "kind": kind,
        "showCard": kind != "literal",
        "intro": intro,
        "likely": likely,
        "others": [{"emoji": MEANING[k]["emoji"], "color": MEANING[k]["color"], "title": MEANING[k]["title"],
                    "text": MEANING[k]["text"], "pct": share[k]} for k in others],
        "note": note,
        "confidence": conf, "confidenceLabel": clabel, "confidenceText": ctext, "confColor": ccolor,
        "breakdown": [{"label": BD_NAME[k], "pct": share[k], "color": MEANING[k]["color"]} for k in order[:3]],
        "insights": ins,
        "context": ["You: " + t for t in history[-2:]],
        "details": [
            ["Genuine / literal", f"{sc['literal']:.2f}"],
            ["Sarcasm", f"{sc['sarcasm']:.2f}"],
            ["Indirect criticism", f"{sc['criticism']:.2f}"],
            ["Hidden request / refusal", f"{sc['request']:.2f}"],
            ["Feeling in the words", f"{EMO_WORD[emo].capitalize()} {int(round(emo_p * 100))}%"],
            ["Rule", "0.50 counts (0.80 for sarcasm or criticism with no earlier message)"],
            ["Models", "HiddenVoice v2 + emotion DistilRoBERTa"],
        ],
        "reply": plain + " " + face,
        "plain": plain,
        "extra": {"kind": kind, "emo": emo, "emo_p": emo_p, "sc": sc, "no_context": no_context,
                  "n_context": n, "share": share, "order": order, "q": q},
    }


EXPLAIN = {
    "sarcasm_criticism": "The words sound {emo}, but they come right after something frustrating. When a positive-sounding sentence follows bad news, it often means the opposite, and that mismatch is my main clue.",
    "sarcasm": "The words and the situation don't quite match, which is often how sarcasm works.",
    "criticism": "The sentence points at something going wrong without saying you're upset directly. People often complain this way.",
    "request": "Short statements that give a reason, like being busy, having plans or being tired, are often a polite way of saying no, or of hinting at a request.",
    "literal": "Nothing in your wording or earlier messages points to a hidden meaning, so I read it as meant.",
    "uncertain": "My scores for every meaning stayed below the line I use to decide, so I don't want to guess. The same words can mean very different things depending on the situation.",
}
CHOSEN = {
    "literal": ["Got it, thanks for telling me. You meant it just as you said it. What happened next?",
                "Okay, I'll take it at face value. Tell me more about it."],
    "sarcasm": ["Thanks for clarifying. I wondered if \"{q}\" was sarcastic. What's really bothering you?",
                "Got it, so it was sarcasm. What would you have liked to happen instead?"],
    "criticism": ["Thanks for telling me, so something wasn't right. What would have made it better?",
                  "Understood, that was a complaint. What would you like to change?"],
    "request": ["Thanks, so there was something behind it. What would you like from me?",
                "Got it. What would help you most right now?"],
}


class Api:
    def __init__(self):
        self._engine = Engine()
        self._history = []
        self._last = ""
        self._lastres = None
        self._asr = None
        self._lock = threading.Lock()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self._engine.load()
        except Exception as e:
            self._engine.error = str(e)
        try:
            from faster_whisper import WhisperModel
            self._asr = WhisperModel("base.en", device="cpu", compute_type="int8")
        except Exception:
            self._asr = None

    def status(self):
        return {"ready": self._engine.ready, "error": self._engine.error}

    def analyze(self, text):
        try:
            with self._lock:
                result = analyze(self._engine, self._history, text, self._last)
                self._history.append(text)
                self._last = result["plain"]
                self._lastres = result
            return result
        except Exception as e:
            return {"error": str(e)}

    def explain(self):
        r = self._lastres
        if not r:
            return "Send me a message first, and then I can explain how I read it."
        ex = r["extra"]
        sc = ex["sc"]
        parts = [EXPLAIN[ex["kind"]].format(emo=EMO_WORD[ex["emo"]])]
        parts.append(f"My scores for that message: genuine {sc['literal']:.2f}, sarcasm {sc['sarcasm']:.2f}, "
                     f"criticism {sc['criticism']:.2f}, hidden request {sc['request']:.2f}. "
                     "I count a meaning at 0.50" +
                     (" (0.80 for sarcasm or criticism when there are no earlier messages)." if ex["no_context"] else "."))
        parts.append(f"I used your last {ex['n_context']} message(s) as context." if ex["n_context"]
                     else "I had no earlier messages to use.")
        parts.append(f"The words themselves sound {EMO_WORD[ex['emo']]} ({int(round(ex['emo_p'] * 100))}%).")
        parts.append("These are patterns I learned from examples, not mind-reading, so I could be wrong. Tell me if I am.")
        return " ".join(parts)

    def alternatives(self):
        r = self._lastres
        if not r:
            return {"error": "Send me a message first, and then I can show other readings."}
        ex = r["extra"]
        options = [{"key": k, "title": MEANING[k]["title"], "pct": ex["share"][k]} for k in ex["order"]]
        return {"intro": "Here are the ways I could read it. Which one feels closest to what you meant?",
                "options": options}

    def choose(self, key):
        r = self._lastres
        if not r or key not in CHOSEN:
            return "Thanks for telling me. Please tell me more."
        return random.choice(CHOSEN[key]).format(q=r["extra"]["q"])

    def change_topic(self):
        self._history = []
        self._last = ""
        self._lastres = None
        return "Sure, let's start a new topic. What's on your mind now?"

    def listen(self):
        try:
            import time
            import sounddevice as sd
            import winsound
            if self._asr is None:
                from faster_whisper import WhisperModel
                self._asr = WhisperModel("base.en", device="cpu", compute_type="int8")
            audio = sd.rec(int(7 * 16000), samplerate=16000, channels=1, dtype="float32")
            time.sleep(0.4)
            winsound.Beep(880, 150)
            sd.wait()
            segs, _ = self._asr.transcribe(audio.flatten(), language="en", beam_size=1, vad_filter=True)
            return {"text": " ".join(s.text.strip() for s in segs).strip()}
        except Exception as e:
            return {"error": str(e)}

    def reset(self):
        self._history = []
        self._last = ""
        self._lastres = None
        return True


if __name__ == "__main__":
    webview.create_window("HiddenVoice", INDEX, js_api=Api(), width=1400, height=820,
                          min_size=(1100, 700), background_color="#070618")
    webview.start()