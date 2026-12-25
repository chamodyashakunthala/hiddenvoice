import random
import pyttsx3
import winsound
import os
import subprocess
import sys
from scipy.io import wavfile
import time
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SR = 16000
SECONDS = 7
MAX_LEN = 128
THR = 0.5

REPLIES = {
    "sarcasm_criticism": [
        "Ugh, that sounds really frustrating. I'm sorry, that's the opposite of what you needed. What can I do to fix it?",
        "Oh no, I can tell that really got to you. Sorry about that. Want me to help sort it out?",
        "Yeah, that doesn't sound great at all. I'm sorry. Tell me what went wrong and we'll fix it.",
    ],
    "sarcasm": [
        "Ha, I'm guessing that wasn't actually good news. What really happened?",
        "That sounded a little sarcastic. Tell me what's really going on.",
    ],
    "criticism": [
        "I hear you. It sounds like something really bothered you. Do you want to talk about it?",
        "Sounds like that wasn't great. What would have made it better?",
    ],
    "request_refusal": [
        "I get the feeling there's something behind that. Are you asking me for something, or politely saying no?",
        "Hmm, are you hinting at something there? Tell me straight, I don't mind.",
    ],
    "literal": [
        "Okay, got it. Tell me more.",
        "I see. Thanks for telling me. What happened next?",
        "Right. How are you feeling about it?",
    ],
    "uncertain": [
        "Hmm, I'm not sure how you mean that. Were you being serious, or a little sarcastic?",
        "I can't quite tell what you mean. Can you say a bit more?",
    ],
}


def make_reply(found):
    s = set(found)
    if not s:
        key = "uncertain"
    elif "sarcasm_irony" in s and "indirect_criticism" in s:
        key = "sarcasm_criticism"
    elif "sarcasm_irony" in s:
        key = "sarcasm"
    elif "indirect_request_refusal" in s:
        key = "request_refusal"
    elif "indirect_criticism" in s:
        key = "criticism"
    else:
        key = "literal"
    return random.choice(REPLIES[key])


print("Loading models...")
asr = WhisperModel("base.en", device="cpu", compute_type="int8")
NAME = "chamodyashakunthala/hiddenvoice-v2"
tok = AutoTokenizer.from_pretrained(NAME)
hv = AutoModelForSequenceClassification.from_pretrained(NAME).eval()
labels = [hv.config.id2label[i] for i in range(4)]


def listen():
    print(f"  Speak AFTER the beep ({SECONDS} seconds)...")
    audio = sd.rec(int(SECONDS * SR), samplerate=SR, channels=1, dtype="float32")
    time.sleep(0.4)
    winsound.Beep(880, 150)
    sd.wait()
    segs, _ = asr.transcribe(audio.flatten(), language="en", beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segs).strip()


def understand(history, text):
    context = " ".join(history[-3:])
    if context:
        enc = tok(context, text, return_tensors="pt", truncation="only_first", max_length=MAX_LEN)
    else:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        return torch.sigmoid(hv(**enc).logits)[0].numpy()

def speak_windows(text):
    engine = pyttsx3.init()
    for v in engine.getProperty("voices"):
        if "zira" in v.name.lower():
            engine.setProperty("voice", v.id)
    engine.setProperty("rate", 170)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

BASE = os.path.dirname(os.path.abspath(__file__))
VOICE = os.path.join(BASE, "voices", "en_US-amy-medium.onnx")
OUT = os.path.join(BASE, "reply.wav")


def speak(text):
    try:
        subprocess.run(
            [sys.executable, "-m", "piper", "--model", VOICE, "--output_file", OUT],
            input=text.encode("utf-8"), check=True, capture_output=True)
        winsound.PlaySound(OUT, winsound.SND_FILENAME)
    except Exception as e:
        print("  (natural voice failed, using the Windows voice):", e)
        speak_windows(text) 

SPEAK = False

history = []
print("Type a message and press Enter. (Press Enter on an empty line to speak.) r = reset, q = quit.")
while True:
    raw = input("\n> ").strip()
    if raw.lower() == "q":
        break
    if raw.lower() == "r":
        history = []
        print("  (conversation reset)")
        continue
    text = listen() if raw == "" else raw
    if not text:
        print("  (I heard nothing, try again)")
        continue
    print("  You said:", text)
    p = understand(history, text)
    scores = ", ".join(f"{n} {s:.2f}" for n, s in sorted(zip(labels, p), key=lambda x: -x[1]))
    found = [n for n, s in zip(labels, p) if s >= THR]
    print("  Scores:", scores)
    print("  Meaning:", ", ".join(found) if found else "UNCERTAIN")
    reply = make_reply(found)
    print("  FRIEND:", reply)
    if SPEAK:
        speak(reply)
    history.append(text)