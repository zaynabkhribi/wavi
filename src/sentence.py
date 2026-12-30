import json
import urllib.request

SINGLE = {
    "water": "I want some water.", "drink": "I want something to drink.",
    "food": "I want food.", "hungry": "I'm hungry.", "milk": "I want some milk.",
    "apple": "I want an apple.", "home": "I want to go home.",
    "sleep": "I want to sleep.", "mom": "I want to see my mom.",
    "dad": "I want to see my dad.", "happy": "I'm happy.", "sad": "I'm sad.",
    "yes": "Yes.", "no": "No.",
}
COMBOS = {
    frozenset(["hungry", "food"]): "I'm hungry, I want food.",
    frozenset(["drink", "water"]): "I want to drink some water.",
    frozenset(["drink", "milk"]): "I want to drink some milk.",
    frozenset(["yes", "water"]): "Yes, I want some water.",
    frozenset(["no", "water"]): "No, I don't want water.",
}
EXTRAS = ("hello", "please", "thankyou", "bye")

PROMPT = """Turn ASL sign words into short, natural English.
The signer is "I" unless another person is named. Add no new information.
Reply with the sentence only.
Words: hungry, food, please
Sentence: I'm hungry, I want food, please.
Words: mom, home
Sentence: Mom is at home.
Words: """


def rules(words):
    core = [w for w in words if w not in EXTRAS]
    text = COMBOS.get(frozenset(core)) or " ".join(
        SINGLE.get(w, w.capitalize() + ".") for w in core)
    if "please" in words:
        text = text.rstrip(".") + ", please." if text else "Please."
    if "hello" in words:
        text = "Hello! " + text
    if "thankyou" in words:
        text += " Thank you."
    if "bye" in words:
        text += " Goodbye!"
    return text.strip()


def compose(words):
    words = list(dict.fromkeys(words))
    if not words:
        return ""
    core = [w for w in words if w not in EXTRAS]
    if len(core) <= 1 or frozenset(core) in COMBOS:
        return rules(words)
    body = json.dumps({
        "model": "gemma3:4b",
        "prompt": PROMPT + ", ".join(words) + "\nSentence:",
        "stream": False,
        "options": {"temperature": 0, "num_predict": 40},
    }).encode()
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            text = json.loads(r.read())["response"].strip().split("\n")[0]
        if text:
            return text.strip('" ')
    except Exception as e:
        print("Ollama unavailable:", e, flush=True)
    return rules(words)