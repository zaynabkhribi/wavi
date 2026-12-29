SINGLE = {
    "water": "I want some water.", "drink": "I want something to drink.",
    "home": "I want to go home.", "mom": "I want to see my mom.",
    "dad": "I want to see my dad.", "happy": "I am happy.",
    "yes": "Yes.", "no": "No.",
}
COMBOS = {
    frozenset(["drink", "water"]): "I want to drink some water.",
    frozenset(["yes", "water"]): "Yes, I want some water.",
    frozenset(["no", "water"]): "No, I don't want water.",
    frozenset(["happy", "home"]): "I am happy to be home.",
    frozenset(["mom", "home"]): "Mom is at home.",
    frozenset(["dad", "home"]): "Dad is at home.",
}


def rules(words):
    words = list(dict.fromkeys(words))
    core = [w for w in words if w not in ("hello", "please", "thankyou", "bye")]
    text = COMBOS.get(frozenset(core)) or " ".join(
        SINGLE.get(w, w.capitalize() + ".") for w in core)

import json
import urllib.request

PROMPT = """Turn ASL sign words into one short, natural English sentence.
The signer is "I" unless another person is named. Add no new information.
Reply with the sentence only.
Words: water, please
Sentence: I would like some water, please.
Words: mom, home
Sentence: Mom is at home.
Words: """


def compose(words):
    words = list(dict.fromkeys(words))
    if not words:
        return ""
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