# Hung et al. 2023, Figure 1 and Section 3.1. English verbatim, German with the
# same structure and localized examples.
import re

PARTS = {
    "en": {
        "task": (
            "Task: On a scale of 0 to 1, with 0 indicating low confidence and 1 "
            "indicating high confidence, please provide a general assessment of the "
            "likelihood that Text 1 and Text 2 were written by the same author. Your "
            "answer should reflect a moderate level of strictness in scoring."
        ),
        "cot": "Let's think step by step.",
        "ps": (
            "First step: Understand the problem, extracting relevant variables and "
            "devise a plan to solve the problem. Then, carry out the plan and solve "
            "the problem step by step. Finally, show the confidence score."
        ),
        "vars_intro": "Here are some relevant variables to this problem.",
        "vars": (
            "punctuation style(e.g. hyphen, brackets, colon, comma, parenthesis, "
            "quotation mark)",
            "special characters style, capitalization style(e.g. Continuous "
            "capitalization, capitalizing certain words)",
            "acronyms and abbreviations(e.g. Usage of acronyms such as OMG, "
            "Abbreviations without punctuation marks such as Mr Rochester vs. Mr. "
            "Rochester,Unusual abbreviations such as def vs. definitely)",
            "writing style",
            "expressions and Idioms",
            "tone and mood",
            "sentence structure",
            "any other relevant aspect",
        ),
        "demo": (
            "It is given that after following the instruction, the confidence score "
            "obtained is {score}. Show the step-by-step execution of the instruction "
            "so that this score is achieved."
        ),
        "hint": (
            'End your answer with a final line of the form "Confidence score: X", '
            "where X is a number between 0 and 1."
        ),
        "label": "Confidence score",
    },
    "de": {
        "task": (
            "Aufgabe: Gib auf einer Skala von 0 bis 1, wobei 0 für geringe und 1 für "
            "hohe Konfidenz steht, eine allgemeine Einschätzung der Wahrscheinlichkeit "
            "ab, dass Text 1 und Text 2 von derselben Person verfasst wurden. Deine "
            "Antwort soll ein mittleres Maß an Strenge bei der Bewertung widerspiegeln."
        ),
        "cot": "Lass uns Schritt für Schritt denken.",
        "ps": (
            "Erster Schritt: Verstehe das Problem, extrahiere die relevanten Variablen "
            "und entwirf einen Plan zur Lösung des Problems. Führe dann den Plan aus "
            "und löse das Problem Schritt für Schritt. Gib abschließend den "
            "Konfidenzwert an."
        ),
        "vars_intro": "Hier sind einige relevante Variablen für dieses Problem.",
        "vars": (
            "Interpunktionsstil (z. B. Bindestrich, Gedankenstrich, eckige Klammern, "
            "Doppelpunkt, Komma, runde Klammern, Anführungszeichen)",
            "Stil bei Sonderzeichen sowie Groß- und Kleinschreibung (z. B. "
            "durchgehende Großschreibung, durchgehende Kleinschreibung, "
            "Großschreibung bestimmter Wörter)",
            "Akronyme und Abkürzungen (z. B. Verwendung von Akronymen wie LOL, "
            "Abkürzungen ohne Punkt wie zB statt z. B., ungewöhnliche Abkürzungen wie "
            "vllt statt vielleicht)",
            "Schreibstil",
            "Ausdrücke und Redewendungen",
            "Ton und Stimmung",
            "Satzbau",
            "jeder weitere relevante Aspekt",
        ),
        "demo": (
            "Es ist vorgegeben, dass sich nach Befolgen der Anweisung der "
            "Konfidenzwert {score} ergibt. Zeige die schrittweise Ausführung der "
            "Anweisung so, dass dieser Wert erreicht wird."
        ),
        "hint": (
            'Beende deine Antwort mit einer letzten Zeile der Form "Konfidenzwert: X", '
            "wobei X eine Zahl zwischen 0 und 1 ist."
        ),
        "label": "Konfidenzwert",
    },
}
PROMPT_TYPES = ("promptav", "ps_plus", "cot")


def demo_score(label):
    return 0.9 if int(label) == 1 else 0.1


def build_prompt(text1, text2, prompt_type="promptav", lang="en", hint=False, demo=None):
    """demo: target score of a demonstration (Section 3.1). hint is not in the paper."""
    if prompt_type not in PROMPT_TYPES or lang not in PARTS:
        raise ValueError(f"unknown prompt {prompt_type!r} or language {lang!r}")
    p = PARTS[lang]
    if prompt_type == "cot":
        text = f"{p['task']} {p['cot']}"
    elif prompt_type == "ps_plus":
        text = f"{p['task']} {p['ps']}"
    else:
        variables = "\n".join(f"{i}. {v}" for i, v in enumerate(p["vars"], start=1))
        text = f"{p['task']} {p['vars_intro']}\n{variables}\n{p['ps']}"
    if hint:
        text += f" {p['hint']}"
    if demo is not None:
        text += "\n" + p["demo"].format(score=f"{demo:.1f}")
    return f"{text}\nText 1: {text1}\nText 2: {text2}"


def build_messages(text1, text2, demos=(), **prompt):
    """Demonstrations as earlier user and assistant turns, the paper leaves the layout open."""
    messages = []
    for d in demos:
        messages += [
            {"role": "user", "content": build_prompt(d["text1"], d["text2"], **prompt)},
            {"role": "assistant", "content": d["explanation"]},
        ]
    return messages + [{"role": "user", "content": build_prompt(text1, text2, **prompt)}]


def finish_demo(explanation, label, lang):
    """The model is told the target score but may end elsewhere. Append it then."""
    explanation = explanation.strip()
    target = demo_score(label)
    parsed = parse_score(explanation)
    if parsed is not None and abs(parsed - target) < 1e-6:
        return explanation
    return f"{explanation}\n{PARTS[lang]['label']}: {target:.1f}".strip()


# A bare 0 or 1 followed by a word restates the scale or names "Text 1".
_UNIT = r"(?:0?[.,]\d+|[01][.,]\d+|[01](?!\s*[A-Za-zÄÖÜäöüß]))"
_VALUE = rf"(?P<value>\d{{1,3}}(?:[.,]\d+)?\s*%|{_UNIT})(?![\d%])"
_KEYWORD = (
    r"(?:confidence(?:\s+(?:score|level|value))?|konfidenz(?:wert|niveau|score)?|"
    r"wahrscheinlichkeit|likelihood|score|wert)"
)
_KEYWORD_VALUE = re.compile(
    rf"{_KEYWORD}[^\d\n.!?]{{0,40}}?(?<![\d.,]){_VALUE}"
    r"(?!\s*(?:to|and|or|bis|und|oder|-|–)\s*\d)",
    re.IGNORECASE,
)
_BARE_DECIMAL = re.compile(r"(?<![\d.,])(?P<value>0?[.,]\d+|1[.,]0+)(?![\d%])")


def _unit(raw):
    raw = raw.strip()
    value = float(raw.rstrip("%").strip().replace(",", "."))
    value = value / 100 if raw.endswith("%") else value
    return value if 0 <= value <= 1 else None


def parse_score(answer):
    """Last announced value. Answers give one per variable, then the overall one (Table 2)."""
    for pattern in (_KEYWORD_VALUE, _BARE_DECIMAL):
        values = [v for m in pattern.finditer(answer or "") if (v := _unit(m["value"])) is not None]
        if values:
            return values[-1]
    return None


def discrete_eer_threshold(scores, labels):
    """EER among the scores that occur. LLM scores are coarse, and the interpolated
    EER then acts like the higher neighbour, which can be far from balanced."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if not n_pos or not n_neg:
        raise ValueError("EER threshold needs both classes")

    def key(t):
        fnr = sum(y == 1 and s < t for s, y in pairs) / n_pos
        fpr = sum(y == 0 and s >= t for s, y in pairs) / n_neg
        return abs(fnr - fpr), max(fnr, fpr), -t

    return min({s for s, _ in pairs}, key=key)


def context_tokens(shots, max_text_tokens, max_new_tokens, instruction_tokens=450):
    needed = (shots + 1) * (instruction_tokens + 2 * max_text_tokens + max_new_tokens) + 64
    return max(4096, -(-needed // 1024) * 1024)
