import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from methods.meta.score_method import eer_threshold
from methods.promptav.engines import ApiEngine, ApiError
from methods.promptav.promptav_method import PromptAV
from methods.promptav.prompts import (
    build_messages,
    build_prompt,
    context_tokens,
    discrete_eer_threshold,
    finish_demo,
    parse_score,
)

# Figure 1 (c) of the paper.
PAPER = (
    "Task: On a scale of 0 to 1, with 0 indicating low confidence and 1 "
    "indicating high confidence, please provide a general assessment of the "
    "likelihood that Text 1 and Text 2 were written by the same author. Your "
    "answer should reflect a moderate level of strictness in scoring. Here are "
    "some relevant variables to this problem.\n"
    "1. punctuation style(e.g. hyphen, brackets, colon, comma, parenthesis, "
    "quotation mark)\n"
    "2. special characters style, capitalization style(e.g. Continuous "
    "capitalization, capitalizing certain words)\n"
    "3. acronyms and abbreviations(e.g. Usage of acronyms such as OMG, "
    "Abbreviations without punctuation marks such as Mr Rochester vs. Mr. "
    "Rochester,Unusual abbreviations such as def vs. definitely)\n"
    "4. writing style\n"
    "5. expressions and Idioms\n"
    "6. tone and mood\n"
    "7. sentence structure\n"
    "8. any other relevant aspect\n"
    "First step: Understand the problem, extracting relevant variables and "
    "devise a plan to solve the problem. Then, carry out the plan and solve "
    "the problem step by step. Finally, show the confidence score.\n"
    "Text 1: A\n"
    "Text 2: B"
)


class FakeEngine:
    llm = None

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def chat(self, conversations, max_new_tokens):
        self.calls.append(conversations)
        return [self.answer(c) for c in conversations]

    def truncate(self, text, max_tokens):
        return " ".join(text.split()[:max_tokens])


def fake(method, answer):
    method.engine = FakeEngine(answer)
    method._close = lambda: None
    return method.engine


def by_author(conversation):
    content = conversation[-1]["content"]
    if "the confidence score obtained is" in content:
        return "Step by step reasoning."
    a, b = content.split("\nText 1: ")[1].split("\nText 2: ")
    return f"Confidence score: {0.8 if a.split()[0] == b.split()[0] else 0.2}"


def write_corpus(root, tag="", n=6):
    root.mkdir(parents=True)
    truth = []
    for i in range(n):
        same = i % 2 == 0
        (root / f"case{i}").mkdir()
        (root / f"case{i}" / "known [a].txt").write_text(f"anna {tag} text {i}")
        (root / f"case{i}" / "unknown [b].txt").write_text(f"{'anna' if same else 'bert'} {tag} other {i}")
        truth.append(f"case{i} {'Y' if same else 'N'}")
    (root / "truth.txt").write_text("\n".join(truth))
    return str(root)


def test_prompt_is_the_papers():
    assert build_prompt("A", "B") == PAPER


def test_prompt_variants():
    assert build_prompt("A", "B", "cot").startswith(PAPER[:40])
    assert "punctuation" not in build_prompt("A", "B", "ps_plus")
    german = build_prompt("A", "B", lang="de")
    assert "Aufgabe:" in german and "\n8. " in german and "\n9. " not in german
    assert "Confidence score: X" in build_prompt("A", "B", hint=True)
    assert "the confidence score obtained is 0.9." in build_prompt("A", "B", demo=0.9)
    with pytest.raises(ValueError):
        build_prompt("A", "B", lang="fr")


def test_demos_come_before_the_case():
    messages = build_messages("A", "B", [{"text1": "d1", "text2": "d2", "explanation": "x"}])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"] == PAPER


@pytest.mark.parametrize("answer, expected", [
    ("... (confidence score: 0.7) that both ...", 0.7),
    ("Confidence: 0.6\nOverall confidence score: 0.3", 0.3),
    ("a confidence level of around 0.3 on the scale of 0 to 1.", 0.3),
    ("Konfidenzwert: 0,25", 0.25),
    ("Der Konfidenzwert beträgt 0,8.", 0.8),
    ("Confidence score: 70%", 0.7),
    ("Confidence score: 1", 1.0),
    ("Confidence score: 0", 0.0),
    ("Confidence score (0 to 1): 0.4", 0.4),
    ("Text 1 and Text 2 differ a lot. I would say .2", 0.2),
    ("**Confidence score:** 0.65", 0.65),
])
def test_reads_the_final_score(answer, expected):
    assert parse_score(answer) == pytest.approx(expected)


@pytest.mark.parametrize("answer", [
    "", "Text 1 and Text 2 look alike.", "Confidence score: 7", "Score: 150%",
    "0 indicates low confidence and 1 indicating high confidence.", PAPER,
])
def test_no_score(answer):
    assert parse_score(answer) is None


def test_demo_ends_at_its_score():
    assert finish_demo("Confidence score: 0.9", 1, "en") == "Confidence score: 0.9"
    assert finish_demo("Score: 0.6", 0, "en").endswith("Confidence score: 0.1")
    assert finish_demo("Ähnlich.", 1, "de").endswith("Konfidenzwert: 0.9")


def test_discrete_eer_is_balanced_where_interpolation_is_not():
    counts = {0.05: (0, 1), 0.10: (0, 2), 0.15: (0, 3), 0.20: (2, 4), 0.30: (1, 1),
              0.40: (1, 0), 0.60: (0, 1), 0.75: (1, 0), 0.80: (1, 0), 0.85: (5, 7),
              0.90: (2, 0), 0.95: (5, 1), 0.98: (1, 0), 0.99: (1, 0)}
    scores = [s for s, (y, n) in counts.items() for _ in range(y + n)]
    labels = [lab for y, n in counts.values() for lab in [1] * y + [0] * n]
    assert discrete_eer_threshold(scores, labels) == 0.85
    assert 0.85 < eer_threshold(np.array(scores), np.array(labels)) < 0.90
    with pytest.raises(ValueError):
        discrete_eer_threshold([0.2, 0.8], [1, 1])


def test_context_size():
    assert context_tokens(0, 512, 1024) == 4096
    assert context_tokens(4, 512, 1024) % 1024 == 0


class Server(BaseHTTPRequestHandler):
    received, fail = [], 0

    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        models = {"/v1/models": {"data": [{"id": "served"}]},
                  "/api/tags": {"models": [{"name": "a:1"}, {"name": "b:2"}]}}
        self._send(200, models[self.path])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if Server.fail:
            Server.fail -= 1
            return self._send(503, {"error": "busy"})
        Server.received.append({"path": self.path, **body})
        message = {"content": "echo " + body["messages"][-1]["content"]}
        self._send(200, {"message": message} if self.path == "/api/chat" else {"choices": [{"message": message}]})


@pytest.fixture
def server(monkeypatch):
    Server.received, Server.fail = [], 0
    monkeypatch.setattr("methods.promptav.engines.time.sleep", lambda s: None)
    monkeypatch.delenv("PROMPTAV_API_BASE", raising=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def conv(text):
    return [{"role": "user", "content": text}]


def test_openai_api(server):
    engine = ApiEngine(f"{server}/v1", concurrency=4, reasoning="off")
    assert engine.model == "served"
    assert engine.chat([conv(f"q{i}") for i in range(12)], 50) == [f"echo q{i}" for i in range(12)]
    sent = Server.received[0]
    assert (sent["path"], sent["temperature"], sent["max_tokens"]) == ("/v1/chat/completions", 0, 50)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_ollama_api(server):
    engine = ApiEngine(server, "a:1", "ollama", reasoning="low", context_tokens=8192)
    assert engine.chat([conv("hi")], 70) == ["echo hi"]
    sent = Server.received[0]
    assert sent["think"] == "low"
    assert sent["options"] == {"temperature": 0, "seed": 42, "num_predict": 70, "num_ctx": 8192}
    with pytest.raises(ApiError, match="a:1, b:2"):
        ApiEngine(server, api_type="ollama")


def test_retries(server):
    engine = ApiEngine(f"{server}/v1", "m", concurrency=1)
    Server.fail = 2
    assert engine.chat([conv("x")], 10) == ["echo x"]
    Server.fail = 99
    with pytest.raises(ApiError, match="HTTP 503"):
        engine.chat([conv("x")], 10)


def test_truncate(server):
    engine = ApiEngine(f"{server}/v1", "m")
    assert engine.truncate("kurz", 32) == "kurz"
    cut = engine.truncate("wort " * 200, 32)
    assert len(cut) <= 112 and cut.endswith("wort")


def test_method_through_the_api(server):
    method = PromptAV(api_base=f"{server}/v1")
    assert method.get_similarity_score("eins", "zwei") == 0.5
    assert "Text 1: eins\nText 2: zwei" in Server.received[0]["messages"][0]["content"]


def test_runs_average_and_keep_the_closest_answer():
    answers = iter(["Confidence score: 0.9", "Confidence score: 0.3", "no idea"])
    method = PromptAV(runs=3)
    fake(method, lambda c: next(answers))
    assert method.get_similarity_score("a", "b") == pytest.approx((0.9 + 0.3 + 0.5) / 3)
    assert method.run_scores == [[0.9, 0.3, 0.5]]
    assert method.explanations == ["no idea"]


def test_train_eval(tmp_path):
    corpus = write_corpus(tmp_path / "c")
    method = PromptAV(language="en")
    fake(method, by_author)
    assert method.train("c", corpus)["acc"] == 1.0
    test = method.eval("c", corpus)
    assert test["acc"] == 1.0 and len(test["explanations"]) == 6
    assert "auc_per_run" not in test
    method.runs = 2
    assert method.eval("c", corpus)["auc_per_run"] == [1.0, 1.0]


def test_few_shot_demos_per_training_corpus(tmp_path):
    method = PromptAV(shots=2)
    engine = fake(method, by_author)
    with pytest.raises(RuntimeError, match="run train"):
        method.get_similarity_score("a", "b")
    method.train("first", write_corpus(tmp_path / "first", "first"))
    method.train("second", write_corpus(tmp_path / "second", "second"))
    assert sorted(d["label"] for d in method.demos) == [0, 1]
    assert all("second" in d["text1"] for d in method.demos)
    assert all(d["explanation"].endswith(("0.9", "0.1")) for d in method.demos)
    assert [m["role"] for m in engine.calls[-1][0]] == ["user", "assistant"] * 2 + ["user"]


def test_german_corpus_gets_the_german_prompt(tmp_path):
    method = PromptAV()
    method.corpus_language = "German"
    engine = fake(method, by_author)
    method.train("c", write_corpus(tmp_path / "c"))
    assert engine.calls[0][0][-1]["content"].startswith("Aufgabe:")
