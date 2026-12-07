import csv
import sys

import numpy as np
import pytest

from common import case_names, read_corpus
from methods.meta.data import Corpus, TextPairDataset
from methods.meta.score_method import ScoreMethod

AUTHORS = ["anna", "bert", "carl", "dora"]


def write_split(root, offset=0):
    root.mkdir(parents=True)
    truth = []
    for i, author in enumerate(AUTHORS):
        other = AUTHORS[(i + 1) % len(AUTHORS)]
        for label, unknown in (("Y", author), ("N", other)):
            name = f"[{label}] {author} vs. {unknown}"
            case = root / name
            case.mkdir()
            (case / f"known {author} - k{i}.txt").write_text(
                f"{author} schreibt hier so wie immer, Text {i + offset}.", "utf-8"
            )
            (case / f"unknown {unknown} - u{i}.txt").write_text(
                f"{unknown} schreibt da auch noch etwas, Text {i + offset}.", "utf-8"
            )
            truth.append(f"{name} {label}")
    (root / "truth.txt").write_text("\n".join(reversed(truth)) + "\n", "utf-8")
    return root


class FirstWord(ScoreMethod):
    def __init__(self):
        super().__init__("FirstWord")

    def get_similarity_score(self, doc1, doc2):
        return float(doc1.split()[0] == doc2.split()[0])


def test_cases_are_read_in_sorted_order(tmp_path):
    split = write_split(tmp_path / "train")
    names = case_names(split)
    assert names == sorted(names)
    problems, labels, author_texts = read_corpus(split)
    assert len(problems) == len(names) == 8
    assert list(labels) == [1.0 if n.startswith("[Y]") else 0.0 for n in names]
    assert problems[0][1] == names[0].split("] ")[1].split(" vs.")[0]
    assert set(author_texts) == set(AUTHORS)


def test_corpus_and_dataset_follow_read_corpus(tmp_path):
    split = write_split(tmp_path / "train")
    problems, labels, _ = read_corpus(split)
    corpus = Corpus.from_path(split, language="German")
    dataset = TextPairDataset.from_corpus(corpus)
    assert list(corpus.cases) == case_names(split)
    assert [(k, u) for k, u, _ in dataset] == [(p[0], p[2]) for p in problems]
    assert list(dataset.targets) == list(labels.astype(int))
    assert corpus.content == {"language": "German"}
    assert len(list(corpus.iter_y())) == len(list(corpus.iter_n())) == 4


def test_score_method_refits_its_threshold_per_corpus(tmp_path):
    method = FirstWord()
    first = method.train("a", str(write_split(tmp_path / "a")))
    assert first["acc"] == 1.0
    method.threshold = 123.0
    method.train("b", str(write_split(tmp_path / "b", offset=10)))
    assert method.threshold != 123.0
    test = method.eval("b", str(tmp_path / "b"))
    assert list(test["preds"]) == list(test["labels"])


def test_fixed_threshold_is_kept():
    class Fixed(FirstWord):
        def __init__(self):
            super().__init__()
            self.threshold = 0.25

    method = Fixed()
    method._compute_scores_and_labels = lambda ds: (np.array([0.1, 0.9]), np.array([0, 1]), None, None)
    method.train("x", Corpus("unused"))
    assert method.threshold == 0.25


def test_run_writes_metrics_and_one_prediction_per_case(tmp_path, monkeypatch):
    corpora = tmp_path / "corpora"
    for masking in ("original", "posnoised"):
        write_split(corpora / masking / "dyi" / "train")
        write_split(corpora / masking / "dyi" / "test", offset=10)
    results = tmp_path / "results"

    import run

    monkeypatch.setattr(sys, "argv", ["run.py", "--corpora", str(corpora),
                                      "--results", str(results), "--methods", "coav"])
    assert run.main() == 0

    test_runs = list(csv.DictReader(open(results / "test_runs.csv", encoding="utf-8")))
    assert {(r["masking"], r["model"], r["run"]) for r in test_runs} == {
        ("original", "coav", "1"), ("posnoised", "coav", "1")}
    preds = list(csv.DictReader(open(results / "predictions.csv", encoding="utf-8")))
    assert len(preds) == 2 * 2 * 8
    names = case_names(corpora / "original" / "dyi" / "test")
    rows = [r for r in preds if r["masking"] == "original" and r["split"] == "test"]
    assert [r["pair"] for r in rows] == names
    assert all(r["y_true"] == ("1" if r["pair"].startswith("[Y]") else "0") for r in rows)
    assert {r["model"] for r in preds} == {"COAV"}


def test_registry_lists_only_buildable_names():
    from methods import DETERMINISTIC, MAIN

    assert MAIN == ["coav", "fevec", "dv", "stylospeaker", "lambdag", "promptav", "selma", "osst"]
    assert DETERMINISTIC <= set(MAIN)


@pytest.mark.parametrize("name", ["promptav", "osst"])
def test_llm_methods_build_without_gpu(name):
    from methods import build

    method = build(name, lang="de")
    assert method.corpus_language == "German"
    assert method.threshold is None
