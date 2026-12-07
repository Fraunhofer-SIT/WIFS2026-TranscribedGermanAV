# Corpus and TextPairDataset as far as SELMA and OSST use them in avlib, filled
# from common.iter_cases so every method sees the same cases in the same order.
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common import iter_cases


@dataclass
class Document:
    text: str
    author_id: str


@dataclass
class Case:
    known_docs: list
    unknown_doc: Document
    label: str


@dataclass
class Corpus:
    path: Path
    language: str = ""
    cases: dict = field(default_factory=dict)

    @classmethod
    def from_path(cls, path, language=""):
        corpus = cls(Path(path), language)
        for name, known, known_author, unknown, unknown_author, label in iter_cases(path):
            corpus.cases[name] = Case([Document(t, known_author) for t in known],
                                      Document(" ".join(unknown), unknown_author), "Y" if label else "N")
        return corpus

    @property
    def content(self):
        return {"language": self.language}

    def __iter__(self):
        return iter(self.cases.items())

    def iter_y(self):
        return ((n, c) for n, c in self if c.label == "Y")

    def iter_n(self):
        return ((n, c) for n, c in self if c.label == "N")


class TextPairDataset:
    def __init__(self, known_docs, unknown_docs, targets):
        self.known_docs, self.unknown_docs = known_docs, unknown_docs
        self.targets = np.asarray(targets, dtype=int)

    @classmethod
    def from_corpus(cls, corpus, treat_as_single_document=True, known_join=" "):
        cases = [c for _, c in corpus]
        known = [known_join.join(d.text for d in c.known_docs) if treat_as_single_document
                 else c.known_docs[0].text for c in cases]
        return cls(known, [c.unknown_doc.text for c in cases], [c.label == "Y" for c in cases])

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.known_docs[i], self.unknown_docs[i], int(self.targets[i])

    def __iter__(self):
        return (self[i] for i in range(len(self)))
