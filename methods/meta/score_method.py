import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

from common import AVMethod, calc_metrics
from methods.meta.data import Corpus, TextPairDataset


def eer_threshold(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    if idx > 0:
        x1, y1, x2, y2 = fpr[idx - 1], fnr[idx - 1], fpr[idx], fnr[idx]
        t1, t2 = thresholds[idx - 1], thresholds[idx]
        if (x2 - x1) != (y2 - y1):
            alpha = (y1 - x1) / ((x2 - x1) - (y2 - y1))
            # The first threshold of roc_curve is infinite and would give nan.
            if 0 <= alpha <= 1 and np.isfinite(t1):
                return float(t1 + alpha * (t2 - t1))
    return float(thresholds[idx])


class ScoreMethod(AVMethod):
    """Scores each pair and thresholds at the EER of the training scores, unless
    a threshold was given. Interface of avlib, so SELMA and OSST run unchanged."""

    def __init__(self, name):
        super().__init__(name)
        self.threshold = None
        self.parallel = False
        self.known_join = " "
        self.corpus_language = ""

    def get_similarity_score(self, doc1, doc2):
        raise NotImplementedError

    def _as_corpus(self, corpus):
        return corpus if isinstance(corpus, Corpus) else Corpus.from_path(corpus, self.corpus_language)

    def _dataset(self, corpus):
        return TextPairDataset.from_corpus(self._as_corpus(corpus), known_join=self.known_join)

    def _compute_scores_and_labels(self, dataset):
        scores = [self.get_similarity_score(a, b) for a, b, _ in dataset]
        return np.asarray(scores, dtype=float), dataset.targets, None, None

    def _fit_threshold(self, scores, labels):
        return eer_threshold(scores, labels)

    def _metrics(self, corpus_name, corpus):
        scores, labels, _, _ = self._compute_scores_and_labels(self._dataset(corpus))
        return scores, labels

    def train(self, corpus_name, corpus, **kwargs):
        # The runner reuses one instance, so a fitted threshold is refit per corpus.
        if not hasattr(self, "_fixed_threshold"):
            self._fixed_threshold = self.threshold
        scores, labels = self._metrics(corpus_name, corpus)
        self.threshold = self._fixed_threshold
        if self.threshold is None:
            self.threshold = self._fit_threshold(scores, labels)
        self.train_metrics = calc_metrics(corpus_name, self.name, scores, scores >= self.threshold, labels)
        return self.train_metrics

    def eval(self, corpus_name, corpus, **kwargs):
        if self.threshold is None:
            raise ValueError("call train() before eval()")
        scores, labels = self._metrics(corpus_name, corpus)
        self.test_metrics = calc_metrics(corpus_name, self.name, scores, scores >= self.threshold, labels)
        return self.test_metrics

    def save_model(self, path):
        state = {"threshold": self.threshold, "hyperparameters": getattr(self, "_hyperparameters", {})}
        Path(path).with_suffix(".json").write_text(json.dumps(state), encoding="utf-8")

    def load_model(self, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self.threshold = state["threshold"]
        self._hyperparameters = state.get("hyperparameters", {})
