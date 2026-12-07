# Hung et al., Who Wrote it and Why? Prompting Large-Language Models for
# Authorship Verification, Findings of EMNLP 2023. No code was published.
import logging
import os
import random

import numpy as np
from sklearn.metrics import roc_auc_score

from methods.meta.score_method import ScoreMethod
from methods.promptav.prompts import (
    PARTS,
    build_messages,
    build_prompt,
    context_tokens,
    demo_score,
    discrete_eer_threshold,
    finish_demo,
    parse_score,
)

logger = logging.getLogger(__name__)

MODELS = {"gemma-3-12b-it": "google/gemma-3-12b-it", "gemma-3-4b-it": "google/gemma-3-4b-it"}
LANG_CODES = {"english": "en", "german": "de", "en": "en", "de": "de"}
UNPARSED = 0.5
BATCH = 64


class PromptAV(ScoreMethod):
    """Score: the confidence the LLM states for one author after comparing eight
    stylometric variables. Defaults: answers were cut off before the score with
    hidden thinking on or 1024 new tokens."""

    def __init__(self, name="PromptAV", backend="api", api_base="http://localhost:8000/v1",
                 api_type="openai", api_model="", concurrency=16, reasoning="off",
                 model="gemma-3-12b-it", model_repo="", prompt_type="promptav", shots=0,
                 runs=1, language="auto", max_text_tokens=2000, max_new_tokens=4096,
                 score_format_hint=True, threshold=None, seed=42):
        super().__init__(name)
        if backend not in ("api", "local") or model not in MODELS or language not in ("auto", *PARTS):
            raise ValueError(f"unknown backend {backend!r}, model {model!r} or language {language!r}")
        self.backend, self.api_base, self.api_type, self.api_model = backend, api_base, api_type, api_model
        self.concurrency, self.reasoning = concurrency, reasoning
        self.repo_id = model_repo.strip() or MODELS[model]
        self.prompt_type, self.shots, self.runs, self.language = prompt_type, shots, runs, language
        self.max_text_tokens, self.max_new_tokens = max_text_tokens, max_new_tokens
        self.hint, self.threshold, self.seed = score_format_hint, threshold, seed
        self.lang = language if language in PARTS else "en"
        self.demos, self.explanations, self.run_scores = [], [], []
        self.engine = None

    def _engine(self):
        if self.engine is None:
            ctx = context_tokens(self.shots, self.max_text_tokens, self.max_new_tokens)
            if self.backend == "api":
                from methods.promptav.engines import ApiEngine

                self.engine = ApiEngine(
                    os.environ.get("PROMPTAV_API_BASE") or self.api_base, self.api_model,
                    self.api_type, self.concurrency, self.reasoning, ctx, self.seed)
            else:
                from methods.osst.osst_core import raise_if_gated_access_error
                from methods.osst.osst_method import Osst
                from methods.promptav.engines import VllmEngine

                util, _ = Osst._live_utilization(cap=0.84, floor=0.92)
                try:
                    self.engine = VllmEngine(self.repo_id, ctx, os.environ.get("HF_TOKEN"), util, self.seed)
                except BaseException as e:
                    raise_if_gated_access_error(e, model_name=self.repo_id, repo_id=self.repo_id)
                    raise
        return self.engine

    def _close(self):
        # vLLM keeps its GPU memory until the process ends otherwise.
        engine, self.engine = self.engine, None
        if getattr(engine, "llm", None) is not None:
            from methods.osst.osst_method import Osst

            Osst._shutdown_llm(engine.llm)

    def _chat(self, conversations):
        engine = self._engine()
        return [a for i in range(0, len(conversations), BATCH)
                for a in engine.chat(conversations[i:i + BATCH], self.max_new_tokens)]

    def _prompt(self):
        return {"prompt_type": self.prompt_type, "lang": self.lang, "hint": self.hint}

    def _score_pairs(self, pairs):
        """Mean over runs. The served model varies even at temperature 0."""
        if len(self.demos) < self.shots:
            raise RuntimeError(f"{self.shots}-shot needs demonstrations, run train first")
        cut = self._engine().truncate
        conversations = [build_messages(cut(a, self.max_text_tokens), cut(b, self.max_text_tokens),
                                        self.demos[:self.shots], **self._prompt()) for a, b in pairs]
        answers = list(zip(*(self._chat(conversations) for _ in range(self.runs))))
        parsed = [[parse_score(a) for a in per_pair] for per_pair in answers]
        missing = sum(v is None for row in parsed for v in row)
        if missing:
            logger.warning("%d of %d answers without a readable score, scored %.1f",
                           missing, len(pairs) * self.runs, UNPARSED)
        self.run_scores = [[UNPARSED if v is None else v for v in row] for row in parsed]
        scores = [float(np.mean(row)) for row in self.run_scores]
        # The kept answer is the one closest to the mean.
        self.explanations = [per_pair[int(np.argmin([abs(v - m) for v in row]))]
                             for per_pair, row, m in zip(answers, self.run_scores, scores)]
        return scores

    def _build_demos(self, dataset):
        """Section 3.1: balanced training pairs, reasoning written by the model
        towards 0.9 for one author and 0.1 otherwise."""
        rng = random.Random(self.seed)
        by_label = {1: [], 0: []}
        for i, y in enumerate(dataset.targets):
            by_label[int(y)].append(i)
        for indices in by_label.values():
            rng.shuffle(indices)
        first, chosen = rng.choice([1, 0]), []
        while len(chosen) < self.shots and (by_label[1] or by_label[0]):
            label = first if len(chosen) % 2 == 0 else 1 - first
            chosen.append((by_label[label] or by_label[1 - label]).pop())
        if len(chosen) < self.shots:
            raise RuntimeError(f"{self.shots} demonstrations need as many training pairs")
        cut = self._engine().truncate
        self.demos = [{"text1": cut(dataset.known_docs[i], self.max_text_tokens),
                       "text2": cut(dataset.unknown_docs[i], self.max_text_tokens),
                       "label": int(dataset.targets[i])} for i in chosen]
        answers = self._chat([[{"role": "user", "content": build_prompt(
            d["text1"], d["text2"], **self._prompt(), demo=demo_score(d["label"]))}] for d in self.demos])
        for d, answer in zip(self.demos, answers):
            d["explanation"] = finish_demo(answer, d["label"], self.lang)

    def get_similarity_score(self, doc1, doc2):
        return self._score_pairs([(doc1, doc2)])[0]

    def _compute_scores_and_labels(self, dataset):
        return np.array(self._score_pairs([(a, b) for a, b, _ in dataset])), dataset.targets, None, None

    def _fit_threshold(self, scores, labels):
        return discrete_eer_threshold(scores, labels)

    def _run(self, step, corpus_name, corpus, **kwargs):
        corpus = self._as_corpus(corpus)
        if self.language == "auto":
            self.lang = LANG_CODES.get(str(corpus.content.get("language") or "").strip().lower(), "en")
        try:
            if step == "train":
                # One instance serves all corpora of a run.
                self.demos = []
                if self.shots:
                    self._build_demos(self._dataset(corpus))
            metrics = getattr(super(), step)(corpus_name, corpus, **kwargs)
        finally:
            self._close()
        metrics["explanations"] = list(self.explanations)
        if self.runs > 1:
            per_run = [roc_auc_score(metrics["labels"], [r[k] for r in self.run_scores]) for k in range(self.runs)]
            metrics.update(auc_per_run=per_run, auc_per_run_mean=float(np.mean(per_run)),
                           auc_per_run_std=float(np.std(per_run)))
        return metrics

    def train(self, corpus_name, corpus, **kwargs):
        return self._run("train", corpus_name, corpus, **kwargs)

    def eval(self, corpus_name, corpus, **kwargs):
        return self._run("eval", corpus_name, corpus, **kwargs)
