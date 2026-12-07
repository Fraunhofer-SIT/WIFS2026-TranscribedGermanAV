"""Unit tests for the OSST method — pure logic only: no GPU, no network.

Engine state is faked via ``object.__new__(Osst)`` where needed, proving the
construction path never touches vllm/torch/transformers (slim-CI contract).
"""

import logging

import pytest

from methods.osst.osst_core import (
    GatedModelError,
    build_example,
    build_pair_prompt,
    mean_logprob,
    normalize_rs,
    normalize_zs,
    normalize_zscore,
    raise_if_gated_access_error,
    symmetric_score,
    zero_shot_prompt,
)
from methods.osst.osst_method import (
    MODEL_CHOICES,
    NEUTRALIZER_CHOICES,
    Osst,
    resolve_quantization,
)


def _bare_osst(**attrs):
    """Osst instance without running __init__, with engine-ish state faked."""
    inst = object.__new__(Osst)
    defaults = dict(
        backbone="gemma-3-4b-pt",
        normalization="rs",
        num_anchors=2,
        verbose=False,
        _extractor_cache={},
        _neut_cache={},
        _trunc_cache={},
        _anchor_pool=[],
        _effective_language="en",
        max_target_tokens=512,
        response_template_tokens=[1, 2],
    )
    defaults.update(attrs)
    for key, value in defaults.items():
        setattr(inst, key, value)
    return inst


class TestTemplates:
    def test_build_example_matches_reference_template(self):
        assert build_example("t", "n") == "Neutral text: n\nStyled text: t"

    def test_build_pair_prompt_joins_blocks_candidate_first(self):
        prompt = build_pair_prompt("c", "cn", "t", "tn")
        assert (
            prompt
            == "Neutral text: cn\nStyled text: c\n\nNeutral text: tn\nStyled text: t"
        )

    def test_zero_shot_prompt_is_build_example(self):
        assert zero_shot_prompt("t", "n") == build_example("t", "n")


class TestEquations:
    def test_mean_logprob(self):
        assert mean_logprob([-0.5, -1.5]) == pytest.approx(-1.0)

    def test_mean_logprob_empty_returns_sentinel(self):
        assert mean_logprob([]) == 1.0

    def test_normalize_zs_eq5(self):
        assert normalize_zs(-4.0, -5.0) == pytest.approx(1.0)

    def test_normalize_rs_eq6(self):
        assert normalize_rs(-4.0, [-5.0, -3.0]) == pytest.approx(0.0)

    def test_symmetric_score_eq4(self):
        assert symmetric_score(1.0, 3.0) == pytest.approx(2.0)

    def test_normalize_zscore_eq3_per_target(self):
        # anchors [-5, -3] -> mean -4, population std 1: score -3 z-scores to +1.
        assert normalize_zscore(-3.0, [-5.0, -3.0]) == pytest.approx(1.0)

    def test_normalize_zscore_single_anchor_is_eq6(self):
        assert normalize_zscore(-4.0, [-5.0]) == pytest.approx(1.0)

    def test_normalize_zscore_zero_variance_keeps_deviation(self):
        assert normalize_zscore(-3.5, [-4.0, -4.0]) == pytest.approx(0.5)

    def test_normalize_zscore_empty_pool_is_raw(self):
        assert normalize_zscore(-4.0, []) == pytest.approx(-4.0)


class TestAnchorPlanning:
    def test_uses_only_first_num_anchors(self):
        inst = _bare_osst(num_anchors=2, _anchor_pool=["a1", "a2", "a3"])
        inst._neutralize = lambda text: text
        inst._truncate = lambda text: text
        plan = inst._plan_case("tt", "uu")
        # rs plans carry anchor prompts for both targets, num_anchors each.
        assert len(plan["anch2"]) == 2
        assert len(plan["anch1"]) == 2
        assert plan["anch2"][0].startswith("Neutral text: a1\nStyled text: a1")
        assert plan["anch1"][1].startswith("Neutral text: a2\nStyled text: a2")
        # pool[:num_anchors] only: the third anchor never appears.
        assert all("a3" not in p for prompts in plan.values() for p in prompts)

    def test_empty_pool_raises(self):
        inst = _bare_osst(_anchor_pool=[])
        inst._neutralize = lambda text: text
        with pytest.raises(RuntimeError, match="anchor pool is empty"):
            inst._plan_case("tt", "uu")

    def test_zs_needs_no_anchors(self):
        inst = _bare_osst(normalization="zs", _anchor_pool=[])
        inst._neutralize = lambda text: text
        inst._truncate = lambda text: text
        plan = inst._plan_case("tt", "uu")
        # Eq. 5 normalizes against the zero-shot prompt, not anchors.
        assert set(plan) == {"fs12", "fs21", "zs1", "zs2"}

    def test_zscore_plans_anchor_prompts(self):
        # "zscore" (Eq. 3) is per-target, so it plans anchors like "rs".
        inst = _bare_osst(
            normalization="zscore", num_anchors=2, _anchor_pool=["a1", "a2"]
        )
        inst._neutralize = lambda text: text
        inst._truncate = lambda text: text
        plan = inst._plan_case("tt", "uu")
        assert len(plan["anch1"]) == 2 and len(plan["anch2"]) == 2
        assert "zs1" not in plan

    def test_combine_case_zscore_is_symmetric_per_target(self):
        inst = _bare_osst(normalization="zscore")
        # Each direction z-scores the few-shot mean against the TARGET's
        # anchor distribution (fs12 scores doc2, so anch2 is its baseline).
        logs = {
            "fs12": [-3.0],
            "fs21": [-4.0],
            "anch1": [-5.0, -3.0],  # doc1 as target: mean -4, population std 1
            "anch2": [-7.0, -3.0],  # doc2 as target: mean -5, population std 2
        }
        # norm12 = (-3 - -5)/2 = +1 ; norm21 = (-4 - -4)/1 = 0 ; Eq. 4 -> 0.5.
        assert inst._combine_case(logs) == pytest.approx(0.5)


class TestQuantizationGate:
    def test_none_and_fp8_are_verbatim(self):
        assert resolve_quantization("none", 46.5, 38.0) is None
        assert resolve_quantization("fp8", 1.0, 38.0) == "fp8"

    def test_auto_quantizes_only_when_bf16_does_not_fit(self):
        # 24B bf16 (46.5 GiB) on a half-H100 (38 free) -> fp8.
        assert resolve_quantization("auto", 46.5, 38.0) == "fp8"
        # 8B bf16 (15 GiB) on the same GPU fits -> keep reference numerics.
        assert resolve_quantization("auto", 15.0, 38.0) is None
        # borderline: fraction of free, not absolute.
        assert resolve_quantization("auto", 26.0, 38.0) is None
        assert resolve_quantization("auto", 28.0, 38.0) == "fp8"

    def test_auto_with_unknown_facts_stays_bf16(self):
        # Cold cache (size unknown) or invisible GPU (free unknown): never
        # silently trade precision for an unmeasured benefit.
        assert resolve_quantization("auto", None, 38.0) is None
        assert resolve_quantization("auto", 46.5, None) is None


class TestInitValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"backbone": "nope"},
            {"neutralizer": "nope"},
            {"prompt_type": "nope"},
            {"normalization": "nope"},
            {"num_anchors": 0},
            {"max_target_tokens": 8},
        ],
    )
    def test_bad_choice_raises(self, kwargs):
        with pytest.raises(ValueError):
            Osst(**kwargs)

    def test_valid_init_is_lazy(self):
        inst = Osst()
        assert not hasattr(inst, "extractor")
        assert not hasattr(inst, "neutralizer_model")
        assert not hasattr(inst, "tokenizer")
        assert inst.parallel is False

    def test_choices_cover_registry_defaults(self):
        inst = Osst()
        assert inst.backbone in MODEL_CHOICES
        assert inst.neutralizer in NEUTRALIZER_CHOICES


class TestCaches:
    def test_neutralize_cache_hits(self):
        inst = _bare_osst()
        calls = {"n": 0}

        class _StubNeutralizer:
            def neutralize(self, texts):
                calls["n"] += 1
                return ["neutralized"]

        inst.neutralizer_model = _StubNeutralizer()
        assert inst._neutralize("some text") == "neutralized"
        assert inst._neutralize("some text") == "neutralized"
        assert calls["n"] == 1

    def test_neutralize_falls_back_to_original_on_none(self):
        inst = _bare_osst()

        class _StubNeutralizer:
            def neutralize(self, texts):
                return [None]

        inst.neutralizer_model = _StubNeutralizer()
        assert inst._neutralize("too short") == "too short"

    def test_phase1_batches_texts_into_few_engine_calls(self):
        inst = _bare_osst()
        calls: list[list[str]] = []

        class _StubNeutralizer:
            def neutralize(self, texts):
                calls.append([t for t, _ in texts])
                return [f"n:{t}" for t, _ in texts]

        inst.neutralizer_model = _StubNeutralizer()
        texts = [f"text-{i}" for i in range(70)]
        inst._prebuild_neutralizations(texts)
        # 70 texts in ceil(70/32)=3 engine submissions, not 70.
        assert [len(c) for c in calls] == [32, 32, 6]
        assert inst._neut_cache["text-0"] == "n:text-0"
        assert inst._neut_cache["text-69"] == "n:text-69"
        # Engine was released after phase 1 (phase-2 contract).
        assert inst.neutralizer_model is None

    def test_score_many_batches_and_caches(self):
        inst = _bare_osst()
        calls = {"c": 0}

        class _StubExtractor:
            def get_logprobs_from_response(self, texts, template_tokens):
                calls["c"] += 1
                return [[-1.0]] * len(texts)

        inst.extractor = _StubExtractor()
        plans = [
            {"fs12": ["p1"], "fs21": ["p2"]},
            {"fs12": ["p1"], "fs21": ["p3"]},  # p1 shared with case 0
        ]
        out = inst._score_many(plans)
        # All unique prompts go out in ONE engine submission (p1 deduped).
        assert calls["c"] == 1
        assert out[0]["fs12"] == [-1.0]
        assert out[1]["fs21"] == [-1.0]
        # Fully cached now: no further engine call.
        out2 = inst._score_many([{"fs12": ["p1"], "fs21": ["p2"]}])
        assert calls["c"] == 1
        assert out2[0]["fs12"] == [-1.0]

    def test_score_many_progress_callback(self):
        inst = _bare_osst()

        class _StubExtractor:
            def get_logprobs_from_response(self, texts, template_tokens):
                return [[-1.0]] * len(texts)

        inst.extractor = _StubExtractor()
        seen: list[tuple[int, int]] = []
        inst._score_many(
            [{"fs12": [f"p{i}" for i in range(3)]}],
            progress_cb=lambda d, t: seen.append((d, t)),
        )
        assert seen == [(3, 3)]

    def test_sentinel_logs_warning(self, caplog):
        inst = _bare_osst(backbone="gemma-3-4b-pt")

        class _StubExtractor:
            def get_logprobs_from_response(self, texts, template_tokens):
                return [[1.0] for _ in texts]

        inst.extractor = _StubExtractor()
        with caplog.at_level(logging.WARNING, logger="methods.osst.osst_method"):
            out = inst._score_many([{"fs12": ["missing-template-prompt"]}])
        assert out[0]["fs12"] == [1.0]
        assert any(
            "response template tokens not found" in rec.message
            for rec in caplog.records
        )


class TestGatedModelError:
    """A gating denial must surface as an obvious, model-naming job error."""

    def _denied(self) -> Exception:
        inner = Exception(
            "403 Client Error: Cannot access gated repo for url "
            "https://huggingface.co/google/gemma-3-4b-it/resolve/main/config.json. "
            "Access to model google/gemma-3-4b-it is restricted and you are not "
            "in the authorized list."
        )
        outer = RuntimeError("Engine core initialization failed.")
        outer.__cause__ = inner
        return outer

    def test_vllm_wrapped_denial_raises_named_error(self):
        with pytest.raises(GatedModelError) as excinfo:
            raise_if_gated_access_error(
                self._denied(),
                model_name="gemma-3-4b-it",
                repo_id="google/gemma-3-4b-it",
            )
        message = str(excinfo.value)
        assert "gemma-3-4b-it" in message  # the UI-selected key is named
        assert "google/gemma-3-4b-it" in message  # and the repo
        assert "401/403" in message and "authorized" in message

    def test_non_gated_error_is_not_reclassified(self):
        original = RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
        raise_if_gated_access_error(original, model_name="x", repo_id="y/x")
        # returning without raising keeps the original exception to be re-raised

    def test_non_gated_engine_failure_is_not_reclassified(self):
        # A load failure without any HF denial marker (e.g. an OOM inside
        # engine init) must keep its original exception — gating detection is
        # marker-driven to avoid misleading "grant HF_TOKEN access" advice.
        raise_if_gated_access_error(
            RuntimeError("Engine core initialization failed. See root cause above."),
            model_name="llama-3.2-1b",
            repo_id="meta-llama/Llama-3.2-1B",
        )

    def test_model_name_and_repo_both_in_message(self):
        with pytest.raises(GatedModelError) as excinfo:
            raise_if_gated_access_error(
                RuntimeError("401 Client Error: Unauthorized"),
                model_name="gemma-3-1b-pt",
                repo_id="google/gemma-3-1b-pt",
            )
        message = str(excinfo.value)
        assert "'gemma-3-1b-pt'" in message
        assert "google/gemma-3-1b-pt" in message
