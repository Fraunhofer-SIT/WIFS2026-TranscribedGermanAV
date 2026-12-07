"""Pure OSST scoring logic (no torch/vllm imports — safe in slim CI).

Ports the reference implementation (github.com/pablomiralles22/OSST,
``simple_example.py``) and the paper's normalization equations:

- Eq. 3: per-target z-score vs the target's anchor-score distribution
  (``normalize_zscore``); applied per case, so it needs no cross-split
  statistics (the paper standardizes across a target's candidate list —
  for AV the anchor set is that comparison set)
- Eq. 4: symmetric AV score ``OSST = ½(OSST(t1|t2) + OSST(t2|t1))``
- Eq. 5: zero-shot subtraction ``nOSST-ZS = OSST - logP[t2 | N(t2)]``
- Eq. 6: anchor subtraction ``nOSST-RS = OSST - mean(anchor OSST scores)``
"""

import math

# Templates used in OSST — verbatim from the reference's simple_example.py.
EXAMPLE_TEMPLATE = "Neutral text: {neutral_text}\nStyled text: {text}"
RESPONSE_TEMPLATE = "Styled text:"


def build_example(text: str, neutral_text: str) -> str:
    """Format a text and its neutral version into the OSST template."""
    return EXAMPLE_TEMPLATE.format(text=text, neutral_text=neutral_text)


def build_pair_prompt(
    cand_text: str, cand_neutral: str, tgt_text: str, tgt_neutral: str
) -> str:
    """Build the Eq. 1 few-shot prompt: candidate block first, target block second."""
    return "\n\n".join(
        [build_example(cand_text, cand_neutral), build_example(tgt_text, tgt_neutral)]
    )


def zero_shot_prompt(text: str, neutral: str) -> str:
    """Zero-shot baseline prompt (Eq. 5): the target block alone."""
    return build_example(text, neutral)


def mean_logprob(logprobs: list[float]) -> float:
    """Mean of a logprob list; empty list returns the reference sentinel 1.0."""
    if not logprobs:
        return 1.0
    return math.fsum(logprobs) / len(logprobs)


def normalize_zs(few_shot_mean: float, zero_shot_mean: float) -> float:
    """Eq. 5 (nOSST-ZS): subtract the zero-shot logprob baseline."""
    return few_shot_mean - zero_shot_mean


def normalize_rs(few_shot_mean: float, anchor_means: list[float]) -> float:
    """Eq. 6 (nOSST-RS): subtract the mean over in-distribution anchors."""
    return few_shot_mean - mean_logprob(anchor_means)


def symmetric_score(a: float, b: float) -> float:
    """Eq. 4: symmetric AV score."""
    return (a + b) / 2.0


def normalize_zscore(few_shot_mean: float, anchor_means: list[float]) -> float:
    """Eq. 3 per target: z-score the OSST score against the anchor-score
    distribution of the *same* target (population std).

    Leakage-free and shift-robust: every case is normalized only against
    its own anchor context, so no cross-split statistics are needed.
    Degenerate baselines degrade gracefully instead of collapsing to a
    constant: one anchor becomes Eq. 6 (subtract its mean), zero-variance
    anchors keep the deviation from their mean.
    """
    n = len(anchor_means)
    if n == 0:
        return few_shot_mean
    mean = math.fsum(anchor_means) / n
    if n == 1:
        return few_shot_mean - mean
    var = math.fsum((x - mean) ** 2 for x in anchor_means) / n
    if var == 0.0:
        return few_shot_mean - mean
    return (few_shot_mean - mean) / math.sqrt(var)


# Substrings of HuggingFace's gated-repo denial text (the hub answers 401
# anonymously and 403 to an unauthorized-but-valid token).
_ACCESS_ERROR_MARKERS = (
    "401 Client Error",
    "403 Client Error",
    "cannot access gated repo",
    "restricted and you are not in the authorized list",
)


class GatedModelError(RuntimeError):
    """The selected OSST model could not be fetched because of HF gating.

    Raised at use time (engine/tokenizer load inside a job), never at launch.
    ``model_name`` names the model as selected in the UI.
    """


def raise_if_gated_access_error(
    exc: BaseException, model_name: str, repo_id: str
) -> None:
    """Re-raise as :class:`GatedModelError` when ``exc`` is an HF gating denial.

    vLLM buries the HF 401/403 text inside ``Engine core initialization
    failed`` child-process tracebacks (and may compress it to a pointer at
    ``VLLM_LOGGING_LEVEL=ERROR``), so match the whole cause/context chain —
    including the case where ``exc``'s own message contains no marker: we can
    only recognize gating from the text we have, and non-gated load errors
    keep their original exception (this returns without raising).
    """
    chain: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    blob = "\n".join(chain).lower()
    if not any(marker.lower() in blob for marker in _ACCESS_ERROR_MARKERS):
        return
    raise GatedModelError(
        f"Cannot access gated model {model_name!r} ({repo_id}): HuggingFace denied "
        "the download (401/403). Grant your HF_TOKEN access to this repository — "
        "open the model's page on huggingface.co with the same account and accept "
        "its license, or use a token that is authorized for it — then rerun the job."
    ) from exc
