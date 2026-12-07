# Authorship Verification on German YouTube Transcripts

Eight authorship verification methods on German YouTube transcripts, with and without POSNoise masking.

- Feature and language model based: COAV, FeVec, DV, StyloSpeaker, LambdaG
- LLM based, without fine-tuning: PromptAV, SELMA, OSST

SETTINGS.md gives the settings of every method, the German adaptations and the differences to the original implementations and to avlib.

## Install

    pip install -r requirements.txt
    ./setup_models.sh
    WITH_ENGLISH=1 ./setup_models.sh

The second call is only needed for `--lang en`. DV needs the upstream implementation, see NOTICE.

    git clone https://github.com/AlexMoreo/diff-vectors methods/dv/external/diff-vectors

SELMA and OSST need a GPU. PromptAV sends its prompts to an OpenAI-compatible server such as vLLM, by default at http://localhost:8000/v1.

    export PROMPTAV_API_BASE=http://<server>:8000/v1
    export HF_TOKEN=<token>

The token is needed for the gated Gemma models of OSST.

## Run

    python run.py
    python run.py --methods coav,lambdag --topics lehr-mathe
    python run.py --methods osst --masking posnoised --runs 3

Flags and defaults:

- `--corpora corpora` with `<masking>/<topic>/{train,test}` below
- `--results results`
- `--methods all`
- `--masking original,posnoised`
- `--topics all`
- `--lang de`, `en` selects the English variant where a method has one
- `--runs 3`, deterministic methods run once
- `--seed` unset, so repeated runs are independent

Output, appended on every run:

- `train_runs.csv`, `test_runs.csv` with the metrics per method, corpus and run
- `predictions.csv` with label, decision and score per case
- `explanations.csv` with the answer of PromptAV per case

## Robustness analyses

The scripts in `analysis` compute confidence intervals, repeated splits, cross-domain runs and significance tests from `predictions.csv`. The approximate randomization test is the implementation of Van Asch used in the PAN 2014 overview. `analysis/port_art.py` fetches it from https://github.com/mikekestemont/ruzicka, checks the checksums and applies the Python 3 port in `analysis/art3.patch`.

    python analysis/port_art.py
    A=analysis
    python $A/make_cv_folds.py --src <corpora> --dst corpora_cv --seeds 42,43,44,45,46 --train-frac 0.4
    python $A/make_cross_domain.py --src <corpora> --dst corpora_cross
    python run.py --corpora corpora       --results results_main  --runs 1
    python run.py --corpora corpora_cv    --results results_cv    --runs 1
    python run.py --corpora corpora_cross --results results_cross --runs 1
    python $A/bootstrap_ci.py --predictions results_main/predictions.csv --out bootstrap_ci.csv --B 1000 --seed 1
    for base in dyi finanzen lehr-mathe; do for mask in original posnoised; do
      for m in COAV FeVec-DE DV-Bin-DE StyloSpeaker LambdaG PromptAV SELMA OSST; do
        python $A/run_art_table.py --predictions results_cv/predictions.csv --mode folds \
            --base $base --model "$m" --masking $mask --r 1000 --seed 7 --out art_splits
      done
    done; done
    for t in dyi finanzen lehr-mathe; do for mask in original posnoised; do
      python $A/run_art_table.py --predictions results_main/predictions.csv --mode methods \
          --corpus $t --masking $mask --r 1000 --seed 7 --exact-threshold 10 --out art_methods
    done; done
    python $A/summarize_splits.py --test-runs results_cv/test_runs.csv --art-dir art_splits --out splits_summary
    python $A/make_cross_table.py --cross results_cross/test_runs.csv --main results_main/test_runs.csv --out cross_table

- Splits follow the published corpora. The speakers of a domain are shuffled with a fixed seed, one ring over this order defines the N cases, and the split cuts the order at 40 % of the speakers. One N case per side therefore holds a document of a speaker from the other side.
- `--seeds 42 --train-frac 0.4` reproduces the published split.
- `--seed` fixes the shuffles of the test and `--r` their number.
- `--exact-threshold` is the number of differing predictions up to which the paired test enumerates all sign assignments. The original uses 20, 10 keeps the comparison of all methods fast.
- Significance marks as in PAN 2014: `***` p < 0.001, `**` p < 0.01, `*` p < 0.05, `=` otherwise.

## Tests

    python -m pytest tests

No GPU, network or model download is needed. The LLM methods run against a fake engine.

## Corpora

Not part of this repository. CORPORA.md describes layout and composition, `preprocessing` the steps from raw transcript to corpus.
