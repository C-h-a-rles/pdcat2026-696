# Paper 696 supplementary materials

## Reproduce the audited statistics
From the archive root, run:

    python pdcat_paper/camera_ready/statistical_analysis.py

This entry point uses only Python standard library (3.10+) and reads frozen
inputs. It writes full-precision paired statistics, Holm/BH values and an audit.
All 12,140 audited task records are retained; merged-sweep logs are separately
included. The source hashes validate provenance. Do not replace archived records.

## Reproduce offline checkpoint diagnostics

    python pdcat_paper/camera_ready/router_diagnostics.py
    python pdcat_paper/camera_ready/rule_cv.py

These require NumPy, PyTorch, Matplotlib and scikit-learn. They make no model API
calls. Checkpoints are loaded with weights_only=True by the diagnostics script.
Current analysis versions: Python 3.10, numpy 2.2.5, torch 2.13.0+cu132,
scipy 1.15.2, scikit-learn 1.6.1, matplotlib 3.10.1. These are not asserted
historical serving versions. CUDA is not needed for the analysis.

## Fresh serving evaluations

    python pdcat_paper/camera_ready/run_evaluation.py --help

The wrapper requires explicit endpoints, group, load and a NEW output path.
It only prints the command until --execute is given. Model serving, AWQ model
weights and sufficient GPU memory must be supplied separately. The runner's
parquet imports require pyarrow for fresh serving. Frozen seeds and tier mapping
override legacy defaults. Sweep CLI covers original-evidence arms; use the
included merged-task constructor and singleton policy to repeat merged evidence.
No fresh LLM experiment was run during this camera-ready revision.

## Contents and limits
prompts/ contains the literal six role system prompts; role_views.json retains
the screened task prompts/views. configs/ lists effective settings and provenance.
Figure_S1.pdf is the original token-success scatter; Figure_S2.pdf is validation
calibration, not an independent held-out calibration study.
See pdcat_paper/camera_ready/supplement_notes.md for statistical assumptions,
low-budget and deadline semantics, float32 cutoff boundaries and superseded
legacy analyses. Only fixed historical checkpoints are bundled; source code for
new execution is supplied as a reproducibility entry point, not a guarantee of
historical latency. Exact original vLLM, driver, batching and memory flags are
unavailable. No private remote endpoint, credential or access script is needed.

## Data and publication

GSM8K task text derives from openai/gsm8k; preserve its source attribution and
applicable dataset terms. Included code/data are provided for scientific review
and archival reference; no separate third-party license grant is asserted here.
Check the conference's supplemental upload and distribution policy before
redistributing the archive.
