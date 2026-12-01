# When Is Collaboration Worth the Cost?

**An Empirical Study of Collaboration Boundaries in Shared-Capacity LLM Agent Systems**

Chenhao Wei, Hong Rao — China University of Mining and Technology, Sun Yueqi Honors College, Xuzhou, China  
PDCAT 2026 · Session E1 (Performance Analysis, Model Serving and Agent Workflows) · Paper 696

[![Paper](https://img.shields.io/badge/paper-PDF-1F4E8C)](paper/main.pdf)
[![Slides](https://img.shields.io/badge/slides-PDF-1F4E8C)](slides/PDCAT2026_696_ConferenceTalk_10min.pdf)
[![Supplement](https://img.shields.io/badge/supplementary-ZIP-1F4E8C)](paper/PDCAT2026_696_Supplementary.zip)

## What this repository contains

| Path | Contents |
|---|---|
| `paper/main.pdf` | Camera-ready paper (PDCAT 2026, Paper 696) |
| `paper/PDCAT2026_696_Supplementary.zip` | Supplementary package: frozen inputs, code, checkpoints, diagnostics |
| `figures/` | Figure 1–3 and supplementary Figures S1–S2 (vector PDF) plus a ZIP |
| `slides/` | Conference talk slides (10-minute version, PDF + PPTX) and a 15-minute rehearsal cut |
| `analysis/` | Frozen paired statistics, exact-test table and the statistical report |

## Abstract (short)

A shared LLM service must decide whether assigning more agents to one request
justifies occupying capacity needed by concurrent requests. We combine a
fixed-view information bound with a shared-pool objective covering failures,
waiting, execution and tokens. On a 54-task controlled workload, mean policy
rankings vary across four arrival rates (descriptive), and separate matched-trace
runs favour a merged-evidence singleton. On 40 complete-prompt tasks, a forced
planner–reasoner policy lowers mean success from 84.0% to 59.5% at low load and
81.0% to 60.0% at high load, with objective differences of +30.9 and +36.7
(paired 95% intervals positive in all five seeds). Learned routers show no
observed mean advantage over simple rules.

## Key numbers

| Claim | Value | Evidence |
|---|---|---|
| High-load objective, Always vs Single | 46.34 vs 43.93 | Fig. 1(a), §5.1 |
| Complete prompts, success drop | 84.0% → 59.5% (low), 81.0% → 60.0% (high) | Table 5, §5.4 |
| Complete prompts, ΔJ | +30.9 [+26.1, +35.7], +36.7 [+31.6, +41.8] | Table 6 |
| Merged evidence vs Single, success | 0.859/0.819/0.778/0.785 vs 0.415/0.419/0.430/0.396 | Table 4, §5.3 |
| Exact-test resolution | minimum p = 0.0625 (five seeds) | §4.4, `analysis/STATISTICAL_REPORT.md` |

These results concern the evaluated serial policies and tiered pool, not
collaboration in general; realized tier changes preclude isolating communication
effects.

## Reproduce

The supplementary README documents three levels of reproduction:

1. **Audited statistics** (standard library only, no GPU):
   `python pdcat_paper/camera_ready/statistical_analysis.py`
2. **Offline checkpoint diagnostics** (NumPy, PyTorch, scikit-learn):
   `python pdcat_paper/camera_ready/router_diagnostics.py` and `rule_cv.py`
3. **Fresh serving runs** (requires your own vLLM endpoints and AWQ weights):
   `python pdcat_paper/camera_ready/run_evaluation.py --help`

See `supplementary/README.md` and
`supplementary/pdcat_paper/camera_ready/supplement_notes.md` for assumptions and
limits. Exact historical vLLM, driver, batching and memory flags are unavailable.

## Citation

```bibtex
@inproceedings{wei2026collaboration,
  title     = {When Is Collaboration Worth the Cost? An Empirical Study of Collaboration Boundaries in Shared-Capacity LLM Agent Systems},
  author    = {Wei, Chenhao and Rao, Hong},
  booktitle = {Proceedings of the International Conference on Parallel and Distributed Computing, Applications and Technologies (PDCAT)},
  year      = {2026},
  note      = {Paper 696}
}
```

(Update `booktitle`, pages and DOI with the final LNCS volume information once
the proceedings are published.)

## Data and licensing notes

- GSM8K task text derives from `openai/gsm8k`; preserve its attribution and terms.
- The paper, figures and slides are the authors' work. The supplementary code is
  shared for scientific review and archival reference; no separate third-party
  license is granted by this repository unless stated in `LICENSE`.
- The conference talk used a modified open-source presentation template; the
  template's own license terms apply to design elements.

## Contact

- Chenhao Wei — 08230916@cumt.edu.cn
