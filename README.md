# Joint location–scale model: analytic marginalization (Marg-v) and LAP

Reproducibility code and archived numerical results accompanying the manuscript:

**Tuyu Han, Yunfei Tang and Wenyuan Sun.** *Estimating the Association Between Residual Variability and Mortality Under Sparse Follow-up: Analytic Marginalization of Random Slopes* (manuscript, 2026).

This repository contains the implementation of the joint location–scale model and two likelihood-integration strategies, **standard/full-block Laplace (LAP)** and **analytic marginalization of random slopes followed by Laplace approximation (Marg-v)**. The accompanying simulation studies examine inference on the residual-variability association under informative visit-arrival, selective marker-recording and competing events.

## Version and scope

This release was assembled from the authors' `LaTeX_Revised_v42_N500_R50.zip` source archive, dated **2026-12-23**. It uses the **N=500, R=50** simulations rather than the obsolete N=312 / 324-endpoint submission package.

- Main simulation: **S1** sparse visits, **S2** denser visits, **S3** null effect; N=500, 50 paired replicates per method and scenario.
- Sample-size sensitivity: S2 at N=200, 500, 800; R=50 per method. The N=500 S2 results are shared with the main experiment, not an extra independent set.
- Correlated-effects sensitivity: **C1 / VW40**, separate from the main 500 endpoint records; N=500, R=50 per method.
- Raw archive: **500 primary/sample-size endpoint records + 100 C1 records**, plus per-rep execution logs and manifests. Local workstation paths in five warning logs were redacted for safe publication; scientific records and code were not changed.

**Important limitation:** The archived package includes the simulation generator and numerical fitting code, simulation endpoint results, peak diagnostics and summary scripts. It **does not contain** the finalized PBC cohort fitting configuration, patient-level application inputs, or complete final fitted endpoint records. Consequently, the real-data analysis reported in the manuscript **cannot be independently reproduced end-to-end from this repository alone**. No unprovided PBC fitting script has been fabricated. PBC data are described in the paper and are available through the R `survival` package, but are not redistributed here.

## Directory layout

```text
code/                      Frozen model, DGP, fitting protocols, and audit scripts (MIT)
  jmlik.py                 Full-block Laplace likelihood
  jmlik_mv.py              Analytically marginalized likelihood backend
  jmfit.py                 Optimizers and inference helpers
  simdgp.py                Data-generation and model specification
  _protocol_ext_v1.py      Main simulation protocol (S1/S2/S3 and sample sizes)
  _protocol_vw40.py        C1 correlated-effects protocol
  reproduce/               Summary, peak, and timing reproduction scripts
results/                   Archived numerical results and diagnostics (CC BY 4.0)
  raw/Simulation_Results_N500_R50.zip   Original full simulation archive
  summaries/               Published metrics and audit output
  criterion/               Raw peak-diagnostic records and corrected summaries
  timing/                  Recorded computational timings
docs/                      Reproduction limits and upload/release instructions
LICENSES.md                Dual-license mapping
requirements.txt           Original numerical environment dependencies
requirements-plot.txt      Optional peak-plot dependency
CITATION.cff               Citation metadata (no publication DOI claimed)
```

## Environment

The source package specified **Python 3.12**, NumPy 2.4.6, SciPy 1.18.1 and psutil 7.2.2. To recreate that declared environment:

```bash
python -m pip install -r requirements.txt
```

To regenerate the peak-diagnostic plots, additionally install `requirements-plot.txt`.

## Reproduce the archived simulation summaries (no fitting)

Run these commands from the **repository root**:

```bash
python code/reproduce/summarize_results.py results/raw/Simulation_Results_N500_R50.zip results/recomputed
python code/reproduce/interval_directions.py results/recomputed
python code/reproduce/summarize_runtime.py results/raw/Simulation_Results_N500_R50.zip --out results/recomputed/runtime_summary.csv
```

The first command verifies recorded hashes, per-rep manifests and consistency of the 600 endpoints. Its outputs can be compared against the fixed files in `results/summaries/`. The original archived results remain unchanged; these commands do **not** rerun model fitting.

Representative figures from `results/summaries/primary_metrics.csv` (bias / coverage):

| Scenario | LAP bias | Marg-v bias | LAP coverage | Marg-v coverage |
| --- | ---: | ---: | ---: | ---: |
| S1 (N=500) | +1.504 | +0.248 | 14.0% | 75.0% |
| S2 (N=500) | +0.314 | +0.095 | 52.0% | 92.0% |
| S3 (N=500, null) | +0.803 | +0.106 | 39.6% | 92.0% |

In S3, the two-sided **false-positive rate** among valid intervals was 60.4% for LAP and 8.0% for Marg-v; see `results/summaries/null_effect_FP.csv`. These figures are empirical estimates based on R=50 replicates, not claims of nominal 95% calibration.

## Optionally rerun a simulation replicate (computationally expensive)

From the repository root, create a local `runs/` directory (excluded by `.gitignore`) and run e.g.:

```bash
mkdir runs
python code/_protocol_ext_v1.py --scen S2_N500 --backend mv --reps 1 --out runs/S2_N500_mv_rep1.jsonl
```

The protocol filenames, JSON configurations and code bytes are preserved from the accompanying raw archive. Full reproduction can be costly and may depend on the original computation environment. The standalone C1 generator/runner is `code/_protocol_vw40.py` / `code/_protocol_vw40_runner.py`.

## Criterion-peak diagnostics

The original numerical diagnostic archive (with local project-directory strings redacted in two config files) is `results/criterion/criterion_N500_R5_original.zip`. Its associated SHA-256 manifest entry was updated accordingly. After extracting it to a temporary directory, run:

```bash
python code/reproduce/recompute_peaks.py TEMP/criterion_N500_R5 TEMP/corrected
python code/reproduce/plot_corrected.py TEMP/criterion_N500_R5 TEMP/corrected/audit.json TEMP/fig1_criterion_rays
```

Replace `TEMP` with the path to the extracted diagnostic folder's parent. The interpolation correction uses actual, potentially nonuniform grid positions; it preserves the underlying likelihood evaluations. The **corrected** diagnostic values are in `results/criterion/` and should be used instead of old peak summaries stored inside the raw diagnostic ZIP.

## Computational timing

See `results/timing/` and `code/reproduce/summarize_runtime.py`. Recorded CPU-time ratios describe the archived implementation and computational environment; the original archive warns against interpreting these as a universal algorithmic speedup. The optional `check_inner.py` remeasures a subset of likelihood evaluations on the reader's hardware.

## Provenance and verification

- Public-safe raw results archive SHA-256: `3ed26e8f1716ac950b42d4d4a0b2d413d062c60b51970f29f9a0174a7e60c113` (original pre-redaction archive SHA-256: `f50ac0e050c568ed1cdc4f565a559c69bc71a9f7f4d8c77caccb9fe3f350653b`)
- Its internal `inventory.json` lists the scenarios and reports a SHA-256 for the merged main endpoints.
- The included `code/*.py` and `code/*.json` are copied byte-for-byte from the same raw archive.
- `MANIFEST_SHA256.txt` records hashes for other distributed files.
- **Verification status:** Archived summary recomputation and source integrity were tested during this release packaging; real-data refitting and full Monte Carlo refitting were not performed. See `docs/RELEASE_NOTES.md`.

## License and data

Python source: **MIT** (`code/LICENSE`). Results and documentation: **CC BY 4.0** (`results/LICENSE`). See [`LICENSES.md`](LICENSES.md). Do not redistribute any restricted patient-level datasets, unpublished third-party material or credentials. Coauthor approval is required before public release.
