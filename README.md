# stroke-mi-period-detection-benchmark

Analysis code and per-patient results for:

> **Benchmarking motor-imagery period detection in stroke EEG across four public datasets: fixed rules, trained classifiers, calibration budgets and a specificity audit.** Yao Xie and Lirui Sun, School of Information Science and Technology, University of Science and Technology of China, 2026 (manuscript submitted).

The study compares a fixed C3/C4 power rule, two-feature LDA, CSP+LDA and an untuned Riemannian tangent-space classifier for detecting cued motor-imagery periods in four public stroke EEG datasets, under one leakage-controlled protocol (physical-trial folds, out-of-sample reference estimation, time-prefix evaluation across sessions), and audits how spatially and physiologically specific the discrimination is.

## What is here

| Path | Content |
|---|---|
| `code/` | All analysis, statistics, figure and supplement scripts (Python; comments partly in Chinese) |
| `results/` | Per-patient result files (JSON) for every analysis, the statistical families, the duplicate audit, and the final figures (`results/figs_paper2/`) |
| `results/tianjin/*_full.json` | Tianjin results **before** excluding duplicated records; the files without `_full` are the main (filtered) analysis |
| `docs/` | Generated tables: single-source number table (`numbers_paper2.md/json`), statistical families (`tables_paper2.md`, `tianjin_stats.md`, `strengthen_stats.md`), duplicate audit and its sensitivity, and the supplementary material in Markdown (`paper2_supplement.md`: S1–S9 as submitted; `paper2_supplement_R1.md`: S1–S10 of the revised manuscript) |
| `data/README.md` | Where to download the four datasets (not redistributed) and the expected folder layout |
| `reproduce.sh` | The pipeline: `stage1` (needs the datasets) and `stage2` (from the JSON files in `results/`) |

Some intermediate tables in `docs/` carry Chinese row labels; the English versions of all tables are in `docs/paper2_supplement.md`.

## Quick check (no data needed)

```bash
pip install -r requirements.txt          # Python 3.11; versions as used for the paper
bash reproduce.sh stage2
git status                               # should show no changes
```

Stage 2 recomputes all statistical families (patient-level Wilcoxon signed-rank tests with Holm correction, patient-bootstrap intervals, Hodges–Lehmann estimates), the number table, the figures and the supplementary Markdown from the result files, including the v1.1.0 and v1.1.1 additions. Before release this was run in a clean copy and reproduced every committed table byte-for-byte and every figure pixel-for-pixel.

## Full pipeline

1. Download and extract the datasets as described in `data/README.md`.
2. `bash reproduce.sh all` (stage 1 takes several hours on 8 cores). Stage-1 commands are taken from the scripts' documented options and the settings recorded in the result files; the main acute analyses use the cue reference (`REST_MODE=cue`), the main paretic-hand analysis the late rest windows (`SF_REST=late`), and the main lower-limb analysis the raw release (`LL_SRC=raw`).

Main scripts: `stroke_mi_vs_rest.py` (acute), `stroke_chronic_mi_vs_rest.py` (chronic), `tianjin_analysis.py` (lower-limb and paretic-hand), `paper2_followups.py`, `rule_montage_variants.py`, `paper2_strengthen.py` (Riemannian baseline, band/occipital, lateralisation, EOG regression, filter transient, held-out window sensitivity), `baseline_stroke.py` (re-implementation of the original left/right baselines), `duplicate_audit.py` and `apply_exclusions.py`.

## Analyses added in revision (v1.1.0)

Version 1.1.0 adds the analyses of Section 3.7 and Supplementary S10 of the revised manuscript; nothing of v1.0.0 is changed, and the new loader reproduces the per-patient rule and Riemannian AUCs of the main analysis exactly (`code/r1_aggregate.py regress`).

| Path | Content |
|---|---|
| `code/r1_analyses.py` | Per-patient analyses: equal tuning budget (nested), MI windows excluding the first 2 s, alternative reference window, window-position contrast, label permutation, operating points at training-fold thresholds, artefact controls (55–95 Hz proxy, amplitude trimming, EOG regression in the Tianjin data), profile of the central-beta increment, filter transient × reference-window position |
| `code/r1_aggregate.py` | `regress`, `summary` (patient-level means, bootstrap intervals, signed-rank tests), `loso` (leave-one-patient-out, with and without recentring), `power` (sensitivity of the lateralisation test) |
| `code/make_supplement_r1.py`, `code/make_fig_r1_folds.py` | Supplementary S10 (Markdown) and Fig. 8 |
| `results/paper2_r1/` | Per-patient JSON files, `summary.json`, `loso_*.json`, `loso_paired.json`, `power.json` |
| `docs/paper2_supplement_S10.md`, `docs/r1_stats.md` | Generated tables (the second has Chinese row labels) |

The per-patient `.npz` files (window covariances, about 140 MB) needed by `loso` and `power` are not stored; `bash code/run_r1_queue.sh` regenerates them from the datasets. The key `evoked_removed` in the per-patient JSON files is **not used**: subtracting class-position mean waveforms creates separability by itself (random pseudo-classes: AUC 0.43 → 0.55), so that analysis was discarded.

## Changes in v1.1.1

Version 1.1.1 accompanies the revised manuscript. The per-patient result files of v1.0.0 and v1.1.0 are unchanged.

**Added**

| Path | Content |
|---|---|
| `code/r1_artefact_rules.py`, `results/paper2_r1/artrules/`, `results/paper2_r1/artrules_summary.json` | Amplitude trimming and EOG regression applied to the two rules of the specificity audit themselves, the distal rule and the occipital-alpha rule (Supplementary S10.8); the script checks its per-patient values against the existing result files |
| `code/r1_aggregate.py timing`, `results/paper2_r1/sf_event_timing.json` | Recorded interval between the rest marker and the MI marker in the paretic-hand data (S10.5) |
| `code/r1_aggregate.py permfold`, `results/paper2_r1/permfold_*.json` | Pooled and fold-wise AUC under label permutation (S10.7; needs the `.npz` files) |
| `results/paper2_r1/splithalf_sf_dedup.json` | Held-out sensitivity of the paretic-hand reference windows on the 22 patients of the main analysis (S10.12) |

**Changed in the statistics of the added analyses** (`code/r1_aggregate.py`; `summary.json`, `loso_paired.json` and `power.json` regenerated). Paired differences are rounded to 12 decimals before zero differences are discarded, and signed-rank tests with at most 25 non-zero differences use an exact distribution that remains exact with tied ranks. The lateralisation sensitivity analysis also reports the rejection proportion at the Bonferroni threshold of the test family. The withdrawn `evoked_removed` variant is no longer computed.

**Corrections.** `docs/paper2_supplement.md` is kept as generated for the submitted manuscript. `code/make_supplement_r1.py` applies the following corrections in place when it builds `docs/paper2_supplement_R1.md`:

- S9.6: two-feature LDA for left-versus-right imagery in the acute data (AUC 0.450) does not survive correction (unadjusted p = 0.007, Holm p = 0.068 in family G1); the text had "significantly below 0.5 (Holm p = 0.047)". The table of family G1 in S8 was correct. The confidence interval of the central-beta-minus-occipital-alpha rule difference is −0.029 to +0.043.
- S9.7: the range of the fixed rule and the proportion above 0.7 are given for the 22 patients of the main paretic-hand analysis (0.601–0.773; 15/22) instead of all 24 released records.
- S8 and S9.5: the paretic-hand rows of the split-half tables are labelled as computed on all 24 released records; the result for the 22 patients is in S10.12.
- S4, last paragraph: evaluation sets of the table stated; placeholder removed.
- S7, families F56–F58 and F61–F63: the equal-channel-number Riemannian comparison in the two Tianjin datasets used **eight** channels per subset, not nine (CPz is the recording reference and is not among the 59 channels; `tianjin_analysis.py` therefore compares eight central with the first eight distal channels). The row labels are corrected; the values are unchanged.

**CSP covariance regularisation.** The term 10⁻⁶·tr(C)/n·I is used in `stroke_chronic_mi_vs_rest.py`, in `tianjin_analysis.py` and in all analyses of `r1_analyses.py`; `stroke_mi_vs_rest.py` (acute data, main text and S1–S9) does not use it. With the term, three acute per-patient CSP+LDA AUCs change by at most 0.000625 and the acute mean by less than 0.00001 (S10.2).

## Data integrity note

A signal-level audit found point-wise identical recordings under different patient identifiers in the two Tianjin releases (lower-limb `sub-23`/`sub-24` pre-training; paretic-hand `sub-21`/`sub-22` pre-training) and an identical follow-up/post-training pair (paretic-hand `sub-02`). The main analysis excludes them; see `data/README.md` and Supplementary S6.6.

## Citation

Please cite the paper (once published), this software archive (see `CITATION.cff`) and the four datasets listed in `data/README.md`.

## Licence

Code and result files: MIT (see `LICENSE`). The datasets keep their original CC BY licences.
