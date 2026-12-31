# P5-NAMC Master Checkpoint — v4.1 (Post-v2.1 Paired CSV Validation)

**Checkpoint date:** 2026-12-31  
**Project ID:** P5-NAMC — Reciprocal PINNs Near Movable Singularities  
**Manuscript title:** *Limits of Reciprocal Reparameterization: Failure Modes of PINNs Near Movable Singularities*  
**Author:** Maryam Jalili  
**Status:** v5/v6A raw data and provenance checks PASS; corrected paired CSVs regenerated locally with v2.1; manuscript revision in progress. No new numerical experiments.  
**Primary local root:** `F:\PythonProjects\P5-Q2-Package\01_manuscript\`

---

## 0. Governing state and restart rule

This checkpoint supersedes v4 and v3 for the P5-NAMC project. It is the current project-state reference as of 2026-12-31. Version v4 is retained as a historical record; this v4.1 corrects its near-error sign counts and records the successful v2.1 CSV-generation run.

**Do not rerun numerical experiments at this stage.** The v5 baseline and v6A tolerance-sensitivity runs are retained. The next work is manuscript revision, derived-table cleanup, and final compilation. Any future numerical run requires a separately justified protocol change and an explicit decision to release the current `HOLD`.

Use the raw JSON files and the locally executed audit script as the controlling numerical record. Do not use the inconsistent native-IC columns or group-level `n_worse_err` counts in the currently supplied derived CSV output.

Decisions are recorded using `LOCK`, `KEEP`, `MODIFY`, `REJECT`, and `HOLD`.

**v4.1 update:** The local v2.1 paired-CSV generator has now run successfully. The correct strict-sign near-error count is 39/50 (not 38/50); residual count remains 40/50; the v6A `<=2` iteration count remains 24/50.

## 1. Project state

| Component | Current decision/status | Canonical location / note |
|---|---|---|
| Manuscript TeX v4 | **KEEP as revision base; MODIFY** | `01_manuscript/main - FINAL_Q1_v4.tex`; v6A not yet integrated |
| Compiled manuscript PDF | **NOT COMPILED** | Compile only after patch integration and source audit |
| v5 raw results | **LOCK — content/key audit passed** | `01_manuscript/matrix_results_v5.json` — 100 records |
| v5 training code | **LOCK** | `01_manuscript/experiment_matrix_v5_lbfgs_fix.py` |
| v6A raw results | **LOCK — content/key/provenance audit passed** | `01_manuscript/matrix_results_v6A_tolerance.json` — 50 records |
| v6A training code | **LOCK** | `01_manuscript/experiment_matrix_v6A_tolerance.py` |
| v4 raw results | **KEEP as historical reference** | `01_manuscript/matrix_results_v4.json` |
| M1 multi-seed ablation | **KEEP; separate protocol** | `01_manuscript/data_mapped/M1_multiseed.npz` |
| Table 1 source CSV | **KEEP** | `01_manuscript/table1_exact_medians.csv` |
| v6A audit script | **PASS** | `audit_v6A_json_v2.py` |
| Corrected paired-CSV generator | **LOCK — local run PASS** | `generate_paired_csvs_v2_1.py`; generated four CSVs in `audit_csv_v2_1` |
| v6A text audit report | **Generated locally; content supplied** | `audit_v6A_data.txt` |
| Earlier derived paired CSVs | **REJECT as canonical** | Prior counts and native-IC columns were inconsistent; v2.1 regenerated corrected tables without native-IC comparisons |
| v6.1 tolerance design | **HOLD / historical** | `01_manuscript/experiment_matrix_v6_tolerance_design.py` |
| New numerical experiments | **HOLD** | No new runs approved |
| Target journal | **OPEN** | CNSNS, JCP, or another genuinely suitable target; no journal locked |

## 2. Mathematical problem and formulations

The benchmark initial-value problem is

\[
 y''=y^3,\qquad y(0)=1,\qquad y'(0)=0.
\]

Its positive solution has the first integral

\[
 (y')^2=\frac{y^4-1}{2}
\]

and a finite blow-up time

\[
 t^*=\frac{\Gamma(1/4)^2}{4\sqrt{\pi}}
 \approx 1.8540746773013719.
\]

The numerical reference used by the code is the event-detected DOP853 value at `y=10^6`,

\[
 t^*_{\rm num}=1.854073263088185,
\]

which differs from the analytic value by approximately \(1.4142\times10^{-6}\). The training/evaluation interval ends at 95% of the numerical event time. The error test therefore probes a prescribed near-pole interval; it does **not** discover the singularity automatically.

Four formulations are studied:

1. **Direct:** \(R_y=y''-y^3\).
2. **Logarithmic:** \(\theta=\log y\), with \(R_\theta=\theta''+(\theta')^2-e^{2\theta}\).
3. **Multiplied reciprocal:** \(w=1/y\), with \(R_m=2(w')^2-ww''-1=w^3R_y\).
4. **Regular reciprocal:** \(R_r=w''+w^3\), obtained using the problem-specific first integral. It must be described as **first-integral-assisted**, not as an information-neutral change of variables.

The regular and multiplied formulations reconstruct \(y=1/w\); nonpositive/small reciprocal outputs are separately diagnosed and clipped at `1e-8` for reconstruction in the implementation. The logarithmic formulation reconstructs \(y=e^\theta\).

## 3. v5 baseline protocol and data

### 3.1 Matrix and training settings

The full v5 JSON contains **100 records**:

- 50 `adam` records retained from v4;
- 50 `adam_lbfgs` records rerun under the corrected v5 implementation.

The 50 L-BFGS configurations comprise five setup types (Direct Soft, Direct Hard, Log Soft, Multiplied Soft, Regular Soft), two precisions (FP32/FP64), and five seeds `{42, 7, 123, 2024, 999}`.

Core settings in the supplied v5 code:

- CPU execution;
- network: `1-64-64-64-1`, three hidden `Tanh` layers;
- `N_TRAIN=1000`, `N_VAL=300`;
- Adam learning rate `1e-3`;
- `EPOCHS_ADAM_LBFGS=10000`;
- `LAMBDA_IC=10` for soft-IC training;
- collocation mixture: one-third uniform, one-third quadratic clustering, one-third quartic clustering;
- L-BFGS: `lr=0.1`, `max_iter=500`, `history_size=100`, `line_search_fn="strong_wolfe"`;
- `tolerance_grad=tolerance_change=1e-12`;
- reference evaluation grid: 2001 points; near-pole mask begins at `t >= 0.5*T_STAR`.

### 3.2 v5 correction

The v4 implementation recorded `val_residual` before L-BFGS while `near_pole_rel_err` was evaluated after L-BFGS. The supplied v5 implementation recomputes validation residual after L-BFGS and retains the pre-L-BFGS value in `val_residual_adam`. Therefore, for `adam_lbfgs` runs, v5 `val_residual` and `near_pole_rel_err` refer to the post-L-BFGS model.

### 3.3 Table 1 reference values

FP64 + Adam-L-BFGS, v5 (`tolerance_grad=tolerance_change=1e-12`):

| Formulation | IC treatment | Median near-pole relative error | Min | Max | Max/Min spread |
|---|---|---:|---:|---:|---:|
| Direct | Soft | 8.1983e-1 | 7.95e-1 | 8.33e-1 | 1.05x |
| Direct | Hard | 4.8105e-1 | 3.96e-1 | 5.23e-1 | 1.32x |
| Log | Soft | 1.4534e-1 | 6.68e-2 | 2.32e-1 | 3.48x |
| Multiplied | Soft | 2.7184e-4 | 4.76e-5 | 6.13e-4 | 12.87x |
| Regular | Soft | 3.7540e-4 | 3.56e-5 | 8.68e-4 | 24.40x |

These values are descriptive results for the specified configurations and protocol. In particular, Direct Hard and reciprocal Soft comparisons do not isolate representation alone because their initial-condition treatments differ.

## 4. v6A matched joint-tolerance sensitivity study

### 4.1 Design

v6A reran the same 50 `adam_lbfgs` configuration keys present in v5. The only intended optimization-protocol change was the **joint** change

\[
(\texttt{tolerance\_grad},\texttt{tolerance\_change}):
(10^{-12},10^{-12})\longrightarrow(10^{-6},10^{-6}).
\]

All other core training choices were retained according to the supplied scripts. v6A additionally records closure calls, native-variable IC diagnostics, reciprocal nonpositive/clipping diagnostics, and provenance fields. These post-training checks do not enter the training objective.

### 4.2 Local audit result

The user ran `audit_v6A_json_v2.py` against the local source files and supplied the terminal result:

```text
[PASS] Strict content, key-set, finite-value, tolerance, and hash checks.
[OK] Wrote audit_v6A_data.txt and paired CSV tables ...
```

The generated audit report establishes:

| Check | Result |
|---|---:|
| v5 records | 100 |
| v6A records | 50 |
| v5/v6A matching keys | 50 |
| v5-only keys | 50 (the 50 Adam-only records) |
| v6A-only keys | 0 |
| v6A precision composition | 25 FP32 + 25 FP64 |
| tolerance pair in all v6A records | `(1e-6, 1e-6)` |
| protocol ID uniformity | PASS |
| finite-value / strict JSON checks | PASS |
| script and baseline hash checks | PASS |

**Provenance values confirmed by the local audit:**

```text
v5 script SHA-256:
6f25200a6aa050902abdaa39549bd3680ac8f5f8b8e18c692579ddeb40c841cb

v5 JSON baseline SHA-256:
bd65a8d8e941be4d2dc1f9d1e0a1c166df7a5600d514b4aa60ea6c8a30fac433

v6A script SHA-256:
422c86b270087de2d390b1ff8f1714a6d44393c3f63f6beaa9246e008a57c2d9

v6A protocol ID:
v6A_joint_tolerance_1e-6_residual_checkpoint_v1
```

The local PASS is accepted as the controlling provenance check. The chat transcript alone is not used to recompute source-file byte hashes.

### 4.3 Paired near-pole error results

For each group, the paired fold is

\[
F_g=\operatorname{median}_{s\in g}
\left(\frac{E_{v6A,s}}{E_{v5,s}}\right),
\]

that is, the median of the five same-seed error ratios; it is **not** the ratio of group medians.

| Formulation | Precision | IC | v5 median | v6A median | Median paired fold | Up / down / equal |
|---|---|---|---:|---:|---:|---:|
| Direct | FP32 | Soft | 8.003e-1 | 8.003e-1 | 1.00 | 3 / 0 / 2 |
| Direct | FP32 | Hard | 4.724e-1 | 7.772e-1 | 1.51 | 4 / 0 / 1 |
| Direct | FP64 | Soft | 8.198e-1 | 8.198e-1 | 1.00 | 0 / 0 / 5 |
| Direct | FP64 | Hard | 4.811e-1 | 6.391e-1 | 1.33 | 5 / 0 / 0 |
| Log | FP32 | Soft | 1.940e-1 | 2.846e-1 | 1.53 | 5 / 0 / 0 |
| Log | FP64 | Soft | 1.453e-1 | 4.166e-1 | 2.71 | 5 / 0 / 0 |
| Multiplied | FP32 | Soft | 7.857e-4 | 1.393e-3 | 1.22 | 5 / 0 / 0 |
| Multiplied | FP64 | Soft | 2.718e-4 | 1.136e-3 | 2.95 | 5 / 0 / 0 |
| Regular | FP32 | Soft | 3.337e-4 | 4.553e-4 | 1.22 | 4 / 1 / 0 |
| Regular | FP64 | Soft | 3.754e-4 | 4.124e-4 | 1.09 | 3 / 2 / 0 |

The successful local run of `generate_paired_csvs_v2_1.py` recomputed the signs from full-precision raw values (without rounding or a tolerance). Across all 50 pairs, near-pole error gives **39 increases, 3 decreases, and 8 exact equalities**. This is a strict sign count, not a count of practically or statistically significant degradations; some increases are very small. Direct Soft FP32 has three increases and two exact equalities even though its median paired fold rounds to 1.00. Direct Soft FP64 is exactly unchanged for all five seeds.

### 4.4 Validation residual results

The same post-optimizer validation residual comparison gives **40 increases, 2 decreases, and 8 exact equalities** across 50 pairs. The v2.1 generator independently checked these strict full-precision counts against the expected audit totals.

Group median residual folds (`median of same-seed residual ratios`) from the audit report:

| Formulation | Precision | IC | Median residual fold | Runs with increased residual |
|---|---|---|---:|---:|
| Direct | FP32 | Soft | 1.00 | 3/5 |
| Direct | FP32 | Hard | 6.27 | 4/5 |
| Direct | FP64 | Soft | 1.00 | 0/5 |
| Direct | FP64 | Hard | 3.33 | 5/5 |
| Log | FP32 | Soft | 2.55 | 5/5 |
| Log | FP64 | Soft | 14.10 | 5/5 |
| Multiplied | FP32 | Soft | 1.00 | 3/5 |
| Multiplied | FP64 | Soft | 12.22 | 5/5 |
| Regular | FP32 | Soft | 1.00 | 5/5 |
| Regular | FP64 | Soft | 13.23 | 5/5 |

The fold of 1.00 in some rows is rounded; it does not imply exact equality of all residuals.

### 4.5 L-BFGS iteration behavior

Across all 50 paired L-BFGS runs:

- pooled median `lbfgs_iters_run`: **299.5 in v5** and **36 in v6A**;
- v6A records with `lbfgs_iters_run <= 2`: **24/50**;
- the 24 comprise all 20 Regular/Multiplied runs and four Direct-Hard runs (three FP32 and one FP64);
- Direct Soft retains 379 (FP32) and 414 (FP64) group medians; Log medians decrease but none of its runs has at most two iterations.

Iteration counts and closure-call counts document optimizer behavior; they do **not** identify the internal stopping reason. No `stop_reason`/termination-code field was recorded. It is therefore not established that all 24 cases represent a particular form of premature termination or that one tolerance parameter caused the behavior.

## 5. Direct-versus-Regular configuration contrast

The supplied gap calculation compares **Direct with Hard IC** against **Regular with Soft IC**. It is not a matched-IC estimate of the isolated causal effect of representation.

Using the raw group medians and the ratio

\[
G=\frac{\operatorname{median}(E_{\rm Direct,Hard})}
         {\operatorname{median}(E_{\rm Regular,Soft})},
\]

the consistent values are:

| Precision | v5 (`1e-12` pair) | v6A (`1e-6` pair) |
|---|---:|---:|
| FP32 | 1415.4x | 1707.2x |
| FP64 | 1281.4x | 1549.7x |

The v6A values above are calculated from the unrounded medians shown in Section 4.3. The supplied CSV values `1707.0x` and `1550.1x` differ slightly from these ratios and should not be copied. The qualitative configuration-level contrast remains of order `10^3`, but it must be described with the different IC treatments and first-integral-assisted Regular residual made explicit.

## 6. M1 ablation — separate protocol

M1 comprises five configurations by five seeds, under a protocol different from the main v5/v6A matrix. It is **not** an exact same-protocol decomposition of the v5/v6A study.

| Config | Network output | Loss residual | Median | Spread |
|---|---|---|---:|---:|
| A | `y` | `R_y` | 7.53e-1 | 1.13x |
| B | `y` | `w^3 R_y` | 9.56e-1 | 3.07x |
| C | `w` | `R_w` | 2.92e-4 | 460.75x |
| D | `w` | `R_w/w^3` | 8.21e-1 | 1.44x |
| E | `y` | `R_y/(1+|y|^3)` | 2.91e-1 | 1.63x |

M1 settings previously identified as different include four hidden layers, 2000 collocation points, 30k Adam epochs, scheduler, FP32/default precision, and no L-BFGS. Present M1 as a separate ablation with an explicit protocol limitation.

## 7. Derived CSV quality control and v2.1 regeneration

The earlier derived CSVs supplied in the chat were not accepted as canonical because their group-level sign counts did not agree with full-precision raw comparisons and their native-IC columns were inconsistent with the source JSON/code. The v2.1 generator was subsequently run locally and completed successfully.

### 7.1 Findings in the earlier CSVs

1. Earlier `n_worse_err` group counts summed to 34 and disagreed with strict full-precision comparisons of the raw JSON records.
2. Earlier prose reported 35 increased validation residuals, while the group-level counts and raw pairs give 40 increases.
3. The earlier `v5_ic_val_err` and `v6A_ic_val_err` columns are rejected. The supplied v5 training code does not record `ic_val_err`; the earlier generator's `r5.get("ic_val_err", 0)` would therefore not produce the nonzero v5 values shown in that CSV. The displayed v6A values also did not consistently match the v6A JSON.
4. The gap table's earlier values contained small arithmetic discrepancies. Use the ratios of exact raw group medians in Section 5.

### 7.2 v2.1 generator — local execution PASS

The user ran `generate_paired_csvs_v2_1.py` from `01_manuscript`. The exact terminal output was:

```text
[PASS] 50 paired rows; 10 groups x 5 seeds; key and file-hash provenance checks passed.
Near-error counts use strict full-precision comparisons (no rounding/tolerance).
Near-error signs: {'up': 39, 'down': 3, 'equal': 8}
Residual signs: {'up': 40, 'down': 2, 'equal': 8}
v6A runs with <=2 iterations: 24 / 50
Wrote corrected CSVs to: F:\PythonProjects\P5-Q2-Package\01_manuscript\audit_csv_v2_1
```

The script checks the v5/v6A record counts, unique keys, exact 50-key pairing, v6A protocol and tolerances, the locked v5 JSON hash, and the v6A script hash. It writes four corrected files into the fresh folder `audit_csv_v2_1`:

- `paired_per_seed_v2.csv` — 50 paired records; comparable fields only, including `y0_abs_err`; no native-variable IC comparison columns.
- `paired_summary_by_group_v2.csv` — 10 formulation/precision/IC groups, including strict near-error and residual sign counts.
- `lbfgs_behavior_by_group_v2.csv` — grouped iteration and closure-call summaries.
- `direct_hard_vs_regular_soft_gap_v2.csv` — explicitly labelled descriptive comparison between different IC treatments.

**Status:** CSV generation and the script's embedded consistency checks are PASS according to the user's local terminal output. The CSV files themselves have not been uploaded into this conversation for independent content inspection; use the local v2.1 output folder as the derived-table source and preserve its files unchanged. Record their SHA-256 hashes in the local checkpoint after hashing them.

## 8. Scientific interpretation: allowed and disallowed claims

### 8.1 Adopted interpretation

The study characterizes the sensitivity of these PINN formulations, for this single finite-time blow-up IVP and prescribed training protocol, to representation, precision, IC treatment, seed, and a **joint L-BFGS stopping-tolerance setting**. The v6A results show that changing the two tolerances together can materially alter iteration counts, near-pole errors, and validation residuals in a formulation-dependent way.

The tolerances are deliberately manipulated experimental/algorithmic factors. Avoid calling them an uncontrolled `confound`; use `optimization setting`, `algorithmic hyperparameter`, or `sensitivity factor`.

### 8.2 Claims allowed with qualification

- The joint tolerance change from `(1e-12, 1e-12)` to `(1e-6, 1e-6)` changes the observed L-BFGS iteration behavior in many runs, especially Regular/Multiplied and Direct-Hard cases.
- Near-pole error increases in 39/50 paired runs by strict full-precision sign comparison; validation residual increases in 40/50.
- Sensitivity varies across formulation, precision, and seed; it is not uniform.
- The tested Direct-Hard versus Regular-Soft median contrast remains of order `10^3` under both tolerance pairs, but is a configuration-level contrast, not an isolated representation effect.
- The regular reciprocal residual uses the first integral and is therefore first-integral-assisted.

### 8.3 Claims not allowed

- “The failure is structural, not precision-induced.”
- “FP64 does not help because the representation is fundamentally inadequate.”
- “The tolerance change proves premature termination” or “identifies `tolerance_grad` as the cause.”
- “The 39 increased errors are all materially/statistically significant.”
- “Reciprocal representations are necessary” as a mathematical necessity claim.
- “The Direct/Regular gap proves an isolated representation effect” without accounting for Hard-versus-Soft IC treatment and the first-integral assistance.
- General claims about all PINNs, all singularities, or all reciprocal parameterizations based on this single IVP.

## 9. Manuscript revision state and approved plan

The v4 TeX source remains the archival revision base. It has not been compiled to a new PDF with v6A. Use the corrected companion patch `P5-NAMC_MANUSCRIPT_PATCH_v6A_v2_2026-12-31.tex` on a COPY of the v4 source; do not overwrite the archival source.

Required edits:

1. Insert Section 2.5, `Sensitivity to Joint L-BFGS Stopping Tolerances`, after Section 2.4 and before Discussion.
2. Replace the old Abstract result passage with the tolerance-aware wording in the patch file. It explicitly qualifies the Direct-Hard versus Multiplied-Soft comparison.
3. Replace the old `Why Precision Is Not the Silver Bullet` discussion paragraph with the new joint-tolerance sensitivity paragraph.
4. Replace the Conclusion with the revised multi-factor, protocol-specific conclusion.
5. Search the full source for old overclaims, including `structural failure`, `structural limitation`, `necessary`, `not merely a numerical artifact`, and any unqualified interpretation of the Direct/Regular gap. Review each occurrence in context rather than applying blind global replacement.
6. Preserve the existing correct mathematical derivations, formulation definitions, and non-v6A results unless there is a specific inconsistency.
7. Recompile and inspect all references, labels, figures, tables, bibliography, and PDF output. Do not assume a successful TeX compile guarantees visual correctness.

## 10. Canonical hashes and preservation

```text
matrix_results_v5.json
SHA-256: bd65a8d8e941be4d2dc1f9d1e0a1c166df7a5600d514b4aa60ea6c8a30fac433

experiment_matrix_v5_lbfgs_fix.py
SHA-256: 6f25200a6aa050902abdaa39549bd3680ac8f5f8b8e18c692579ddeb40c841cb

experiment_matrix_v6A_tolerance.py
SHA-256: 422c86b270087de2d390b1ff8f1714a6d44393c3f63f6beaa9246e008a57c2d9

P5_raw_bundle_20261231-153459_459e708a.zip
SHA-256 reported in prior local output:
4DC10362616E1878FE28955647EFD4601F7097349041785526216F58CA4CEEBB

M1_multiseed.npz
SHA-256: 69cd379d8d57437c01f8377e6b59da00b7881c2973df5334d788a94b730f4eac

table1_exact_medians.csv
SHA-256: 07dca34270c9890f059d273d731c629dd2c898f0675c8261df8a05ddef007f54

matrix_results_v4.json (historical)
SHA-256: 11054c966f985d9f51ad6558ed763ce367611035d2910d9a4e6026c612d24816
```

The full v6A JSON hash, revised TeX hash, compiled PDF hash, and any new corrected CSV hashes have not been recorded in this checkpoint. Record them after their actual local creation.

## 11. Immediate next actions

- [ ] Apply the companion manuscript patch to `main - FINAL_Q1_v4.tex` without overwriting the v4 archival copy; create a new named revision.
- [x] Run `generate_paired_csvs_v2_1.py` locally; it passed its strict pairing, hash, and sign-count checks and generated four corrected CSVs in `audit_csv_v2_1`.
- [ ] Run a final source-level claim audit on the new TeX.
- [ ] Compile the manuscript and inspect the PDF, including figures, tables, references, and page count.
- [ ] Compute SHA-256 hashes of the revised TeX, PDF, and corrected CSV files; append them to the checkpoint.
- [ ] Only then perform journal-fit assessment and submission preparation.

## 12. Resume instructions

For a new conversation, provide this checkpoint and the current canonical files. The highest-priority files are:

1. `P5-NAMC_MASTER_CHECKPOINT_2026-12-31_v4_1.md`
2. `matrix_results_v5.json`
3. `matrix_results_v6A_tolerance.json`
4. `experiment_matrix_v5_lbfgs_fix.py`
5. `experiment_matrix_v6A_tolerance.py`
6. current manuscript TeX (v4 base or the newly revised source)
7. current audit report and corrected paired CSVs, once regenerated

Resume instruction:

> Continue P5-NAMC from Master Checkpoint v4.1. Treat v5 and v6A raw JSONs as locked and audited; treat the v2.1 paired CSV generation as locally PASS. Do not run new experiments. Continue with the manuscript patch, derived-table correction, and read-only source/PDF audit.

---

**End of Master Checkpoint v4.1 — 2026-12-31**
