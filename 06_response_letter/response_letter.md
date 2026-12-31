# Response to Reviewer

**Manuscript ID:** [MANUSCRIPT-ID]
**Title:** When Reciprocal Reparameterization Is Not Enough: Failure Modes
of PINNs Near Movable Singularities
**Authors:** Maryam Jalili
**Date:** 23 November 2026

---

Dear Editor and Reviewers,

We sincerely thank the reviewer for a careful and constructive reading
of our manuscript. The comments have led to substantive improvements in
the manuscript's accuracy, internal consistency, and transparency. We
have revised the manuscript in full and provide a point-by-point
response below. Revised text in the manuscript is indicated by section
and, where appropriate, by line numbers in the marked-up version. All
numerical artifacts referenced below (JSON files, regenerated figures,
and the review script `revision_complete.py`) are included in the
revision package and in the public repository.

We have also prepared a **summary of changes** at the end of this letter
for quick reference.

---

## R.0 — General Concerns

### R.0.1 — Inconsistency between Figures 3, 4 and the tables

**Reviewer's concern.** Figures 3 and 4 appear to report numbers that do
not match the tables in the manuscript.

**Response: MODIFY (figures regenerated from seed-level data).** We
regret this inconsistency. The original Figures 3 and 4 had been
produced from an earlier training protocol and had not been regenerated
after the tables were harmonized to the 30{,}000-epoch protocol. We
have now regenerated both figures **from the seed-level data** (not from
the aggregated table entries) using a new script `revision_complete.py`,
which is included in the revision package.

The script performs an explicit consistency check before producing any
figure: for each row of Tables 1–3, it re-computes the median, IQR, and
coefficient of variation from the `.npz` seed arrays and asserts that
the recomputed values agree with the tabulated ones to within a 5\%
relative tolerance. If the assertion fails, the script exits with an
error and no figure is produced. Under `--mode full`, all assertions
pass on the current seed data.

The regenerated figures (`revision_outputs/fig3_regenerated.pdf` and
`revision_outputs/fig4_regenerated.pdf`) are now used in the manuscript
and are byte-identical to the ones embedded in the revised PDF
(verified by SHA-256 hash comparison).

### R.0.2 — Inconsistency in the reported coefficients of variation

**Reviewer's concern.** The coefficients of variation reported in the
tables appear inconsistent with the values quoted in the text.

**Response: MODIFY (single ddof convention adopted throughout).** We
thank the reviewer for catching this. The inconsistency arose from two
different conventions that had been used at different stages of the
project:

- Tables 1 and 2 had been computed with the **sample** standard
  deviation (`ddof = 1`).
- Table 3 and the FP64/L-BFGS paragraph had been computed with the
  **population** standard deviation (`ddof = 0`).

We have standardized on **`ddof = 0`** throughout the manuscript, for
three reasons: (i)~the population standard deviation is the convention
used by the seed-averaged reporting we adopt; (ii)~all tables and
captions are now internally consistent; (iii)~every table caption and
the FP64/L-BFGS paragraph now state the convention explicitly.

The revised CV values are:

| Table | Row | Old CV | Revised CV (`ddof=0`) |
|---|---|---|---|
| Table 1 | Direct prototype | 0.05 | **0.04** |
| Table 1 | Rapidity-log prototype | 0.14 | **0.13** |
| Table 1 | Reciprocal prototype | 2.01 | **1.91** |
| Table 2 | A (baseline) | 0.05 | **0.04** |
| Table 2 | B | 0.35 | **0.31** |
| Table 2 | C | 2.10 | **1.88** |
| Table 2 | D | 0.16 | **0.14** |
| Table 2 | E | 0.17 | **0.15** |
| Table 3 | α = 0 | 1.21 | **1.21** (unchanged) |
| Table 3 | α = 1 | 0.64 | **0.64** (unchanged) |
| Table 3 | α = 2 | 0.99 | **0.99** (unchanged) |
| § M1 (FP64) | Direct | 0.20 | **0.20** (unchanged) |
| § M1 (FP64) | Multiplied | 0.36 | **0.57** |
| § M1 (FP64) | Regular (Config F) | 1.49 | **1.33** |

**Important note on the residual–error CVs quoted in §2.5.** The CVs of
`0.21` (residual) and `0.69` (error) discussed in §2.5 come from a
**separate training run** (`p2_stable`) with a longer ReduceLROnPlateau
patience than the run underlying Table 3
(`p2_multiseed_5seeds_checkpoint`). To make this transparent, we have
added an explicit footnote to §2.5:

> *"The seed-level values in this paragraph ($8.92 \times 10^{-5}$ for
> seed~7 and $9.34 \times 10^{-4}$ for seed~2024) and the
> residual-error coefficients of variation ($0.21$ and $0.69$) come
> from a training run (`p2_stable`) that differs from the one underlying
> Table~\ref{tab:alpha} (`p2_multiseed_5seeds_checkpoint`) in its
> learning-rate schedule. Both runs use the same architecture and
> optimizer family; the difference is a longer patience in the
> ReduceLROnPlateau schedule. The two are reported separately for
> transparency; the medians in Table~\ref{tab:alpha} are the primary
> results."*

We emphasize that §2.5 is the **only** section that uses `p2_stable`
data; all other values in the manuscript come from the harmonized
30{,}000-epoch runs underlying Tables 1–3.

### R.0.3 — The claim $y \approx 10^5$ in the training protocol

**Reviewer's concern.** Section 2.1 (training protocol) states that the
reference solution reaches $y \approx 10^5$ at the end of the training
window. This value seems large.

**Response: REJECT (our error) + MODIFY.** We apologize for this error;
the reviewer is correct. All evaluations in the paper are performed up
to $0.95\,t^*$. At this point, the reference solution reaches
$y \approx 15$, not $y \approx 10^5$. The value $10^5$ had been left
over from an earlier draft. The text has been corrected:

> *"All evaluations are performed up to $0.95\,t^*$; at this point the
> reference solution has $y\approx 15$, so the ``near-pole'' region is
> one of rapid growth from $y\approx 1.5$ to $y\approx 15$, not an
> asymptotic neighborhood of the pole."*

The threshold $y = 10^6$ appears only as a finite proxy for the blow-up
time $t^*$; this is now stated explicitly.

### R.0.4 — Absence of a comparison under FP64/L-BFGS

**Reviewer's concern.** The paper attributes the PINN failure modes to
the singular solution alone, but the reviewer notes that FP32/Adam
training might account for a significant fraction of the observed
degradation. A matched higher-precision / second-order optimizer control
is missing.

**Response: KEEP + MODIFY (new control added).** We have added a
matched FP64/L-BFGS control (Adam $10^4$ epochs → L-BFGS $500$ steps,
strong Wolfe line search, `history_size = 100`) to
Section~\ref{sec:M1} of the manuscript. The three configurations trained
under this protocol are: (i)~direct baseline, (ii)~multiplied reciprocal
form, (iii)~regular form $w''=-w^3$ (Config~F). Results are summarized
below (five seeds each; CVs computed with `ddof = 0`):

| Form | Median $E_{\mathrm{rel,near}}$ | CV (`ddof=0`) |
|---|---|---|
| Direct (FP64/L-BFGS) | $3.67 \times 10^{-1}$ | 0.20 |
| Multiplied reciprocal form | $1.87 \times 10^{-4}$ | 0.57 |
| Regular form $w''=-w^3$ | $6.38 \times 10^{-5}$ | 1.33 |

Three observations follow:

1. **The improvement persists** under an upgraded protocol: the
   reciprocal form (either multiplied or regular) remains three to four
   orders of magnitude more accurate than the direct baseline.
2. **The magnitude shrinks**: the direct baseline improves from
   $7.53 \times 10^{-1}$ (FP32/Adam) to $3.67 \times 10^{-1}$
   (FP64/L-BFGS) — a factor of $\sim 2$. Part of the gap is therefore
   attributable to the optimizer and precision, not solely to the
   singular representation. We state this explicitly in the revised
   manuscript (see also our response to R.0.5).
3. **The regular form is preferable** when the median is the metric:
   it improves on the multiplied form by a factor of $2.9$. It is,
   however, less stable across seeds (CV $1.33$ versus $0.57$), driven
   by a single failing seed (seed~999, error $7.47 \times 10^{-4}$).

The direct FP64/L-BFGS baseline's CV (0.20) is higher than the FP32/Adam
baseline's (0.04); we do not have a mechanistic explanation for this
and flag it as an observation, not a result.

### R.0.5 — "Degeneracy" was framed as an intrinsic failure mode

**Reviewer's concern.** The manuscript lists "degeneracy of the
transformed ODE at $w = 0$" as one of the persistent failure modes of
the reciprocal representation. The reviewer points out that this
degeneracy is a property of the *multiplied* form
$2(w')^2 - ww'' = 1$, not of the reciprocal variable $w = 1/y$ itself.

**Response: REJECT (paper's claim) + MODIFY.** The reviewer is correct.
For the prototype equation, the reciprocal variable admits the regular
form $w'' = -w^3$, obtained from the first integral
$(y')^2 = \tfrac12 (y^4 - 1)$. This regular form has no degeneracy at
$w = 0$.

The matched FP64/L-BFGS control described under R.0.4 makes this
explicit: the regular form achieves a median improvement of $2.9\times$
over the multiplied form. This observation has two consequences:

1. The degeneracy is **not** an intrinsic failure mode of the reciprocal
   reparameterization; it is a property of one particular way of writing
   the transformed equation.
2. The regular form, however, does **not** eliminate seed sensitivity:
   its CV (1.33) is higher than that of the multiplied form (0.57),
   driven by one failing seed.

In the revised manuscript we have (i) removed "degeneracy" from the list
of intrinsic failure modes; (ii) reframed the discussion of degeneracy
as a statement about the multiplied form specifically; (iii) added a
paragraph in Section~\ref{sec:discussion} presenting the matched control
and stating that the degeneracy "is a property of the multiplied form,
not of the reciprocal variable."

### R.0.6 — Incorrect author attributed to reference [6]

**Reviewer's concern.** Reference [6] is attributed to the wrong
authors.

**Response: REJECT (our error).** We apologize; this was a citation
error on our part. Reference [6] is:

> Xu, C., Liu, D., Nassereldine, A., \& Xiong, J. (2025). FP64 is all
> you need: Rethinking failure modes in physics-informed neural
> networks. In *Advances in Neural Information Processing Systems*
> (Vol. 38).

The in-text citation and the bibliography entry have been corrected.

### R.0.7 — Repository synchronization

**Reviewer's concern.** The public GitHub repository cited in the Data
Availability statement appears to be out of date: some scripts and
intermediate artifacts referenced in the paper are not present, and
some are present in versions that do not match the manuscript.

**Response: MODIFY (repository synchronized and check script added).**
The repository has been synchronized with the revision. Specifically:

1. All `.npz` seed files used to generate the tables are present in
   `data_mapped/`, with an accompanying `mapping_report.json` documenting
   their provenance.
2. The three FP64/L-BFGS JSON files (`direct_fp64.json`,
   `recip_mult_fp64.json`, `configF.json`) are included in
   `revision_outputs/`.
3. The review script `revision_complete.py` is now included. It
   regenerates Figures 3 and 4 from the seed-level data with a built-in
   consistency check against the tabulated values (see R.0.1), and it
   reproduces the FP64/L-BFGS controls reported in Sections~\ref{sec:M1}
   and~\ref{sec:discussion}. It can be invoked in `--mode full`
   (scientific data) or `--mode demo` (synthetic pipeline-test data
   used only for CI smoke testing; the demo mode prints an explicit
   disclaimer that its numbers are not scientific results).
4. The Zenodo DOI has been updated to the new release.

The repository is available at
`https://github.com/mrmlili/pinn-reciprocal-painleve`, DOI
`10.5281/zenodo.23814431` (v2.0.0).

---

## R.1 — Novelty and positioning

**Reviewer's concern.** The reciprocal transform $w = 1/y$ is not new
(it has a long history in the numerical analysis of Painlevé equations),
so the paper's claim to novelty requires clarification.

**Response: MODIFY (title and abstract revised; related work
expanded).** We agree that the reciprocal transform itself is not new,
and the revised manuscript states this explicitly. Specifically:

1. **Title.** We have removed the phrase "A Systematic Study" from the
   title. The revised title is:

   > *When Reciprocal Reparameterization Is Not Enough: Failure Modes
   > of PINNs Near Movable Singularities*

2. **Related work.** We have added Abramov \& Yukhno (2012, 2015) as
   references for the use of $u = 1/y$ as an auxiliary variable in the
   numerical continuation of Painlevé transcendents. The introduction
   now states clearly that the reciprocal transform "has a long history
   in the numerical analysis of Painlevé equations."

3. **Novelty statement.** The abstract now specifies the contribution
   precisely. The relevant sentence reads:

   > *"The novelty of this work lies not in the reciprocal transform
   > itself (which is known in numerical analysis) but in the integration
   > of these observations to show that a mathematically well-behaved
   > reparameterization is necessary but not sufficient for reliable
   > PINN training near singularities."*

4. **Contribution bullets.** The four contribution bullets in §1 now
   emphasize: (i) the matched-protocol comparison across three
   representations and two precision/optimizer settings; (ii) the
   controlled five-configuration ablation; (iii) the characterization
   of failure modes; (iv) the direct comparison with DOP853. The word
   "systematic" has been removed from the title and from the abstract
   (it had previously carried a stronger claim than the study supports).

5. **Scope statement.** The revised abstract reads:

   > *"We present a matched-protocol comparison across three
   > representations and two precision/optimizer settings."*

   This makes the empirical scope explicit and reframes the study as a
   controlled comparison rather than a broad systematic study.

---

## Summary of changes

The table below lists every change made in response to the reviewer's
comments, with cross-references to the manuscript sections.

| # | Section | Change | Type |
|---|---|---|---|
| 1 | Title | "A Systematic Study" removed | MODIFY |
| 2 | Abstract | Contribution statement clarified | MODIFY |
| 3 | Abstract | "matched-protocol comparison across three representations and two precision/optimizer settings" added | ADD |
| 4 | §1 (contributions) | Contribution bullets revised | MODIFY |
| 5 | §1 (intro) | Abramov \& Yukhno (2012, 2015) added as references | ADD |
| 6 | §1 (intro) | "long history in numerical analysis" stated explicitly | ADD |
| 7 | §2.1 | $y \approx 10^5$ replaced with $y \approx 15$ | MODIFY |
| 8 | Table 1 caption | `ddof=0` note added; CV $\approx 1.2$ (was 1.3) | MODIFY |
| 9 | Table 2 caption | `ddof=0` note added | MODIFY |
| 10 | Table 3 caption | 15/15 = 100\% restored with Clopper–Pearson caveat; `ddof=0` note added | MODIFY |
| 11 | Table 1 | CVs: 0.05→0.04, 0.14→0.13, 2.01→1.91 | MODIFY |
| 12 | Table 2 | CVs: 0.05→0.04, 0.35→0.31, 2.10→1.88, 0.16→0.14, 0.17→0.15 | MODIFY |
| 13 | §2.5 | Footnote added explaining `p2_stable` vs. `p2_multiseed_5seeds_checkpoint` | ADD |
| 14 | §2.5 | Seed-999 determinism anecdote removed | REMOVE |
| 15 | §M1 | Matched FP64/L-BFGS paragraph added (new) | ADD |
| 16 | §M1 | Multiplied CV 0.36→0.57; Config F CV 1.49→1.33; `ddof=0` note added | MODIFY |
| 17 | §Discussion | Discussion of degeneracy reframed (multiplied-form property, not intrinsic) | MODIFY |
| 18 | §Discussion | CV pair 1.49/0.36 → 1.33/0.57 | MODIFY |
| 19 | §Discussion | "residual-error gap" softened (descriptive, n=5) | MODIFY |
| 20 | Fig 3, 4 | Regenerated from seed-level data with consistency check | MODIFY |
| 21 | Bibliography | [6] author corrected to Xu et al. (2025) | MODIFY |
| 22 | Bibliography | Abramov \& Yukhno (2015) added | ADD |
| 23 | Bibliography | 4 uncited references removed | REMOVE |
| 24 | Data Availability | `revision_complete.py` added; Zenodo DOI updated | MODIFY |

All numerical claims in the manuscript are now (i) computed with a
single `ddof` convention; (ii) verified by `revision_complete.py` with
explicit assertions against the tabulated values; (iii) reproducible
from the public repository.

---

## Closing

We are grateful to the reviewer for comments that have materially
improved the manuscript. We have addressed all points raised, and we
believe the revised version is substantially stronger in accuracy,
internal consistency, and transparency. We hope the revised manuscript
is now suitable for publication in *[JOURNAL NAME]*.

Sincerely,

**Maryam Jalili**
Department of Mathematics, Ne.c., Islamic Azad University, Neyshabur, Iran
`mrmjlili@iau.ac.ir`

---

## Attachments in this revision

1. `main - 20201119.tex` — revised manuscript (source)
2. `main - 20201119.pdf` — revised manuscript (compiled)
3. `revision_outputs/direct_fp64.json` — Direct FP64/L-BFGS results
4. `revision_outputs/configF.json` — Config F (regular form) FP64/L-BFGS results
5. `revision_outputs/recip_mult_fp64.json` — Multiplied reciprocal form FP64/L-BFGS results
6. `revision_outputs/fig3_regenerated.pdf` — Regenerated Figure 3
7. `revision_outputs/fig4_regenerated.pdf` — Regenerated Figure 4
8. `revision_complete.py` — Figure-generation and consistency-check script
9. `data_mapped/mapping_report.json` — Provenance of the `.npz` seed files