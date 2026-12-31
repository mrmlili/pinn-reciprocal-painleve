# P5-NAMC Final Package

**Project:** Limits of Reciprocal Reparameterization: Failure Modes of PINNs Near Movable Singularities
**Author:** Maryam Jalili (mrmjlili@iau.ac.ir)
**Paper:** main - FINAL_Q1_v7.tex / .pdf
**Built:** 2026-12-31 21:42

## Structure
- 01_paper/ — final manuscript (v7) + 5 figures
- 02_data/ — LOCKED JSON + NPZ + Table 1 CSV
- 03_code/ — all experiment + analysis scripts
- 04_audit_csv/ — paired comparison CSVs
- 05_checkpoints/ — Master Checkpoint v4.1 + Patch v6A v2 + audit data
- 06_response_letter/ — response letter to Q1 reviewer
- 07_environment/ — requirements + environment capture

## Key Numbers (LOCKED)
- v5 baseline: 100 runs (tolerance 1e-12)
- v6A sensitivity: 50 runs (tolerance 1e-6)
- M1 ablation: 25 runs (5 configs x 5 seeds)
- near-pole worse/better/equal: 39/3/8 (n=50)
- residual worse/better/equal: 40/2/8 (n=50)
- v6A runs at <=2 iterations: 24/50
- Best v5 seed (Regular FP64, seed 2024): 3.56e-5 -> 4.22e-4 (11.86x worse)

## Scientific Framing (adopted)
- Multi-factor sensitivity: representation, precision, tolerance, seed interact
- No single binary explanation ('structural' vs 'precision') is sufficient
- Tolerance is an algorithmic hyperparameter deliberately varied in v6A

## Paper Status
- v7 compiled successfully (17+ pages)
- All reframe items applied
- Table 3 (tolerance) with W/B/E column
- Figure 5 (tolerance sensitivity) with paired plot
- Ready for Q1 submission
