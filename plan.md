## Plan: Detailed Implementation Steps for New DKI Modules

TL;DR - Add a new postprocessing analysis script that constructs a corrected perturbation response matrix, scores candidate competitor species across samples, evaluates functional overlap, and optionally adds network-based side evidence. Keep the core `DKI.py` workflow unchanged and reuse the existing R-based postprocessing style.

**Implementation Steps**

1. Create a new script in the repository root.
   - File: `postprocessing_analysis.R`
   - Purpose: centralize downstream analysis after `DKI.py` prediction.
   - This preserves the existing model pipeline and avoids adding postprocessing complexity to `DKI.py`.

2. Organize `postprocessing_analysis.R` into logical sections.
   - Data input and validation.
   - Module 1: response matrix construction.
   - Module 2: candidate competitor scoring.
   - Module 3: functional overlap analysis.
   - Module 4: network side-evidence analysis.
   - Output writing and summary reporting.

3. Implement data loading and alignment.
   - Read `data/Species_id.csv`, `data/Sample_id.csv`, `data/Ptrain.csv`, `data/GCN.csv`.
   - Read `results/qtst.csv` and `results/qtrn.csv` written by `DKI.py`.
   - Validate matrix dimensions and sample/species ordering.
   - Use `Ptrain` sample columns to confirm that each removal experiment references a valid sample.
   - If needed, add an explicit check that row/column counts are consistent between `Ptrain`, `qtrn`, and `qtst`.

4. Implement Module 1: corrected perturbation response matrix.
   - For each row `k` in `qtst`:
     - determine removed species `i <- Species_id[k]` and original sample `s <- Sample_id[k]`.
     - get `q_i = qtrn[s, ]` as the predicted composition for sample `s` before removal.
     - set `q_i[i] = 0`, renormalize `q_i` to sum to 1 to obtain the control composition `q_control`.
     - set `q_after = qtst[k, ]` as the predicted composition after species removal.
     - compute `response = q_after - q_control` for all species `j`.
   - Save results in two formats:
     - `results/response_matrix.csv`: wide matrix with one experiment per row and one species per column.
     - `results/response_matrix_long.csv`: long-format table with columns `experiment`, `original_sample`, `removed_species`, `target_species`, `response`.
   - Add comments emphasizing that this compares to the control composition, not raw before/after relative abundance.

5. Implement Module 2: cross-sample candidate competitor scoring.
   - Define sample inclusion logic:
     - a species pair `(i, j)` is eligible only when both species are present in the original sample before removal.
     - derive presence from `Ptrain[, sample_s] > 0` or `qtrn[s, ] > 0`.
   - For each ordered pair `(i, j)` where `i != j`:
     - aggregate `response` values across all eligible experiments.
     - compute summary statistics:
       - `n_cooccur` = number of eligible experiments.
       - `n_positive` = count of responses > 0.
       - `prop_positive` = `n_positive / n_cooccur`.
       - `median_positive_response` = median of positive response values.
       - `median_response_all` = median of all responses.
     - derive a composite score, for example:
       - `score = prop_positive * median_positive_response * log10(n_cooccur + 1)`.
   - Implement bootstrap stability estimation:
     - resample eligible experiments with replacement for each pair `B = 200` or `500` times.
     - recompute the composite score per bootstrap replicate.
     - calculate `score_CI_lower`, `score_CI_upper`, and `score_CV`.
   - Save:
     - `results/candidate_competitors.csv` with all summary metrics and bootstrap intervals.
     - optionally, `results/candidate_competitors_top.csv` filtered by thresholds such as `prop_positive >= 0.6`, `n_cooccur >= 5`, and high score.
   - Include comments that this is a candidate ranking, not proof of direct competition.

6. Implement Module 3: functional overlap analysis.
   - Read `data/GCN.csv` as a species-by-feature matrix.
   - Normalize species feature vectors appropriately (e.g., row sum = 1 or unit length) before similarity calculation.
   - Compute cosine similarity for each candidate species pair.
   - Construct a random background distribution of species pairs (e.g. random pairs or all non-candidate pairs).
   - Compare candidate pair functional similarity against background using a rank-sum or permutation test.
   - Save:
     - `results/function_overlap_pairs.csv` with `removed_species`, `target_species`, `function_similarity`, and candidate metrics.
     - `results/function_overlap_summary.csv` with candidate mean similarity, background mean similarity, p-value, and effect direction.
   - Add narrative caution that functional similarity is supporting evidence for overlap, not evidence of actual competition.

7. Implement Module 4: network side-evidence analysis.
   - Add a separate script or section, e.g. `network_side_evidence.R`, to keep optional dependencies isolated.
   - Use R package `SpiecEasi` if available.
   - Input the original abundance matrix `Ptrain.csv` and infer an association network with `spiec.easi()`.
   - Extract network edges and identify species pairs with negative associations.
   - Cross-reference the candidate competitor pairs with negative network edges.
   - Save:
     - `results/network_support.csv` with `removed_species`, `target_species`, `association_strength`, `association_sign`, and `is_negative_edge`.
     - update `results/candidate_competitors.csv` to include a `network_support` or `negative_edge` flag.
   - If `SpiecEasi` is unavailable, document this module as optional and require package installation.

8. Update documentation.
   - Add a new pipeline section to `README.md` describing the four modules, input files, output files, and interpretation guidance.
   - Optionally update `README_zh.md` with the same description in Chinese.
   - Document the execution sequence:
     1. Run `DKI.py` to generate `results/qtst.csv` and `results/qtrn.csv`.
     2. Run `postprocessing_analysis.R`.
     3. Inspect `results/response_matrix.csv`, `results/candidate_competitors.csv`, `results/function_overlap_pairs.csv`, and `results/network_support.csv`.
   - Clearly state that all findings are candidate associations and supporting evidence, not direct causal proof.

9. Verification.
   - Run the new script with existing data and confirm all expected result files are generated.
   - Validate Module 1 by manually checking one removal experiment: `response = qtst - renormalized(qtrn with removed species zeroed)`.
   - Validate Module 2 by checking that `n_cooccur` and `prop_positive` are consistent with the underlying long-format responses.
   - Validate Module 3 by confirming candidate similarity values are within the valid cosine range and that the summary yields a meaningful p-value.
   - Validate Module 4 by confirming `results/network_support.csv` contains negative-edge flags for candidate pairs when a network is inferred.

**Relevant files**
- `DKI.py` — existing model prediction pipeline.
- `postprocessing_analysis.R` — new downstream analysis script.
- `network_side_evidence.R` — optional network evidence script.
- `README.md` / `README_zh.md` — documentation updates.
- `data/GCN.csv`, `data/Species_id.csv`, `data/Sample_id.csv` — input metadata.
- `results/qtst.csv`, `results/qtrn.csv` — DKI prediction outputs.

**Notes**
- This plan keeps all new analysis outside `DKI.py`.
- The response matrix must use a control composition correction, not a naive before/after comparison.
- Candidate competitor scoring must be cross-sample and bootstrap-stabilized.
- Functional and network analyses are supporting evidence only.
