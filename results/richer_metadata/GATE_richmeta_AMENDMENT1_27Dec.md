# Gate RM, Amendment 1 (27 Dec 2026), written after the I0 STOP and before any amended run.
Change of instrument only: use the paper's own tool, baseline-increment 0.13.0, with the same flags as the paper (--label hallucinated --group response --strata task_type --perm-strata task_type), on in_p.csv.
- I0': with --baselines task_type,log_words,n_chunks the tool must reproduce the paper's refit increments within 0.005 (same instrument).
- M1': --baselines task_type,log_words,n_chunks,tXlw_<task>,tXnc_<task> (interaction columns = task dummy × log_words and × n_chunks, added to the CSV).
- M2 (boosted trees) is dropped: the tool fits logistic baselines only.
Decision rule unchanged: ROBUST if the increment changes by ≤ 0.02 and whether its 95% interval excludes zero is unchanged; else FRAGILE.
