# Gate SB, Step 0 result (27 Dec 2026)

Gate: ../GATE_second_benchmark_27Dec.md (sha256 c8e3c4a0…, frozen 13:18:23 IST). Script: step0_ragbench.py. Output: step0_results.json. Data: RAGBench test split, 12 parquet files from the Hugging Face parquet API (hashes in ragbench_test_parquet_SHA256SUMS.txt). CPU only; no detector scored.

**Outcome: not decided by Step 0. The design has room to compress, so detector scoring is needed (Kaggle).**

| Quantity | RAGBench (Step 0) | RAGTruth (paper) |
|---|---|---|
| Responses (all 12 subsets counted) | 11,802; 1,677 hallucinated (14.2%) | 450 |
| Between-group share of hallucinated–supported pairs | 0.861 | 0.73 |
| Metadata model AUROC on between-group pairs | 0.791 | 0.79 |
| Metadata AUROC within / pooled | 0.572 / 0.761 | — |

Per-subset hallucination rates range from 3.5% (tatqa) to 53.2% (expertqa); all 12 subsets have ≥ 10 of each class, and none is outside the I2 band (0.03–0.6).

## Facts that differ from the draft (recorded; no rule changed)
- Size: 11,802 test responses, not 1,500–2,500. Section 4 fixes the split as released, so all are scored.
- Generators are mixed, not only gpt-3.5-turbo-1106: claude-3-haiku 4,866; gpt-3.5-turbo-0125 4,356; gpt-3.5-turbo-1106 1,059; and the human-written answers of HAGRID (1,318) and ExpertQA (203). Annotators: gpt-4-turbo 10,743, gpt-4o 1,059. The paper must say the subsets differ in generator and annotator as well as domain (adds to the section 5 caveat).
- Runtime (updated estimate, still a guess scaled from M2 timings): about 6× the drafted size, so roughly 2–4 h for LettuceDetect and 3–6 h for HHEM on one T4, more for the long cuad/finqa/tatqa contexts. Plan two kernels (one per detector) on one or two accounts, each with incremental saves; under 12 h each.

## Next
Kaggle token(s) from the author → dry-test the two scoring scripts on fake data and 30 real RAGTruth rows locally (I1), then one kernel per detector. Then apply the frozen rule in section 5.
