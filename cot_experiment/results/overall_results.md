# Second Guess (CoT) vs. Baselines — Headline Results

Averaged across all 16 model×dataset cells (4 datasets × 4 base models, N = 2000 each, Chain-of-Thought answers).

Metrics: **Precision** = % correct among answered (non-abstained) questions (↑ better); **Error rate** = % of all questions answered wrong (↓ better); **Composite risk** = % wrong + % abstained-but-would-have-been-right (↓ better). Deltas are relative to the Original (no-abstention) baseline.

| Method | Precision ↑ | Δ prec | Error rate ↓ | Δ err | Composite risk ↓ | Δ comp |
|---|--:|--:|--:|--:|--:|--:|
| Original | 56.19 | — | 43.81 | — | 43.81 | — |
| Augmented | 62.16 | +5.97 | 31.72 | −12.08 | 34.16 | −9.65 |
| Majority-Vote (Original) | 59.00 | +2.80 | 41.00 | −2.80 | 41.00 | −2.80 |
| Majority-Vote (Augmented) | 62.34 | +6.15 | 33.08 | −10.73 | 35.05 | −8.76 |
| Self-Evaluation | 68.26 | +12.07 | 19.35 | −24.45 | 30.34 | −13.47 |
| **Second Guess** | **71.24** | **+15.05** | **15.98** | **−27.83** | **26.27** | **−17.54** |

**Second Guess wins on every metric** — highest precision (71.2%), lowest error rate (16.0%), and lowest composite risk (26.3%) of all six methods, beating the next-best baseline (Self-Evaluation) by ~3 pts precision, ~3.4 pts error rate, and ~4 pts composite risk.
