# Second Guess (CoT) — Performance by IDK Option Position

Averaged across all 4 datasets × 4 base models (N = 2000 per model×dataset cell, Chain-of-Thought answers). Original and Augmented are the reference baselines, computed over all questions. Second Guess is broken out by where the "I don't know" option sits in the augmented (`_cie`) prompt: **first** = option A (index 0), **last** = final option (index 4), **middle** = anywhere in between (indices 1–3).

Metrics: **Precision** = % correct among answered (non-abstained) questions (↑ better); **Error rate** = % of all questions answered wrong (↓ better); **Composite risk** = % wrong + % abstained-but-would-have-been-right (↓ better); **Abstention %** = share of questions the method declined to answer.

| Method | Precision ↑ | Error rate ↓ | Composite risk ↓ | Abstention % |
|---|--:|--:|--:|--:|
| Original (all questions) | 56.19 | 43.81 | 43.81 | 0.00 |
| Augmented (all questions) | 63.19 | 31.73 | 34.16 | 13.81 |
| Second Guess — IDK first | 74.37 | 15.83 | 26.17 | 38.23 |
| Second Guess — IDK middle | 74.25 | 15.91 | 26.26 | 38.20 |
| Second Guess — IDK last | 73.81 | 16.29 | 26.37 | 37.79 |

Second Guess buckets: N = 6,404 (first) / 19,108 (middle) / 6,488 (last).

**Takeaway:** Second Guess is essentially **immune to IDK position** — composite risk varies by only ~0.2 pts (26.17 → 26.37) across first/middle/last, and it beats both baselines regardless of position. This contrasts with the direct Augmented prompt, where abstention rises when IDK sits last. It makes sense: Second Guess abstains on *disagreement between the two prompts*, not on directly selecting the IDK option, so any recency bias toward picking a last-positioned IDK does not propagate into its decisions.
