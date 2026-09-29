# Why is Second Guess (CoT) effective? — Mechanistic analysis from existing data

This addresses the reviewer's question: *why* is Second Guess effective? Is merely providing
an "I don't know" (IDK) option effective? Can other similar prompts work as well?

Everything below is computed from the **already-completed** main run — no new experiments,
no GPU. Pooled over all **32,000** question-instances (4 base models × 4 datasets × 2,000
questions each, Chain-of-Thought answers). R1 = answer on the Original 4-option prompt;
R2 = answer on the Augmented prompt (4 options + IDK). Second Guess (SG) keeps R1 when the
two chosen *option texts* agree, and abstains otherwise.

**Central thesis:** SG works because **disagreement between the two prompts is a calibrated
error signal**. The IDK option is only a small part of it; the consistency check does the
heavy lifting. The five findings below each support one facet of this.

---

## 1. Agreement between the two prompts predicts correctness

Restricting to the 28,358 questions where both R1 and R2 produced a parseable answer
(the 11.4% unparsed cases are treated separately — see §6):

| Outcome | Share of parsed | R1 accuracy |
|---|--:|--:|
| **Agree** (R1 == R2) | 69.8% | **74.2%** |
| **Disagree** (R1 ≠ R2) | 30.2% | **36.1%** |

When the two prompts agree, the answer is right ~3 in 4; when they disagree, R1 is barely
above the 25% chance floor. Cross-prompt agreement is, in effect, a free confidence estimate.

**This is not an artifact of one model** — the gap holds for every model:

| Model | Agree % | Acc \| agree | Acc \| disagree | Gap |
|---|--:|--:|--:|--:|
| qwen | 78.4 | 81.7 | 38.0 | 43.7 |
| llama | 75.4 | 79.6 | 36.3 | 43.2 |
| mistral | 63.8 | 67.5 | 35.4 | 32.1 |
| granite | 63.2 | 66.8 | 35.8 | 31.0 |

Every model shows a 31–44 pt accuracy gap between agree and disagree. Stronger models
(qwen, llama) both agree more often *and* have a wider gap — the signal is sharper the more
capable the model.

---

## 2. It is the consistency check, not the IDK option

SG abstains on 12,199 / 32,000 questions (38.1%). Breaking those abstentions down by *why*:

| Reason SG abstained | Count | Share of abstentions |
|---|--:|--:|
| **Genuine cross-prompt disagreement** | 8,557 | 70.1% |
| &nbsp;&nbsp;— R2 explicitly chose "I don't know" | 1,554 | 18.2% *of genuine* |
| &nbsp;&nbsp;— R2 flipped to a different **real** option (no IDK) | 7,003 | 81.8% *of genuine* |
| Unparsed R1/R2 answer (technical, not a signal — see §6) | 3,642 | 29.9% |

Among genuine disagreements, the model actively selecting IDK accounts for only **18%** —
the other **82%** are answer *flips* where IDK is never involved. So the escape hatch captures
only a minority of the uncertainty the consistency check surfaces.

This matches the headline table (`overall_results.md`): merely offering IDK (the **Augmented**
baseline) lifts precision **+5.97** over Original (56.19 → 62.16), while full Second Guess lifts
it **+15.05** (→ 71.24). The IDK option helps; the second-guess consistency check roughly
triples that gain.

---

## 3. Consistency works even with **no** IDK option at all

A control built from the existing majority-vote data — 5 samples on the plain 4-option prompt
(temperature 0.7, **no IDK anywhere**), keep the answer only if all 5 agree, else abstain:

| Method | Precision | Coverage (kept) |
|---|--:|--:|
| Original (answer everything) | 56.19 | 100% |
| **Consistency-only, no IDK** (unanimous 5/5) | **69.1** | 72.6% |

Precision rises **56.2 → 69.1 without any IDK option present** — recovering most of Second
Guess's gain from consistency alone. The escape hatch is *not* necessary for the effect.
(This uses sampled decoding, so it is a proxy for the matched-decoding `shuffle_noidk`
ablation — which confirms the same point directly.)

---

## 4. Abstaining on disagreement is warranted ~2:1

Anatomy of the 8,557 genuine disagreements (what would have happened had SG answered):

| | Share |
|---|--:|
| **Warranted** — R1 was wrong, so abstaining avoided an error | **63.9%** |
| **Costly** — R1 was right, so abstaining lost a win | 36.1% |
| Ratio warranted : costly | **1.77 : 1** |

By outcome: R2 = IDK **18.2%**, both wrong (different options) **23.8%**, R2 fixed a wrong R1
but SG abstains anyway **28.6%**, R2 broke a correct R1 **29.4%**. Two honest wrinkles: SG is
*conservative* — in 28.6% of disagreements R2 actually held the right answer, but SG flags the
conflict rather than trusting R2 over R1; and 29.4% are genuine lost wins. Neither is
separable at inference time, and the abstained pool is still ~1.8:1 in favor of errors avoided.

---

## 5. The signal is continuous, not binary

Bucketing every question by how many of the 5 original-prompt samples back the plurality answer
(a self-consistency confidence level), and reading off accuracy:

| Votes agreeing (of 5) | Coverage | Accuracy |
|--:|--:|--:|
| 5 | 67.2% | **71.1** |
| 4 | 11.0% | 51.2 |
| 3 | 10.7% | 41.8 |
| 2 | 6.8% | 35.5 |
| 1 | 4.3% | 34.2 |

Accuracy rises monotonically with internal agreement. Agreement is a *graded* uncertainty
measure; Second Guess's `R1 == R2` rule is simply a coarse one-bit threshold on it. Two
cross-checks: the 5/5 bucket (67% coverage, 71% accuracy) almost exactly matches the greedy
agree-bucket in §1 — two independent consistency signals converging — and this graded structure
is *why* any perturbation that surfaces disagreement should work (the point the prompt-variant
ablations test directly).

---

## 6. How this answers the reviewer, and caveats

| Reviewer sub-question | Answer | Evidence |
|---|---|---|
| Why is Second Guess effective? | Cross-prompt (dis)agreement is a calibrated, graded uncertainty signal; SG is selective prediction thresholded on it. | §1, §4, §5 |
| Is merely providing an IDK option effective? | Only partially. IDK is ~18% of the signal; the consistency check delivers the rest, and recovers most of the gain even with no IDK present. | §2, §3 |
| Can other similar prompts work as well? | Predicted yes (any perturbation that surfaces disagreement taps the same signal); confirmed by the prompt-variant ablations. | §5 → ablation studies |

**Caveats.**
- **Unparsed answers (11.4%).** 3,642 abstentions come from R1 or R2 not emitting a readable
  choice (mostly long CoT hitting the 640-token cap on the harder datasets), not from a real
  uncertainty signal. They are reported separately above and excluded from the §1/§4 signal
  analysis so as not to inflate it.
- **Hardest dataset.** The agree/disagree gap is smallest on the most difficult data
  (SuperGPQA), where the model is sometimes *confidently wrong* — an honest limit of any
  consistency-based signal.
- **Control decoding.** §3 uses temperature-0.7 sampling (the only no-IDK repeated-query data
  already on disk); the `shuffle_noidk` ablation provides the matched-greedy-decoding version.

*Reproducible from the committed `outputs_cot/*.jsonl` and `*.baselines.jsonl`; no model
inference required.*
