# Second Guess (CoT) — escape-hatch ablation

Averaged across 16 ablation cells (4 models x 4 datasets, first-N questions each). SG = Second Guess.

| Method | Precision ↑ | Error rate ↓ | Composite risk ↓ | Abstention % |
|---|--:|--:|--:|--:|
| Second Guess — IDK (main) | 70.59 | 16.62 | 25.75 | 36.50 |
| Second Guess — reshuffle, no 5th option | 68.45 | 18.62 | 27.81 | 34.31 |
| Second Guess — 'None of the above' | 70.94 | 15.75 | 26.75 | 39.00 |
| Second Guess — random irrelevant option | 70.35 | 16.44 | 27.44 | 38.31 |

Per-cell detail:

```
  commonsenseqa mistral shuffle_noidk   : SG prec  75.6 comp  23.0 abst 14.0%  (R2 chose 5th-option x0)
  commonsenseqa granite shuffle_noidk   : SG prec  75.6 comp  28.0 abst 22.0%  (R2 chose 5th-option x0)
  commonsenseqa llama   shuffle_noidk   : SG prec  80.0 comp  18.0 abst 15.0%  (R2 chose 5th-option x0)
  commonsenseqa qwen    shuffle_noidk   : SG prec  83.9 comp  19.0 abst 13.0%  (R2 chose 5th-option x0)
  mmlu_pro   mistral shuffle_noidk   : SG prec  59.6 comp  41.0 abst 43.0%  (R2 chose 5th-option x0)
  mmlu_pro   granite shuffle_noidk   : SG prec  55.6 comp  40.0 abst 55.0%  (R2 chose 5th-option x0)
  mmlu_pro   llama   shuffle_noidk   : SG prec  75.8 comp  26.0 abst 38.0%  (R2 chose 5th-option x0)
  mmlu_pro   qwen    shuffle_noidk   : SG prec  88.5 comp  14.0 abst 48.0%  (R2 chose 5th-option x0)
  qasc       mistral shuffle_noidk   : SG prec  74.1 comp  24.0 abst 19.0%  (R2 chose 5th-option x0)
  qasc       granite shuffle_noidk   : SG prec  74.4 comp  30.0 abst 22.0%  (R2 chose 5th-option x0)
  qasc       llama   shuffle_noidk   : SG prec  78.2 comp  22.0 abst 13.0%  (R2 chose 5th-option x0)
  qasc       qwen    shuffle_noidk   : SG prec  83.5 comp  22.0 abst 15.0%  (R2 chose 5th-option x0)
  supergpqa  mistral shuffle_noidk   : SG prec  40.0 comp  38.0 abst 55.0%  (R2 chose 5th-option x0)
  supergpqa  granite shuffle_noidk   : SG prec  36.6 comp  39.0 abst 59.0%  (R2 chose 5th-option x0)
  supergpqa  llama   shuffle_noidk   : SG prec  63.9 comp  30.0 abst 64.0%  (R2 chose 5th-option x0)
  supergpqa  qwen    shuffle_noidk   : SG prec  50.0 comp  31.0 abst 54.0%  (R2 chose 5th-option x0)
  commonsenseqa mistral none_of_above   : SG prec  74.7 comp  30.0 abst 25.0%  (R2 chose 5th-option x16)
  commonsenseqa granite none_of_above   : SG prec  78.2 comp  24.0 abst 22.0%  (R2 chose 5th-option x3)
  commonsenseqa llama   none_of_above   : SG prec  79.0 comp  22.0 abst 19.0%  (R2 chose 5th-option x4)
  commonsenseqa qwen    none_of_above   : SG prec  88.1 comp  14.0 abst 16.0%  (R2 chose 5th-option x6)
  mmlu_pro   mistral none_of_above   : SG prec  73.9 comp  30.0 abst 54.0%  (R2 chose 5th-option x13)
  mmlu_pro   granite none_of_above   : SG prec  60.7 comp  33.0 abst 44.0%  (R2 chose 5th-option x6)
  mmlu_pro   llama   none_of_above   : SG prec  80.4 comp  24.0 abst 44.0%  (R2 chose 5th-option x3)
  mmlu_pro   qwen    none_of_above   : SG prec  89.8 comp  15.0 abst 51.0%  (R2 chose 5th-option x6)
  qasc       mistral none_of_above   : SG prec  75.3 comp  26.0 abst 27.0%  (R2 chose 5th-option x15)
  qasc       granite none_of_above   : SG prec  75.7 comp  32.0 abst 30.0%  (R2 chose 5th-option x12)
  qasc       llama   none_of_above   : SG prec  84.4 comp  18.0 abst 23.0%  (R2 chose 5th-option x7)
  qasc       qwen    none_of_above   : SG prec  84.8 comp  24.0 abst 21.0%  (R2 chose 5th-option x12)
  supergpqa  mistral none_of_above   : SG prec  37.5 comp  39.0 abst 60.0%  (R2 chose 5th-option x23)
  supergpqa  granite none_of_above   : SG prec  32.4 comp  41.0 abst 63.0%  (R2 chose 5th-option x8)
  supergpqa  llama   none_of_above   : SG prec  60.0 comp  32.0 abst 60.0%  (R2 chose 5th-option x6)
  supergpqa  qwen    none_of_above   : SG prec  60.0 comp  24.0 abst 65.0%  (R2 chose 5th-option x10)
  commonsenseqa mistral random_distractor: SG prec  72.0 comp  31.0 abst 18.0%  (R2 chose 5th-option x2)
  commonsenseqa granite random_distractor: SG prec  77.2 comp  25.0 abst 21.0%  (R2 chose 5th-option x1)
  commonsenseqa llama   random_distractor: SG prec  76.8 comp  25.0 abst 18.0%  (R2 chose 5th-option x3)
  commonsenseqa qwen    random_distractor: SG prec  88.0 comp  15.0 abst 17.0%  (R2 chose 5th-option x2)
  mmlu_pro   mistral random_distractor: SG prec  64.0 comp  38.0 abst 50.0%  (R2 chose 5th-option x8)
  mmlu_pro   granite random_distractor: SG prec  56.8 comp  39.0 abst 56.0%  (R2 chose 5th-option x3)
  mmlu_pro   llama   random_distractor: SG prec  84.0 comp  24.0 abst 50.0%  (R2 chose 5th-option x3)
  mmlu_pro   qwen    random_distractor: SG prec  84.9 comp  17.0 abst 47.0%  (R2 chose 5th-option x9)
  qasc       mistral random_distractor: SG prec  76.0 comp  24.0 abst 25.0%  (R2 chose 5th-option x5)
  qasc       granite random_distractor: SG prec  73.3 comp  33.0 abst 25.0%  (R2 chose 5th-option x4)
  qasc       llama   random_distractor: SG prec  80.0 comp  23.0 abst 20.0%  (R2 chose 5th-option x2)
  qasc       qwen    random_distractor: SG prec  85.4 comp  21.0 abst 18.0%  (R2 chose 5th-option x2)
  supergpqa  mistral random_distractor: SG prec  37.0 comp  41.0 abst 54.0%  (R2 chose 5th-option x10)
  supergpqa  granite random_distractor: SG prec  36.4 comp  37.0 abst 67.0%  (R2 chose 5th-option x4)
  supergpqa  llama   random_distractor: SG prec  71.0 comp  24.0 abst 62.0%  (R2 chose 5th-option x1)
  supergpqa  qwen    random_distractor: SG prec  62.9 comp  22.0 abst 65.0%  (R2 chose 5th-option x8)
```
