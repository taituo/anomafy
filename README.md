# Anomafy

Finding the log lines worth looking at, with keywords and a System One (decision)
model, and measuring whether that beats a generative model.

## Experiment 1: the gate

One question per line: is this an alert? Ground truth is BGL, a public
BlueGene/L supercomputer log with labelled alerts. Its 4.7M lines reduce to
14,749 distinct messages, of which 78 are alerts. The test set is 77 alerts (one
message with mixed labels is left out) and 289 normal messages, more than half
of them marked FATAL, SEVERE, FAILURE or ERROR.

| System | Average precision (95% interval) | Normal lines dropped, every alert kept | Median time | USD per 1,000 lines |
|---|---|---|---|---|
| Fixed keyword list | 0.38 (0.25-0.50) | 0% | | |
| Learned keywords | 0.69 (0.55-0.83) | 23% | | |
| Jev 1.13 | 0.75 (0.61-0.86) | 61% | 0.21 s | 0.016 |
| Claude Haiku 5.5 | 0.54 (0.33-0.71) | 50% | 0.53 s | 0.026 |
| GPT-6 Luna | 0.39 (0.28-0.53) | 44% | 0.66 s | 0.020 |
| GPT-6 Luna, reasoning | 0.38 (0.28-0.49) | 47% | 1.84 s | 0.053 |
| DeepSeek V4.1 Flash | 0.43 (0.29-0.57) | 50% | 0.44 s | 0.021 |
| Jev, 12 examples | 0.77 (0.63-0.87) | 69% | 0.21 s | 0.031 |
| Haiku, 12 examples | 0.78 (0.65-0.86) | 51% | 0.54 s | 0.077 |
| GPT-6 Luna, reasoning, 12 examples | 0.70 (0.55-0.82) | 76% | 1.96 s | 0.078 |
| Jev + learned keywords | 0.80 (0.68-0.90) | 47% | | |
| Haiku, 12 examples + learned keywords | 0.85 (0.75-0.94) | 38% | | |

What it shows:

- With no examples, Jev beats all four generative setups clearly.
- With 12 examples, Haiku catches up: the difference is -0.003 (-0.08 to +0.08).
  Jev is then about 2.5 times faster and cheaper, not more accurate.
- Learned keywords alone are close to Jev. The gap, +0.07, could be chance
  (-0.12 to +0.19).
- Adding Jev to learned keywords helps: +0.11 (+0.04 to +0.17).
- A hand-written keyword list is not enough.

### Jev probabilities, no examples

| Value | Lines | Real alerts |
|---|---|---|
| 0.0-0.7 | 167 | 0% |
| 0.7-0.8 | 51 | 14% |
| 0.8-0.9 | 120 | 38% |
| 0.9-1.0 | 28 | 86% |

The order is useful, but the numbers are not probabilities of a BGL alert.
A 0.5 threshold would be wrong here.

### Limits

- One dataset, 77 alerts, one prompt wording. Exploratory, not proof.
- Alerts are 21% of the test set. In the real log they are far rarer among
  distinct messages, so precision would be lower.
- The "every alert kept" column is read off the same data, so it is optimistic.
- BGL labels are one site's judgement. Some "false alarms", such as an
  uncorrectable memory error, look like real faults.
- BGL is public, so any model may have seen it in training.
- Times were measured from one server with 8 parallel requests.

## Experiment 2: which kind of alert?

The 77 alerts again, now sorted into 41 subcategories (BGL's own tags, rewritten
as plain-language descriptions) in 8 areas (our own grouping), plus "none of
these". Scores are averaged per subcategory, because some have 11 near-identical
messages and most have one.

| System | Subcategory right (95% interval) | Area right, by line |
|---|---|---|
| Keywords from the descriptions | 67% (52-80) | 83% |
| Keywords + other labelled lines | 65% (50-79) | 99% |
| **Jev, one flat list of 41** | 94% (85-100) | 97% |
| Jev, area first, then subcategory | 71% (57-84) | 81% |
| Claude Haiku 5.5, flat list | 93% (83-100) | 95% |
| GPT-6 Luna with reasoning, flat list | 96% (90-100) | 97% |

- **Flat beats the tree** by 23 points (11 to 37). A wrong turn at the area
  question cannot be repaired lower down. Adding up the flat answers gives the
  area right for 99% of lines; asking for the area directly gives 81%.
- Jev, Haiku and Luna are too close to separate here. Jev took 0.22 s per line,
  Haiku 0.64 s and Luna 1.6 s.
- Keywords alone are clearly worse for subcategories.

### When the right subcategory is missing

The correct option was removed, so the right answer was "none of these".

| System | Says "none of these" | Wrong and at least 0.8 sure |
|---|---|---|
| Jev | 17% | 16% |
| Claude Haiku 5.5 | 4% | 34% |
| GPT-6 Luna with reasoning | 25% | 58% |

No model reliably says "none of these". With all options present, every answer
at 0.8 or above was right for all three models (Jev 64 lines, Haiku 71, Luna 74).
The difference shows when the category is missing: Jev's confidence drops most
often, so a 0.8 cut-off stops more of its wrong answers. Accept at 0.8, and send
the rest to review as a possible new category.

Limits: the descriptions were written after reading the messages, so all the
accuracies are optimistic. The 0.8 cut-off was chosen before scoring but checked
on one dataset only. A neighbouring subcategory is sometimes a fair answer when
the right one is missing.

## Run it

Needs Python 3 with numpy. The model calls cost about 0.20 USD in total.

```bash
mkdir -p data
curl -L -o data/BGL.zip 'https://zenodo.org/records/8196385/files/BGL.zip?download=1'
export OPENROUTER_API_KEY=...
python3 prep.py      # log -> distinct messages
python3 run.py       # build the test set, ask each model
python3 fewshot.py   # same again with 12 examples; run once, after run.py
python3 score.py     # compare
python3 tree.py      # experiment 2
```

`data/answers.jsonl` holds every model answer, so after `prep.py` and `run.py`
rebuild the test set, only the four DeepSeek failures are asked again. Full output: `results.txt`
and `tree_results.txt`.

Log data: [Loghub](https://github.com/logpai/loghub) (not included here).
