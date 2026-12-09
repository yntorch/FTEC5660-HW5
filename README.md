# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File         | Questions | What it is for                                                               |
| ------------ | --------- | ---------------------------------------------------------------------------- |
| `learn.json` | 80        | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100       | more answered questions: test a new version here before you keep it          |
| `test.json`  | 100       | new questions, used only at the end to print your score                      |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part                                                   | Must you change it?            | What it is                                                                                |
| ------------------------------------------------------ | ------------------------------ | ----------------------------------------------------------------------------------------- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)`                          |
| `INITIAL_INSTRUCTIONS`                                 | optional                       | where the loop starts (do **not** write this desk's house style here)                     |
| `answer(llm, instructions, item)`                      | optional                       | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper                            | What it does                                                                                                                           |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)`               | one wrong row as text, ready for your optimizer prompt                                                                                 |
| `ask(llm, system, user)`          | one model call, returns the reply text                                                                                                 |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number                                                                                                 |
| `calc(formula)`                   | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")`                                                                             |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Loop

```mermaid
flowchart LR
  A[Initial instructions] --> B[Score on check]
  B --> C[Extract operands from learn + check]
  C --> D[Propose rules per question kind]
  D --> E[Score best on learn: mistakes]
  E --> F[Select rules fitted on learn]
  F --> G[Score candidate on check]
  G --> H{Better by >= 2 points?}
  H -- yes --> I[Keep candidate]
  H -- no --> J[Keep incumbent]
  I --> K{Stop: 5 rounds, >=90%, or stale}
  J --> K
  K -- no --> D
  K -- yes --> L[Test with best instructions]
```

Each round shows the analyst's wrong `learn` answers, sampled round-robin across
kinds (at most two per kind, with an overall cap of eight examples, so not every
kind is necessarily shown), after classifying each mismatch as wrong
interpretation, execution, extraction, sign, units or instability. The
optimizer prompt asks for general, company-independent rules for each kind;
`learn` fits the rules and `check` only judges them. A card is kept only when its
check score improves by at least two questions (a one-point gain stays
provisional until confirmed) and no kind regresses by more than five points. The
loop stops after five rounds, at 90% check, or after two stale rounds. The
analyst reads the table, returns a JSON formula plus number, and computes the
formula with `calc()`; no rounding is allowed.

### Scores

| Round       | 0    | 1    | 2     | 3–5     |
| ----------- | ---- | ---- | ----- | ------- |
| Check score | 56.0 | 79.0 | 100.0 | stopped |

Check score by round (one block ≈ 10 points):

```text
Round 0  56.0  ██████
Round 1  79.0  ████████
Round 2 100.0  ██████████
```

**Test score: 99/100.** Source: `history.csv`, `results.csv`.

### Learned instructions

`best_instructions.txt` found five of the public desk's six conventions: change
as a signed percentage, annualised growth, share change in percentage points,
"by how much" as an absolute amount, and average as the mean. No rounding rule
appeared. The growth expression `((v2/v1)**(n/n/n)-n/n)` is awkward but
algebraically the annualised rate. The ratio rule was not learned; ratio
questions were still answered by the generic instructions. No formula, sign or
rounding rule is materially wrong, except that `change` divides by `abs(v1)`,
which can differ from the desk on a negative starting value.

### Remaining mistake

`T100` gives `4.955` instead of `-4.955`; the fitted share rule has the right
order, so the analyst most likely read or applied the two shares in the wrong
order at test time.

## Reflection

Task 3: [Reflection.pdf](Reflection.pdf).
