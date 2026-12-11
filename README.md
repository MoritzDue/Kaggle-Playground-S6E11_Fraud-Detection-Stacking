# Kaggle Playground S6E11: Credit-Card Fraud Detection

146th of 3,769 teams (top 4%) in Kaggle's November 2026 Playground competition, 831 places above my position on the public
leaderboard.

The task was to predict which synthetic card transactions are fraudulent (700k training rows, 1.67% fraud, scored by ROC AUC).
My final submission is a logistic-regression stack of my own LightGBM model and 154 models that other competitors published.
All model selection was done on cross-validation; I did not use the public leaderboard to choose between submissions.

## Results

| submission | CV AUC | public LB | private LB |
|---|---|---|---|
| my own LightGBM | 0.95028 | 0.95065 | 0.94763 |
| stack of 142 models | 0.95236 | 0.95245 | 0.94945 |
| + zero-fraud zones (final B) | 0.95239 | 0.95248 | **0.94949** |
| + 13 more community models (final A) | **0.95254** | **0.95281** | 0.94948 |

![Progress](figures/progress.png)

The private leaderboard is scored on different rows, so its absolute level is lower; the gains are what matter. Stacking added
+0.0021 on CV and +0.0018 on the private leaderboard. The later changes improved the public score but made no measurable difference
on the private one, which is in line with how small they were on CV.

## Approach

**Single model.** I started by reimplementing a strong public recipe (goodpjw2008): a shallow LightGBM on the raw columns plus
target encodings of exact values and of "digit keys" such as the integer part, leading digits and cents. The data generator
produces numbers digit by digit, so these keys carry signal. This reached CV 0.9503.

**Stacking.** Many competitors published out-of-fold predictions on the same 5-fold split, which makes them directly stackable.
A logistic regression on the rank-transformed predictions of 142 models (141 public plus mine) reached CV 0.9524. This was the
largest gain of the project by a wide margin. More flexible stackers did worse: a LightGBM stacker lost 0.001 and forward model
selection lost 0.0004. With 700k rows and highly correlated inputs, a strongly regularised linear model was hard to beat.

**Validation.** The public leaderboard covers only 20% of the test set (about 60k rows), so differences below roughly 0.00035
between two submissions are noise. Every improvement after the first stack was smaller than that, so I relied on CV alone:

- the stack is evaluated on separate outer splits (3 seeds × 5 folds), and anything that uses labels is fitted inside them;
- two candidates are compared with a paired DeLong test on the same rows;
- for the final week, a change had to gain at least 0.00005 AUC and improve 4 of 5 folds, a threshold fixed in advance;
- every final pipeline was rerun with shuffled labels as a leakage check and scored 0.497, as it should.

**What helped after the first stack.** Out of more than 40 experiments, two changes passed:

- *Zero-fraud zones.* Some feature ranges, such as very low `merchant_risk_score`, contain no fraud in the training data. Moving
  those rows to the bottom of the ranking gained only 0.00004, but did so on all 15 outer splits.
- *13 additional community models* (sadamtorres) gained 0.00015, about three standard errors, and improved 13 of 15 splits. Most of
  the gain came from two GLM-boost models trained with 10-fold CV, so each saw 90% of the data rather than 80%.

**What did not help.** My own additional features and models (more target encodings, fingerprints of rows copied from the original
dataset, my own 10-fold GLM-boost) were reasonable on their own but added nothing to the stack. Other model families, such as
TabPFN and GPT-2 on rows as text, were already represented through public predictions.

![What did not work](figures/what_did_not_work.png)

**Final submissions.** I submitted two finals. A includes the 13 additional models; B leaves them out, because their test
predictions come from full-data refits that CV cannot check. B finished 0.00001 ahead, which is well within noise. A 10-fold
model I had rejected under the threshold scored the same as both. The top of the leaderboard was similarly flat: rank 10 scored
0.94975 and rank 386 scored 0.94923.

The full analysis, with all figures and numbers, is in [`research.ipynb`](research.ipynb). It runs in seconds from the saved results.

## How it was built

I ran the experiments through an AI agent setup that I built and supervised. Claude reviewed the forum and public notebooks and
proposed experiments, OpenAI Codex implemented them, and a Python controller ran each job in a sandbox and recomputed its CV. I set
the validation rules, decided which ideas to pursue or drop, and chose and submitted every entry. The code in this repository was
condensed from those runs with AI assistance.

## Reproducing

Requires Python 3.14, the [competition data](https://www.kaggle.com/competitions/playground-series-s6e11/data) in `data/`, and a
Kaggle API token.

```bash
pip install -r requirements.txt
python -m unittest                    # a few seconds
python fetch_members.py               # downloads the 154 public models (~1.4 GB) and checks hashes
python train_own_member.py            # my LightGBM, ~25 min on 12 threads
python run_stack.py                   # ~6 min; rebuilds both finals and prints "matches original runs: True"
python run_stack.py --shuffle-labels  # leakage check, CV ≈ 0.5
```

The rebuild reproduces both original CV scores and submission files exactly (`results/stack_check.json`). If an author has
published a new version of their dataset since, `fetch_members.py` reports the changed hashes.

```
research.ipynb        full analysis, run from saved results
src/stack.py          logistic stack on rank-transformed predictions, nested CV, zero-fraud zones
src/stats.py          paired DeLong test for two AUCs
src/features.py       digit keys and cross-fitted target encoding
train_own_member.py   my LightGBM model
fetch_members.py      downloads the public models from Kaggle
run_stack.py          rebuilds the two finals and writes submissions
members.csv           every model in the stack: source, author, licence, CV AUC
results/              experiment log (CV, public and private scores), split results, leakage checks
tests/                unit tests
```

## Credit and limitations

Most of the stack is community work, shared on Kaggle under CC0 or CC BY 4.0 and credited per model in `members.csv`. Thanks to
goodpjw2008, alexchilton, mathsonchain, sadamtorres, wenimohamed, megayak, masayakawamata and busyaprime.

The CV is only as reliable as the public models: they use the shared folds and passed my checks, but I could not retrain them.
I also had no GPU, so TabPFN and language-model predictions come only from the community.
