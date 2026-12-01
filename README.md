# Movie Review Sentiment Classification

A compact, end-to-end text-classification project that predicts whether a short
movie review expresses **Positive** or **Negative** sentiment. The project is
built around a small, transparent dataset so a reviewer can inspect the input
examples, understand the preprocessing, and see exactly what the notebook
predicts.

> **Important:** This is a learning and portfolio demonstration, not a
> production sentiment model. Its 40 hand-written examples are far too few to
> support reliable real-world conclusions.

## At a glance

| Item | Details |
| --- | --- |
| Task | Binary sentiment classification |
| Domain | Short English-language movie reviews |
| Dataset | 40 manually curated examples: 20 positive and 20 negative |
| Primary model | TF-IDF features with Logistic Regression |
| Other models explored | Multinomial Naive Bayes, Linear SVM, BiLSTM, and a lightweight Transformer |
| Notebook | [`WebEarl_Project_2.ipynb`](./WebEarl_Project_2.ipynb) |
| Dataset file | [`data/demo_sentiment_dataset.csv`](./data/demo_sentiment_dataset.csv) |

## What is in this repository?

```text
.
├── README.md
├── WebEarl_Project_2.ipynb
└── data/
    └── demo_sentiment_dataset.csv
```

The notebook contains the data preparation, exploratory analysis, model
training, evaluation, error analysis, and single/batch inference examples. It
also defines the original 40 examples in code; the CSV is a convenient,
human-readable copy of those records.

## Dataset and labels

The dataset is a small, manually written demonstration dataset included in the
notebook; it is **not** downloaded from an external provider and does not
contain customer or other personal data. Each row is a short movie-review-like
sentence.

| Column | Meaning |
| --- | --- |
| `text` | Original review text supplied to the model |
| `label` | Numeric target: `0` = Negative, `1` = Positive |
| `sentiment` | Readable class name corresponding to `label` |

The notebook adds `clean_text` and `word_count` during preprocessing. These
are derived columns, not required input columns in the original CSV.

### Sample dataset records

| `text` | `label` | `sentiment` |
| --- | ---: | --- |
| This movie was amazing and wonderful | 1 | Positive |
| I absolutely loved this film | 1 | Positive |
| Excellent acting and beautiful story | 1 | Positive |
| This movie was terrible and boring | 0 | Negative |
| I absolutely hated this film | 0 | Negative |
| Awful acting and terrible story | 0 | Negative |

The complete 40-row dataset is in
[`data/demo_sentiment_dataset.csv`](./data/demo_sentiment_dataset.csv).

## How the notebook works

1. **Inspect and prepare the data.** The notebook checks class counts and
   missing values, lowercases text, removes URLs, replaces most punctuation
   with spaces, normalizes whitespace, and calculates word counts.
2. **Create reproducible splits.** It uses a stratified split with
   `random_state=42`: 28 training rows, 6 validation rows, and 6 test rows.
3. **Train traditional baselines.** A TF-IDF vectorizer with unigrams and
   bigrams feeds Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
   The best traditional pipeline is selected by test-set F1 in the notebook.
4. **Explore neural models.** The notebook also trains a BiLSTM and a small
   Transformer encoder using the same tiny dataset.
5. **Evaluate and inspect errors.** Accuracy, precision, recall, and F1 are
   calculated; the notebook also prints a confusion matrix, example mistakes,
   and predictions for hand-written challenge sentences.
6. **Run inference.** `predict_sentiment(text)` returns the original text,
   numeric prediction, and sentiment name. `predict_batch(texts)` applies the
   model to several reviews.

The traditional-model training code reads the validation split but does not
use it for tuning. It selects the "best" traditional model using F1 on the
six-row test split, then reports scores on that same split. This means the test
set is involved in model selection and is not an independent final evaluation;
the scores should be treated as an illustrative notebook run, not an unbiased
estimate of future performance.

## Example input and actual notebook output

The notebook's saved run selected **Logistic Regression** as its best
traditional model. Its prediction function accepts one review string:

```python
result = predict_sentiment("Excellent acting and a wonderful story")
print(result)
```

Recorded output:

```json
{
  "text": "Excellent acting and a wonderful story",
  "prediction": 1,
  "sentiment": "Positive"
}
```

The saved notebook run produced these example predictions:

| Input review | Prediction | Sentiment |
| --- | ---: | --- |
| This movie was amazing and I absolutely loved it | 0 | Negative |
| The movie was boring and terrible | 0 | Negative |
| Excellent acting and a wonderful story | 1 | Positive |
| I hated this film and regret watching it | 0 | Negative |
| This movie was fantastic and entertaining | 1 | Positive |

The first result is a useful example of a **wrong prediction**: the model
labels an obviously positive review as negative. This is shown intentionally,
not hidden; the tiny training set does not teach the model enough vocabulary
or context to generalize reliably. The output is a class label, not a
confidence score.

## Results from the notebook's saved run

The test set contains only six reviews, so one changed prediction moves
accuracy by about 16.7 percentage points. The test set is also used to choose
the best traditional model (see above). Treat these numbers as a demonstration
of the evaluation workflow, not as evidence of production performance.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.667 | 0.667 | 0.667 | 0.667 |
| Linear SVM | 0.667 | 0.667 | 0.667 | 0.667 |
| BiLSTM | 0.500 | 0.500 | 1.000 | 0.667 |
| Multinomial Naive Bayes | 0.500 | 0.500 | 0.333 | 0.400 |
| Lightweight Transformer | 0.500 | 0.000 | 0.000 | 0.000 |

These are the values recorded in the supplied notebook. Neural-model results
may vary between runs because the notebook does not set all random seeds.
Traditional-model results may also differ if the data or software versions
change. The notebook's saved run reports two errors among the six test
examples.

## Run it

The notebook was written for Google Colab and uses the working directory
`/content/Jupyter_WebEarl`. In Colab, upload and open
[`WebEarl_Project_2.ipynb`](./WebEarl_Project_2.ipynb), install the notebook's
dependencies, and run the analysis/model cells in order. TensorFlow is needed
for the BiLSTM and Transformer sections. The final optional Google Drive cell
requires Google Colab authentication; it is not needed to understand or run
the preceding analysis.

For a local Jupyter environment, install the notebook dependencies
(`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `tensorflow`)
and change the notebook's `PROJECT` variable from the Colab path to a writable
local directory. The CSV can be opened independently with pandas:

```python
import pandas as pd

reviews = pd.read_csv("data/demo_sentiment_dataset.csv")
print(reviews.head())
print(reviews["sentiment"].value_counts())
```

## Limitations and responsible interpretation

- Only 40 short, manually curated movie-review examples are available.
- The task has two labels only; neutral and mixed sentiment are not represented.
- The dataset is balanced by construction and is not representative of
  naturally occurring reviews.
- The small test split makes all reported metrics highly sensitive to a few
  examples.
- Negation, sarcasm, mixed opinions, unseen vocabulary, and other domains can
  lead to incorrect predictions.
- A model prediction should not be treated as a reliable assessment of a
  person's opinion or as a basis for consequential decisions.

## Skills demonstrated

Data inspection and cleaning, stratified splitting, TF-IDF feature
engineering, traditional text classifiers, introductory neural text models,
classification metrics, error analysis, and single/batch inference.
