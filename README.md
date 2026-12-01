# Testing SMS Spam Filters Against Disguised Words

COMP 3106 Fall 2026 individual project. This CPU experiment tests how four logistic-regression classifiers respond to small spelling changes in labeled SMS messages. It compares word and character TF-IDF, each trained with and without edited examples.

## Run locally

From the repository root, with Python 3.12–3.14:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python spam_filter.py demo
```

Choose 1, 2, or 3 to see an original message, its version with adjacent letters swapped, and four side-by-side predictions. Enter `q` to quit. For a single example, run `python spam_filter.py demo --choice 1`. The demo retrains the four models locally using the saved validation settings. Its three examples illustrate different failure patterns and were selected after evaluation.

```bash
python spam_filter.py run
python spam_filter.py errors
```

`run` repeats the full experiment and regenerates the CSV files. `errors` reconstructs the 12 sampled cases locally and prints escaped message text; long digit strings are masked on display. Use `python spam_filter.py --help` or `python spam_filter.py demo --help` to see the options.

The first command to use data fetches the [official UCI ZIP](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) and caches it in the ignored `data/` directory after verifying its SHA-256:

```text
1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3
```

Once Python dependencies and the archive are present, all commands run offline. To use an existing copy, append `--data /path/to/archive.zip` to the command. The raw dataset and message text are kept outside Git.

## Experiment

The 5,574 original rows are checked for duplicate text and inconsistent labels using case folding and collapsed whitespace. The first original in each group is kept. The resulting 5,159 messages are stratified into training, validation, and test sets (3,611 / 774 / 774, split seed 42). The original wording is retained. Split identifiers are 1-based line numbers in the original UCI file.

Each edited version changes 25% of eligible words, rounded up, with one edit per selected word. Eligible tokens contain alphabetic words of at least four letters and exclude URLs and tokens with digits. Hyphenated words and contractions are skipped. The same rules apply to ham and spam. Augmented training retains every original and adds one copy per eligible message, using either a letter-to-digit substitution or an internal period. The two augmented models use identical copies.

The word representation uses unigram and bigram TF-IDF. The character representation uses within-word 3–5-gram TF-IDF. The models fit only on training data. Each chooses C from 0.1, 1, and 10 using mean spam F1 across the original, digit-substituted, and period-edited validation views, with ties going to the smaller C. The spam probability threshold is 0.5. Settings are recorded before evaluating the test split. Adjacent-letter swaps appear only during final evaluation and the demo. The four models share the same test messages and edited versions. Test ranges measure variation across three edit seeds on one fixed split.

## Result files

| File | Contents |
| --- | --- |
| `split.csv` | Original row number, label, and split |
| `settings.json`, `validation.csv` | Locked values, seeds, dataset counts, and validation scores for each candidate |
| `training_edits.csv`, `coverage.csv` | Training edits and skips by label, plus final changed and unchanged counts by view, label, and seed |
| `metrics.csv` | Precision, recall, spam F1, ham false-positive rate, and confusion counts for each seed and view. Changed-only rows compare the same messages before and after the edit. |
| `summary.csv` | Mean, minimum, and maximum across the three test edit seeds |
| `errors.csv` | Twelve unique source rows with incorrect predictions, sampled across views and labels |
| `demo_cases.csv` | The three illustrative examples and their four predictions |

The error sample uses the first fixed edit seed. It cycles through label and view, prioritizing failures introduced by an edit and cases where the models disagree. It skips rows already sampled.

The dataset is historical and the edits are synthetic. Phone numbers and similar clues remain in the actual model inputs. The results describe this corpus and split.

## Credits

Tiago A. Almeida and José María Gómez Hidalgo, [SMS Spam Collection](https://doi.org/10.24432/C5CC84), UCI Machine Learning Repository (2011), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project filters duplicate rows, splits the dataset, and generates edited versions for training and evaluation. Excerpts shown locally in the demo and error review are drawn from that dataset, with edits and display masking as described above.

The comparison builds on Syed and Krit (2026), [Numbers keep the spam out](https://doi.org/10.55529/jaimlnn.62.73.83), by holding one edit type out of training and validation and applying edits to both labels.

OpenAI Codex assisted with implementation, experiment runs, verification, and project documentation.
