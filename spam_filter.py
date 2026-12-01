"""Train and compare four SMS spam classifiers on a fixed dataset split."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "uci-sms-spam-collection.zip"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_SHA = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
SPLIT_SEED = 42
TRAIN_SEED = 91
VALIDATION_SEED = 121
TEST_SEEDS = (519, 601, 733)
KNOWN_EDITS = ("digits", "period")
EDIT_VIEWS = ("original", *KNOWN_EDITS, "swap")
DIGITS = str.maketrans("eaiosEAIOS", "3410534105")
TOKEN = re.compile(r"\S+")
WORD = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
URL = re.compile(
    r"[a-z][a-z0-9+.-]*://|\bwww\.|@|(?:[a-z0-9-]+\.)+[a-z]{2,}(?![a-z])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Message:
    row: int
    label: str
    text: str


def load_data(path):
    """Keep the first original of each normalized message and audit its label."""
    download = path == DATA_PATH and not path.exists()
    if download:
        with urlopen(DATA_URL, timeout=30) as response:
            archive = response.read()
    else:
        archive = path.read_bytes()

    if hashlib.sha256(archive).hexdigest() != DATA_SHA:
        raise ValueError(f"Archive differs from the verified UCI file: {path}")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)

    with ZipFile(io.BytesIO(archive)) as zipped:
        lines = zipped.read("SMSSpamCollection").decode("utf-8").splitlines()

    unique = {}
    raw_counts = Counter()
    for row, line in enumerate(lines, start=1):
        label, text = line.split("\t", 1)
        raw_counts[label] += 1
        normalized = " ".join(text.casefold().split())
        previous = unique.setdefault(normalized, Message(row, label, text))
        if previous.label != label:
            raise ValueError(f"Inconsistent labels at dataset rows {previous.row} and {row}")
    return list(unique.values()), raw_counts


def split_data(messages):
    """Stratify both stages so all three sets have similar spam proportions."""
    train, remainder = train_test_split(
        messages, test_size=0.30, random_state=SPLIT_SEED,
        stratify=[message.label for message in messages],
    )
    validation, test = train_test_split(
        remainder, test_size=0.5, random_state=SPLIT_SEED,
        stratify=[message.label for message in remainder],
    )
    return {"train": train, "validation": validation, "test": test}


def eligible_words(text):
    # Evaluate whole whitespace tokens first to avoid editing part of a digit or URL token.
    for token in TOKEN.finditer(text):
        value = token.group()
        if any(character.isdigit() for character in value) or URL.search(value):
            continue
        for match in WORD.finditer(value):
            word = match.group()
            if len(word) >= 4 and word.isalpha():
                yield token.start() + match.start(), word


def edit_positions(word, kind):
    if kind == "digits":
        return [index for index, letter in enumerate(word) if ord(letter) in DIGITS]
    if kind == "period":
        return list(range(1, len(word)))
    return [
        index for index in range(1, len(word) - 2)
        if word[index].lower() != word[index + 1].lower()
    ]


def edit_message(message, kind, seed):
    """Change one character position in a quarter of eligible words, rounded up."""
    rng = random.Random(f"{seed}:{message.row}:{kind}")
    candidates = []
    for start, word in eligible_words(message.text):
        positions = edit_positions(word, kind)
        if positions:
            candidates.append((start, word, positions))

    pieces = []
    cursor = 0
    chosen = rng.sample(candidates, math.ceil(len(candidates) / 4))
    for start, word, positions in sorted(chosen):
        index = rng.choice(positions)
        if kind == "digits":
            edited = word[:index] + word[index].translate(DIGITS) + word[index + 1:]
        elif kind == "period":
            edited = word[:index] + "." + word[index:]
        else:
            edited = word[:index] + word[index + 1] + word[index] + word[index + 2:]
        pieces.append(message.text[cursor:start] + edited)
        cursor = start + len(word)
    return "".join(pieces) + message.text[cursor:]


def augment_train(messages):
    """Keep each original and add at most one edit using one of the known types."""
    augmented = []
    counts = Counter()
    for message in messages:
        edits = [
            (kind, text) for kind in KNOWN_EDITS
            if (text := edit_message(message, kind, TRAIN_SEED)) != message.text
        ]
        if edits:
            rng = random.Random(f"{TRAIN_SEED}:{message.row}:train-type")
            kind, text = rng.choice(edits)
            augmented.append(Message(message.row, message.label, text))
            counts[(message.label, kind)] += 1
        else:
            counts[(message.label, "skipped")] += 1
    return augmented, counts


C_VALUES = (0.1, 1, 10)
MODEL_NAMES = ("word_original", "word_augmented", "char_original", "char_augmented")
LABELS = ("ham", "spam")
RESULTS = ROOT / "results"


def view_texts(messages, kind, seed):
    if kind == "original":
        return [message.text for message in messages]
    return [edit_message(message, kind, seed) for message in messages]


def build_model(name, c, unique_train, augmented):
    if name.startswith("word"):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    else:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))

    train = unique_train
    if name.endswith("augmented"):
        train = unique_train + augmented

    model = make_pipeline(
        vectorizer, LogisticRegression(C=c, solver="liblinear", random_state=SPLIT_SEED),
    )
    model.fit([message.text for message in train], [message.label for message in train])
    return model


def predict(model, texts):
    spam_column = list(model.classes_).index("spam")
    spam_probabilities = model.predict_proba(texts)[:, spam_column]
    return ["spam" if probability >= 0.5 else "ham" for probability in spam_probabilities]


def select_models(train, augmented, validation):
    views = {
        kind: view_texts(validation, kind, VALIDATION_SEED)
        for kind in ("original", *KNOWN_EDITS)
    }
    truth = [message.label for message in validation]
    chosen = {}
    models = {}
    rows = []
    for name in MODEL_NAMES:
        best_score = -1
        for c in C_VALUES:
            model = build_model(name, c, train, augmented)
            scores = {
                kind: f1_score(truth, predict(model, texts), pos_label="spam", zero_division=0)
                for kind, texts in views.items()
            }
            score = sum(scores.values()) / len(scores)
            rows.append({"model": name, "c": c, **scores, "mean_spam_f1": score})
            # Candidates are ordered from smaller to larger C, so ties keep smaller C.
            if score > best_score:
                best_score = score
                chosen[name] = c
                models[name] = model

    return models, chosen, rows


def write_csv(name, rows):
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_validation(splits, chosen, raw_counts, train_edits, validation_rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv("split.csv", [
        {"split": name, "row": message.row, "label": message.label}
        for name, messages in splits.items() for message in sorted(messages, key=lambda m: m.row)
    ])
    write_csv("validation.csv", validation_rows)
    settings = {
        "data_sha256": DATA_SHA,
        "dataset_raw_counts": raw_counts,
        "split_counts": {
            name: Counter(message.label for message in messages)
            for name, messages in splits.items()
        },
        "split_seed": SPLIT_SEED,
        "train_edit_seed": TRAIN_SEED,
        "validation_edit_seed": VALIDATION_SEED,
        "test_edit_seeds": TEST_SEEDS,
        "threshold": 0.5,
        "chosen_c": chosen,
    }
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    write_csv("training_edits.csv", [
        {"label": label, "edit": kind, "count": train_edits[label, kind]}
        for label in LABELS for kind in (*KNOWN_EDITS, "skipped")
    ])


def evaluate_metrics(truth, predictions):
    tn, fp, fn, tp = (
        int(count) for count in confusion_matrix(truth, predictions, labels=LABELS).ravel()
    )
    return {
        "n": len(truth),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "spam_precision": tp / (tp + fp) if tp + fp else 0.0,
        "spam_recall": tp / (tp + fn) if tp + fn else 0.0,
        "spam_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "ham_fpr": fp / (tn + fp) if tn + fp else 0.0,
    }


def compare_view(rows, metadata, indices, truth, original_pred, edited_pred):
    test_truth = [truth[index] for index in indices]
    original = evaluate_metrics(test_truth, [original_pred[index] for index in indices])
    edited = evaluate_metrics(test_truth, [edited_pred[index] for index in indices])
    rows.append({
        **metadata,
        **edited,
        "paired_original_spam_f1": original["spam_f1"],
        "delta_spam_f1": edited["spam_f1"] - original["spam_f1"],
        "paired_original_ham_fpr": original["ham_fpr"],
        "delta_ham_fpr": edited["ham_fpr"] - original["ham_fpr"],
    })


def evaluate_test(test, models):
    rows = []
    coverage = []
    error_candidates = []
    truth = [message.label for message in test]
    original_texts = view_texts(test, "original", TEST_SEEDS[0])
    original_pred = {name: predict(model, original_texts) for name, model in models.items()}

    for seed in TEST_SEEDS:
        for kind in EDIT_VIEWS:
            texts = view_texts(test, kind, seed)
            changed = [index for index, (a, b) in enumerate(zip(original_texts, texts)) if a != b]
            changed_by_label = Counter(truth[index] for index in changed)
            for label in LABELS:
                total = truth.count(label)
                coverage.append({
                    "seed": seed, "view": kind, "label": label, "total": total,
                    "changed": changed_by_label[label], "unchanged": total - changed_by_label[label],
                })

            edited_pred = {}
            for name, model in models.items():
                edited_pred[name] = original_pred[name] if kind == "original" else predict(model, texts)
                metadata = {"model": name, "seed": seed, "view": kind}
                compare_view(rows, {**metadata, "subset": "all"}, range(len(test)),
                             truth, original_pred[name], edited_pred[name])
                if changed:
                    compare_view(rows, {**metadata, "subset": "changed_only"}, changed,
                                 truth, original_pred[name], edited_pred[name])

            if seed == TEST_SEEDS[0]:
                gather_errors(error_candidates, kind, seed, test, changed, original_pred, edited_pred)

    return rows, coverage, sample_errors(error_candidates)


def gather_errors(candidates, kind, seed, test, changed, original_pred, edited_pred):
    indices = range(len(test)) if kind == "original" else changed
    for index in indices:
        message = test[index]
        wrong = [name for name in MODEL_NAMES if edited_pred[name][index] != message.label]
        if not wrong:
            continue
        newly_wrong = [name for name in wrong if original_pred[name][index] == message.label]
        candidates.append({
            "row": message.row,
            "truth": message.label,
            "view": kind,
            "seed": seed,
            "originally_correct_now_wrong": " ".join(newly_wrong),
            **{name: edited_pred[name][index] for name in MODEL_NAMES},
        })


def sample_errors(candidates):
    # Cover all views and labels. Prefer edit-induced failures, then model disagreement.
    selection = []
    used = set()
    buckets = []
    for kind in ("swap", "digits", "period", "original"):
        for label in LABELS:
            bucket = [row for row in candidates if row["truth"] == label and row["view"] == kind]
            bucket.sort(key=lambda row: (
                not bool(row["originally_correct_now_wrong"]),
                len({row[name] for name in MODEL_NAMES}) == 1,
                row["row"],
            ))
            buckets.append(bucket)

    for _ in range(2):
        for bucket in buckets:
            for row in bucket:
                if row["row"] not in used:
                    selection.append(row)
                    used.add(row["row"])
                    break
            if len(selection) == 12:
                return selection
    return selection


def summarize(rows):
    scores = (
        "tn", "fp", "fn", "tp", "spam_precision", "spam_recall", "spam_f1", "ham_fpr",
        "paired_original_spam_f1", "delta_spam_f1", "paired_original_ham_fpr", "delta_ham_fpr",
    )
    groups = {}
    for row in rows:
        key = (row["model"], row["view"], row["subset"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (model, view, subset), group in groups.items():
        for score in scores:
            values = [row[score] for row in group]
            summary.append({
                "model": model, "view": view, "subset": subset, "metric": score,
                "mean": mean(values), "min": min(values), "max": max(values),
            })
    return summary


DEMO_CASES = {
    1: (1964, "Spam example with a model disagreement"),
    2: (2290, "Legitimate message with a false positive"),
    3: (2805, "Spam example all four models miss after the edit"),
}


def save_demo_cases(test, models):
    test_rows = {message.row: message for message in test}
    rows = []
    for choice, (row, description) in DEMO_CASES.items():
        message = test_rows[row]
        texts = [message.text, edit_message(message, "swap", TEST_SEEDS[0])]
        for name, model in models.items():
            original, swapped = predict(model, texts)
            rows.append({
                "choice": choice, "description": description, "row": row,
                "seed": TEST_SEEDS[0], "label": message.label, "model": name,
                "original_prediction": original, "swap_prediction": swapped,
            })
    write_csv("demo_cases.csv", rows)


def run_experiment(splits, raw_counts):
    augmented, train_edits = augment_train(splits["train"])
    models, chosen, validation_rows = select_models(splits["train"], augmented, splits["validation"])
    save_validation(splits, chosen, raw_counts, train_edits, validation_rows)
    print("Selected C using validation only:", chosen, flush=True)

    metrics, coverage, errors = evaluate_test(splits["test"], models)
    summary = summarize(metrics)
    write_csv("metrics.csv", metrics)
    write_csv("summary.csv", summary)
    write_csv("coverage.csv", coverage)
    write_csv("errors.csv", errors)
    save_demo_cases(splits["test"], models)

    main_scores = {
        (item["model"], item["view"]): item["mean"]
        for item in summary if item["metric"] == "spam_f1" and item["subset"] == "all"
    }
    print("\nModel                 Clean F1  Mean swap F1   Change")
    for name in MODEL_NAMES:
        clean = main_scores[name, "original"]
        swap = main_scores[name, "swap"]
        print(f"{name:20}  {clean:.4f}    {swap:.4f}         {swap - clean:+.4f}")
    print("\nSaved results in", RESULTS)


def quoted(text):
    # Escape control characters and mask contact-length digit strings for display.
    return ascii(re.sub(r"\d{5,}", "[number]", text))


def show_demo_case(choice, cases, models):
    row, _ = DEMO_CASES[choice]
    message = cases[row]
    edited = edit_message(message, "swap", TEST_SEEDS[0])
    print(f"\nDataset row {row} | true label: {message.label} | edit seed: {TEST_SEEDS[0]}")
    print("Original:", quoted(message.text))
    print("Swapped: ", quoted(edited))
    print(f"\n{'Model':20} {'Original':>9} {'Swapped':>9}")
    for name, model in models.items():
        original_label, swapped_label = predict(model, [message.text, edited])
        print(f"{name:20} {original_label:>9} {swapped_label:>9}")


def demo(splits, choice):
    print("Fitting four models on the training split using the saved C values...", flush=True)
    settings = json.loads((RESULTS / "settings.json").read_text())
    augmented, _ = augment_train(splits["train"])
    models = {
        name: build_model(name, settings["chosen_c"][name], splits["train"], augmented)
        for name in MODEL_NAMES
    }
    cases = {message.row: message for message in splits["test"]}
    if choice is not None:
        show_demo_case(choice, cases, models)
        return

    while True:
        print("\nChoose a held-out example (q to quit)")
        for number, (_, description) in DEMO_CASES.items():
            print(f"  {number}. {description}")
        choice = input("> ").strip().lower()
        if choice in ("q", "quit"):
            return
        if choice not in ("1", "2", "3"):
            print("Enter 1, 2, 3, or q.")
            continue
        show_demo_case(int(choice), cases, models)


def review_errors(splits):
    messages = {message.row: message for message in splits["test"]}
    with (RESULTS / "errors.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            message = messages[int(row["row"])]
            print(f"\nRow {message.row} | label: {message.label} | {row['view']} | seed: {row['seed']}")
            print("Original:", quoted(message.text))
            if row["view"] != "original":
                text = edit_message(message, row["view"], int(row["seed"]))
                print("Edited:  ", quoted(text))
            print("Predictions:", ", ".join(f"{name}={row[name]}" for name in MODEL_NAMES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "run": "select C on validation data and regenerate final results",
        "demo": "compare four predictions on a few held-out examples",
        "errors": "show the saved test error sample and its message pairs",
    }
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description)
        command.add_argument("--data", type=Path, default=DATA_PATH, metavar="ZIP",
                             help="use a verified local UCI archive instead of the automatic download")
        if name == "demo":
            command.add_argument("--choice", type=int, choices=DEMO_CASES, metavar="{1,2,3}",
                                 help="show one example and exit")
    args = parser.parse_args()
    try:
        messages, raw_counts = load_data(args.data)
        splits = split_data(messages)
        with threadpool_limits(limits=1):
            if args.command == "run":
                run_experiment(splits, raw_counts)
            elif args.command == "demo":
                demo(splits, args.choice)
            else:
                review_errors(splits)
    except EOFError:
        print()
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
