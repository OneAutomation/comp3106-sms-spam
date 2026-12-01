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
