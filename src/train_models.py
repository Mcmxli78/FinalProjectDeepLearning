from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import load_dataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)

from sklearn.model_selection import train_test_split

from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]

LABELS = ["factual", "belief", "uncertain"]

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

BELIEF_CUES = {
    "believe", "believes", "expect", "expects", "think", "thinks",
    "assumes", "hope", "views", "argues", "considers",
    "forecast", "predict", "predicted", "analysts"
}

UNCERTAIN_CUES = {
    "may", "might", "could", "uncertain", "unclear",
    "risk", "risks", "possibility", "doubt",
    "depends", "if", "whether", "possibly",
    "potential", "volatile"
}

FINANCE_CUES = {
    "revenue", "income", "stock", "shares", "bank",
    "cash", "assets", "debt", "market", "earnings",
    "profit", "dividend", "bond"
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


def weak_label(text):
    t = text.lower()

    if any(w in t for w in BELIEF_CUES):
        return "belief"

    if any(w in t for w in UNCERTAIN_CUES):
        return "uncertain"

    return "factual"


def cue_features(text):
    words = tokenize(text)

    total = max(len(words), 1)

    counts = Counter(words)

    belief_score = sum(counts[w] for w in BELIEF_CUES) / total

    uncertain_score = sum(counts[w] for w in UNCERTAIN_CUES) / total

    finance_score = sum(counts[w] for w in FINANCE_CUES) / total

    length_score = min(total / 30.0, 1.0)

    return [
        belief_score,
        uncertain_score,
        finance_score,
        length_score,
    ]


def build_vocab(texts):
    counts = Counter()

    for text in texts:
        counts.update(tokenize(text))

    vocab = {"<pad>": 0, "<unk>": 1}

    for word, _ in sorted(counts.items()):
        vocab[word] = len(vocab)

    return vocab


def encode(text, vocab, max_len):
    ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]

    return ids + [0] * (max_len - len(ids))


class EpistemicDataset(Dataset):
    def __init__(self, frame, vocab, max_len):
        self.ids = [
            encode(t, vocab, max_len)
            for t in frame.text.tolist()
        ]

        self.features = [
            cue_features(t)
            for t in frame.text.tolist()
        ]

        self.labels = [
            LABEL_TO_ID[x]
            for x in frame.label.tolist()
        ]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": torch.tensor(
                self.ids[i],
                dtype=torch.long,
            ),

            "features": torch.tensor(
                self.features[i],
                dtype=torch.float32,
            ),

            "label": torch.tensor(
                self.labels[i],
                dtype=torch.long,
            ),
        }


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_labels):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            64,
            padding_idx=0,
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True,
        )

        self.drop = nn.Dropout(0.2)

        self.classifier = nn.Linear(
            128,
            num_labels,
        )

    def forward(self, input_ids, features=None):
        embedded = self.embedding(input_ids)

        _, (h, _) = self.lstm(embedded)

        forward_hidden = h[-2]

        backward_hidden = h[-1]

        combined = torch.cat(
            [forward_hidden, backward_hidden],
            dim=1,
        )

        combined = self.drop(combined)

        return self.classifier(combined)


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_labels, max_len):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            64,
            padding_idx=0,
        )

        self.position = nn.Embedding(
            max_len,
            64,
        )

        layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=2,
        )

        self.drop = nn.Dropout(0.2)

        self.classifier = nn.Linear(
            64,
            num_labels,
        )

    def forward(self, input_ids, features=None):
        positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device,
        ).unsqueeze(0)

        padding_mask = input_ids.eq(0)

        x = (
            self.embedding(input_ids)
            + self.position(positions)
        )

        encoded = self.encoder(
            x,
            src_key_padding_mask=padding_mask,
        )

        valid_tokens = (~padding_mask).unsqueeze(-1)

        pooled = (
            encoded * valid_tokens
        ).sum(1) / valid_tokens.sum(1).clamp(min=1)

        pooled = self.drop(pooled)

        return self.classifier(pooled)


class MultimodalFusionClassifier(nn.Module):
    def __init__(self, vocab_size, num_labels, max_len):
        super().__init__()

        self.text = TransformerClassifier(
            vocab_size,
            64,
            max_len,
        )

        self.text.classifier = nn.Identity()

        self.feature_encoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.classifier = nn.Linear(
            80,
            num_labels,
        )

    def forward(self, input_ids, features):
        text_vector = self.text(input_ids)

        feature_vector = self.feature_encoder(features)

        fused = torch.cat(
            [text_vector, feature_vector],
            dim=1,
        )

        return self.classifier(fused)


def evaluate(model, loader, device):
    model.eval()

    gold = []
    pred = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)

            features = batch["features"].to(device)

            labels = batch["label"]

            logits = model(
                input_ids,
                features,
            )

            predictions = logits.argmax(1).cpu().tolist()

            pred.extend(predictions)

            gold.extend(labels.tolist())

    accuracy = accuracy_score(gold, pred)

    macro_f1 = f1_score(
        gold,
        pred,
        average="macro",
    )

    report = classification_report(
        gold,
        pred,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
    }


def train_one(
    model,
    train_loader,
    val_loader,
    epochs,
    lr,
    model_name,
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
    )

    loss_fn = nn.CrossEntropyLoss()

    best_state = None

    best_f1 = -1

    print("\n" + "=" * 80)
    print(f"Training model: {model_name}")
    print(f"Using device: {device}")
    print(f"Epochs: {epochs}")
    print("=" * 80)

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0

        correct = 0

        total = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)

            features = batch["features"].to(device)

            labels = batch["label"].to(device)

            optimizer.zero_grad()

            logits = model(
                input_ids,
                features,
            )

            loss = loss_fn(logits, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            predictions = logits.argmax(1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = total_loss / len(train_loader)

        train_accuracy = correct / total

        val_metrics = evaluate(
            model,
            val_loader,
            device,
        )

        print(
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_accuracy:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            print(
                f"  New best validation Macro-F1: "
                f"{best_f1:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"Best validation Macro-F1 "
        f"for {model_name}: {best_f1:.4f}"
    )

    return model, device


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max-len",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=13,
    )

    args = parser.parse_args()

    set_seed(args.seed)

    print("\n" + "=" * 80)
    print("HYPERPARAMETERS")
    print("=" * 80)

    print(f"Seed: {args.seed}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Maximum sequence length: {args.max_len}")
    print(f"Learning rate: 2e-3")

    print("\nModel configurations:")
    print("LSTM hidden size: 64")
    print("Transformer embedding dimension: 64")
    print("Transformer attention heads: 4")
    print("Transformer encoder layers: 2")
    print("Dropout rate: 0.2")

    print("=" * 80)

    print("\nLoading large financial dataset...")

    ds = load_dataset(
        "zeroshot/twitter-financial-news-sentiment",
        split="train",
    )

    df = pd.DataFrame(ds)

    df = df[["text"]]

    df["text"] = (
        df["text"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df.text.str.len() > 0
    ].drop_duplicates("text")

    df["label"] = df["text"].apply(weak_label)

    print(f"Loaded {len(df)} financial samples.")

    print("\nLabel distribution:")
    print(df.label.value_counts())

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df.label,
        random_state=args.seed,
    )

    train_df, val_df = train_test_split(
        train_df,
        test_size=0.1,
        stratify=train_df.label,
        random_state=args.seed,
    )

    print("\nSplit sizes:")
    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")

    vocab = build_vocab(
        train_df.text.tolist()
    )

    print(f"\nVocabulary size: {len(vocab)}")

    train_loader = DataLoader(
        EpistemicDataset(
            train_df,
            vocab,
            args.max_len,
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        EpistemicDataset(
            val_df,
            vocab,
            args.max_len,
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        EpistemicDataset(
            test_df,
            vocab,
            args.max_len,
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )

    models = {
        "lstm": LSTMClassifier(
            len(vocab),
            len(LABELS),
        ),

        "transformer": TransformerClassifier(
            len(vocab),
            len(LABELS),
            args.max_len,
        ),

        "multimodal_late_fusion":
        MultimodalFusionClassifier(
            len(vocab),
            len(LABELS),
            args.max_len,
        ),
    }

    results = {}

    for name, model in models.items():
        trained_model, device = train_one(
            model,
            train_loader,
            val_loader,
            args.epochs,
            2e-3,
            name,
        )

        test_metrics = evaluate(
            trained_model,
            test_loader,
            device,
        )

        results[name] = test_metrics

        print("\n" + "-" * 80)

        print(f"FINAL TEST RESULTS FOR {name}")

        print("-" * 80)

        print(
            f"Accuracy: "
            f"{test_metrics['accuracy']:.4f}"
        )

        print(
            f"Macro-F1: "
            f"{test_metrics['macro_f1']:.4f}"
        )

    payload = {
        "results": results
    }

    results_dir = ROOT / "results"

    results_dir.mkdir(exist_ok=True)

    output_path = (
        results_dir / "metrics.json"
    )

    output_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("ALL TRAINING COMPLETE")
    print("=" * 80)

    print(
        f"Saved metrics to: "
        f"{output_path}"
    )

    print("\nSummary:")

    for name, result in results.items():
        print(
            f"{name:25s} | "
            f"accuracy={result['accuracy']:.4f} | "
            f"macro_f1={result['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()