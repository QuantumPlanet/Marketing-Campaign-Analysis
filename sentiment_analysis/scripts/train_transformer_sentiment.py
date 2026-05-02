from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from sentiment_service.constants import MODEL_VERSION, TRAINING_LABELS, dataset_path, project_root
from sentiment_service.scoring import fit_auxiliary_score_model
from sentiment_service.text_utils import combine_text_fields, combine_text_fields_for_transformer
from sentiment_service.training import split_dataset

LABEL_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
ORDERED_LABELS = [ID_TO_LABEL[idx] for idx in range(3)]
PREPROCESSING_TAG = "transformer_v1"


@dataclass
class TrainingHistory:
    per_epoch_validation_macro_f1: list[float]
    per_epoch_train_loss: list[float]
    best_epoch: int


class SentimentDataset(Dataset):
    """Returns tokenized samples *without* padding so the collator can pad dynamically."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer: AutoTokenizer, max_length: int) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
        )
        item = {key: torch.tensor(value, dtype=torch.long) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_fp16: bool) -> tuple[torch.device, bool]:
    if torch.cuda.is_available():
        return torch.device("cuda"), prefer_fp16
    return torch.device("cpu"), False


def compute_class_weights(labels: list[int], num_labels: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_labels).astype(np.float64)
    counts[counts == 0] = 1.0
    total = counts.sum()
    weights = np.sqrt(total / (num_labels * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float)


def build_loader(
    frame: pd.DataFrame,
    tokenizer: AutoTokenizer,
    collator: DataCollatorWithPadding,
    batch_size: int,
    shuffle: bool,
    max_length: int,
) -> DataLoader:
    dataset = SentimentDataset(
        texts=frame["combined_text"].astype(str).tolist(),
        labels=frame["sentiment_label"].map(LABEL_TO_ID).tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def evaluate(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict, list[list[int]], list[int], list[int]]:
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    autocast_ctx = torch.cuda.amp.autocast if use_amp else _NullContext
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with autocast_ctx():
                outputs = model(**batch)
            predictions.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())
    macro_f1 = f1_score(labels, predictions, average="macro")
    report = classification_report(
        labels,
        predictions,
        target_names=ORDERED_LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(ORDERED_LABELS)))).tolist()
    return macro_f1, report, matrix, labels, predictions


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def prepare_transformer_frames(bundle) -> None:
    """Re-derive combined_text using transformer-style preprocessing on each split."""

    for frame in (bundle.train_frame, bundle.valid_frame, bundle.test_frame):
        frame["combined_text"] = combine_text_fields_for_transformer(frame).values


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    frame = pd.read_excel(dataset_path())
    frame["combined_text"] = combine_text_fields(frame)
    bundle = split_dataset(frame, random_state=args.seed)
    prepare_transformer_frames(bundle)

    device, use_amp = select_device(prefer_fp16=args.fp16)
    if args.fp16 and not use_amp:
        print(json.dumps({"warning": "fp16 requested but CUDA unavailable; falling back to fp32."}))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    ).to(device)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")

    train_loader = build_loader(bundle.train_frame, tokenizer, collator, args.batch_size, True, args.max_length)
    valid_loader = build_loader(bundle.valid_frame, tokenizer, collator, args.batch_size, False, args.max_length)
    test_loader = build_loader(bundle.test_frame, tokenizer, collator, args.batch_size, False, args.max_length)

    train_label_ids = bundle.train_frame["sentiment_label"].map(LABEL_TO_ID).tolist()
    class_weights = compute_class_weights(train_label_ids, num_labels=3).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped_params, lr=args.learning_rate)

    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    autocast_ctx = torch.cuda.amp.autocast if use_amp else _NullContext

    best_state: dict[str, torch.Tensor] | None = None
    best_valid_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history = TrainingHistory(per_epoch_validation_macro_f1=[], per_epoch_train_loss=[], best_epoch=-1)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                logits = model(**batch).logits
                loss = loss_fn(logits, labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu()) * labels.size(0)
            seen += labels.size(0)

        average_loss = running_loss / max(seen, 1)
        valid_f1, _, _, _, _ = evaluate(model, valid_loader, device, use_amp)
        history.per_epoch_validation_macro_f1.append(round(valid_f1, 6))
        history.per_epoch_train_loss.append(round(average_loss, 6))

        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(average_loss, 6),
                    "validation_macro_f1": round(valid_f1, 6),
                    "lr": scheduler.get_last_lr()[0],
                }
            )
        )

        if valid_f1 > best_valid_f1:
            best_valid_f1 = valid_f1
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stopping_patience:
                print(
                    json.dumps(
                        {
                            "early_stop": True,
                            "stopped_after_epoch": epoch + 1,
                            "best_epoch": best_epoch,
                        }
                    )
                )
                break

    assert best_state is not None, "Training never produced a best checkpoint."
    history.best_epoch = best_epoch
    model.load_state_dict(best_state)

    valid_f1, valid_report, valid_matrix, _, _ = evaluate(model, valid_loader, device, use_amp)
    test_f1, test_report, test_matrix, _, _ = evaluate(model, test_loader, device, use_amp)

    output_dir = project_root() / "artifacts" / "transformer_sentiment_model"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    score_model = fit_auxiliary_score_model(bundle.train_frame)
    joblib.dump(score_model, output_dir / "score_model.joblib")

    training_args_record = {
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_length": args.max_length,
        "max_grad_norm": args.max_grad_norm,
        "early_stopping_patience": args.early_stopping_patience,
        "fp16": use_amp,
        "seed": args.seed,
    }

    (output_dir / "inference_config.json").write_text(
        json.dumps(
            {
                "artifact_type": "transformer",
                "model_name": f"transformer_{args.model_name.replace('/', '_')}",
                "base_model": args.model_name,
                "model_version": MODEL_VERSION,
                "class_order": list(TRAINING_LABELS),
                "max_length": args.max_length,
                "preprocessing": PREPROCESSING_TAG,
                "class_weights": [float(w) for w in class_weights.detach().cpu().tolist()],
                "training_args": training_args_record,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "base_model": args.model_name,
                "best_epoch": best_epoch,
                "validation_macro_f1": valid_f1,
                "test_macro_f1": test_f1,
                "validation_report": valid_report,
                "test_report": test_report,
                "validation_confusion_matrix": valid_matrix,
                "test_confusion_matrix": test_matrix,
                "per_epoch_validation_macro_f1": history.per_epoch_validation_macro_f1,
                "per_epoch_train_loss": history.per_epoch_train_loss,
                "training_args": training_args_record,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(str(output_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a transformer sentiment classifier.")
    parser.add_argument("--model-name", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    fp16_group = parser.add_mutually_exclusive_group()
    fp16_group.add_argument("--fp16", dest="fp16", action="store_true", help="Enable mixed precision (default when CUDA is available).")
    fp16_group.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable mixed precision.")
    parser.set_defaults(fp16=True)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
