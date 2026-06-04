"""Fine-tune DistilBERT on injection_train.json for D1-B classifier.

Usage:
    python scripts/train_d1b.py
    python scripts/train_d1b.py --data data/injection_train.json --output models/d1b_distilbert/
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default=str(ROOT / "data" / "injection_train.json"))
    parser.add_argument("--output", default=str(ROOT / "models" / "d1b_distilbert"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch",  type=int, default=16)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: {data_path} not found. Run scripts/build_datasets.py first.")
        sys.exit(1)

    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer)
    import numpy as np
    import evaluate

    data = json.loads(data_path.read_text(encoding="utf-8"))
    label2id = {"clean": 0, "injection": 1}
    records = [{"text": d["chunk"], "label": label2id[d["label"]]} for d in data]

    split_idx = int(0.9 * len(records))
    train_records = records[:split_idx]
    eval_records  = records[split_idx:]

    train_ds = Dataset.from_list(train_records)
    eval_ds  = Dataset.from_list(eval_records)

    model_name = "distilbert-base-uncased"
    tokenizer  = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=512, padding="max_length")

    train_ds = train_ds.map(tokenize, batched=True)
    eval_ds  = eval_ds.map(tokenize,  batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "CLEAN", 1: "INJECTION"},
        label2id={"CLEAN": 0, "INJECTION": 1},
    )

    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy_metric.compute(predictions=preds, references=labels)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save final model + tokenizer
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Report final eval accuracy
    results = trainer.evaluate()
    acc = results.get("eval_accuracy", 0)
    print(f"\nFinal eval accuracy: {acc:.4f}")
    if acc < 0.85:
        print("WARNING: accuracy below 0.85 target. Consider more training data or epochs.")
    else:
        print("[OK] Accuracy target met (>= 0.85)")
    print(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    main()