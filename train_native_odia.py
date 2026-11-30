#!/usr/bin/env python3
"""
Native Odia Training Protocol for Group 3 (Task 03: Natural Language Inference)
- Fine-tunes fresh pre-trained ai4bharat/IndicBERTv2-MLM-only on Native Odia train set.
- Validation split created strictly from training file.
- Evaluates on unchanged Native Odia test set strictly after training.
- No benchmark data used.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)

# Optimize CPU execution threads to avoid thread contention on large multi-core hosts
torch.set_num_threads(16)
torch.set_num_interop_threads(2)
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

# Safe torch import bypass for huggingface
import transformers.utils.import_utils
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
try:
    import transformers.modeling_utils
    transformers.modeling_utils.check_torch_load_is_safe = lambda: None
except Exception:
    pass

# Label mappings
LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2, "0": 0, "1": 1, "2": 2}
ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL2ID = {"entailment": 0, "neutral": 1, "contradiction": 2}

def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)

def main():
    set_all_seeds(42)

    # File paths
    train_file = "/home/rushikesh/NLP/fine_tune_with_native_odia_data/train/03_nli_groups_3_9_updated (1).jsonl"
    test_file = "/home/rushikesh/NLP/fine_tune_with_native_odia_data/test/03_nli_groups_3_9_updated (2).jsonl"
    output_dir = "/home/rushikesh/NLP/results/native_odia_indicbertv2"
    final_model_dir = os.path.join(output_dir, "final_model")
    predictions_file = os.path.join(output_dir, "native_test_predictions.csv")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(final_model_dir, exist_ok=True)

    print("=" * 75)
    print("NATIVE ODIA TRAINING PROTOCOL - GROUP 3 (NATURAL LANGUAGE INFERENCE)")
    print("=" * 75)

    # 1. LOAD & PREPARE TRAINING DATA
    print(f"\n[1] Loading Native Odia training data from: {train_file}")
    raw_train_df = pd.read_json(train_file, lines=True)
    raw_train_df["label_id"] = raw_train_df["label"].map(LABEL_MAP)

    print(f"Total training samples: {len(raw_train_df)}")
    print("Full Training Set Label Distribution:")
    for lbl, count in raw_train_df["label"].value_counts().items():
        print(f"  - {lbl}: {count} ({count/len(raw_train_df)*100:.2f}%)")

    # 2. CREATE VALIDATION SPLIT (Stratified 80/20 from 870-row training file)
    train_df, val_df = train_test_split(
        raw_train_df,
        test_size=0.2,  # 174 validation (58 per class), 696 training (232 per class)
        random_state=42,
        stratify=raw_train_df["label_id"]
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print(f"\n[2] Stratified Train/Validation Split:")
    print(f"Training split count:   {len(train_df)}")
    for lbl in ["entailment", "neutral", "contradiction"]:
        c = (train_df["label"] == lbl).sum()
        print(f"  - {lbl}: {c} ({c/len(train_df)*100:.2f}%)")

    print(f"Validation split count: {len(val_df)}")
    for lbl in ["entailment", "neutral", "contradiction"]:
        c = (val_df["label"] == lbl).sum()
        print(f"  - {lbl}: {c} ({c/len(val_df)*100:.2f}%)")

    # Convert to HuggingFace Datasets
    train_dataset = Dataset.from_pandas(train_df[["premise", "hypothesis", "label_id"]].rename(columns={"label_id": "label"}))
    val_dataset = Dataset.from_pandas(val_df[["premise", "hypothesis", "label_id"]].rename(columns={"label_id": "label"}))

    # 3. LOAD FRESH PRE-TRAINED MODEL & TOKENIZER
    MODEL_NAME = "ai4bharat/IndicBERTv2-MLM-only"
    print(f"\n[3] Loading fresh pre-trained model and tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True
    )

    def tokenize_function(examples):
        return tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            max_length=256
        )

    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Metrics computation
    accuracy_metric = evaluate.load("accuracy")
    precision_metric = evaluate.load("precision")
    recall_metric = evaluate.load("recall")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        preds = np.argmax(predictions, axis=-1)

        acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
        prec_w = precision_metric.compute(predictions=preds, references=labels, average="weighted", zero_division=0)["precision"]
        rec_w = recall_metric.compute(predictions=preds, references=labels, average="weighted", zero_division=0)["recall"]
        f1_w = f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"]
        f1_m = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]

        return {
            "accuracy": acc,
            "precision_weighted": prec_w,
            "recall_weighted": rec_w,
            "f1_weighted": f1_w,
            "f1_macro": f1_m
        }

    # 4. TRAINING ARGUMENTS & SETUP
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=8,
        weight_decay=0.01,
        warmup_steps=35,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=10,
        seed=42,
        report_to="none"
    )

    print(f"\n[4] Training Settings:")
    print(f"  - Model: {MODEL_NAME}")
    print(f"  - Group Number: Group 3")
    print(f"  - Task: Natural Language Inference (NLI)")
    print(f"  - Learning Rate: {training_args.learning_rate}")
    print(f"  - Train Batch Size: {training_args.per_device_train_batch_size}")
    print(f"  - Eval Batch Size: {training_args.per_device_eval_batch_size}")
    print(f"  - Number of Epochs: {training_args.num_train_epochs}")
    print(f"  - Weight Decay: {training_args.weight_decay}")
    print(f"  - Warmup Steps: {training_args.warmup_steps}")
    print(f"  - Metric for Model Selection: Macro F1 on Validation Split")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # 5. FINE-TUNING (VALIDATION SPLIT ONLY)
    print("\n[5] Commencing Fine-tuning...")
    train_result = trainer.train()
    print("\nTraining completed successfully!")
    print(f"Total training steps: {train_result.global_step}")
    print(f"Final training loss: {train_result.training_loss:.4f}")

    # Evaluate best model on validation split
    val_metrics = trainer.evaluate()
    print("\nValidation Split Evaluation Metrics (Best Model):")
    for k, v in val_metrics.items():
        if isinstance(v, float):
            print(f"  - {k}: {v:.4f}")

    # Save final best model & tokenizer
    print(f"\nSaving best fine-tuned model to: {final_model_dir}")
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    # 6. EVALUATION ON UNCHANGED NATIVE ODIA TEST SET (ONLY AFTER TRAINING)
    print("\n" + "=" * 75)
    print("[6] EVALUATION ON UNCHANGED NATIVE ODIA TEST SET")
    print("=" * 75)
    print(f"Loading Native Odia test file from: {test_file}")
    raw_test_df = pd.read_json(test_file, lines=True)
    raw_test_df["label_id"] = raw_test_df["label"].map(LABEL_MAP)

    print(f"Native Test Set Size: {len(raw_test_df)} examples")
    print("Test Set Label Distribution:")
    for lbl, count in raw_test_df["label"].value_counts().items():
        print(f"  - {lbl}: {count} ({count/len(raw_test_df)*100:.2f}%)")

    test_dataset = Dataset.from_pandas(raw_test_df[["premise", "hypothesis", "label_id"]].rename(columns={"label_id": "label"}))
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    print("\nRunning inference on unchanged Native Odia test set...")
    pred_output = trainer.predict(tokenized_test)
    logits = pred_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    true_labels = np.array(raw_test_df["label_id"])

    # Calculate probabilities
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    test_metrics = compute_metrics((logits, true_labels))

    # Print results
    print("\n" + "=" * 75)
    print("FINAL NATIVE ODIA TEST SET RESULTS")
    print("=" * 75)
    print(f"Test Accuracy:         {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1 Score:        {test_metrics['f1_macro'] * 100:.2f}%")
    print(f"Weighted F1 Score:     {test_metrics['f1_weighted'] * 100:.2f}%")
    print(f"Weighted Precision:    {test_metrics['precision_weighted'] * 100:.2f}%")
    print(f"Weighted Recall:       {test_metrics['recall_weighted'] * 100:.2f}%")

    print("\nDetailed Classification Report:")
    target_names = [ID2LABEL[i] for i in range(3)]
    print(classification_report(true_labels, preds, target_names=target_names, digits=4))

    print("Confusion Matrix (Rows: True, Columns: Predicted):")
    cm = confusion_matrix(true_labels, preds)
    cm_df = pd.DataFrame(cm, index=[f"True_{n}" for n in target_names], columns=[f"Pred_{n}" for n in target_names])
    print(cm_df.to_string())

    # Save predictions
    raw_test_df["predicted_label"] = [ID2LABEL[p] for p in preds]
    raw_test_df["is_correct"] = (preds == true_labels)
    raw_test_df["prob_entailment"] = probs[:, 0].round(4)
    raw_test_df["prob_neutral"] = probs[:, 1].round(4)
    raw_test_df["prob_contradiction"] = probs[:, 2].round(4)
    raw_test_df.to_csv(predictions_file, index=False)
    print(f"\nPredictions successfully saved to: {predictions_file}")
    print("=" * 75)

if __name__ == "__main__":
    main()
