'''
use this to train from top level:
python -m train_tiny_router.py
'''


from pathlib import Path
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tiny_lane_model import TinyLanePresenceCNN
from dataset.lane_presence_dataset import LanePresenceDataset


# -------------------------
# Config
# -------------------------

TRAIN_CSV = "dataset/dataset_labels/train.csv"
VAL_CSV = "dataset/dataset_labels/val.csv"

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

INPUT_WIDTH = 224
INPUT_HEIGHT = 128
ROI_Y_START_FRAC = 0.40

NUM_WORKERS = 0  # use 0 on Windows/macOS if you get multiprocessing issues

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------
# Metrics
# -------------------------

def compute_binary_metrics(logits, labels, threshold=0.5):
    """
    logits: raw model outputs, shape [B, 1]
    labels: ground truth labels, shape [B, 1]
    """

    probs = torch.sigmoid(logits)
    preds = probs >= threshold
    targets = labels >= 0.5

    tp = ((preds == 1) & (targets == 1)).sum().item()
    tn = ((preds == 0) & (targets == 0)).sum().item()
    fp = ((preds == 1) & (targets == 0)).sum().item()
    fn = ((preds == 0) & (targets == 1)).sum().item()

    return tp, tn, fp, fn


def summarise_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


# -------------------------
# Train / validation loops
# -------------------------

def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()

    running_loss = 0.0

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        tp, tn, fp, fn = compute_binary_metrics(logits.detach(), labels)
        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = summarise_metrics(total_tp, total_tn, total_fp, total_fn)

    return epoch_loss, metrics


def validate_one_epoch(model, dataloader, criterion):
    model.eval()

    running_loss = 0.0

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0

    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)

            tp, tn, fp, fn = compute_binary_metrics(logits, labels)
            total_tp += tp
            total_tn += tn
            total_fp += fp
            total_fn += fn

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = summarise_metrics(total_tp, total_tn, total_fp, total_fn)

    confusion = {
        "tp": total_tp,
        "tn": total_tn,
        "fp": total_fp,
        "fn": total_fn,
    }

    return epoch_loss, metrics, confusion


# -------------------------
# Main
# -------------------------

def main():
    print(f"Using device: {DEVICE}")

    train_dataset = LanePresenceDataset(
        TRAIN_CSV,
        input_width=INPUT_WIDTH,
        input_height=INPUT_HEIGHT,
        roi_y_start_frac=ROI_Y_START_FRAC,
        augment=True,
    )

    val_dataset = LanePresenceDataset(
        VAL_CSV,
        input_width=INPUT_WIDTH,
        input_height=INPUT_HEIGHT,
        roi_y_start_frac=ROI_Y_START_FRAC,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    model = TinyLanePresenceCNN().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_val_loss = float("inf")
    best_val_f1 = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = time.time()

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_metrics, confusion = validate_one_epoch(
            model,
            val_loader,
            criterion,
        )

        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        print()
        print(f"Epoch {epoch}/{NUM_EPOCHS} - {elapsed:.1f}s")
        print(f"Train loss: {train_loss:.4f}")
        print(
            f"Train acc: {train_metrics['accuracy']:.4f} | "
            f"precision: {train_metrics['precision']:.4f} | "
            f"recall: {train_metrics['recall']:.4f} | "
            f"f1: {train_metrics['f1']:.4f}"
        )

        print(f"Val loss:   {val_loss:.4f}")
        print(
            f"Val acc:   {val_metrics['accuracy']:.4f} | "
            f"precision: {val_metrics['precision']:.4f} | "
            f"recall: {val_metrics['recall']:.4f} | "
            f"f1: {val_metrics['f1']:.4f}"
        )

        print(
            f"Confusion matrix: "
            f"TP={confusion['tp']} | "
            f"TN={confusion['tn']} | "
            f"FP={confusion['fp']} | "
            f"FN={confusion['fn']}"
        )

        # Save latest model every epoch
        latest_path = CHECKPOINT_DIR / "lane_router_latest.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_f1": val_metrics["f1"],
                "input_width": INPUT_WIDTH,
                "input_height": INPUT_HEIGHT,
                "roi_y_start_frac": ROI_Y_START_FRAC,
            },
            latest_path,
        )

        # Save best model by validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            best_loss_path = CHECKPOINT_DIR / "lane_router_best_loss.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_f1": val_metrics["f1"],
                    "input_width": INPUT_WIDTH,
                    "input_height": INPUT_HEIGHT,
                    "roi_y_start_frac": ROI_Y_START_FRAC,
                },
                best_loss_path,
            )

            print(f"Saved new best-loss model: {best_loss_path}")

        # Save best model by validation F1
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]

            best_f1_path = CHECKPOINT_DIR / "lane_router_best_f1.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_f1": val_metrics["f1"],
                    "input_width": INPUT_WIDTH,
                    "input_height": INPUT_HEIGHT,
                    "roi_y_start_frac": ROI_Y_START_FRAC,
                },
                best_f1_path,
            )

            print(f"Saved new best-F1 model: {best_f1_path}")

    print()
    print("Training complete.")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best val F1:   {best_val_f1:.4f}")


if __name__ == "__main__":
    main()