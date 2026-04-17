#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFile
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PlantVillage image classifier on local folder split.")
    parser.add_argument("--train-dir", type=str, default="data_distribution_for_SVM/train", help="Train folder (ImageFolder format).")
    parser.add_argument("--val-dir", type=str, default="data_distribution_for_SVM/test", help="Validation folder (ImageFolder format).")
    parser.add_argument("--output-dir", type=str, default="outputs/pv_classifier", help="Directory for checkpoints and metadata.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug limit for train batches per epoch (0 = full).")
    parser.add_argument("--max-val-batches", type=int, default=0, help="Debug limit for val batches per epoch (0 = full).")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Checkpoint path to resume from. If omitted, auto-uses <output-dir>/last_model.pt when present.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1_from_confusion(conf_mat: np.ndarray) -> float:
    eps = 1e-9
    f1_scores = []
    for i in range(conf_mat.shape[0]):
        tp = conf_mat[i, i]
        fp = conf_mat[:, i].sum() - tp
        fn = conf_mat[i, :].sum() - tp
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        f1_scores.append(float(f1))
    return float(np.mean(f1_scores))


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, num_classes: int, max_batches: int = 0):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item() * labels.size(0)
            total_correct += (preds == labels).sum().item()
            total_seen += labels.size(0)

            labels_np = labels.cpu().numpy()
            preds_np = preds.cpu().numpy()
            for gt, pr in zip(labels_np, preds_np):
                conf_mat[gt, pr] += 1

    avg_loss = total_loss / max(total_seen, 1)
    acc = total_correct / max(total_seen, 1)
    macro_f1 = macro_f1_from_confusion(conf_mat)
    return avg_loss, acc, macro_f1


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(args.img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_tfms = transforms.Compose(
        [
            transforms.Resize(int(args.img_size * 1.14)),
            transforms.CenterCrop(args.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tfms)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=val_tfms)

    num_classes = len(train_ds.classes)
    if num_classes < 2:
        raise ValueError("Need at least 2 classes for training.")

    class_counts = np.bincount(train_ds.targets, minlength=num_classes).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1.0)
    class_weights = class_weights / class_weights.mean()

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    metadata = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "num_classes": num_classes,
        "class_to_idx": train_ds.class_to_idx,
        "idx_to_class": {str(v): k for k, v in train_ds.class_to_idx.items()},
        "args": vars(args),
        "history": [],
    }

    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"

    metadata_path = out_dir / "metadata.json"
    start_epoch = 1

    # Resume from explicit checkpoint path or from default last checkpoint.
    resume_path = Path(args.resume) if args.resume else last_path
    if resume_path.exists():
        ckpt = torch.load(str(resume_path), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resuming from checkpoint: {resume_path} (next epoch: {start_epoch})")

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                old_metadata = json.load(f)
            old_history = old_metadata.get("history", [])
            if isinstance(old_history, list):
                metadata["history"] = old_history

    if metadata_path.exists() and not metadata["history"]:
        with open(metadata_path, "r", encoding="utf-8") as f:
            existing_metadata = json.load(f)
        old_history = existing_metadata.get("history", [])
        if isinstance(old_history, list):
            metadata["history"] = old_history

    best_macro_f1 = -1.0
    if metadata["history"]:
        best_macro_f1 = max(float(x.get("val_macro_f1", -1.0)) for x in metadata["history"])

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    if start_epoch > args.epochs:
        print(f"No training needed. Checkpoint epoch already >= target epochs ({args.epochs}).")
        print(f"Final metadata: {metadata_path}")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_seen = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            if args.max_train_batches > 0 and batch_idx >= args.max_train_batches:
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            running_loss += loss.item() * labels.size(0)
            running_correct += (preds == labels).sum().item()
            running_seen += labels.size(0)

        scheduler.step()

        train_loss = running_loss / max(running_seen, 1)
        train_acc = running_correct / max(running_seen, 1)

        val_loss, val_acc, val_macro_f1 = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            max_batches=args.max_val_batches,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        metadata["history"].append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f}"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx,
                "epoch": epoch,
                "metrics": epoch_record,
            },
            last_path,
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_ds.class_to_idx,
                    "epoch": epoch,
                    "metrics": epoch_record,
                },
                best_path,
            )

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print(f"Training complete. Best model: {best_path}")
    print(f"Final metadata: {metadata_path}")


if __name__ == "__main__":
    main()
