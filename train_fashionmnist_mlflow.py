# ============================================================
# FashionMNIST training script with MLflow logging.
#
# MLflow key concepts used in this script:
#   mlflow.set_experiment()     – choose/create the active experiment
#   mlflow.start_run()          – start a new run under that experiment
#   mlflow.log_params()         – log hyperparameters/config values
#   mlflow.log_metric()         – log scalar metrics over time (supports step=...)
#   mlflow.set_tags()           – log searchable metadata (useful for grouping)
#   mlflow.log_artifact()       – upload files such as checkpoints/images
#   mlflow.log_figure()         – log matplotlib figures (e.g. confusion matrix)
#   mlflow.log_table()          – log JSON tables for predictions / mistakes
#   mlflow.log_dict()           – log structured JSON/YAML metadata
#   mlflow.pytorch.log_model()  – log a PyTorch model in MLflow format
# ============================================================

import os
import random
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


# ============================================================
# CONFIG
# ============================================================
def get_config():
    config = {
        "experiment_name": "fashionmnist-pytorch-demo",
        "group_name": "model_comparison",   # searchable tag, similar to W&B grouping
        "model_name": "cnn",                # options: "mlp" or "cnn"
        "data_dir": "data",
        "checkpoint_dir": "checkpoints_mlflow",
        "batch_size": 128,
        "learning_rate": 1e-3,              # try 1e-2, 1e-3, 1e-4
        "epochs": 10,
        "hidden_dim_1": 256,
        "hidden_dim_2": 128,
        "cnn_channels_1": 32,
        "cnn_channels_2": 64,
        "num_classes": 10,
        "seed": 42,
    }

    if config["model_name"] == "mlp":
        config["run_name"] = (
            f"mlp-lr{config['learning_rate']}-"
            f"bs{config['batch_size']}-"
            f"h1{config['hidden_dim_1']}-"
            f"h2{config['hidden_dim_2']}-"
            f"seed{config['seed']}"
        )
    elif config["model_name"] == "cnn":
        config["run_name"] = (
            f"cnn-lr{config['learning_rate']}-"
            f"bs{config['batch_size']}-"
            f"c1{config['cnn_channels_1']}-"
            f"c2{config['cnn_channels_2']}-"
            f"seed{config['seed']}"
        )
    else:
        raise ValueError(f"Unsupported model_name: {config['model_name']}")

    return config


# ============================================================
# SETUP
# ============================================================
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device

# ============================================================
# DATA
# ============================================================
def build_dataloaders(config):
    transform = transforms.ToTensor()

    train_dataset = datasets.FashionMNIST(
        root=config["data_dir"],
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=config["data_dir"],
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    return train_loader, test_loader


# ============================================================
# MODEL
# ============================================================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10, c1=32, c2=64):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),   # 28x28 -> 14x14

            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),   # 14x14 -> 7x7
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(config):
    if config["model_name"] == "mlp":
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, config["hidden_dim_1"]),
            nn.ReLU(),
            nn.Linear(config["hidden_dim_1"], config["hidden_dim_2"]),
            nn.ReLU(),
            nn.Linear(config["hidden_dim_2"], config["num_classes"]),
        )
    elif config["model_name"] == "cnn":
        model = SimpleCNN(
            num_classes=config["num_classes"],
            c1=config["cnn_channels_1"],
            c2=config["cnn_channels_2"],
        )
    else:
        raise ValueError(f"Unsupported model_name: {config['model_name']}")

    return model


# ============================================================
# TRAIN
# ============================================================
def train_one_epoch(model, dataloader, loss_fn, optimizer, device, epoch):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Global step is more convenient than only batch_idx for the MLflow charts
        global_step = (epoch - 1) * len(dataloader) + batch_idx

        if batch_idx % 100 == 0:
            mlflow.log_metric("train_batch_loss", loss.item(), step=global_step)
            mlflow.log_metric("train_epoch_number", epoch, step=global_step)

    return total_loss / total_samples


# ============================================================
# EVAL
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions = outputs.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


@torch.no_grad()
def collect_predictions(model, dataloader, device):
    model.eval()

    all_true = []
    all_pred = []
    all_images = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_true.extend(labels.cpu().tolist())
        all_pred.extend(predictions.cpu().tolist())
        all_images.extend(images.cpu())

    return all_images, all_true, all_pred


def build_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def log_vision_artifacts(images, y_true, y_pred, artifact_dir="vision", max_samples=24, max_misclassified=24):
    """
    MLflow version of the W&B visual logging:
      - save sample prediction images as artifacts
      - save misclassified images as artifacts
      - log two tables that reference those artifact paths
      - log a confusion matrix figure
    """
    os.makedirs(artifact_dir, exist_ok=True)

    sample_rows = {
        "image_artifact": [],
        "true_label": [],
        "pred_label": [],
        "correct": [],
    }

    misclassified_rows = {
        "image_artifact": [],
        "true_label": [],
        "pred_label": [],
    }

    sample_count = 0
    misclassified_count = 0

    for idx, (img_tensor, t, p) in enumerate(zip(images, y_true, y_pred)):
        image_np = img_tensor.squeeze(0).numpy()  # 28 x 28
        correct = (t == p)

        if sample_count < max_samples:
            sample_path = os.path.join(artifact_dir, f"sample_{idx:03d}_true_{t}_pred_{p}.png")
            plt.imsave(sample_path, image_np, cmap="gray")

            mlflow.log_artifact(sample_path, artifact_path="vision/sample_predictions")

            sample_rows["image_artifact"].append(f"vision/sample_predictions/{Path(sample_path).name}")
            sample_rows["true_label"].append(CLASS_NAMES[t])
            sample_rows["pred_label"].append(CLASS_NAMES[p])
            sample_rows["correct"].append(correct)
            sample_count += 1

        if (not correct) and misclassified_count < max_misclassified:
            mis_path = os.path.join(artifact_dir, f"misclassified_{idx:03d}_true_{t}_pred_{p}.png")
            plt.imsave(mis_path, image_np, cmap="gray")

            mlflow.log_artifact(mis_path, artifact_path="vision/misclassified_examples")

            misclassified_rows["image_artifact"].append(f"vision/misclassified_examples/{Path(mis_path).name}")
            misclassified_rows["true_label"].append(CLASS_NAMES[t])
            misclassified_rows["pred_label"].append(CLASS_NAMES[p])
            misclassified_count += 1

        if sample_count >= max_samples and misclassified_count >= max_misclassified:
            break

    # Tables are stored as JSON artifacts in MLflow
    mlflow.log_table(sample_rows, artifact_file="tables/sample_predictions.json")
    mlflow.log_table(misclassified_rows, artifact_file="tables/misclassified_examples.json")

    # Confusion matrix figure
    cm = build_confusion_matrix(y_true, y_pred, num_classes=len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Test Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    mlflow.log_figure(fig, "plots/confusion_matrix.png")
    plt.close(fig)


def main():
    # ----------------------------
    # config / setup
    # ----------------------------
    config = get_config()
    seed_everything(config["seed"])
    device = get_device()

    print(f"Using device: {device}")
    print(f"Experiment name: {config['experiment_name']}")
    print(f"Group tag: {config['group_name']}")
    print(f"Run name: {config['run_name']}")

    # Set active experiment (MLflow's equivalent of a project container)
    mlflow.set_experiment(config["experiment_name"])

    # Optional if you are running a local tracking server:
    mlflow.set_tracking_uri("http://localhost:5000")

    with mlflow.start_run(run_name=config["run_name"]):
        # Tags are MLflow's best equivalent to W&B grouping / extra metadata
        mlflow.set_tags({
            "group_name": config["group_name"],
            "model_name": config["model_name"],
            "task": "fashionmnist_classification",
            "framework": "pytorch",
            "device": str(device),
        })

        # Log params for later comparison/search
        mlflow.log_params(config)

        # Save config and label metadata as JSON artifacts too
        mlflow.log_dict(config, "metadata/config.json")
        mlflow.log_dict({"class_names": CLASS_NAMES}, "metadata/class_names.json")

        checkpoint_dir = os.path.join(config["checkpoint_dir"], config["model_name"])
        os.makedirs(checkpoint_dir, exist_ok=True)

        # ----------------------------
        # data
        # ----------------------------
        train_loader, test_loader = build_dataloaders(config)

        # ----------------------------
        # model
        # ----------------------------
        model = build_model(config).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

        # ----------------------------
        # train / eval loop
        # ----------------------------
        best_accuracy = 0.0
        best_model_path = os.path.join(checkpoint_dir, "best_model.pt")

        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_one_epoch(
                model=model,
                dataloader=train_loader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
            )

            val_loss, val_accuracy = evaluate(
                model=model,
                dataloader=test_loader,
                loss_fn=loss_fn,
                device=device,
            )

            print(
                f"Epoch [{epoch}/{config['epochs']}] "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"val_accuracy={val_accuracy:.4f}"
            )

            # Epoch-level metrics
            mlflow.log_metric("train_epoch_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(model.state_dict(), best_model_path)

                mlflow.log_metric("best_val_accuracy", best_accuracy, step=epoch)
                mlflow.set_tag("best_epoch", epoch)
                print(f"Saved best model to: {best_model_path}")

        # ----------------------------
        # final save
        # ----------------------------
        final_model_path = os.path.join(checkpoint_dir, "final_model.pt")
        torch.save(model.state_dict(), final_model_path)
        print(f"Saved final model to: {final_model_path}")

        # Log checkpoint files as run artifacts
        mlflow.log_artifact(best_model_path, artifact_path="checkpoints")
        mlflow.log_artifact(final_model_path, artifact_path="checkpoints")

        # Log the final PyTorch model in MLflow model format
        mlflow.pytorch.log_model(model, name="final_model")

        # ----------------------------
        # vision-oriented logging
        # ----------------------------
        # Reload best checkpoint so the qualitative artifacts match best_val_accuracy
        model.load_state_dict(torch.load(best_model_path, map_location=device))

        images, y_true, y_pred = collect_predictions(
            model=model,
            dataloader=test_loader,
            device=device,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_vision_artifacts(
                images=images,
                y_true=y_true,
                y_pred=y_pred,
                artifact_dir=tmp_dir,
                max_samples=24,
                max_misclassified=24,
            )

        print("MLflow run finished.")
        print("Open the MLflow UI and inspect:")
        print("  - Params / metrics on the run page")
        print("  - Tags such as group_name and model_name")
        print("  - Artifacts under checkpoints/, plots/, vision/, tables/, metadata/")
        print("  - Logged model under final_model/")


if __name__ == "__main__":
    main()