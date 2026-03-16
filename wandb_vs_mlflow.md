# WandB vs MLflow — Comparative Learning Guide

> Based on `train_fashionmnist_wandb.py` and `train_fashionmnist_mlflow.py`.  
> Each section focuses on **one concept** and shows both tools side by side so you can learn the mental model once and see how each library expresses it.

---

## Table of Contents

- [WandB vs MLflow — Comparative Learning Guide](#wandb-vs-mlflow--comparative-learning-guide)
  - [Table of Contents](#table-of-contents)
  - [1. Design Philosophy](#1-design-philosophy)
    - [Mental model analogy](#mental-model-analogy)
  - [2. Concept Vocabulary Map](#2-concept-vocabulary-map)
  - [3. Installation \& Imports](#3-installation--imports)
  - [4. Configuring a Run](#4-configuring-a-run)
  - [5. Organizing Experiments \& Grouping Runs](#5-organizing-experiments--grouping-runs)
  - [6. Starting a Run](#6-starting-a-run)
  - [7. Logging Hyperparameters](#7-logging-hyperparameters)
  - [8. Logging Metrics — Batch Level](#8-logging-metrics--batch-level)
  - [9. Logging Metrics — Epoch Level](#9-logging-metrics--epoch-level)
  - [10. Tracking Best / Summary Values](#10-tracking-best--summary-values)
  - [11. Gradient \& Weight Monitoring](#11-gradient--weight-monitoring)
  - [12. Logging Images \& Prediction Tables](#12-logging-images--prediction-tables)
  - [13. Logging a Confusion Matrix](#13-logging-a-confusion-matrix)
  - [14. Saving Checkpoints as Artifacts](#14-saving-checkpoints-as-artifacts)
  - [15. Saving the Trained Model](#15-saving-the-trained-model)
  - [16. Ending a Run](#16-ending-a-run)
  - [17. Full `main()` Side by Side](#17-full-main-side-by-side)
  - [18. Viewing the Dashboard](#18-viewing-the-dashboard)
    - [Searching for runs programmatically](#searching-for-runs-programmatically)
  - [19. Quick API Reference Table](#19-quick-api-reference-table)
  - [20. When to Choose Which Tool](#20-when-to-choose-which-tool)
    - [Choose WandB when…](#choose-wandb-when)
    - [Choose MLflow when…](#choose-mlflow-when)
    - [They can coexist](#they-can-coexist)

---

## 1. Design Philosophy

Understanding the **intent** behind each tool prevents confusion when their APIs diverge.

| Dimension | WandB | MLflow |
|---|---|---|
| **Core focus** | Experiment tracking + collaboration for deep learning teams | End-to-end ML lifecycle (tracking → packaging → deployment) |
| **Hosting** | Cloud-first; free tier available; self-hosted option | Local-first (`mlruns/` folder); optional remote tracking server |
| **UI** | Rich real-time dashboard at wandb.ai | Local `mlflow ui` server you run yourself |
| **Model serving** | Separate product (W&B Launch / Registry) | Built-in `mlflow models serve` |
| **Gradient tracking** | Built-in via `wandb.watch()` | Not built-in; requires manual hooks |
| **Tone** | Opinionated, batteries-included | Modular; you assemble the pieces you need |

### Mental model analogy

- **WandB** is like a team wiki that updates in real time — every run streams live to a shared cloud workspace.  
- **MLflow** is like a local lab notebook that you can optionally publish to a server — runs are plain files on disk until you choose to share them.

---

## 2. Concept Vocabulary Map

Before diving into code, map the terminology so you always know which concept corresponds to which.

| Concept | WandB term | MLflow term |
|---|---|---|
| Top-level container for all runs of one task | **Project** (`project=` in `wandb.init`) | **Experiment** (`mlflow.set_experiment()`) |
| A single training execution | **Run** | **Run** |
| Sub-grouping of runs within a project | **Group** (`group=` in `wandb.init`) | **Tag** (e.g. `group_name` tag via `mlflow.set_tags()`) |
| Human-readable run label | **Run name** (`name=` in `wandb.init`) | **Run name** (`run_name=` in `mlflow.start_run()`) |
| Hyperparameters | **Config** (`wandb.config`) | **Params** (`mlflow.log_params()`) |
| Time-series scalars | **Logged metrics** (`wandb.log()`) | **Metrics** (`mlflow.log_metric()`) |
| Final/best scalar (not time-series) | **Summary** (`wandb.run.summary`) | Metric logged once, or a tag |
| Files attached to a run | **Artifacts** (`wandb.save()`) | **Artifacts** (`mlflow.log_artifact()`) |
| Packaged model with schema | W&B Model Registry | **MLflow Model** (`mlflow.pytorch.log_model()`) |
| Searchable key-value metadata | Part of config | **Tags** (`mlflow.set_tags()`) |

---

## 3. Installation & Imports

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```bash
pip install wandb
wandb login        # authenticate once; stores token in ~/.netrc
```

```python
import wandb
```

</td>
<td>

```bash
pip install mlflow
# No login needed for local tracking.
# For a remote server: set MLFLOW_TRACKING_URI env var.
```

```python
import mlflow
import mlflow.pytorch   # framework-specific sub-package
```

</td>
</tr>
</table>

**Key difference:** WandB requires a cloud account and a one-time `wandb login`. MLflow works entirely offline by default — runs are stored in `./mlruns/` with no account required.

---

## 4. Configuring a Run

Both scripts define all hyperparameters in a single `get_config()` dict before anything else. This is good practice regardless of which tool you use.

<table>
<tr>
<th width="50%">WandB — <code>get_config()</code></th>
<th width="50%">MLflow — <code>get_config()</code></th>
</tr>
<tr>
<td>

```python
config = {
    "project_name":   "fashionmnist-pytorch-demo",
    "group_name":     "model_comparison",
    "model_name":     "cnn",
    "batch_size":     128,
    "learning_rate":  1e-3,
    "epochs":         10,
    "hidden_dim_1":   256,
    "hidden_dim_2":   128,
    "cnn_channels_1": 32,
    "cnn_channels_2": 64,
    "num_classes":    10,
    "seed":           42,
}
```

WandB reads this dict at `wandb.init(config=config)` and exposes every key via `wandb.config`.

</td>
<td>

```python
config = {
    "experiment_name": "fashionmnist-pytorch-demo",
    "group_name":      "model_comparison",  # becomes a Tag
    "model_name":      "cnn",
    "batch_size":      128,
    "learning_rate":   1e-3,
    "epochs":          10,
    "hidden_dim_1":    256,
    "hidden_dim_2":    128,
    "cnn_channels_1":  32,
    "cnn_channels_2":  64,
    "num_classes":     10,
    "seed":            42,
}
```

MLflow stores this via `mlflow.log_params(config)` — values are plain strings in the run record.

</td>
</tr>
</table>

> The two dicts are almost identical. The only structural difference is `project_name` (WandB) vs `experiment_name` (MLflow) — different vocabulary, same concept.

---

## 5. Organizing Experiments & Grouping Runs

One of the most practically important organisational concepts: how do you group related runs (e.g. MLP vs CNN sweeps) together in the UI?

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
wandb.init(
    project="fashionmnist-pytorch-demo",  # top-level bucket
    name="cnn-lr0.001-bs128-...",         # this run's label
    group="model_comparison",             # visual cluster
    config=config,
)
```

- **Project** = the namespace (one per task/paper/team effort).
- **Group** = a visual lane inside the project; all runs with the same group string are clustered together in the UI.
- Both `project` and `group` are first-class UI concepts with dedicated columns and filters.

</td>
<td>

```python
mlflow.set_experiment("fashionmnist-pytorch-demo")  # top-level bucket

with mlflow.start_run(run_name="cnn-lr0.001-bs128-..."):
    mlflow.set_tags({
        "group_name": "model_comparison",   # searchable tag
        "model_name": "cnn",
        "task":       "fashionmnist_classification",
        "framework":  "pytorch",
        "device":     str(device),
    })
```

- **Experiment** = the namespace (created automatically if it doesn't exist).
- **Tags** are the grouping mechanism — no dedicated "group" concept. Filter runs in the UI by tag value.
- Tags are also useful for arbitrary metadata (device, framework, etc.).

</td>
</tr>
</table>

**Takeaway:** WandB's `group` is a dedicated UI feature; MLflow achieves the same with free-form tags. WandB is more opinionated; MLflow is more flexible.

---

## 6. Starting a Run

This is the central lifecycle call in both tools.

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# Function call — returns a Run object
wandb.init(
    project=config["project_name"],
    name=config["run_name"],
    group=config["group_name"],
    config=config,
)

# Update config with values known after init
wandb.config.update(
    {"device": str(device)},
    allow_val_change=True
)

# ... all your training code ...

wandb.finish()  # must call explicitly
```

`wandb.init()` immediately opens a connection to the cloud and starts streaming. The run stays active until `wandb.finish()`.

</td>
<td>

```python
# Context manager — preferred pattern
mlflow.set_experiment(config["experiment_name"])
mlflow.set_tracking_uri("http://localhost:5000")  # optional

with mlflow.start_run(run_name=config["run_name"]):
    mlflow.set_tags({...})
    mlflow.log_params(config)

    # ... all your training code ...

# Run ends automatically when the `with` block exits
```

`mlflow.start_run()` is commonly used as a context manager. The run is finalised (status = FINISHED) on a clean exit, or FAILED on an exception.

</td>
</tr>
</table>

**Key difference:**

| | WandB | MLflow |
|---|---|---|
| Pattern | Imperative (`init` … `finish`) | Context manager (`with start_run`) |
| Safety on crash | Auto-marked CRASHED if process dies | Auto-marked FAILED on exception exit |
| Config update after init | `wandb.config.update(...)` | Not needed — `log_params` can be called any time |

---

## 7. Logging Hyperparameters

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# Done at init time — no separate call needed
wandb.init(config=config)

# Access anywhere in the run:
lr = wandb.config.learning_rate
```

Config is uploaded as a structured dict. In the dashboard you see each key as a column in the runs table, with type-aware filtering.

</td>
<td>

```python
# Explicit call — can be done any time inside start_run
mlflow.log_params(config)

# Also save as a JSON artifact for richer querying:
mlflow.log_dict(config, "metadata/config.json")
```

Params are stored as strings in the run record. The dashboard shows them as filterable columns. `log_dict` lets you also store the full config as a structured file.

</td>
</tr>
</table>

**Gotcha:** MLflow `log_params` converts all values to strings. `{"learning_rate": 0.001}` becomes `"0.001"` in the param store, which can break search queries that compare numerically. Use `log_metric` for values you want numeric filtering on.

---

## 8. Logging Metrics — Batch Level

Both scripts log loss every 100 batches during training. The step semantics differ.

<table>
<tr>
<th width="50%">WandB — inside <code>train_one_epoch()</code></th>
<th width="50%">MLflow — inside <code>train_one_epoch()</code></th>
</tr>
<tr>
<td>

```python
if batch_idx % 100 == 0:
    wandb.log({
        "train/batch_loss": loss.item(),
        "train/epoch":      epoch,
        "train/batch_idx":  batch_idx,
    })
```

- `wandb.log()` auto-increments an internal step counter.
- Keys with a `/` prefix (e.g. `train/`) create named sub-sections in the UI — a namespace convention, not a language feature.
- Log multiple keys in one dict call to keep them on the **same x-axis step**.

</td>
<td>

```python
# Compute a monotonically increasing global step
global_step = (epoch - 1) * len(dataloader) + batch_idx

if batch_idx % 100 == 0:
    mlflow.log_metric(
        "train_batch_loss", loss.item(), step=global_step
    )
    mlflow.log_metric(
        "train_epoch_number", epoch, step=global_step
    )
```

- MLflow has **no auto-step counter** — you must pass `step=` explicitly.
- `global_step` = epoch offset + batch_idx ensures the metric chart has a meaningful, monotonic x-axis across epochs.
- No namespace separator in metric names; use underscores by convention.

</td>
</tr>
</table>

**Key difference:** WandB manages the step automatically; MLflow makes you own it. In WandB you can reset the step per epoch if you want; with MLflow you must compute a global step once your training runs multiple epochs.

---

## 9. Logging Metrics — Epoch Level

<table>
<tr>
<th width="50%">WandB — inside <code>main()</code> training loop</th>
<th width="50%">MLflow — inside <code>main()</code> training loop</th>
</tr>
<tr>
<td>

```python
for epoch in range(1, config["epochs"] + 1):
    train_loss = train_one_epoch(...)
    val_loss, val_accuracy = evaluate(...)

    wandb.log({
        "epoch":            epoch,
        "train/epoch_loss": train_loss,
        "val/loss":         val_loss,
        "val/accuracy":     val_accuracy,
    })
```

Multiple metrics in one `wandb.log({})` call share the same x-axis step — they all plot against the same point on the time axis.

</td>
<td>

```python
for epoch in range(1, config["epochs"] + 1):
    train_loss = train_one_epoch(...)
    val_loss, val_accuracy = evaluate(...)

    mlflow.log_metric("train_epoch_loss", train_loss,   step=epoch)
    mlflow.log_metric("val_loss",         val_loss,     step=epoch)
    mlflow.log_metric("val_accuracy",     val_accuracy, step=epoch)
```

Each metric is logged individually. Passing `step=epoch` keeps all three on the same x-axis in the UI.

</td>
</tr>
</table>

**Tip:** Both tools let you plot any two metrics against each other in the dashboard. The step value is just the x-axis default — you can visualise `val_accuracy` vs `val_loss` regardless of how you logged them.

---

## 10. Tracking Best / Summary Values

You often want to record a single "best" value for a run (e.g. best validation accuracy) that is easy to sort/filter across dozens of runs — separate from the per-step time-series.

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
if val_accuracy > best_accuracy:
    best_accuracy = val_accuracy

    # wandb.run.summary is a dict of "final" values.
    # They appear in the runs table for sorting/filtering
    # but are NOT plotted on a time-series chart.
    wandb.run.summary["best_val_accuracy"] = best_accuracy
```

`wandb.run.summary` is a **dedicated concept** — there is a clear semantic distinction between "metric over time" (`wandb.log`) and "final result" (`run.summary`).

</td>
<td>

```python
if val_accuracy > best_accuracy:
    best_accuracy = val_accuracy

    # Option 1: log as a metric with the current epoch as step.
    # The latest value becomes the "summary" in the MLflow UI.
    mlflow.log_metric(
        "best_val_accuracy", best_accuracy, step=epoch
    )

    # Option 2: store as a tag (string only, but searchable).
    mlflow.set_tag("best_epoch", epoch)
```

MLflow has **no dedicated summary concept**. The last logged value of a metric is shown as the summary cell in the experiments table. You can also use a tag for string metadata about the best run.

</td>
</tr>
</table>

**Key difference:** WandB's `run.summary` is semantically distinct from `wandb.log`. In MLflow you simulate it by logging a metric whose latest value happens to be the best — just a convention.

---

## 11. Gradient & Weight Monitoring

Tracking how gradients and weights evolve during training is critical for diagnosing vanishing/exploding gradients.

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# One line — hooks into PyTorch autograd automatically
wandb.watch(
    model,
    loss_fn,
    log="all",      # "all" = gradients + parameters
                    # "gradients" = gradients only
                    # "parameters" = weights only
    log_freq=100,   # record every 100 optimizer steps
)
```

`wandb.watch()` registers backward hooks on all model parameters. Gradient histograms appear in the **Gradients** panel of the W&B run page automatically.

</td>
<td>

```python
# MLflow has NO built-in equivalent to wandb.watch().
# To approximate it you must write manual hooks:

for name, param in model.named_parameters():
    if param.grad is not None:
        mlflow.log_metric(
            f"grad_norm_{name}",
            param.grad.norm().item(),
            step=global_step
        )
```

This is verbose and only captures gradient norms, not full histograms. MLflow is not designed for deep learning introspection at this level.

</td>
</tr>
</table>

**Key difference:** This is arguably WandB's biggest advantage over MLflow for deep learning practitioners. `wandb.watch()` requires zero boilerplate and gives histogram visualisations. MLflow requires custom code and gives only numeric norms.

---

## 12. Logging Images & Prediction Tables

After training, both scripts log sample predictions and misclassified examples, but with very different mechanics.

<table>
<tr>
<th width="50%">WandB — <code>log_vision_predictions()</code></th>
<th width="50%">MLflow — <code>log_vision_artifacts()</code></th>
</tr>
<tr>
<td>

```python
# Wrap a tensor directly — no file saving needed
image_for_wandb = wandb.Image(
    images_cpu[i],
    caption=f"true={CLASS_NAMES[t]}, pred={CLASS_NAMES[p]}"
)

# Build an interactive table in memory
sample_table = wandb.Table(
    columns=["image", "true_label", "pred_label", "correct"],
    data=sample_rows,   # rows contain wandb.Image objects
)

# Log everything in one call
wandb.log({
    "eval/sample_predictions":    sample_table,
    "eval/misclassified_examples": misclassified_table,
})
```

Images are embedded inline in the table. In the W&B UI you can click any row and see the image, filter by column, and sort — all without downloading files.

</td>
<td>

```python
# Save each image to disk first
sample_path = os.path.join(
    artifact_dir,
    f"sample_{idx:03d}_true_{t}_pred_{p}.png"
)
plt.imsave(sample_path, image_np, cmap="gray")

# Upload the saved file as an artifact
mlflow.log_artifact(
    sample_path,
    artifact_path="vision/sample_predictions"
)

# Log a JSON table that references artifact paths
mlflow.log_table(
    {"image_artifact": [...], "true_label": [...], ...},
    artifact_file="tables/sample_predictions.json"
)
```

MLflow stores images as files in the artifact store. The table is a JSON file. Images are not embedded in the table — you navigate the artifact tree to find them.

</td>
</tr>
</table>

**Key difference:**

| | WandB | MLflow |
|---|---|---|
| Image in memory | `wandb.Image(tensor)` — no file I/O | Must `plt.imsave()` first |
| Table with embedded images | Yes — `wandb.Table` + `wandb.Image` | No — table stores paths, not pixels |
| Interactivity | Filter, sort, zoom in the UI | Browse files in the artifact tree |
| Disk usage | No local files created | Temp directory of PNGs required |

---

## 13. Logging a Confusion Matrix

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# One-liner — built-in chart, fully interactive heatmap
confusion = wandb.plot.confusion_matrix(
    preds=all_pred,
    y_true=all_true,
    class_names=CLASS_NAMES,
    title="Test Confusion Matrix",
)

wandb.log({"eval/confusion_matrix": confusion})
```

`wandb.plot.confusion_matrix()` renders an **interactive** heatmap directly in the dashboard — you can hover to see counts, zoom in on classes, and compare across runs.

</td>
<td>

```python
# Build manually with matplotlib
cm = build_confusion_matrix(y_true, y_pred, len(CLASS_NAMES))
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, cmap="Blues")
ax.set_title("Test Confusion Matrix")
# ... axis labels, tick labels, cell text ...
fig.tight_layout()

# Log the figure — stored as a PNG artifact
mlflow.log_figure(fig, "plots/confusion_matrix.png")
plt.close(fig)
```

The MLflow confusion matrix is a static PNG. You can view it in the artifacts tab, but cannot interact with it in the UI.

</td>
</tr>
</table>

> This pattern repeats across many chart types: WandB provides built-in interactive charts (`wandb.plot.*`) while MLflow stores static matplotlib figures as artifacts.

---

## 14. Saving Checkpoints as Artifacts

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# Save the best model during training
best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
torch.save(model.state_dict(), best_model_path)

# After training — upload with a glob pattern
wandb.save(os.path.join(checkpoint_dir, "*.pt"))
```

`wandb.save()` uploads files matching a glob pattern. Files are attached to the current run and accessible from the run's **Files** tab in the UI.

</td>
<td>

```python
# Save the best model during training
torch.save(model.state_dict(), best_model_path)

# Upload explicitly — each file is a separate call
mlflow.log_artifact(
    best_model_path,
    artifact_path="checkpoints"   # subfolder in the artifact store
)
mlflow.log_artifact(
    final_model_path,
    artifact_path="checkpoints"
)
```

`mlflow.log_artifact()` uploads one file at a time (or a directory with `log_artifacts()`). The `artifact_path` sets the folder structure inside the run's artifact store.

</td>
</tr>
</table>

---

## 15. Saving the Trained Model

Beyond raw `.pt` files, both tools support saving a model in a **portable format** that includes metadata, dependencies, and a standard load interface.

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# WandB's approach: save the state_dict file as an artifact.
# For a full registry-registered model, use the W&B Model Registry
# (typically done via the W&B UI or artifact versioning API).
wandb.save(os.path.join(checkpoint_dir, "*.pt"))
```

WandB focuses on artifact versioning through its **Artifact** API (not used directly in this script). The Model Registry is a separate UI-driven workflow built on top of artifacts.

</td>
<td>

```python
# MLflow's built-in model packaging:
# Saves the model + conda/pip environment + a MLmodel manifest
mlflow.pytorch.log_model(model, name="final_model")

# Later, load it anywhere without knowing the architecture:
loaded = mlflow.pytorch.load_model("runs:/<run_id>/final_model")
```

`mlflow.pytorch.log_model()` stores the model in **MLflow Model format** — a directory containing the serialised model, a `MLmodel` manifest describing the flavors (pytorch, python_function), and the Python environment. This is the foundation for `mlflow models serve`.

</td>
</tr>
</table>

**Key difference:** MLflow's model packaging (`log_model`) is production-grade out of the box — it captures the environment and exposes a standard loading API. WandB's equivalent requires the separate Artifacts and Model Registry workflow.

---

## 16. Ending a Run

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

```python
# Must call explicitly at the end of the script
wandb.finish()
```

`wandb.finish()` flushes any remaining buffered metrics, marks the run as **Finished** in the dashboard, and stops the background sync thread. Forgetting this call in a long script may leave the run in a **Running** state.

Alternatively, use `wandb.init()` as a context manager:

```python
with wandb.init(project=..., config=...) as run:
    ...
# finish() called automatically on exit
```

</td>
<td>

```python
# Preferred: context manager — run ends automatically
with mlflow.start_run(run_name=config["run_name"]):
    ...
# Status set to FINISHED on clean exit, FAILED on exception

# Alternative: explicit calls
run = mlflow.start_run()
try:
    ...
    mlflow.end_run()          # status = FINISHED
except Exception:
    mlflow.end_run("FAILED")  # explicit failure status
    raise
```

</td>
</tr>
</table>

---

## 17. Full `main()` Side by Side

This is the complete orchestration view — every tracking call annotated with its purpose.

<table>
<tr>
<th width="50%">WandB — <code>main()</code></th>
<th width="50%">MLflow — <code>main()</code></th>
</tr>
<tr>
<td>

```python
def main():
    config = get_config()
    seed_everything(config["seed"])
    device = get_device()

    # ① Start run, upload config
    wandb.init(
        project=config["project_name"],
        name=config["run_name"],
        group=config["group_name"],
        config=config,
    )
    # ② Late config update
    wandb.config.update(
        {"device": str(device)}, allow_val_change=True
    )

    train_loader, test_loader = build_dataloaders(config)
    model = build_model(config).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"]
    )

    # ③ Hook gradient/weight logging
    wandb.watch(model, loss_fn, log="all", log_freq=100)

    best_accuracy = 0.0
    for epoch in range(1, config["epochs"] + 1):
        train_loss = train_one_epoch(...)   # logs batch metrics
        val_loss, val_accuracy = evaluate(...)

        # ④ Log epoch metrics
        wandb.log({
            "epoch":            epoch,
            "train/epoch_loss": train_loss,
            "val/loss":         val_loss,
            "val/accuracy":     val_accuracy,
        })

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), best_model_path)
            # ⑤ Store summary (non-time-series) value
            wandb.run.summary["best_val_accuracy"] = best_accuracy

    torch.save(model.state_dict(), final_model_path)

    # ⑥ Log images, tables, confusion matrix
    log_vision_predictions(model, test_loader, device)

    # ⑦ Upload checkpoint files
    wandb.save(os.path.join(checkpoint_dir, "*.pt"))

    # ⑧ Close the run
    wandb.finish()
```

</td>
<td>

```python
def main():
    config = get_config()
    seed_everything(config["seed"])
    device = get_device()

    # ① Set experiment container
    mlflow.set_experiment(config["experiment_name"])
    mlflow.set_tracking_uri("http://localhost:5000")

    with mlflow.start_run(run_name=config["run_name"]):
        # ② Tags for grouping / metadata
        mlflow.set_tags({
            "group_name": config["group_name"],
            "model_name": config["model_name"],
            "device":     str(device),
        })

        # ③ Log all hyperparameters + config artifact
        mlflow.log_params(config)
        mlflow.log_dict(config, "metadata/config.json")

        train_loader, test_loader = build_dataloaders(config)
        model = build_model(config).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config["learning_rate"]
        )
        # No equivalent to wandb.watch() here

        best_accuracy = 0.0
        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_one_epoch(...)  # logs batch metrics
            val_loss, val_accuracy = evaluate(...)

            # ④ Log epoch metrics (step= required)
            mlflow.log_metric("train_epoch_loss", train_loss,   step=epoch)
            mlflow.log_metric("val_loss",         val_loss,     step=epoch)
            mlflow.log_metric("val_accuracy",     val_accuracy, step=epoch)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(model.state_dict(), best_model_path)
                # ⑤ Approximate summary — log metric + tag
                mlflow.log_metric("best_val_accuracy", best_accuracy, step=epoch)
                mlflow.set_tag("best_epoch", epoch)

        torch.save(model.state_dict(), final_model_path)

        # ⑥ Upload checkpoint files
        mlflow.log_artifact(best_model_path,  artifact_path="checkpoints")
        mlflow.log_artifact(final_model_path, artifact_path="checkpoints")

        # ⑦ Log model in MLflow portable format
        mlflow.pytorch.log_model(model, name="final_model")

        # ⑧ Log images, tables, confusion matrix (file-based)
        model.load_state_dict(torch.load(best_model_path))
        images, y_true, y_pred = collect_predictions(model, test_loader, device)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_vision_artifacts(images, y_true, y_pred, artifact_dir=tmp_dir)

    # Run ends automatically — no finish() needed
```

</td>
</tr>
</table>

---

## 18. Viewing the Dashboard

<table>
<tr>
<th width="50%">WandB</th>
<th width="50%">MLflow</th>
</tr>
<tr>
<td>

1. Run your script: `python train_fashionmnist_wandb.py`
2. Open the URL printed in the terminal — it goes directly to your run: `https://wandb.ai/<username>/fashionmnist-pytorch-demo/runs/<run_id>`
3. The **project** page shows all runs in a table; use **Group** to cluster MLP vs CNN runs.
4. Click a run → **Charts** for metric plots, **Gradients** for weight histograms, **Media** for images and tables, **Files** for artifacts.

**No server to start.**

</td>
<td>

1. Run your script: `python train_fashionmnist_mlflow.py`
2. Start the tracking UI: `mlflow ui` (or `mlflow ui --port 5001`)
3. Open `http://localhost:5000` in your browser.
4. The **Experiments** page lists all experiments. Click one to see run rows.
5. Click a run → **Parameters**, **Metrics** (time-series charts), **Tags**, **Artifacts** (file browser), **Models**.

**Must start the UI server manually each session.**

</td>
</tr>
</table>

### Searching for runs programmatically

<table>
<tr>
<th width="50%">WandB Python API</th>
<th width="50%">MLflow Python API (see search_mlflow_runs.py)</th>
</tr>
<tr>
<td>

```python
import wandb
api = wandb.Api()
runs = api.runs(
    "username/fashionmnist-pytorch-demo",
    filters={"config.model_name": "cnn"}
)
for r in runs:
    print(r.name, r.summary["best_val_accuracy"])
```

</td>
<td>

```python
import mlflow
runs = mlflow.search_runs(
    experiment_names=["fashionmnist-pytorch-demo"],
    filter_string="tags.model_name = 'cnn'",
    order_by=["metrics.best_val_accuracy DESC"],
)
print(runs[["run_id", "metrics.best_val_accuracy"]])
```

`search_runs` returns a **pandas DataFrame** — easy to manipulate without touching the UI.

</td>
</tr>
</table>

---

## 19. Quick API Reference Table

| Task | WandB | MLflow |
|---|---|---|
| Set active project/experiment | `wandb.init(project=...)` | `mlflow.set_experiment(name)` |
| Start a run | `wandb.init(name=...)` | `mlflow.start_run(run_name=...)` |
| Log hyperparameters | `wandb.init(config=dict)` | `mlflow.log_params(dict)` |
| Read config inside run | `wandb.config.key` | Pass `config` dict by reference |
| Add searchable metadata | `group=` in `wandb.init` | `mlflow.set_tags(dict)` |
| Log scalar metric (one step) | `wandb.log({"key": value})` | `mlflow.log_metric("key", value, step=n)` |
| Log multiple metrics (same step) | `wandb.log({"k1": v1, "k2": v2})` | Three separate `mlflow.log_metric()` calls with same `step=` |
| Store final summary value | `wandb.run.summary["key"] = val` | `mlflow.log_metric("key", val, step=n)` (last value shown as summary) |
| Track gradients/weights | `wandb.watch(model, log="all")` | Manual backward hooks |
| Log image | `wandb.log({"img": wandb.Image(tensor)})` | `plt.imsave(path); mlflow.log_artifact(path)` |
| Log interactive table | `wandb.log({"tbl": wandb.Table(...)})` | `mlflow.log_table(dict, artifact_file=...)` |
| Log confusion matrix | `wandb.plot.confusion_matrix(...)` | `mlflow.log_figure(matplotlib_fig, path)` |
| Log arbitrary file | `wandb.save(glob_pattern)` | `mlflow.log_artifact(path, artifact_path=folder)` |
| Log structured JSON | `wandb.init(config=...)` or `wandb.log` | `mlflow.log_dict(dict, artifact_path)` |
| Save portable model | W&B Artifact + Model Registry | `mlflow.pytorch.log_model(model, name=...)` |
| End run | `wandb.finish()` | Exit `with mlflow.start_run()` block |
| Search runs programmatically | `wandb.Api().runs(filters=...)` | `mlflow.search_runs(filter_string=...)` |
| Launch local UI | *(cloud — no local server)* | `mlflow ui` → `localhost:5000` |

---

## 20. When to Choose Which Tool

### Choose WandB when…

- Your team does **collaborative deep learning** — the cloud dashboard, shared projects, and live run comparison are hard to match.
- You want **gradient/weight histograms** without writing custom hooks (`wandb.watch`).
- You need **interactive media** — images embedded in sortable/filterable tables, interactive confusion matrices.
- You run **hyperparameter sweeps** (`wandb sweep`) — WandB's sweep agent integrates natively.
- Your team uses **MacOS / Linux laptops** and wants zero infrastructure to manage.

### Choose MLflow when…

- You work in an **enterprise** environment where data cannot leave the building (MLflow is fully self-hostable).
- You need an **end-to-end deployment pipeline** — MLflow's model packaging, model registry, and `mlflow models serve` form a coherent path from training to production.
- You want a **pandas-friendly** run search API (`search_runs` returns a DataFrame).
- Your team uses **multiple frameworks** (sklearn, XGBoost, Spark MLlib, PyTorch) — MLflow has native flavors for all of them.
- Your infrastructure team already manages a **shared MLflow tracking server**.

### They can coexist

Nothing prevents you from using both in the same training script:

```python
wandb.init(...)        # real-time cloud dashboard + gradient tracking
mlflow.start_run()     # local artifact store + portable model packaging

# Log everything to both
wandb.log({"val/accuracy": acc})
mlflow.log_metric("val_accuracy", acc, step=epoch)

wandb.finish()
mlflow.end_run()
```

A common hybrid pattern: use WandB during **iterative experimentation** for its rich live UI, then log the final artifact to MLflow for **deployment** via `mlflow.pytorch.log_model`.
