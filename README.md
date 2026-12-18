# Extension of Ultralytics API - for YOLOE26 Genetic Hyperparameter Tuning

A focused patch set that extends the Ultralytics tuning workflow to accept a custom trainer, including `YOLOEPESegTrainer`,'YOLOESegtrainer' for YOLOE segmentation experiments.

This repository contains only the three modified Ultralytics source files and the accompanying project documentation. It is **not** a standalone replacement for the Ultralytics package: the files are intended to be applied to a compatible Ultralytics source checkout.

## What was changed

### `ultralytics/engine/model.py`

- Adds an optional `trainer` argument to `Model.tune()`.
- Passes the current model and custom trainer into `Tuner`.
- Rejects the combination of a custom trainer and Ray Tune explicitly.

### `ultralytics/engine/tuner.py`

- Extends `Tuner` to retain the model and optional trainer.
- Keeps the original subprocess-based training path when no custom trainer is supplied.
- When a custom trainer is supplied, creates a fresh model for each tuning iteration and calls its `.train()` method with the selected trainer and trial arguments.
- Continues to read the resulting checkpoint metrics for the tuning process.

### `ultralytics/utils/__init__.py`

- Adds explicit shallow-copy, deep-copy, and state-restoration methods to `IterableSimpleNamespace`.
- Handles missing Python special-method lookups without masking them with the custom attribute error.

## Applying the patch

1. Clone a compatible Ultralytics source checkout:

   ```bash
   git clone https://github.com/ultralytics/ultralytics.git
   cd ultralytics
   ```

2. Back up the three corresponding files in that checkout.
3. Copy the three files from this repository into the matching paths, preserving the directory structure.
4. Install the checkout in editable mode in your environment:

   ```bash
   pip install -e .
   ```

5. Verify that Python imports the intended local checkout before running experiments.

> These files were modified against a particular Ultralytics codebase. Before applying them to a different release or commit, compare the source and resolve any API differences.

## Example: YOLOE segmentation tuning

The intended call pattern is:

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOEPESegTrainer, YOLOESegtrainer

model = YOLOE("path/to/yoloe-seg-checkpoint.pt")

model.tune(
    trainer=YOLOEPESegTrainer,
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
)
```

Adjust the checkpoint, dataset, and training settings to match your experiment and the trainer API in the Ultralytics checkout you are using. The custom-trainer path in this implementation is not supported together with `use_ray=True`.

## Scope and limitations

- This is a source-code patch/extension, not a fork containing the complete Ultralytics package.
- The custom trainer must be compatible with the model and training arguments passed to each trial.
- Each custom-trainer trial instantiates a fresh model using the configured model reference. Confirm that this reference is a valid checkpoint/model identifier in your environment.
- Validate checkpoint creation and metric availability for your trainer before running a large tuning sweep.
- The uploaded source snapshot contains no dedicated automated test suite for this patch. Run a small smoke test on your own dataset before a full experiment.

## License

The included `LICENSE` file retains the Ultralytics AGPL-3.0 license. The modified source files retain their original Ultralytics license notices. Review the license obligations before redistributing or deploying modified versions.
