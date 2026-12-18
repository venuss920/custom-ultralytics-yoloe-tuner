# Extension of Ultralytics API - for YOLOE26 Genetic Hyperparameter Tuning

A focused patch set that extends the Ultralytics tuning workflow to accept a custom trainer, including `YOLOEPESegTrainer`,'YOLOESegTrainer' for YOLOE segmentation experiments.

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
6. Installation instructions
# 1. Create virtual environment
python -m venv .venv

# 2. Activate environment
.venv\Scripts\activate

# 3. Install PyTorch with CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 4. Install dependencies
pip install -r requirements.txt

# 5. Install your modified local Ultralytics repository
pip install -e .
> These files were modified against a particular Ultralytics codebase. Before applying them to a different release or commit, compare the source and resolve any API differences.
>
## Verification: Custom YOLOE Trainer Integration

A verification script was implemented to test the modifications to the Ultralytics tuning workflow before running a complete hyperparameter optimization.

### 1. Load the local Ultralytics implementation

The local repository is added to the Python path to ensure that the modified source files are used rather than another installed Ultralytics package.

```python
import sys
sys.path.insert(0, r"D:\ultralytics-yoloe-tuner")

import ultralytics
import torch

print("Ultralytics:", ultralytics.__file__)
print("Version:", ultralytics.__version__)
print("PyTorch:", torch.__version__)
```

### 2. Verify IterableSimpleNamespace deepcopy support

The modified `IterableSimpleNamespace` is tested using Python's `deepcopy()` operation.

```python
from copy import deepcopy
from ultralytics.utils import IterableSimpleNamespace

obj = IterableSimpleNamespace(a=1)

print("Object:", obj)
print("Deepcopy:", deepcopy(obj))
```

This verifies that the namespace can be deep-copied, addressing the `__deepcopy__` compatibility issue encountered during tuning.

### 3. Verify YOLOE model and trainer availability

Load the YOLOE-26 segmentation checkpoint and inspect the available trainer classes.

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import (
    YOLOESegTrainer,
    YOLOEPESegTrainer,
)

model = YOLOE("yoloe-26s-seg.pt")

print("Model:", type(model).__name__)
print("Task:", model.task)

print(
    "Default trainer:",
    model.task_map[model.task]["trainer"].__name__
)

print("Custom trainer:", YOLOEPESegTrainer.__name__)
```

### 4. Verify the modified model.tune() interface

Inspect the modified tuning method to confirm that it supports the additional `trainer` argument.

```python
import inspect

print("Tune signature:", inspect.signature(model.tune))
```

### 5. Verify custom trainer registration in Tuner

Instantiate the modified `Tuner` without starting any optimization iterations.

```python
from ultralytics.engine.tuner import Tuner

tuner = Tuner(
    args={"model": "yoloe-26s-seg.pt"},
    model=model,
    trainer=YOLOESegTrainer, or YOLOEPESegTrainer
)

print("Tuner model:", type(tuner.model).__name__)
print("Tuner trainer:", tuner.trainer.__name__)
```

### Verify that the modified local source files are imported

```python
import ultralytics.engine.model as model_module
import ultralytics.engine.tuner as tuner_module

print("Ultralytics:", ultralytics.__file__)
print("Model module:", model_module.__file__)
print("Tuner module:", tuner_module.__file__)
```

### Verification scope

These checks verify:

- Local modified Ultralytics source code is being imported.
- `IterableSimpleNamespace` supports deep copying.
- YOLOE-26 segmentation model loading works.
- The modified `model.tune()` interface exposes the custom trainer argument.
- The modified `Tuner` accepts and stores the model and trainer.

**Note:** This is an initialization and integration test. It does not execute a complete hyperparameter tuning run or verify the final optimization results. The example uses `YOLOESegTrainer`; `YOLOEPESegTrainer` is also imported and identified for the linear-probing workflow.


## Example: YOLOE segmentation tuning

The intended call pattern is:

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOEPESegTrainer, YOLOESegtrainer

model = YOLOE("yoloe-26n-seg.pt")

model.tune(
    trainer=YOLOEPESegTrainer, or YOLOEPESegTrainer
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
)
```

Adjust the checkpoint, dataset, and training settings to match your experiment and the trainer API in the Ultralytics checkout you are using. The custom-trainer path in this implementation is not supported together with `use_ray=True`.

### Initial Testing with COCO8 Segmentation Dataset

Before applying the modified tuning workflow to a custom dataset, an initial test was performed using the Ultralytics COCO8 segmentation dataset (`coco8-seg.yaml`).

The purpose was to check whether the modified trainer integration could work with a standard segmentation dataset and validate the tuning workflow in a controlled environment.

**Testing objectives:**
- Verify compatibility with the COCO8 segmentation dataset.
- Check whether the custom trainer can be passed through `model.tune()`.
- Validate model initialization and training configuration.
- Identify potential issues in the modified tuning and trainer execution workflow before using custom annotations.

**Dataset configuration:**

```python
data = "coco8-seg.yaml"
```

**Example tuning configuration:**

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOESegTrainer

model = YOLOE("yoloe-26s-seg.pt")

model.tune(
    trainer=YOLOESegTrainer,
    data="coco8-seg.yaml",
    epochs=10,
    iterations=5,
    imgsz=640,
    batch=2,
)
```

The COCO8 test serves as an initial integration test. It should not be interpreted as a benchmark or final performance evaluation.

**Next step:** Apply the same modified tuning workflow to the custom segmentation dataset and evaluate the resulting hyperparameter configurations.

## Scope and limitations

- This is a source-code patch/extension, not a fork containing the complete Ultralytics package.
- The custom trainer must be compatible with the model and training arguments passed to each trial.
- Each custom-trainer trial instantiates a fresh model using the configured model reference. Confirm that this reference is a valid checkpoint/model identifier in your environment.
- Validate checkpoint creation and metric availability for your trainer before running a large tuning sweep.
- The uploaded source snapshot contains no dedicated automated test suite for this patch. Run a small smoke test on your own dataset before a full experiment.

## License

The included `LICENSE` file retains the Ultralytics AGPL-3.0 license. The modified source files retain their original Ultralytics license notices. Review the license obligations before redistributing or deploying modified versions.
