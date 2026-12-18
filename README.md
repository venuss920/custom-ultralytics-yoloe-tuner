# Extension of the Ultralytics API – YOLOE-26 Genetic Hyperparameter Tuning

A focused source-code patch that extends the Ultralytics hyperparameter tuning workflow to support custom trainers, including `YOLOESegTrainer` and `YOLOEPESegTrainer`, for YOLOE-26 segmentation experiments.

This extension enables the use of custom YOLOE trainers within the existing genetic hyperparameter optimization workflow provided by Ultralytics.

**Important:** This repository contains only three modified Ultralytics source files and accompanying project documentation. It is not a standalone replacement for the Ultralytics package. The patch must be applied to a compatible, complete Ultralytics source checkout.

## 1. What was changed

### `ultralytics/engine/model.py`

- Extended `Model.tune()` with an optional `trainer` argument.
- Passed the current model instance and custom trainer class to the `Tuner`.
- Preserved the existing tuning interface for standard Ultralytics models.
- Explicitly rejects the combination of a custom trainer and Ray Tune (`use_ray=True`).

### `ultralytics/engine/tuner.py`

- Extended the `Tuner` class to retain the model instance and optional custom trainer.
- Preserved the original subprocess-based training workflow when no custom trainer is supplied.
- Added a custom-trainer execution path.
- Creates a fresh model instance for each tuning iteration.
- Calls the model's `.train()` method with the selected trainer and trial-specific hyperparameters.
- Reads the resulting checkpoint metrics for evaluating each genetic tuning iteration.

### `ultralytics/utils/__init__.py`

- Added explicit shallow-copy support.
- Added explicit deep-copy support.
- Added state-restoration methods.
- Handles missing Python special-method lookups without masking them with the custom attribute error.

These changes address the `IterableSimpleNamespace` `__deepcopy__` compatibility issue encountered during the tuning implementation.

## Source Code Modifications

This project extends the original Ultralytics framework to support custom YOLOE segmentation trainers within its existing genetic hyperparameter optimization workflow.

Three Ultralytics source files were modified to introduce custom trainer integration, fresh model initialization for individual tuning trials, and namespace copy compatibility.

### 1. `ultralytics/engine/model.py`

**Modification: Extended the `Model.tune()` interface.**

The original `tune()` method did not expose a custom trainer argument to the Tuner.

The following changes were introduced:

- Added `trainer=None` to the `tune()` method.
- Passed the current model instance (`self`) to the Tuner.
- Forwarded the selected custom trainer class to the Tuner.
- Added a compatibility check to prevent combining custom trainers with Ray Tune.

Trainer Attribute Initialization

Added a trainer attribute to the Model class constructor (__init__()).

Code change:

self.callbacks = callbacks.get_default_callbacks()
self.predictor = None  # reuse predictor
self.model = None      # model object
self.trainer = None    # trainer object
self.ckpt = {}         # if loaded from *.pt

Purpose:

Initializes self.trainer when a new Model instance is created.

Provides a dedicated attribute to maintain a trainer reference.

Supports the custom trainer integration introduced for genetic hyperparameter tuning.

Note: This change initializes the trainer attribute. The actual custom trainer execution and integration with the tuning workflow are implemented separately in model.py's tune() method and tuner.py.

**Implementation:**

```python
def tune(
    self,
    use_ray=False,
    iterations=10,
    trainer=None,
    *args: Any,
    **kwargs: Any,
):
.
.
.
if use_ray and trainer is not None:
    raise ValueError(
        "Custom trainers are not supported with Ray Tune."
    )

return Tuner(
    args=args,
    _callbacks=self.callbacks,
    model=self,
    trainer=trainer,
)(iterations=iterations)
```

**Purpose:**

This modification makes custom trainer selection accessible directly through the Ultralytics model API.

### 2. `ultralytics/engine/tuner.py`

**Modification: Extended the genetic hyperparameter tuning engine.**

The original Tuner primarily executed training through a subprocess using the Ultralytics CLI.

The following modifications were introduced:

**A. Extended Tuner initialization**

Added two optional parameters:

```python
def __init__(
    self,
    args=DEFAULT_CFG,
    _callbacks: dict | None = None,
    model=None,
    trainer=None,
):
```

Stored the supplied model and trainer:

```python
self.model = model
self.trainer = trainer
```

**B. Custom trainer execution**

Introduced conditional training execution inside `Tuner.__call__()`.

- If no custom trainer is provided, the original subprocess-based training workflow is retained.
- If a custom trainer is provided, training is executed directly through `model.train()`.
- A fresh model instance is initialized from the original checkpoint for every genetic optimization iteration.
- The selected custom trainer and all training arguments are forwarded to the training process.

**Implementation:**

```python
if self.trainer is None:
    # Original Ultralytics subprocess implementation
    launch = [
        __import__("sys").executable,
        "-m",
        "ultralytics.cfg.__init__",
    ]

    cmd = [
        *launch,
        "train",
        *(f"{k}={v}" for k, v in train_args.items()),
    ]

    subprocess.run(cmd, check=True)

else:
    # Create a fresh model for every tuning iteration
    trial_model = self.model.__class__(self.args.model)

    # Execute training with the selected custom trainer
    trial_model.train(
        trainer=self.trainer,
        **train_args,
    )
```

**C. Training metric extraction**

After each training iteration, the implementation retrieves the best available checkpoint (`best.pt`, falling back to `last.pt`) and extracts its training metrics:

```python
ckpt_file = weights_dir[j] / (
    "best.pt" if (weights_dir[j] / "best.pt").exists()
    else "last.pt"
)

metrics_i = torch_load(ckpt_file)["train_metrics"]
metrics = metrics_i
```

These metrics are used by the genetic optimization workflow to calculate fitness and evaluate hyperparameter configurations.

**Purpose:**

This modification enables the existing Ultralytics genetic tuning engine to execute custom YOLOE segmentation trainers while preserving the original training workflow for standard YOLO models.

### 3. `ultralytics/utils/__init__.py`

**Modification: Extended `IterableSimpleNamespace` copy compatibility.**

Additional methods were implemented in `IterableSimpleNamespace` to support object copying and state restoration.

**A. Deep copy support**

```python
def __deepcopy__(self, memo):
    from copy import deepcopy

    cls = self.__class__
    result = cls.__new__(cls)

    memo[id(self)] = result

    for key, value in vars(self).items():
        setattr(result, key, deepcopy(value, memo))

    return result
```

**B. State restoration support**

```python
def __setstate__(self, state):
    self.__dict__.update(state)
```

**C. Shallow copy support**

```python
def __copy__(self):
    """Return a shallow copy of the namespace."""
    return self.__class__(**self.__dict__.copy())
```

Additionally, `__getattr__()` was modified to handle Python special-method lookups and simplify attribute error handling.

**Purpose:**

These changes improve compatibility with Python copy operations and configuration namespace handling used during model and trainer initialization.

---

## Result of the Modifications

The three source-code modifications establish the integration required to use custom YOLOE segmentation trainers within the Ultralytics genetic hyperparameter tuning workflow.

The resulting implementation provides:

- Custom trainer selection through `model.tune()`.
- Integration of `YOLOEPESegTrainer` into the genetic tuning loop.
- Fresh model initialization for each tuning iteration.
- Forwarding of mutated hyperparameters and training configuration.
- Extraction of checkpoint training metrics for fitness evaluation.
- Preservation of the original subprocess-based training path when no custom trainer is supplied.
- Improved copy and state restoration compatibility for `IterableSimpleNamespace`.

## 2. Repository structure

The GitHub repository contains the following patch files:

```text
Ultralytics-YOLOE-Tuner/
│
├── ultralytics/
│   ├── engine/
│   │   ├── model.py
│   │   └── tuner.py
│   │
│   └── utils/
│       └── __init__.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

The three Python files are modified versions of their corresponding files in the Ultralytics source repository.

## 3. Applying the patch to Ultralytics

### Step 1: Clone the original Ultralytics repository

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
```

### Step 2: Back up the original source files

Before applying the modifications, create backups of:

```text
ultralytics/engine/model.py
ultralytics/engine/tuner.py
ultralytics/utils/__init__.py
```

### Step 3: Apply the modified files

Copy the three files from this repository into the corresponding locations in the complete Ultralytics checkout.

Preserve the original directory structure.

### Step 4: Install the modified Ultralytics source

Install the complete, modified Ultralytics checkout in editable mode.

```bash
pip install -e .
```

This ensures that Python imports the modified local implementation rather than an unrelated PyPI installation.

## 4. Environment setup and installation

### Verified environment

| Component | Version |
|---|---|
| Ultralytics | 8.4.71 (modified source) |
| PyTorch | 2.6.0+cu124 |
| Torchvision | 0.21.0 |
| CUDA wheel index | CUDA 12.4 |

### Step 1: Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Step 2: Install PyTorch with CUDA 12.4

```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### Step 3: Install the remaining dependencies

From the patch repository directory:

```powershell
pip install -r requirements.txt
```

### Step 4: Install the modified Ultralytics checkout

Navigate to the complete Ultralytics checkout where the three modified files were applied:

```powershell
cd D:\ultralytics
pip install -e .
```

**Important:** `requirements.txt` intentionally does not contain `ultralytics`. The project must use the modified local Ultralytics source code.

## 5. Verification of the modified implementation

A verification script was implemented to check the modifications before executing a complete hyperparameter optimization.

### 5.1 Verify the local Ultralytics installation

```python
import sys
import torch
import ultralytics

sys.path.insert(0, r"D:\ultralytics")

import ultralytics.engine.model as model_module
import ultralytics.engine.tuner as tuner_module

print("Ultralytics:", ultralytics.__file__)
print("Version:", ultralytics.__version__)
print("PyTorch:", torch.__version__)

print("Model module:", model_module.__file__)
print("Tuner module:", tuner_module.__file__)
```

The displayed paths should point to the complete local Ultralytics checkout.

### 5.2 Verify IterableSimpleNamespace deepcopy support

```python
from copy import deepcopy
from ultralytics.utils import IterableSimpleNamespace

obj = IterableSimpleNamespace(a=1)

print("Original:", obj)
print("Deepcopy:", deepcopy(obj))
```

This checks that the modified namespace supports Python's deep-copy operation.

### 5.3 Verify YOLOE model and trainer availability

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

print("YOLOE segmentation trainer:", YOLOESegTrainer.__name__)
print("YOLOE-PE trainer:", YOLOEPESegTrainer.__name__)
```

### 5.4 Verify the modified model.tune() interface

```python
import inspect

print("Tune signature:", inspect.signature(model.tune))
```

The modified method should expose the additional `trainer` argument.

### 5.5 Verify custom trainer registration in Tuner

```python
from ultralytics.engine.tuner import Tuner

tuner = Tuner(
    args={"model": "yoloe-26s-seg.pt"},
    model=model,
    trainer=YOLOESegTrainer,
)

print("Tuner model:", type(tuner.model).__name__)
print("Tuner trainer:", tuner.trainer.__name__)
```

This verifies that the modified `Tuner` accepts and retains the model and custom trainer.

## 6. Example: YOLOE segmentation genetic tuning

The intended workflow supports two different YOLOE trainer configurations.

### A. Standard YOLOE segmentation trainer

`YOLOESegTrainer` can be used for standard YOLOE segmentation training.

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOESegTrainer

model = YOLOE("yoloe-26s-seg.pt")

model.tune(
    trainer=YOLOESegTrainer,
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
)
```

### B. YOLOE-PE segmentation trainer (linear probing)

`YOLOEPESegTrainer` can be used for the YOLOE-PE linear-probing workflow.

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOEPESegTrainer

model = YOLOE("yoloe-26s-seg.pt")

model.tune(
    trainer=YOLOEPESegTrainer,
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
)
```

Both examples use the same extended `model.tune()` interface. The trainer determines the training procedure used for each trial.

The checkpoint, dataset, and hyperparameters should be selected according to the intended experiment and trainer requirements.

**Limitation:** The custom-trainer execution path is not supported together with `use_ray=True`.

## 7. For Custom Genetic Search Space - From Ultralytics

The extended tuning workflow supports defining a custom hyperparameter search space through the existing Ultralytics `space` argument.

This allows users to control which hyperparameters are explored during genetic optimization and specify their respective search ranges.

Instead of relying entirely on the default search space, users can define parameter-specific ranges for their YOLOE segmentation experiments.

### Example: Define a custom search space

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOESegTrainer

model = YOLOE("yoloe-26s-seg.pt")

custom_space = {
    "lr0": (1e-5, 1e-2),
    "lrf": (0.01, 1.0),
    "momentum": (0.6, 0.98),
    "weight_decay": (0.0, 0.001),
    "warmup_epochs": (0.0, 5.0),
    "box": (1.0, 10.0),
    "cls": (0.1, 4.0),
    "dfl": (0.5, 4.0),
    "hsv_h": (0.0, 0.1),
    "hsv_s": (0.0, 0.9),
    "hsv_v": (0.0, 0.9),
    "degrees": (0.0, 45.0),
    "translate": (0.0, 0.2),
    "scale": (0.0, 0.9),
    "flipup": (0.0, 1.0),
    "fliplr": (0.0, 1.0),
}

model.tune(
    trainer=YOESegTrainer,
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
    space=custom_space,
)
```

### Search-space configuration

| Hyperparameter | Search range | Purpose |
|---|---:|---|
| `lr0` | 0.00001–0.01 | Initial learning rate |
| `lrf` | 0.01–1.0 | Final learning-rate factor |
| `momentum` | 0.6–0.98 | Optimizer momentum |
| `weight_decay` | 0–0.001 | Weight regularization |
| `warmup_epochs` | 0–5 | Warmup duration |
| `box` | 1–10 | Bounding-box loss gain |
| `cls` | 0.1–4 | Classification loss gain |
| `dfl` | 0.5–4 | Distribution focal loss gain |
| `hsv_h` | 0–0.1 | Hue augmentation |
| `hsv_s` | 0–0.9 | Saturation augmentation |
| `hsv_v` | 0–0.9 | Value augmentation |
| `degrees` | 0–45 | Rotation augmentation |
| `translate` | 0–0.2 | Translation augmentation |
| `scale` | 0–0.9 | Scaling augmentation |
| `fliplr` | 0–1 | Horizontal flip probability |

The ranges are illustrative starting values and should be adjusted according to the selected model, dataset, and trainer.

**Note:** Only include hyperparameters supported by the selected trainer and its training configuration. In particular, verify that the loss gains and optimizer parameters are actually consumed by the YOLOE trainer.

### Using the search space with YOLOE-PE

The same approach can be applied to the YOLOE-PE linear-probing trainer:

```python
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_seg import YOLOEPESegTrainer

model = YOLOE("yoloe-26s-seg.pt")

model.tune(
    trainer=YOLOEPESegTrainer,
    data="path/to/data.yaml",
    epochs=50,
    iterations=20,
    imgsz=640,
    batch=8,
    space=custom_space,
)
```

This provides a unified interface for exploring hyperparameter configurations with both YOLOE segmentation training and YOLOE-PE linear probing.

## 8. Initial testing with COCO8 segmentation

Before applying the modified tuning workflow to the custom segmentation dataset, an initial integration test was performed using the Ultralytics COCO8 segmentation dataset.

Dataset configuration:

```python
data = "coco8-seg.yaml"
```

Example:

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
### Successful Integration Test – YOLOE-26 Segmentation Genetic Tuning

The modified Ultralytics tuning implementation was successfully executed using the YOLOE-26 small segmentation checkpoint and the standard `YOLOESegTrainer`.

**Test configuration:**

| Parameter | Value |
|---|---|
| Ultralytics | 8.4.71 (modified source) |
| PyTorch | 2.6.0+cu124 |
| Model | YOLOE-26s-seg |
| Trainer | YOLOESegTrainer |
| Dataset | COCO8 Segmentation |
| Epochs per iteration | 2 |
| Genetic tuning iterations | 2 |
| Image size | 640 |
| Batch size | 2 |
| GPU | NVIDIA RTX 4060 Laptop GPU |

**Observed results:**

| Metric | Best observed value |
|---|---:|
| Box Precision | 0.64983 |
| Box Recall | 0.69465 |
| Box mAP50 | 0.85490 |
| Box mAP50-95 | 0.65397 |
| Mask Precision | 0.65578 |
| Mask Recall | 0.70000 |
| Mask mAP50 | 0.83125 |
| Mask mAP50-95 | 0.59294 |
| Best fitness | 1.24691 |

**Verified functionality:**

- Custom trainer successfully passed through the modified `model.tune()` interface.
- The modified Tuner initialized with the supplied YOLOE model and trainer.
- Fresh YOLOE model instances were initialized for tuning trials.
- Two training iterations completed successfully.
- Genetic mutation generated different hyperparameter configurations between iterations.
- Validation metrics and checkpoint files were retrieved successfully.
- Best hyperparameters were saved to `best_hyperparameters.yaml`.
- Tuning fitness and scatter plots were generated.

**Result:** The integration test confirms that the modified custom-trainer execution path works with `YOLOESegTrainer` for YOLOE-26 segmentation.

**Limitations:** This was a short integration test using only two iterations, two epochs per iteration, and the small COCO8 dataset. The results demonstrate execution and integration, not convergence or generalization performance. YOLOE-PE linear-probing integration and custom search-space behavior require separate testing.

### Testing objectives

- Verify compatibility with a standard segmentation dataset.
- Check whether a custom trainer can be passed through `model.tune()`.
- Validate model initialization and training configuration.
- Identify issues in the modified tuning and trainer execution workflow.
- Establish a baseline integration test before using custom annotations.

The COCO8 test is an initial integration test, not a benchmark or final performance evaluation.

### Next step

Apply the same modified tuning workflow to the custom segmentation dataset and evaluate the resulting hyperparameter configurations.

## 8. Scope and limitations

- This repository is a focused source-code extension, not a complete Ultralytics fork.
- The patch was developed against a particular Ultralytics codebase (8.4.71).
- Applying it to other versions may require additional API modifications.
- Custom trainers must be compatible with the model, checkpoint, and training arguments used in each trial.
- Each custom-trainer trial creates a fresh model instance using the configured model reference.
- Checkpoint creation and metric availability must be verified for the selected trainer.
- A small smoke test is recommended before running a large optimization sweep.
- The included verification checks cover initialization and integration, not the complete correctness of a long-running genetic optimization.

## 9. License

The included `LICENSE` file retains the Ultralytics AGPL-3.0 license.

The modified source files retain their original Ultralytics license notices.

Review the applicable AGPL-3.0 obligations before redistributing or deploying modified versions of the source code.

## 10. Citation and References

- @misc{wang2025yoloerealtimeseeing,
      title={YOLOE: Real-Time Seeing Anything},
      author={Ao Wang and Lihao Liu and Hui Chen and Zijia Lin and Jungong Han and Guiguang Ding},
      year={2025},
      eprint={2503.07465},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.07465},
}


- https://github.com/ultralytics/ultralytics

---

**Project objective:** Extend the existing Ultralytics genetic hyperparameter tuning API to support custom YOLOE segmentation trainers, enabling experimentation with both standard YOLOE segmentation training and YOLOE-PE linear probing through a unified tuning interface.
