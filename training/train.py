import os
import warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from anomalib.data import Folder
    from anomalib.models import Patchcore
    from anomalib.engine import Engine
    from anomalib.deploy import ExportType
    from torchvision.transforms import Compose, Resize, RandomRotation, ColorJitter, ToTensor
except ImportError as e:
    print(f"Error: Failed to import anomalib or its dependencies: {e}")
    print("Please install the missing package using: pip install <package_name>")
    print("If the error persists, try: pip install \"numpy<2.0\" anomalib requests")
    exit(1)

# fix dla windows symlink
import pathlib
_original_symlink_to = pathlib.Path.symlink_to

def _safe_symlink_to(self, target, target_is_directory=False):
    try:
        _original_symlink_to(self, target, target_is_directory)
    except OSError as e:
        if getattr(e, 'winerror', 0) == 1314:
            print(f"Warning: Could not create symlink (Privilege Error). Skipping: {self}")
        elif getattr(e, 'winerror', 0) == 183:
            print(f"Warning: Could not create symlink (File Exists). Skipping: {self}")
        else:
            raise

pathlib.Path.symlink_to = _safe_symlink_to

_original_unlink = pathlib.Path.unlink

def _safe_unlink(self, missing_ok=False):
    try:
        _original_unlink(self, missing_ok)
    except OSError as e:
        if getattr(e, 'winerror', 0) == 5:
            print(f"Warning: Could not unlink {self} (Access Denied). Ignoring.")
        else:
            raise

pathlib.Path.unlink = _safe_unlink

def train():
    print("Initializing Training...")
    
    dataset_root = Path("dataset")
    if not dataset_root.exists():
        print(f"Error: Dataset directory '{dataset_root}' not found.")
        print("Please use 'Data Collection Mode' in the app to collect images first.")
        return

    print("Setting up data module...")
    train_transform = Compose([
        Resize((256, 256)),
        RandomRotation(degrees=360),
        ColorJitter(brightness=0.2, contrast=0.2),
    ])
    
    eval_transform = Compose([
        Resize((256, 256)),
    ])

    abnormal_dir = "anomaly"
    abnormal_path = dataset_root / abnormal_dir
    if not abnormal_path.exists() or not any(abnormal_path.iterdir()):
        print("Warning: No anomaly images found. Training on 'good' images only.")
        abnormal_dir = None

    datamodule = Folder(
        name="cookie",
        root=dataset_root,
        normal_dir="good",
        abnormal_dir=abnormal_dir,
        train_batch_size=32,
        eval_batch_size=32,
        train_augmentations=train_transform,
        val_augmentations=eval_transform,
    )

    # expand dataset zeby symulowac wiecej epok
    original_setup = datamodule.setup
    target_epochs = 5

    def expanded_setup(stage=None):
        original_setup(stage)
        if stage == 'fit' or stage is None:
            if hasattr(datamodule, 'train_data') and hasattr(datamodule.train_data, 'samples'):
                print(f"Expanding dataset {target_epochs}x to simulate epochs...")
                original_len = len(datamodule.train_data.samples)
                datamodule.train_data.samples = pd.concat([datamodule.train_data.samples] * target_epochs, ignore_index=True)
                print(f"Dataset expanded from {original_len} to {len(datamodule.train_data.samples)} images.")

    datamodule.setup = expanded_setup

    print("Initializing PatchCore model...")
    model = Patchcore(
        backbone="resnet18",
        pre_trained=True,
    )

    print("Starting training engine...")
    engine = Engine(
        default_root_dir="training/results",
        max_epochs=1,
        devices=1,
        accelerator="auto",
    )

    print("Training...")
    engine.fit(datamodule=datamodule, model=model)

    print("Exporting model...")
    
    try:
        engine.export(
            model=model,
            export_type=ExportType.OPENVINO,
            export_root="models",
        )
        print("OpenVINO model exported successfully.")
    except Exception as e:
        print(f"Warning: Failed to export OpenVINO model: {e}")

    try:
        engine.export(
            model=model,
            export_type=ExportType.TORCH,
            export_root="models",
        )
        print("Torch model exported successfully.")
    except Exception as e:
        print(f"Error: Failed to export Torch model: {e}")
    
    print("Training complete!")
    print("Model saved to 'models/' directory.")
    print("You can now select the .xml (OpenVINO) or .pt (Torch) file in the application settings.")

if __name__ == "__main__":
    train()
