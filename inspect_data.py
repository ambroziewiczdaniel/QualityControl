import warnings
warnings.filterwarnings("ignore")
from anomalib.data import Folder
from pathlib import Path

def inspect_datamodule():
    dataset_root = Path("dataset")
    (dataset_root / "good").mkdir(parents=True, exist_ok=True)
    (dataset_root / "anomaly").mkdir(parents=True, exist_ok=True)
    
    for i in range(10):
        (dataset_root / "good" / f"dummy_{i}.png").touch()
    for i in range(5):
        (dataset_root / "anomaly" / f"dummy_anomaly_{i}.png").touch()

    datamodule = Folder(
        name="cookie",
        root=dataset_root,
        normal_dir="good",
        abnormal_dir="anomaly",
    )
    
    datamodule.setup()
    
    print(f"Train Data Type: {type(datamodule.train_data)}")
    print(f"Has 'samples' attribute: {hasattr(datamodule.train_data, 'samples')}")
    
    if hasattr(datamodule.train_data, 'samples'):
        print(f"Samples Type: {type(datamodule.train_data.samples)}")
        print(f"Samples Length: {len(datamodule.train_data.samples)}")
        print("Head of samples:")
        print(datamodule.train_data.samples.head())

if __name__ == "__main__":
    inspect_datamodule()
