"""
Pakuje dataset do zipa do trenowania na Colab
"""
import os
import zipfile
from pathlib import Path

def create_training_pack():
    print("Preparing Training Package...")
    
    base_dir = Path(__file__).parent
    output_filename = base_dir / "training_pack.zip"
    
    to_include = [
        "train.py",
        "requirements.txt",
        "dataset",
    ]
    
    dataset_good = base_dir / "dataset" / "good"
    if not dataset_good.exists() or not any(dataset_good.iterdir()):
        print("WARNING: 'dataset/good' seems empty!")
        print("   Make sure you have collected data before zipping.")
        response = input("   Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return

    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zf:
        for item_name in to_include:
            item_path = base_dir / item_name
            if not item_path.exists():
                print(f"Warning: {item_name} not found, skipping.")
                continue
            
            if item_path.is_file():
                print(f"Adding {item_name}...")
                zf.write(item_path, arcname=item_name)
            elif item_path.is_dir():
                print(f"Adding folder {item_name}...")
                for root, dirs, files in os.walk(item_path):
                    for file in files:
                        file_path = Path(root) / file
                        arcname = file_path.relative_to(base_dir)
                        zf.write(file_path, arcname=arcname)
    
    print(f"\nSUCCESS! Package created at: {output_filename}")
    print("Upload this file to Google Colab when requested.")

if __name__ == "__main__":
    create_training_pack()
