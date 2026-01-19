"""Download trained models from Modal volume to local directory.

Usage:
    modal run scripts/download_models_from_modal.py
"""

import sys
from pathlib import Path
import modal

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Modal app
app = modal.App("lunar-model-download")

# Get the same volume used for training
model_volume = modal.Volume.from_name("lunar-models", create_if_missing=False)

# Minimal image for file operations
image = modal.Image.debian_slim(python_version="3.11")


@app.function(
    image=image,
    volumes={"/models": model_volume},
)
def list_models_in_volume():
    """List files in the models directory of the volume."""
    models_path = Path("/models")
    
    if not models_path.exists():
        return {"error": "Models directory not found", "files": []}
    
    model_files = []
    for item in models_path.rglob("*"):
        if item.is_file():
            relative_path = item.relative_to(models_path)
            model_files.append({
                "path": str(relative_path),
                "size": item.stat().st_size,
            })
    
    return {"files": model_files}


@app.function(
    image=image,
    volumes={"/models": model_volume},
)
def read_file_from_volume(file_path: str) -> bytes:
    """Read a file from the volume and return its contents as bytes."""
    full_path = Path("/models") / file_path
    
    if not full_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    return full_path.read_bytes()


@app.local_entrypoint()
def main():
    """Download models from Modal volume to local directory."""
    print("=" * 80)
    print("DOWNLOADING MODELS FROM MODAL VOLUME")
    print("=" * 80)
    
    local_models_dir = project_root / "models"
    local_models_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"\n📥 Downloading models from Modal volume...")
    print(f"📁 Local destination: {local_models_dir}")
    
    try:
        # List files in volume
        print("\n🔍 Listing files in volume...")
        file_list = list_models_in_volume.remote()
        
        if "error" in file_list:
            print(f"  ❌ {file_list['error']}")
            return
        
        files = file_list.get("files", [])
        if not files:
            print("  ⚠️  No files found in volume")
            return
        
        print(f"  📦 Found {len(files)} file(s) in volume:")
        for f in files:
            size_mb = f["size"] / 1024 / 1024
            print(f"     - {f['path']} ({size_mb:.2f} MB)")
        
        # Filter for model files and metadata
        model_files = [f for f in files if f["path"].endswith(".h5")]
        metadata_files = [f for f in files if f["path"] == "model_metadata.json"]
        
        downloaded_count = 0
        
        # Download model files
        if model_files:
            print(f"\n📥 Downloading {len(model_files)} model file(s)...")
            for file_info in model_files:
                print(f"  ⬇️  Downloading {file_info['path']}...")
                file_bytes = read_file_from_volume.remote(file_info["path"])
                
                dest_path = local_models_dir / Path(file_info["path"]).name
                dest_path.write_bytes(file_bytes)
                
                size_mb = file_info["size"] / 1024 / 1024
                print(f"  ✅ Downloaded {dest_path.name} ({size_mb:.2f} MB)")
                downloaded_count += 1
        
        # Download metadata file
        if metadata_files:
            print(f"\n📥 Downloading metadata...")
            file_info = metadata_files[0]
            file_bytes = read_file_from_volume.remote(file_info["path"])
            
            dest_metadata = local_models_dir / "model_metadata.json"
            dest_metadata.write_bytes(file_bytes)
            
            print(f"  ✅ Downloaded model_metadata.json")
            downloaded_count += 1
        else:
            print(f"\n  ⚠️  model_metadata.json not found in volume")
        
        if downloaded_count > 0:
            print(f"\n{'='*80}")
            print(f"✅ Successfully downloaded {downloaded_count} file(s)!")
            print(f"📁 Models location: {local_models_dir}")
            print(f"{'='*80}\n")
        else:
            print("\n⚠️  No files were downloaded")
                
    except Exception as e:
        print(f"\n❌ Error downloading models: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    # This file is run with: modal run scripts/download_models_from_modal.py
    pass
