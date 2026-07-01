import argparse
import json
from pathlib import Path
import urllib.request

from huggingface_hub import hf_hub_download

HF_REPO = "sharonn18/tgcn-wlasl"

VARIANTS = {
    "asl100":  {"classes": 100,  "hidden": 64,  "stages": 20},
    "asl300":  {"classes": 300,  "hidden": 256, "stages": 24},
    "asl1000": {"classes": 1000, "hidden": 256, "stages": 24},
    "asl2000": {"classes": 2000, "hidden": 256, "stages": 24},
}

WLASL_JSON_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def download_labels(variant, out_path):
    n = VARIANTS[variant]["classes"]
    try:
        print("Downloading WLASL label list from GitHub...")
        with urllib.request.urlopen(WLASL_JSON_URL, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        labels = [item["gloss"] for item in data[:n]]
        if len(labels) != n:
            raise RuntimeError("Not enough labels found.")
    except Exception as e:
        print("Could not download label mapping:", e)
        print("Using fallback CLASS_0, CLASS_1... labels.")
        labels = [f"CLASS_{i}" for i in range(n)]

    out_path.write_text("\n".join(labels), encoding="utf-8")
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="asl100", choices=sorted(VARIANTS.keys()))
    args = parser.parse_args()

    variant = args.variant
    model_dir = Path("models") / "wlasl" / variant
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {variant} checkpoint from {HF_REPO}...")

    ckpt = hf_hub_download(
        repo_id=HF_REPO,
        filename=f"checkpoints/{variant}/pytorch_model.bin",
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
    )

    try:
        cfg = hf_hub_download(
            repo_id=HF_REPO,
            filename=f"checkpoints/{variant}/config.ini",
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
        )
    except Exception:
        cfg = None

    labels_path = model_dir / "labels.txt"
    labels = download_labels(variant, labels_path)

    meta = {
        "variant": variant,
        "checkpoint": str(ckpt),
        "config": str(cfg) if cfg else None,
        "num_classes": VARIANTS[variant]["classes"],
        "hidden_size": VARIANTS[variant]["hidden"],
        "num_stages": VARIANTS[variant]["stages"],
        "labels_file": str(labels_path),
    }
    (model_dir / "model_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nDownload complete.")
    print("Model folder:", model_dir)
    print("Labels:", labels_path)
    print("First labels:", ", ".join(labels[:10]))


if __name__ == "__main__":
    main()
