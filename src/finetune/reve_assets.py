"""Explicit one-time download of pinned REVE-Base data files for offline training."""

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from dotenv import load_dotenv

from .data import ROOT, sha256

WEIGHTS = "model.safetensors"
POSITIONS = "reve_positions.json"
BASE_REVISION = "33841986f6cc1438d9dcdbca5a2137d60f6007d9"
BANK_REVISION = "befa5b57a455b77cf302daf610c2e9ed8140bace"
ASSETS = {
    WEIGHTS: (
        f"https://huggingface.co/brain-bzh/reve-base/resolve/{BASE_REVISION}/model.safetensors",
        "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe",
    ),
    POSITIONS: (
        f"https://huggingface.co/brain-bzh/reve-positions/resolve/{BANK_REVISION}/positions.json",
        "f62ca8d7dd4b88e1422ea17348440a41ed0b73b9ff7d12c3b1229492c9b448a5",
    ),
}


def checkpoint_path() -> Path:
    """Resolve the checkpoint file from the already loaded environment."""
    return Path(os.getenv("REVE_CHECKPOINT") or ROOT / "models" / "reve-base" / WEIGHTS).expanduser()


def verify_asset(path: Path, name: str) -> None:
    """Reject missing or modified assets before Braindecode can attempt a download."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing REVE {name}. Run python -m finetune.reve_assets on a connected host.")
    if sha256(path) != ASSETS[name][1]:
        raise ValueError(f"REVE-Base checksum mismatch for {name}. Check the official revision and file.")


def main() -> None:
    """Fetch missing files atomically, retaining any existing files."""
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing assets without network access")
    args = parser.parse_args()
    checkpoint = checkpoint_path()
    for name, (url, _) in ASSETS.items():
        path = checkpoint if name == WEIGHTS else checkpoint.with_name(name)
        if not path.exists() and not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {name}", flush=True)
            with NamedTemporaryFile(dir=path.parent) as tmp:
                with urlopen(url, timeout=120) as response:
                    copyfileobj(response, tmp)
                tmp.flush()
                verify_asset(Path(tmp.name), name)
                os.link(tmp.name, path)
        verify_asset(path, name)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
