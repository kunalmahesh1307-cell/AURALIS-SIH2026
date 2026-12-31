"""Download the published GTCRN ONNX model into the AURALIS model directory."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speech-enhancement-models/gtcrn_simple.onnx"
)
DEFAULT_DESTINATION = (
    Path(__file__).resolve().parents[1] / "models" / "gtcrn" / "gtcrn_simple.onnx"
)


def download_model(destination: Path = DEFAULT_DESTINATION) -> Path:
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    fd, temporary_name = tempfile.mkstemp(
        prefix="gtcrn_", suffix=".onnx.part", dir=str(destination.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with urlopen(MODEL_URL, timeout=60) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded file is unexpectedly small; refusing to keep it")
        try:
            import onnx
        except ImportError:
            onnx = None
        if onnx is not None:
            onnx.checker.check_model(str(temporary))
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description="Download the official GTCRN ONNX model")
    parser.add_argument("--output", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    path = download_model(args.output)
    print(f"GTCRN model ready: {path}")
    print(f"Size: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
