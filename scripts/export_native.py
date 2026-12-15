"""Export a GateRV3 checkpoint as a pemulih-gambar model package via pemulih-gambar-cli."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pemulih_gambar import GateRV3Model, peek_model

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/1x_umzi_digital_decompress_gaterv3_1.pth"
OUTPUT_DIR = ROOT / "output/native"
CLI_NAME = "pemulih-gambar-cli.exe" if os.name == "nt" else "pemulih-gambar-cli"


def _find_cli(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    release = ROOT / "target" / "release" / CLI_NAME
    if release.is_file():
        return release
    found = shutil.which("pemulih-gambar-cli")
    if found is not None:
        return Path(found)
    raise FileNotFoundError(f"Could not locate {CLI_NAME}; build with `cargo build --release -p pemulih-gambar-cli`.")


def _run_export(cli: Path, model: Path, output: Path, kernel: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(cli), "export", str(model), "-o", str(output), "--kernel", kernel], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--kernel", choices=("gaterv3",), default="gaterv3")
    parser.add_argument("--output", type=Path, help=".ummodel output path")
    parser.add_argument("--cli", type=Path, help="Path to pemulih-gambar-cli binary")
    args = parser.parse_args()
    cli = _find_cli(args.cli)

    if args.output is not None:
        if args.output.suffix.lower() != ".ummodel":
            parser.error("The model package filename must end in .ummodel")
        _run_export(cli, args.model, args.output, args.kernel)
        info = peek_model(args.output)
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
            staged = Path(staging) / "model.ummodel"
            _run_export(cli, args.model, staged, args.kernel)
            info = peek_model(staged)
            assert isinstance(info.payload, GateRV3Model)
            name = "gaterv3.ummodel" if info.payload.alignment == 16 else f"{args.model.stem}.ummodel"
            output = info.path.replace(OUTPUT_DIR / name)
            info = info.with_path(output)
    assert isinstance(info.payload, GateRV3Model)
    print(f"Exported {info.path} with {info.payload.operations} operations\nCheckpoint {info.payload.checkpoint}")


if __name__ == "__main__":
    main()
