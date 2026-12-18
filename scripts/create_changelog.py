from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CHANGELOG_FILE = ROOT_DIR / "CHANGELOG.md"
CHANGELOG_GENERATED_FILE = ROOT_DIR / "CHANGELOG-GENERATED.md"

INNER_DESC_TEMPLATE = """The following release notes are automatically generated.

For the complete changelog, visit [here](https://github.com/noaione/pemulih-gambar-rt/blob/master/CHANGELOG.md).
If you find any problems, please report them on the [issues](https://github.com/noaione/pemulih-gambar-rt/issues) page.

> [!NOTE]
> **Requirements**:
> - NVIDIA GPU with compute capability 7.5 or newer (Turing / RTX 20 series and later)
> - CUDA 13-compatible NVIDIA driver, cuBLASLt 13, and cuDNN 9 (plus cuFFT 12 for **GFISRv2** and **FiGSR**)
> - OR, AMD GPU with ROCm 10.2 runtime libraries on Windows or Linux x64 for the HIP backend
> - OR, Vulkan 1.2 compatible GPU for the Vulkan backend

### Installing

```powershell
{install_cmd}
```

## Changelog"""

OUTER_DESC_TEMPLATE = """---

Following are the files included in this release:
- `pemulih_gambar_rt-{version}-cp312-abi3-win_amd64.whl` (Python 3.12+ wheel, Windows x64)
- `pemulih_gambar_rt-{version}-cp312-abi3-manylinux_2_34_x86_64.whl` (Python 3.12+ wheel,
  Linux x64 `manylinux_2_34`; CUDA, Vulkan, and AMD HIP)
- `pemulih_gambar_rt-{version}-cp312-abi3-macosx_11_0_arm64.whl` (Python 3.12+ wheel, macOS arm64)
- `pemulih-gambar-cli-windows-x64.exe` (Standalone CLI, Windows x64)
- `pemulih-gambar-cli-linux-x64` (Standalone CLI, Linux x64; CUDA, Vulkan, and AMD HIP)
- `pemulih-gambar-cli-macos-arm64` (Standalone CLI, macOS arm64)

The Linux x64 artifacts include the HIP backend for AMD GPUs and need the ROCm 10.2
runtime libraries at run time. Please make sure to download the correct file for your system.
"""


def parse_version(raw_ref: str) -> str:
    if raw_ref.startswith("refs/tags/"):
        raw_ref = raw_ref.rsplit("/", 1)[-1]
    elif "/" in raw_ref:
        raise ValueError(f"Invalid git tag format: {raw_ref}")
    return raw_ref.removeprefix("v")


def _extract_section(changelog_text: str, heading_prefix: str) -> str | None:
    lines: list[str] = []
    started = False
    for line in changelog_text.splitlines():
        if line.startswith("## ") and started:
            break
        if line.startswith(heading_prefix):
            started = True
            continue
        if started:
            lines.append(line)

    if not started:
        return None
    body = "\n".join(lines).strip()
    return body or None


def extract_changelog(
    changelog_text: str,
    version: str,
    *,
    wheel_version: str | None = None,
    prerelease: bool = False,
) -> str:
    install_target = wheel_version or version
    if prerelease:
        install_cmd = (
            "python -m pip install --pre --extra-index-url https://pypi.serik.at/simple/ "
            f'"pemulih-gambar-rt=={install_target}"'
        )
    else:
        install_cmd = "python -m pip install --extra-index-url https://pypi.serik.at/simple/ pemulih-gambar-rt"
    inner_desc = INNER_DESC_TEMPLATE.format(install_cmd=install_cmd)

    headings = [f"## [{version}]"]
    if wheel_version and wheel_version != version:
        headings.append(f"## [{wheel_version}]")
    if prerelease:
        headings.append("## Unreleased")

    for heading in headings:
        body = _extract_section(changelog_text, heading)
        if body is not None:
            return f"{inner_desc}\n\n{body}"

    return f"{inner_desc}\n\nNo changelog found for version {version}"


def build_release_notes(
    version: str,
    attest_url: str | None = None,
    *,
    wheel_version: str | None = None,
    prerelease: bool = False,
) -> str:
    effective_wheel_version = wheel_version or version
    changelog_text = CHANGELOG_FILE.read_text(encoding="utf-8")
    notes = extract_changelog(
        changelog_text,
        version,
        wheel_version=effective_wheel_version,
        prerelease=prerelease,
    )
    notes += "\n\n" + OUTER_DESC_TEMPLATE.format(version=effective_wheel_version).rstrip("\n") + "\n"
    if attest_url:
        notes += f"\n---\n\n**Attestation URL**: {attest_url}\n"
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate changelog for the release")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate the changelog but don't write it to the file",
    )
    parser.add_argument(
        "--version",
        help="Git tag or version string (defaults to VERSION environment variable)",
    )
    parser.add_argument(
        "--wheel-version",
        help="PEP 440 wheel version for artifact filenames (defaults to WHEEL_VERSION or --version)",
    )
    parser.add_argument(
        "--prerelease",
        action="store_true",
        default=os.getenv("PRERELEASE", "").strip().lower() in {"1", "true", "yes"},
        help="Format notes for a pre-release and fall back to Unreleased changelog entries",
    )
    args = parser.parse_args()

    raw_version = args.version or os.getenv("VERSION")
    if not raw_version:
        raise ValueError("No git tag found in VERSION environment variable or --version")

    version = parse_version(raw_version)
    raw_wheel_version = args.wheel_version or os.getenv("WHEEL_VERSION")
    wheel_version = parse_version(raw_wheel_version) if raw_wheel_version else None
    notes = build_release_notes(
        version,
        os.getenv("ATTEST_URL"),
        wheel_version=wheel_version,
        prerelease=args.prerelease,
    )

    if args.dry_run:
        print(notes, end="")
        sys.exit(0)

    CHANGELOG_GENERATED_FILE.write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    main()
