from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PYPROJECT_FILE = ROOT_DIR / "pyproject.toml"

_PRE_LABEL_MAP = {
    "a": "a",
    "alpha": "a",
    "b": "b",
    "beta": "b",
    "c": "rc",
    "rc": "rc",
    "pre": "rc",
    "preview": "rc",
}

_VERSION_RE = re.compile(
    r"""
    ^
    (?P<release>\d+(?:\.\d+)*)
    (?:[._-]?(?P<pre_l>a|alpha|b|beta|c|rc|pre|preview)[._-]?(?P<pre_n>\d+))?
    (?:[._-]?post[._-]?(?P<post_n>\d+))?
    (?:[._-]?dev[._-]?(?P<dev_n>\d+))?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PROJECT_SECTION_RE = re.compile(r"(?ms)^\[project\]\s*\n(.*?)(?=^\[|\Z)")
_VERSION_LINE_RE = re.compile(r'(?m)^version\s*=\s*"[^"]*"')


def parse_version_info(raw: str) -> tuple[str, str, bool]:
    """Parse a release or pre-release version string.

    Returns ``(release_tag, wheel_version, is_prerelease)``.
    """
    cleaned = raw.strip()
    if cleaned.startswith("refs/tags/"):
        cleaned = cleaned.removeprefix("refs/tags/")
    if "/" in cleaned:
        raise ValueError(f"Invalid version format: {raw!r}")

    stripped = cleaned[1:] if cleaned[:1] in ("v", "V") else cleaned
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise ValueError(f"Invalid version {raw!r}; expected a PEP 440 version such as '0.0.11rc1' or '0.0.11-rc1'")

    release = ".".join(str(int(part)) for part in match.group("release").split("."))
    pre_l = match.group("pre_l")
    pre_n = match.group("pre_n")
    post_n = match.group("post_n")
    dev_n = match.group("dev_n")

    wheel_version = release
    is_prerelease = False
    if pre_l is not None and pre_n is not None:
        wheel_version += f"{_PRE_LABEL_MAP[pre_l.lower()]}{int(pre_n)}"
        is_prerelease = True
    if post_n is not None:
        wheel_version += f".post{int(post_n)}"
    if dev_n is not None:
        wheel_version += f".dev{int(dev_n)}"
        is_prerelease = True

    release_tag = f"v{stripped}"
    return release_tag, wheel_version, is_prerelease


def parse_prerelease_version(raw: str) -> tuple[str, str]:
    """Validate a pre-release version input and return ``(release_tag, wheel_version)``."""
    release_tag, wheel_version, is_prerelease = parse_version_info(raw)
    if not is_prerelease:
        raise ValueError(f"rc_version {raw!r} must include a pre-release suffix such as '0.0.11rc1' or '0.0.11-rc1'")
    return release_tag, wheel_version


def read_pyproject_version(pyproject_path: Path = PYPROJECT_FILE) -> str:
    """Read ``[project].version`` from ``pyproject.toml``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    return version


def set_pyproject_version(version: str, pyproject_path: Path = PYPROJECT_FILE) -> None:
    """Update ``[project].version`` in ``pyproject.toml`` without modifying other sections."""
    _, normalized, _ = parse_version_info(version)
    if normalized != version:
        raise ValueError(f"Expected PEP 440 normalized version, got {version!r} (expected {normalized!r})")

    content = pyproject_path.read_text(encoding="utf-8")
    section_match = _PROJECT_SECTION_RE.search(content)
    if section_match is None:
        raise ValueError(f"Missing [project] section in {pyproject_path}")

    section_body = section_match.group(1)
    updated_body, replacements = _VERSION_LINE_RE.subn(f'version = "{version}"', section_body, count=1)
    if replacements != 1:
        raise ValueError(f"Failed to locate [project].version line in {pyproject_path}")

    start, end = section_match.span(1)
    updated_content = content[:start] + updated_body + content[end:]
    pyproject_path.write_text(updated_content, encoding="utf-8")

    verified = read_pyproject_version(pyproject_path)
    if verified != version:
        raise RuntimeError(f"Updated {pyproject_path} version mismatch: got {verified!r}, expected {version!r}")


def resolve_ci_outputs(
    *,
    event_name: str,
    git_ref: str,
    git_ref_name: str,
    rc_version: str,
    event_deleted: bool,
    pyproject_path: Path = PYPROJECT_FILE,
) -> dict[str, str]:
    """Compute CI version outputs for tag releases, workflow-dispatch RCs, and regular builds."""
    rc_input = rc_version.strip()
    if event_name == "workflow_dispatch" and rc_input:
        release_tag, wheel_version = parse_prerelease_version(rc_input)
        return {
            "is_rc_dispatch": "true",
            "is_release": "true",
            "wheel_version": wheel_version,
            "release_tag": release_tag,
            "prerelease": "true",
        }

    if event_name == "push" and git_ref.startswith("refs/tags/v") and not event_deleted:
        try:
            _, _, is_prerelease = parse_version_info(git_ref_name)
        except ValueError:
            is_prerelease = "-" in git_ref_name
        return {
            "is_rc_dispatch": "false",
            "is_release": "true",
            "wheel_version": read_pyproject_version(pyproject_path),
            "release_tag": git_ref_name,
            "prerelease": "true" if (is_prerelease or "-" in git_ref_name) else "false",
        }

    return {
        "is_rc_dispatch": "false",
        "is_release": "false",
        "wheel_version": "",
        "release_tag": "",
        "prerelease": "false",
    }


def _write_github_output(outputs: dict[str, str], output_path: Path | None) -> None:
    lines = [f"{key}={value}" for key, value in outputs.items()]
    payload = "\n".join(lines) + "\n"
    if output_path is not None:
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
    else:
        sys.stdout.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve and apply CI pre-release versions")
    subparsers = parser.add_subparsers(dest="command", required=True)

    resolve_parser = subparsers.add_parser("resolve", help="Resolve GitHub Actions build/release outputs")
    resolve_parser.add_argument("--event-name", default=os.getenv("EVENT_NAME", ""))
    resolve_parser.add_argument("--ref", dest="git_ref", default=os.getenv("GITHUB_REF", ""))
    resolve_parser.add_argument("--ref-name", dest="git_ref_name", default=os.getenv("GITHUB_REF_NAME", ""))
    resolve_parser.add_argument("--rc-version", default=os.getenv("RC_VERSION", ""))
    resolve_parser.add_argument(
        "--deleted",
        action="store_true",
        default=os.getenv("EVENT_DELETED", "").strip().lower() == "true",
    )
    resolve_parser.add_argument("--github-output", type=Path, default=None)

    pyproject_parser = subparsers.add_parser("set-pyproject", help="Patch [project].version in pyproject.toml")
    pyproject_parser.add_argument("version", help="PEP 440 version string to write to pyproject.toml")
    pyproject_parser.add_argument("--pyproject", type=Path, default=PYPROJECT_FILE)

    args = parser.parse_args()

    if args.command == "resolve":
        outputs = resolve_ci_outputs(
            event_name=args.event_name,
            git_ref=args.git_ref,
            git_ref_name=args.git_ref_name,
            rc_version=args.rc_version,
            event_deleted=args.deleted,
        )
        _write_github_output(outputs, args.github_output)
        return

    if args.command == "set-pyproject":
        set_pyproject_version(args.version, args.pyproject)
        return


if __name__ == "__main__":
    main()
