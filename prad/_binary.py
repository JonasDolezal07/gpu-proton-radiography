"""Locate the proton_tracer binary and set up the Vulkan environment for prad."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Optional, Tuple


def find_binary(override: Optional[str] = None) -> Path:
    """
    Return the path to the proton_tracer binary.

    Search order:
      1. `override` argument (explicit path)
      2. PROTON_TRACER_BIN environment variable
      3. Bundled binary inside the installed package  (wheel install)
      4. shutil.which("proton_tracer")  (PATH)
      5. <repo>/rust/target/release/proton_tracer     (dev/repo layout)
    """
    if override:
        p = Path(override)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Binary not found at explicit path: {p}")

    env_path = os.environ.get("PROTON_TRACER_BIN")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"PROTON_TRACER_BIN={env_path} does not exist")

    bundled = Path(__file__).parent / "bin" / "proton_tracer"
    if bundled.is_file():
        return bundled

    which = shutil.which("proton_tracer")
    if which:
        return Path(which)

    repo_bin = Path(__file__).parent.parent / "rust" / "target" / "release" / "proton_tracer"
    if repo_bin.is_file():
        return repo_bin

    raise FileNotFoundError(
        "proton_tracer binary not found.\n"
        "If you installed via pip, this is a bug — please report it.\n"
        "Otherwise:\n"
        "  • Set PROTON_TRACER_BIN=/path/to/proton_tracer\n"
        "  • Place proton_tracer on your PATH\n"
        "  • Build from source: cd rust && cargo build --release"
    )


def vulkan_env() -> dict:
    """Return os.environ copy with Vulkan env vars set for macOS/MoltenVK."""
    env = os.environ.copy()
    if platform.system() != "Darwin":
        return env

    icd = Path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")
    lib_dir = Path("/opt/homebrew/lib")

    if icd.exists() and "VK_ICD_FILENAMES" not in env:
        env["VK_ICD_FILENAMES"] = str(icd)

    if lib_dir.exists():
        existing = env.get("DYLD_LIBRARY_PATH", "")
        if str(lib_dir) not in existing:
            env["DYLD_LIBRARY_PATH"] = (str(lib_dir) + ":" + existing).rstrip(":")

    return env


_VERSION_RE = re.compile(r"^proton_tracer\s+\S+\s+commit=(\S+)\s+dirty=(true|false)\s*$")


def binary_commit(binary: Path) -> Optional[Tuple[str, bool]]:
    """Return (commit, dirty) embedded in the binary via `proton_tracer version`,
    or None if the binary predates the version subcommand."""
    try:
        out = subprocess.run(
            [str(binary), "version"],
            capture_output=True, text=True, timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if out.returncode != 0:
        return None
    m = _VERSION_RE.match(out.stdout.strip())
    if not m:
        return None
    return m.group(1), m.group(2) == "true"


def source_tree_commit(binary: Path) -> Optional[Tuple[str, bool]]:
    """Return (commit, dirty) for the source tree the binary likely came from,
    or None if git isn't available / the path isn't in a repo. Walks up from the
    binary to find a .git dir — handles the dev layout (binary at rust/target/release)."""
    for parent in binary.resolve().parents:
        if (parent / ".git").exists():
            repo = parent
            break
    else:
        return None
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if commit.returncode != 0 or dirty.returncode != 0:
        return None
    return commit.stdout.strip(), bool(dirty.stdout.strip())


def check_binary_freshness(binary: Path) -> None:
    """Warn if the binary's embedded commit hash disagrees with the source tree,
    or if the binary predates the `version` subcommand (which also likely means
    stale). Silent when everything matches or when not in a git checkout."""
    bin_info = binary_commit(binary)
    if bin_info is None:
        warnings.warn(
            f"prad: binary {binary} does not support `version` subcommand — "
            "likely stale from before the build-hash feature. "
            "Rebuild: cd rust && cargo build --release",
            stacklevel=3,
        )
        return
    src_info = source_tree_commit(binary)
    if src_info is None:
        return  # not a git checkout — nothing to compare against
    bin_commit, bin_dirty = bin_info
    src_commit, src_dirty = src_info
    if bin_commit != src_commit:
        warnings.warn(
            f"prad: binary built at commit {bin_commit} but source tree is at "
            f"{src_commit}. Rebuild to match: cd rust && cargo build --release",
            stacklevel=3,
        )
    elif src_dirty and not bin_dirty:
        warnings.warn(
            f"prad: source tree is dirty (uncommitted changes) but binary was "
            f"built from a clean tree at {bin_commit}. Rebuild to pick up changes.",
            stacklevel=3,
        )


def run_binary(args: list[str], *, cwd: Optional[Path] = None, timeout: int = 600) -> subprocess.CompletedProcess:
    """Run the binary, streaming stderr to the caller. Raises on non-zero exit."""
    result = subprocess.run(
        args,
        cwd=cwd,
        env=vulkan_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"proton_tracer exited with code {result.returncode}\n"
            f"stderr:\n{result.stderr}\n"
            f"stdout:\n{result.stdout}"
        )
    return result
