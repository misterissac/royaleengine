"""JVM discovery and crforge path resolution utilities for RoyaleEngine."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_VERSION = "17.456.261206"
DEFAULT_INSTALL_DIR = REPO_ROOT / "third_party" / "crforge" / "env" / "build" / "install" / "env"
DEFAULT_TABLES_DIR = Path("~/.crforge/tables").expanduser() / DEFAULT_DATA_VERSION


def find_jdk21_home() -> Path | None:
    """Locate a JDK 21 installation containing libjvm (e.g., Gradle-provisioned Adoptium JDK 21).

    On macOS hosts where default JAVA_HOME points to an incompatible or incomplete JDK 22 layout,
    preferring the Gradle toolchain JDK 21 ensures JPype starts cleanly and matches crforge's
    Unsafe-based DeepCopy target runtime.
    """
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        candidate = Path(env_home).expanduser()
        if _has_libjvm(candidate):
            return candidate

    search_roots = [
        Path("~/.gradle/jdks").expanduser(),
        Path("/Library/Java/JavaVirtualMachines"),
        Path("~/Library/Java/JavaVirtualMachines").expanduser(),
        Path("/usr/lib/jvm"),
    ]
    matches: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for pat in ("*21*", "*jdk-21*", "*temurin-21*", "*corretto-21*", "*adoptium-21*"):
            for entry in sorted(root.glob(pat)):
                for sub in (entry / "Contents" / "Home", entry):
                    if _has_libjvm(sub):
                        matches.append(sub)
                        break
                for nested in sorted(entry.glob("jdk-21*")):
                    for sub in (nested / "Contents" / "Home", nested):
                        if _has_libjvm(sub):
                            matches.append(sub)
                            break
    if matches:
        return matches[0]
    return None


def _has_libjvm(java_home: Path) -> bool:
    if not java_home.is_dir():
        return False
    return any(
        (java_home / rel).exists()
        for rel in (
            "lib/server/libjvm.dylib",
            "lib/server/libjvm.so",
            "bin/server/jvm.dll",
        )
    )


def ensure_java_home() -> str | None:
    """Ensure JAVA_HOME points to a usable JDK 21 (or valid libjvm) before starting JPype."""
    current = os.environ.get("JAVA_HOME")
    if current and _has_libjvm(Path(current).expanduser()):
        return current
    jdk21 = find_jdk21_home()
    if jdk21 is not None:
        os.environ["JAVA_HOME"] = str(jdk21)
        return str(jdk21)
    return current


def resolve_crforge_paths(
    install: str | Path | None = None,
    tables: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve crforge env install and game tables directories."""
    inst = (
        Path(install or os.environ.get("CRFORGE_INSTALL") or DEFAULT_INSTALL_DIR)
        .expanduser()
        .resolve()
    )
    tbl = (
        Path(tables or os.environ.get("CRFORGE_TABLES") or DEFAULT_TABLES_DIR)
        .expanduser()
        .resolve()
    )
    if not (inst / "lib").is_dir():
        raise FileNotFoundError(
            f"crforge env install not found at {inst}; build with `./gradlew :env:installDist`"
        )
    if not tbl.is_dir():
        raise FileNotFoundError(
            f"crforge game tables not found at {tbl}; build with "
            "`./gradlew :tables:dataVersionTables -Pcrforge.assetSource=cdn`"
        )
    return inst, tbl


def default_jvm_args(heap: str = "2g") -> list[str]:
    """Return conservative JVM arguments suitable for 8 GB laptops and 4-vCPU cloud workers."""
    return [f"-Xmx{heap}"]
