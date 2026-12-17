"""Package and upload prebuilt crforge (17.456.261210 tables) as a private Kaggle dataset."""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

DATASET_ID = "izyghk/crforge-prebuilt-17456-261210"
DATASET_TITLE = "crforge Prebuilt 17.456.261210"
ARCHIVE_NAME = "crforge-prebuilt-17456-261210.tar.gz"


def _dataset_exists(api: object, dataset_id: str) -> bool:
    try:
        status = api.dataset_status(dataset_id)  # type: ignore[attr-defined]
        return bool(status)
    except Exception:
        return False


def _filter_tarinfo(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if any(p in ("__pycache__", ".pytest_cache", "build") for p in parts):
        return None
    if tarinfo.name.endswith((".pyc", ".pyo")):
        return None
    return tarinfo


def build_archive(env_dir: Path, python_dir: Path, tables_dir: Path, archive_path: Path) -> None:
    """Package `env/`, `python/`, and `tables/` (`17.456.261210`) into a clean tarball."""
    for p, desc in (
        (env_dir / "lib", "crforge install env/lib"),
        (python_dir, "crforge python package"),
        (tables_dir, "crforge tables 17.456.261210"),
    ):
        if not p.is_dir():
            raise FileNotFoundError(f"Missing {desc}: {p}")

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(env_dir, arcname="env", filter=_filter_tarinfo)
        tar.add(python_dir, arcname="python", filter=_filter_tarinfo)
        tar.add(tables_dir, arcname="tables", filter=_filter_tarinfo)


def main() -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi

    repo_root = Path(__file__).resolve().parent.parent.parent
    env_dir = repo_root / "third_party" / "crforge" / "env" / "build" / "install" / "env"
    python_dir = repo_root / "third_party" / "crforge" / "python"
    tables_dir = Path("~/.crforge/tables/17.456.261210").expanduser().resolve()

    api = KaggleApi()
    api.authenticate()

    metadata = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "other"}],
    }
    with tempfile.TemporaryDirectory(prefix="royale_crforge_261210_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        archive_path = tmp_dir / ARCHIVE_NAME
        print(f"Packaging crforge (17.456.261210) -> {archive_path} ...", flush=True)
        build_archive(env_dir, python_dir, tables_dir, archive_path)
        size_mb = archive_path.stat().st_size / (1024.0 * 1024.0)
        print(f"Archive size: {size_mb:.1f} MB", flush=True)

        if _dataset_exists(api, DATASET_ID):
            action = "Updated"
            result = api.dataset_create_version(
                str(tmp_dir),
                "Update prebuilt crforge 17.456.261210",
                delete_old_versions=True,
            )
        else:
            action = "Created"
            result = api.dataset_create_new(str(tmp_dir), public=False)
            if (
                result is not None
                and str(getattr(result, "status", "")).lower() != "ok"
                and "already" in str(getattr(result, "error", "")).lower()
            ):
                action = "Updated"
                result = api.dataset_create_version(
                    str(tmp_dir),
                    "Update prebuilt crforge 17.456.261210",
                    delete_old_versions=True,
                )

        status = str(getattr(result, "status", "")).lower() if result is not None else ""
        if status == "ok":
            url = getattr(result, "url", "")
            print(f"{action} private dataset '{DATASET_ID}'." + (f" ({url})" if url else ""))
            return 0

        err = getattr(result, "error", None) if result is not None else None
        print(
            f"Failed to upload private Kaggle dataset '{DATASET_ID}': {err or 'unknown error'}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
