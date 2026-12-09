"""Package and upload FirstLight_CR Everlight v15 runtime as a private Kaggle dataset."""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
from pathlib import Path

DATASET_ID = "izyghk/firstlight-everlight-v15"
DATASET_TITLE = "FirstLight Everlight v15"
ARCHIVE_NAME = "firstlight-everlight-v15.tar.gz"


def _dataset_exists(api: object, dataset_id: str) -> bool:
    try:
        status = api.dataset_status(dataset_id)  # type: ignore[attr-defined]
        return bool(status)
    except Exception:
        return False


def _filter_native_runner(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if any(p in ("__pycache__", "tests", "probe") for p in parts):
        return None
    if tarinfo.name.endswith((".pyc", ".pyo")):
        return None
    return tarinfo


def build_archive(firstlight_dir: Path, archive_path: Path) -> None:
    """Create a slim tarball with `native_runner` and the Everlight v15 checkpoint."""
    native_runner = firstlight_dir / "native_runner"
    ckpt = firstlight_dir / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
    if not native_runner.is_dir():
        raise FileNotFoundError(f"Missing native_runner directory: {native_runner}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing Everlight checkpoint: {ckpt}")

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(native_runner, arcname="native_runner", filter=_filter_native_runner)
        tar.add(
            ckpt,
            arcname="checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt",
        )


def main() -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi

    repo_root = Path(__file__).resolve().parent.parent.parent
    firstlight_dir = repo_root / "third_party" / "FirstLight_CR"

    api = KaggleApi()
    api.authenticate()

    metadata = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "other"}],
    }
    with tempfile.TemporaryDirectory(prefix="royale_everlight_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        archive_path = tmp_dir / ARCHIVE_NAME
        print(f"Packaging {firstlight_dir} -> {archive_path} ...", flush=True)
        build_archive(firstlight_dir, archive_path)
        size_mb = archive_path.stat().st_size / (1024.0 * 1024.0)
        print(f"Archive size: {size_mb:.1f} MB", flush=True)

        if _dataset_exists(api, DATASET_ID):
            action = "Updated"
            result = api.dataset_create_version(
                str(tmp_dir),
                "Update FirstLight Everlight v15 runtime",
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
                    "Update FirstLight Everlight v15 runtime",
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
