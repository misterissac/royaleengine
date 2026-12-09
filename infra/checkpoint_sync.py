"""Cloud checkpoint packaging, SHA-256 verification, retention pruning, and auto-resume.

Supports three storage backends:
- ``local``: local filesystem mirror (for development, tests, and smoke runs)
- ``hf``: private Hugging Face Hub repository (``HF_TOKEN``)
- ``r2``: Cloudflare R2 / S3-compatible object store (``R2_ENDPOINT_URL``, ``R2_ACCESS_KEY_ID``,
  ``R2_SECRET_ACCESS_KEY``)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

MANIFEST_FILENAME = "manifest.json"


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit(repo_dir: Path | None = None) -> str:
    """Best-effort short HEAD git commit hash."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir or Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


@dataclass
class CheckpointRecord:
    """Metadata record for one uploaded checkpoint archive."""

    step: int
    filename: str
    sha256: str
    size_bytes: int
    timestamp_utc: str
    metrics: dict[str, float] = field(default_factory=dict)
    git_commit: str = "unknown"
    is_dir: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointRecord:
        return cls(
            step=int(data["step"]),
            filename=str(data["filename"]),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
            timestamp_utc=str(data["timestamp_utc"]),
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
            git_commit=str(data.get("git_commit", "unknown")),
            is_dir=bool(data.get("is_dir", False)),
        )


class StorageBackend(Protocol):
    """Minimal object storage interface for checkpoint synchronization."""

    def upload_file(self, local_path: Path, remote_name: str) -> None: ...

    def download_file(self, remote_name: str, local_path: Path) -> None: ...

    def delete_file(self, remote_name: str) -> None: ...

    def exists(self, remote_name: str) -> bool: ...

    def read_text(self, remote_name: str) -> str | None: ...

    def write_text_atomic(self, remote_name: str, text: str) -> None: ...


class LocalBackend:
    """Local filesystem mirror backend."""

    def __init__(self, remote_dir: str | Path) -> None:
        self.root = Path(remote_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def upload_file(self, local_path: Path, remote_name: str) -> None:
        dest = self.root / remote_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        shutil.copy2(local_path, tmp)
        os.replace(tmp, dest)

    def download_file(self, remote_name: str, local_path: Path) -> None:
        src = self.root / remote_name
        if not src.is_file():
            raise FileNotFoundError(f"Remote checkpoint missing: {src}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)

    def delete_file(self, remote_name: str) -> None:
        target = self.root / remote_name
        if target.exists():
            target.unlink()

    def exists(self, remote_name: str) -> bool:
        return (self.root / remote_name).is_file()

    def read_text(self, remote_name: str) -> str | None:
        target = self.root / remote_name
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8")

    def write_text_atomic(self, remote_name: str, text: str) -> None:
        target = self.root / remote_name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)


class HuggingFaceBackend:
    """Private Hugging Face Hub model repository backend."""

    def __init__(
        self, repo_id: str, *, prefix: str = "checkpoints", token: str | None = None
    ) -> None:
        if not repo_id:
            raise ValueError("hf_repo_id must be set for Hugging Face backend")
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required for the hf backend") from exc

        tok = token or os.environ.get("HF_TOKEN")
        if not tok:
            raise RuntimeError("HF_TOKEN environment variable is required for Hugging Face sync")
        self.repo_id = repo_id
        self.prefix = prefix.strip("/")
        self.token = tok
        self._api = HfApi(token=tok)
        self._download = hf_hub_download
        self._api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)

    def _path(self, remote_name: str) -> str:
        return f"{self.prefix}/{remote_name}" if self.prefix else remote_name

    def upload_file(self, local_path: Path, remote_name: str) -> None:
        self._api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=self._path(remote_name),
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=f"Upload {remote_name}",
        )

    def download_file(self, remote_name: str, local_path: Path) -> None:
        cached = Path(
            self._download(
                repo_id=self.repo_id,
                filename=self._path(remote_name),
                repo_type="model",
                token=self.token,
                force_download=True,
            )
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, local_path)

    def delete_file(self, remote_name: str) -> None:
        try:
            self._api.delete_file(
                path_in_repo=self._path(remote_name),
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Prune {remote_name}",
            )
        except Exception:
            pass

    def exists(self, remote_name: str) -> bool:
        try:
            files = self._api.list_repo_files(repo_id=self.repo_id, repo_type="model")
            return self._path(remote_name) in files
        except Exception:
            return False

    def read_text(self, remote_name: str) -> str | None:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                dst = Path(tmpdir) / "manifest.json"
                self.download_file(remote_name, dst)
                return dst.read_text(encoding="utf-8")
        except Exception:
            return None

    def write_text_atomic(self, remote_name: str, text: str) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / Path(remote_name).name
            src.write_text(text, encoding="utf-8")
            self.upload_file(src, remote_name)


class R2Backend:
    """Cloudflare R2 / S3-compatible bucket backend."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "royaleengine/checkpoints",
        endpoint_url: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("r2_bucket must be set for R2 backend")
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for the r2 backend (`pip install -e '.[r2]'`)"
            ) from exc

        ep = endpoint_url or os.environ.get("R2_ENDPOINT_URL")
        ak = access_key_id or os.environ.get("R2_ACCESS_KEY_ID")
        sk = secret_access_key or os.environ.get("R2_SECRET_ACCESS_KEY")
        if not (ep and ak and sk):
            raise RuntimeError(
                "R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY "
                "are required for R2 sync"
            )
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._client = boto3.client(
            "s3",
            endpoint_url=ep,
            aws_access_key_id=ak,
            aws_secret_access_key=sk,
            region_name="auto",
        )

    def _key(self, remote_name: str) -> str:
        return f"{self.prefix}/{remote_name}" if self.prefix else remote_name

    def upload_file(self, local_path: Path, remote_name: str) -> None:
        self._client.upload_file(str(local_path), self.bucket, self._key(remote_name))

    def download_file(self, remote_name: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, self._key(remote_name), str(local_path))

    def delete_file(self, remote_name: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=self._key(remote_name))

    def exists(self, remote_name: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self._key(remote_name))
            return True
        except Exception:
            return False

    def read_text(self, remote_name: str) -> str | None:
        try:
            obj = self._client.get_object(Bucket=self.bucket, Key=self._key(remote_name))
            return obj["Body"].read().decode("utf-8")
        except Exception:
            return None

    def write_text_atomic(self, remote_name: str, text: str) -> None:
        self._client.put_object(
            Bucket=self.bucket,
            Key=self._key(remote_name),
            Body=text.encode("utf-8"),
            ContentType="application/json",
        )


def build_backend(
    backend_name: str,
    *,
    local_dir: str | Path = "runs/local_remote",
    hf_repo_id: str | None = None,
    r2_bucket: str | None = None,
    prefix: str = "royaleengine/checkpoints",
) -> StorageBackend:
    """Construct a storage backend by name."""
    name = backend_name.lower()
    if name == "local":
        return LocalBackend(local_dir)
    if name == "hf":
        return HuggingFaceBackend(
            hf_repo_id or os.environ.get("HF_REPO_ID", ""),
            prefix=prefix,
        )
    if name == "r2":
        return R2Backend(
            r2_bucket or os.environ.get("R2_BUCKET", ""),
            prefix=prefix,
        )
    raise ValueError(f"Unsupported checkpoint backend {backend_name!r}; expected local, hf, or r2")


class CheckpointSyncer:
    """Manages atomic checkpoint uploads, SHA-256 verified auto-resume, and retention pruning."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        keep_top_k: int = 3,
        milestone_interval: int = 1000,
        primary_metric: str = "elo",
    ) -> None:
        self.backend = backend
        self.keep_top_k = max(1, int(keep_top_k))
        self.milestone_interval = max(0, int(milestone_interval))
        self.primary_metric = primary_metric
        self._last_sync_monotonic: float | None = None

    def should_sync(self, interval_minutes: float = 20.0) -> bool:
        """Return True if at least `interval_minutes` have elapsed since the last marked sync."""
        if self._last_sync_monotonic is None:
            return True
        return (time.monotonic() - self._last_sync_monotonic) >= (float(interval_minutes) * 60.0)

    def mark_synced(self, now_monotonic: float | None = None) -> None:
        """Update last-sync wall-clock timestamp."""
        self._last_sync_monotonic = (
            time.monotonic() if now_monotonic is None else float(now_monotonic)
        )

    def sync_auxiliary_file(self, local_path: str | Path, remote_name: str) -> None:
        """Upload an auxiliary file (e.g., `metrics.jsonl` or `bc_init.pt`) if it exists."""
        p = Path(local_path).expanduser().resolve()
        if p.is_file():
            self.backend.upload_file(p, remote_name)

    def download_auxiliary_file(self, remote_name: str, local_path: str | Path) -> bool:
        """Download an auxiliary file from remote storage if present; returns True on success."""
        p = Path(local_path).expanduser().resolve()
        try:
            if not self.backend.exists(remote_name):
                return False
            self.backend.download_file(remote_name, p)
            return p.is_file()
        except Exception:
            return False

    def _load_manifest(self) -> list[CheckpointRecord]:
        raw = self.backend.read_text(MANIFEST_FILENAME)
        if not raw:
            return []
        doc = json.loads(raw)
        records = [CheckpointRecord.from_dict(item) for item in doc.get("checkpoints", [])]
        records.sort(key=lambda r: r.step)
        return records

    def _save_manifest(self, records: list[CheckpointRecord]) -> None:
        ordered = sorted(records, key=lambda r: r.step)
        payload = {
            "version": 1,
            "updated_utc": datetime.now(UTC).isoformat(),
            "primary_metric": self.primary_metric,
            "checkpoints": [r.to_dict() for r in ordered],
        }
        self.backend.write_text_atomic(MANIFEST_FILENAME, json.dumps(payload, indent=2) + "\n")

    def _package_payload(self, source: Path, archive_path: Path) -> bool:
        is_dir = source.is_dir()
        if not source.exists():
            raise FileNotFoundError(f"Checkpoint source does not exist: {source}")
        with tarfile.open(archive_path, "w:gz") as tar:
            if is_dir:
                for child in sorted(source.rglob("*")):
                    tar.add(child, arcname=child.relative_to(source).as_posix(), recursive=False)
            else:
                tar.add(source, arcname=source.name)
        return is_dir

    def _retain_set(self, records: list[CheckpointRecord]) -> set[int]:
        if not records:
            return set()
        keep_steps: set[int] = {max(records, key=lambda r: r.step).step}
        if self.milestone_interval > 0:
            for rec in records:
                if rec.step > 0 and rec.step % self.milestone_interval == 0:
                    keep_steps.add(rec.step)
        scored = sorted(
            records,
            key=lambda r: (r.metrics.get(self.primary_metric, float("-inf")), r.step),
            reverse=True,
        )
        for rec in scored[: self.keep_top_k]:
            keep_steps.add(rec.step)
        return keep_steps

    def save_checkpoint(
        self,
        step: int,
        source_path: str | Path,
        *,
        metrics: dict[str, float] | None = None,
        git_commit: str | None = None,
    ) -> CheckpointRecord:
        """Package, hash, upload, update manifest atomically, and prune non-retained checkpoints."""
        source = Path(source_path).expanduser().resolve()
        filename = f"checkpoint_step_{int(step):09d}.tar.gz"
        with tempfile.TemporaryDirectory() as tmpdir:
            archive = Path(tmpdir) / filename
            is_dir = self._package_payload(source, archive)
            digest = compute_sha256(archive)
            size_bytes = archive.stat().st_size
            # Upload archive before publishing manifest entry so readers avoid partial state.
            self.backend.upload_file(archive, filename)

        record = CheckpointRecord(
            step=int(step),
            filename=filename,
            sha256=digest,
            size_bytes=size_bytes,
            timestamp_utc=datetime.now(UTC).isoformat(),
            metrics={str(k): float(v) for k, v in (metrics or {}).items()},
            git_commit=git_commit or current_git_commit(),
            is_dir=is_dir,
        )
        existing = [r for r in self._load_manifest() if r.step != record.step]
        existing.append(record)
        keep_steps = self._retain_set(existing)
        pruned: list[CheckpointRecord] = []
        for rec in existing:
            if rec.step in keep_steps:
                pruned.append(rec)
            else:
                self.backend.delete_file(rec.filename)
        self._save_manifest(pruned)
        self.mark_synced()
        return record

    def load_latest(self, dest_dir: str | Path) -> tuple[CheckpointRecord, Path]:
        """Download, verify SHA-256, and extract newest intact checkpoint with fallback."""
        records = self._load_manifest()
        if not records:
            raise FileNotFoundError("No checkpoints found in remote manifest")

        dest = Path(dest_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []

        for rec in sorted(records, key=lambda r: r.step, reverse=True):
            with tempfile.TemporaryDirectory() as tmpdir:
                archive = Path(tmpdir) / rec.filename
                try:
                    self.backend.download_file(rec.filename, archive)
                    actual_sha = compute_sha256(archive)
                    if actual_sha != rec.sha256:
                        raise ValueError(
                            f"SHA-256 mismatch for {rec.filename}: "
                            f"expected {rec.sha256}, got {actual_sha}"
                        )
                    extract_dir = Path(tmpdir) / "extracted"
                    extract_dir.mkdir()
                    with tarfile.open(archive, "r:gz") as tar:
                        tar.extractall(extract_dir, filter="data")
                    target_dir = dest / f"step_{rec.step:09d}"
                    if target_dir.exists():
                        shutil.rmtree(target_dir)
                    shutil.copytree(extract_dir, target_dir)
                    if not rec.is_dir:
                        entries = list(target_dir.iterdir())
                        if len(entries) == 1 and entries[0].is_file():
                            return rec, entries[0]
                    return rec, target_dir
                except Exception as exc:
                    errors.append(f"step {rec.step}: {exc}")
                    continue

        raise ValueError(f"All checkpoints failed verification/download: {'; '.join(errors)}")


def run_smoke_test(
    backend_name: str,
    *,
    local_dir: str | Path | None = None,
    hf_repo_id: str | None = None,
    r2_bucket: str | None = None,
) -> None:
    """End-to-end push -> wipe local -> pull -> SHA-256 verification smoke check."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        remote_dir = Path(local_dir) if local_dir else (tmp / "remote")
        backend = build_backend(
            backend_name,
            local_dir=remote_dir,
            hf_repo_id=hf_repo_id,
            r2_bucket=r2_bucket,
            prefix=f"royaleengine/smoke/{int(time.time())}",
        )
        syncer = CheckpointSyncer(backend, keep_top_k=2, milestone_interval=100)

        work_ckpt = tmp / "work" / "model.pt"
        work_ckpt.parent.mkdir(parents=True)
        payload = b"royaleengine-phase0-smoke-" + os.urandom(256)
        work_ckpt.write_bytes(payload)
        expected_payload_sha = compute_sha256(work_ckpt)

        rec = syncer.save_checkpoint(step=100, source_path=work_ckpt, metrics={"elo": 1525.0})
        shutil.rmtree(work_ckpt.parent)
        assert not work_ckpt.exists()

        resumed_dir = tmp / "resumed"
        loaded_rec, loaded_path = syncer.load_latest(resumed_dir)
        assert loaded_rec.sha256 == rec.sha256
        assert compute_sha256(loaded_path) == expected_payload_sha
        print(
            f"[checkpoint_sync smoke-test] backend={backend_name} step={loaded_rec.step} "
            f"sha256={loaded_rec.sha256[:16]}... OK"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoyaleEngine checkpoint sync CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", default="local", choices=("local", "hf", "r2"))
        p.add_argument("--local-dir", default="runs/local_remote")
        p.add_argument("--hf-repo", default=None)
        p.add_argument("--r2-bucket", default=None)
        p.add_argument("--prefix", default="royaleengine/checkpoints")

    p_push = sub.add_parser("push", help="Upload a checkpoint file or directory")
    add_common(p_push)
    p_push.add_argument("--step", type=int, required=True)
    p_push.add_argument("--path", required=True)
    p_push.add_argument("--elo", type=float, default=None)
    p_push.add_argument("--keep-top-k", type=int, default=3)
    p_push.add_argument("--milestone-interval", type=int, default=1000)

    p_pull = sub.add_parser("pull", help="Pull and verify latest intact checkpoint")
    add_common(p_pull)
    p_pull.add_argument("--dest", default="runs/resumed")

    p_smoke = sub.add_parser("smoke-test", help="Run round-trip save/wipe/resume smoke test")
    add_common(p_smoke)

    args = parser.parse_args(argv)
    if args.cmd == "smoke-test":
        run_smoke_test(
            args.backend,
            local_dir=args.local_dir if args.local_dir != "runs/local_remote" else None,
            hf_repo_id=args.hf_repo,
            r2_bucket=args.r2_bucket,
        )
        return 0

    backend = build_backend(
        args.backend,
        local_dir=args.local_dir,
        hf_repo_id=args.hf_repo,
        r2_bucket=args.r2_bucket,
        prefix=args.prefix,
    )
    if args.cmd == "push":
        syncer = CheckpointSyncer(
            backend,
            keep_top_k=args.keep_top_k,
            milestone_interval=args.milestone_interval,
        )
        metrics = {"elo": args.elo} if args.elo is not None else {}
        rec = syncer.save_checkpoint(args.step, args.path, metrics=metrics)
        print(json.dumps(rec.to_dict(), indent=2))
        return 0

    if args.cmd == "pull":
        syncer = CheckpointSyncer(backend)
        rec, path = syncer.load_latest(args.dest)
        print(json.dumps({"record": rec.to_dict(), "restored_path": str(path)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
