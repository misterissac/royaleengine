"""Headless Kaggle GPU kernel script to pull RoyaleEngine and run Phase 1 PPO training."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


_SECRETS_DATASET_CANDIDATES = (
    Path("/kaggle/input/royaleengine-secrets"),
    Path("/kaggle/input/datasets/izyghk/royaleengine-secrets"),
)
_REQUIRED_SECRET_KEYS = ("HF_TOKEN", "HF_REPO_ID")


def _load_secrets_from_dataset(
    candidates: tuple[Path, ...] | list[Path] | None = None,
) -> dict[str, str]:
    search_paths = _SECRETS_DATASET_CANDIDATES if candidates is None else candidates
    dataset_dir = next((p for p in search_paths if p.exists()), None)
    if dataset_dir is None:
        searched = ", ".join(str(p) for p in search_paths)
        raise RuntimeError(
            "Unable to load Kaggle secrets via UserSecretsClient and secrets dataset was not "
            f"found under {searched}. Upload private dataset 'izyghk/royaleengine-secrets' first."
        )

    json_path = dataset_dir / "secrets.json"
    if json_path.is_file():
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Expected JSON object in {json_path}")
        values = {str(k): str(v).strip() for k, v in loaded.items() if v is not None}
    else:
        env_path = dataset_dir / ".env"
        if not env_path.is_file():
            raise RuntimeError(
                f"Neither 'secrets.json' nor '.env' found inside mounted dataset {dataset_dir}."
            )
        values = {}
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            values[key] = val

    missing = [k for k in _REQUIRED_SECRET_KEYS if not values.get(k)]
    if missing:
        raise RuntimeError(
            f"Missing required secret key(s) in {dataset_dir}: {', '.join(missing)}"
        )
    return values


def _setup_secrets() -> tuple[str, str]:
    values: dict[str, str] | None = None
    try:
        from kaggle_secrets import UserSecretsClient

        secrets = UserSecretsClient()
        candidate = {k: secrets.get_secret(k) for k in _REQUIRED_SECRET_KEYS}
        if all(candidate.values()):
            values = {k: str(v).strip() for k, v in candidate.items()}
    except Exception:
        values = None

    if values is None:
        values = _load_secrets_from_dataset()

    hf_token = values["HF_TOKEN"]
    hf_repo_id = values["HF_REPO_ID"]
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_REPO_ID"] = hf_repo_id
    return hf_token, hf_repo_id


def _locate_prebuilt_crforge() -> Path:
    candidates = [
        Path("/kaggle/input/crforge-prebuilt-17456"),
        Path("/kaggle/input/datasets/izyghk/crforge-prebuilt-17456"),
    ]
    dataset_dir = next((p for p in candidates if p.exists()), None)
    if dataset_dir is None:
        raise FileNotFoundError(
            "Prebuilt dataset 'izyghk/crforge-prebuilt-17456' is not mounted under /kaggle/input."
        )
    if (dataset_dir / "env" / "lib").is_dir():
        return dataset_dir

    prebuilt_root = Path("/kaggle/working/crforge_prebuilt")
    if not (prebuilt_root / "env" / "lib").is_dir():
        prebuilt_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dataset_dir / "crforge-prebuilt-17456.tar.gz", "r:gz") as tf:
            tf.extractall(prebuilt_root)
    return prebuilt_root


def _ensure_java_21() -> None:
    proc = subprocess.run(["java", "-version"], capture_output=True, text=True)
    if 'version "21.' not in proc.stderr + proc.stdout:
        _run(["sudo", "apt-get", "update", "-qq"])
        _run(["sudo", "apt-get", "install", "-y", "-qq", "openjdk-21-jdk-headless"])
    if not os.environ.get("JAVA_HOME"):
        java_bin = shutil.which("java")
        if java_bin:
            os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)
    print("JAVA_HOME =", os.environ.get("JAVA_HOME", ""), flush=True)


def main() -> int:
    _, hf_repo_id = _setup_secrets()

    prebuilt_root = _locate_prebuilt_crforge()
    os.environ["CRFORGE_INSTALL"] = str(prebuilt_root / "env")
    os.environ["CRFORGE_TABLES"] = str(prebuilt_root / "tables")
    os.environ["CRFORGE_PYTHON"] = str(prebuilt_root / "python")
    print("CRFORGE_INSTALL =", os.environ["CRFORGE_INSTALL"], flush=True)
    print("CRFORGE_TABLES  =", os.environ["CRFORGE_TABLES"], flush=True)

    _ensure_java_21()

    workdir = Path("/kaggle/working/royaleengine")
    repo_url = "https://github.com/misterissac/royaleengine.git"
    if not (workdir / ".git").is_dir():
        _run(["git", "clone", "--depth", "1", repo_url, str(workdir)])
    else:
        _run(["git", "-C", str(workdir), "pull", "--ff-only"])

    crforge_py = Path("/tmp/crforge_python")
    shutil.rmtree(crforge_py, ignore_errors=True)
    shutil.copytree(os.environ["CRFORGE_PYTHON"], crforge_py)
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-q",
            str(crforge_py),
            "-e",
            ".[dev,fl]",
        ],
        cwd=workdir,
    )

    import torch
    import yaml

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"Detected {n_gpus} CUDA GPU(s): {gpu_names}, CPUs={os.cpu_count()}", flush=True)

    cfg_rel = os.environ.get("ROYALE_CONFIG", "configs/phase1_smoke.yaml")
    run_name = os.environ.get("ROYALE_RUN_NAME", "phase1_smoke_v7")
    sync_prefix = os.environ.get("ROYALE_SYNC_PREFIX", "royaleengine/smoke_v7")
    should_resume = os.environ.get("ROYALE_RESUME", "").lower() in ("1", "true", "yes")
    updates_override = os.environ.get("ROYALE_UPDATES")
    n_cpus = os.cpu_count() or 0
    use_ddp_env = os.environ.get("ROYALE_USE_DDP", "").strip().lower()
    use_ddp = (n_gpus >= 2) and (
        use_ddp_env in ("1", "true", "yes") or (use_ddp_env == "" and n_cpus >= 8)
    )

    cfg_path = workdir / cfg_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg["device"] = "cuda" if n_gpus > 0 else "cpu"
    if use_ddp:
        env_sec = dict(cfg.get("env") or {})
        ppo_sec = dict(cfg.get("ppo") or {})
        if int(env_sec.get("num_envs", 32)) // n_gpus < 32:
            ppo_sec["num_minibatches"] = max(1, int(ppo_sec.get("num_minibatches", 2)) // n_gpus)
            cfg["ppo"] = ppo_sec
    sync_cfg = dict(cfg.get("checkpoint_sync") or {})
    sync_cfg["sync_backend"] = "hf"
    sync_cfg["sync_hf_repo_id"] = hf_repo_id
    sync_cfg["sync_prefix"] = sync_prefix
    sync_cfg["sync_interval_minutes"] = 5.0
    cfg["checkpoint_sync"] = sync_cfg

    run_cfg_path = Path(f"/kaggle/working/kaggle_{run_name}.yaml")
    run_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out_dir = Path(f"/kaggle/working/runs/{run_name}")
    if use_ddp:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc_per_node={n_gpus}",
            "--master_addr=127.0.0.1",
            "--master_port=29500",
            "--local_addr=127.0.0.1",
            "-m",
            "training.ppo_learner",
            "--config",
            str(run_cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    else:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "training.ppo_learner",
            "--config",
            str(run_cfg_path),
            "--out-dir",
            str(out_dir),
        ]
    if updates_override:
        cmd.extend(["--updates", updates_override])
    if should_resume:
        cmd.append("--resume")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if use_ddp:
        env.setdefault("NCCL_IB_DISABLE", "1")
        env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
    print("Launching:", " ".join(cmd), flush=True)
    try:
        _run(cmd, cwd=workdir, env=env)
    finally:
        metrics_src = out_dir / "metrics.jsonl"
        if metrics_src.is_file():
            shutil.copy2(metrics_src, Path("/kaggle/working/metrics.jsonl"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
