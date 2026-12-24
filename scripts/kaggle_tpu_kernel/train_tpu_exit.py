"""Headless Kaggle TPU v5e-8 kernel script to pull RoyaleEngine and run v3.1 ExIt training."""

from __future__ import annotations

import importlib.util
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


def _locate_prebuilt_crforge_261210() -> Path:
    candidates = [
        Path("/kaggle/input/crforge-prebuilt-17456-261210"),
        Path("/kaggle/input/datasets/izyghk/crforge-prebuilt-17456-261210"),
    ]
    dataset_dir = next((p for p in candidates if p.exists()), None)
    if dataset_dir is None:
        raise FileNotFoundError(
            "Prebuilt dataset 'izyghk/crforge-prebuilt-17456-261210' "
            "is not mounted under /kaggle/input."
        )
    if (dataset_dir / "env" / "lib").is_dir():
        return dataset_dir

    prebuilt_root = Path("/kaggle/working/crforge_prebuilt_261210")
    if not (prebuilt_root / "env" / "lib").is_dir():
        prebuilt_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dataset_dir / "crforge-prebuilt-17456-261210.tar.gz", "r:gz") as tf:
            tf.extractall(prebuilt_root)
    return prebuilt_root


def _locate_firstlight_everlight() -> Path | None:
    candidates = [
        Path("/kaggle/input/firstlight-everlight-v15"),
        Path("/kaggle/input/datasets/izyghk/firstlight-everlight-v15"),
    ]
    dataset_dir = next((p for p in candidates if p.exists()), None)
    if dataset_dir is None:
        return None
    if (dataset_dir / "native_runner").is_dir():
        return dataset_dir

    archive = dataset_dir / "firstlight-everlight-v15.tar.gz"
    if not archive.is_file():
        return None
    fl_root = Path("/kaggle/working/firstlight_everlight_v15")
    if not (fl_root / "native_runner").is_dir():
        fl_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(fl_root)
    return fl_root


def _ensure_java_21() -> None:
    has_java21 = False
    if shutil.which("java"):
        proc = subprocess.run(["java", "-version"], capture_output=True, text=True)
        has_java21 = 'version "21.' in proc.stderr + proc.stdout
    if not has_java21:
        apt_prefix = ["sudo"] if (os.geteuid() != 0 and shutil.which("sudo")) else []
        _run([*apt_prefix, "apt-get", "update", "-qq"])
        _run([*apt_prefix, "apt-get", "install", "-y", "-qq", "openjdk-21-jdk-headless"])
    if not os.environ.get("JAVA_HOME"):
        java_bin = shutil.which("java")
        if java_bin:
            os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)
    print("JAVA_HOME =", os.environ.get("JAVA_HOME", ""), flush=True)


def _ensure_tpu_light_deps(workdir: Path) -> None:
    """Install crforge_python and royaleengine with --no-deps so Kaggle's torch_xla stays intact."""
    crforge_py = Path("/tmp/crforge_python_261210")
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
            "--no-deps",
            str(crforge_py),
            "-e",
            ".",
        ],
        cwd=workdir,
    )
    missing: list[str] = []
    for mod, pkg in (
        ("jpype", "jpype1"),
        ("gymnasium", "gymnasium"),
        ("pettingzoo", "pettingzoo"),
        ("yaml", "pyyaml"),
        ("huggingface_hub", "huggingface_hub"),
        ("dotenv", "python-dotenv"),
        ("einops", "einops"),
        ("orjson", "orjson"),
        ("tqdm", "tqdm"),
    ):
        if importlib.util.find_spec(mod) is None:
            missing.append(pkg)
    if missing:
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-q",
                *missing,
            ],
            cwd=workdir,
        )


def main() -> int:
    hf_token, hf_repo_id = _setup_secrets()

    prebuilt_root = _locate_prebuilt_crforge_261210()
    os.environ["CRFORGE_INSTALL"] = str(prebuilt_root / "env")
    os.environ["CRFORGE_TABLES"] = str(prebuilt_root / "tables")
    os.environ["CRFORGE_PYTHON"] = str(prebuilt_root / "python")
    print("CRFORGE_INSTALL =", os.environ["CRFORGE_INSTALL"], flush=True)
    print("CRFORGE_TABLES  =", os.environ["CRFORGE_TABLES"], flush=True)

    fl_root = _locate_firstlight_everlight()
    if fl_root is not None:
        os.environ["FIRSTLIGHT_DIR"] = str(fl_root)
        ckpt_p = fl_root / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
        if ckpt_p.is_file():
            os.environ["EVERLIGHT_CHECKPOINT"] = str(ckpt_p)
        print("FIRSTLIGHT_DIR  =", os.environ["FIRSTLIGHT_DIR"], flush=True)

    _ensure_java_21()

    workdir = Path("/kaggle/working/royaleengine")
    repo_url = "https://github.com/misterissac/royaleengine.git"
    if not (workdir / ".git").is_dir():
        _run(["git", "clone", "--depth", "1", repo_url, str(workdir)])
    else:
        _run(["git", "-C", str(workdir), "pull", "--ff-only"])

    _ensure_tpu_light_deps(workdir)

    os.environ.setdefault("PJRT_DEVICE", "TPU")
    probe_code = (
        "import os, torch_xla, torch_xla.runtime as xr; "
        "print(f\"Detected PyTorch-XLA {getattr(torch_xla, '__version__', '?')}, "
        "PJRT_DEVICE={os.environ.get('PJRT_DEVICE')}, xr.device_type={xr.device_type()}\")"
    )
    probe_proc = subprocess.run(
        [os.path.abspath(sys.executable), "-c", probe_code],
        env={**os.environ, "PJRT_DEVICE": os.environ.get("PJRT_DEVICE", "TPU")},
        capture_output=True,
        text=True,
        check=False,
    )
    if probe_proc.returncode == 0 and probe_proc.stdout.strip():
        print(probe_proc.stdout.strip(), flush=True)
    else:
        err_msg = (probe_proc.stderr or probe_proc.stdout or f"rc={probe_proc.returncode}").strip()
        print(f"Warning checking torch_xla in probe subprocess: {err_msg}", flush=True)

    import yaml

    cfg_rel = os.environ.get("ROYALE_CONFIG", "configs/phase3_tpu_v31_exit.yaml")
    run_name = os.environ.get("ROYALE_RUN_NAME", "phase3_tpu_v31_exit_v2")
    sync_prefix = os.environ.get("ROYALE_SYNC_PREFIX", "royaleengine/phase3_tpu_v31_exit_v2")
    should_resume = os.environ.get("ROYALE_RESUME", "1").lower() in ("1", "true", "yes")
    rounds_override = os.environ.get("ROYALE_TPU_ROUNDS")
    wall_override = os.environ.get("ROYALE_MAX_WALL_MINUTES")

    cfg_path = workdir / cfg_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if wall_override:
        exit_sec = dict(cfg.get("exit") or {})
        exit_sec["max_wall_minutes"] = float(wall_override)
        cfg["exit"] = exit_sec

    sync_cfg = dict(cfg.get("checkpoint_sync") or {})
    sync_cfg["sync_backend"] = "hf"
    sync_cfg["sync_hf_repo_id"] = hf_repo_id
    sync_cfg["sync_prefix"] = sync_prefix
    sync_cfg["sync_interval_minutes"] = 10.0
    cfg["checkpoint_sync"] = sync_cfg

    run_cfg_path = Path(f"/kaggle/working/kaggle_{run_name}.yaml")
    run_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out_dir = Path(f"/kaggle/working/runs/{run_name}")
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "training.tpu_exit_trainer",
        "--config",
        str(run_cfg_path),
        "--out-dir",
        str(out_dir),
    ]
    if rounds_override:
        cmd.extend(["--rounds", rounds_override])
    if should_resume:
        cmd.append("--resume")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PJRT_DEVICE"] = "TPU"
    env["HF_TOKEN"] = hf_token
    env["HF_REPO_ID"] = hf_repo_id
    print("Launching TPU ExIt:", " ".join(cmd), flush=True)
    try:
        _run(cmd, cwd=workdir, env=env)
    finally:
        metrics_src = out_dir / "metrics.jsonl"
        if metrics_src.is_file():
            shutil.copy2(metrics_src, Path("/kaggle/working/metrics.jsonl"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
