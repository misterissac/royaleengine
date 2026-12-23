"""Headless Kaggle GPU kernel script to pull RoyaleEngine and run Phase 2 DDP training."""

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


def _download_hf_artifact(
    repo_id: str,
    token: str,
    source_prefix: str,
    filename: str,
    dest_dir: Path,
) -> Path:
    """Download a HF Hub artifact (extracting `.tar.gz` archives) and return the local file path."""
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    remote_path = f"{source_prefix.strip('/')}/{filename}" if source_prefix.strip("/") else filename
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type="model",
            token=token,
            force_download=True,
        )
    )
    if filename.endswith(".tar.gz"):
        stem = filename[: -len(".tar.gz")]
        extract_dir = dest_dir / stem
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(cached, "r:gz") as tf:
            try:
                tf.extractall(extract_dir, filter="data")
            except TypeError:
                tf.extractall(extract_dir)
        latest_pt = extract_dir / "latest.pt"
        if latest_pt.is_file():
            return latest_pt
        found_pts = sorted(extract_dir.rglob("*.pt"))
        if not found_pts:
            raise FileNotFoundError(f"No .pt file found inside {remote_path}")
        return found_pts[0]
    out_path = dest_dir / Path(filename).name
    shutil.copy2(cached, out_path)
    return out_path


def _download_hf_latest_checkpoint(
    repo_id: str,
    token: str,
    source_prefix: str,
    dest_dir: Path,
    preferred_filename: str,
) -> Path:
    """Download `preferred_filename` or fall back to the highest-step entry in `manifest.json`."""
    try:
        return _download_hf_artifact(repo_id, token, source_prefix, preferred_filename, dest_dir)
    except Exception:
        from huggingface_hub import hf_hub_download

        clean_prefix = source_prefix.strip("/")
        manifest_remote = f"{clean_prefix}/manifest.json" if clean_prefix else "manifest.json"
        manifest_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=manifest_remote,
                repo_type="model",
                token=token,
                force_download=True,
            )
        )
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = list(doc.get("checkpoints") or [])
        if not records:
            raise FileNotFoundError(f"No checkpoints found in {manifest_remote}") from None
        latest_rec = max(records, key=lambda r: int(r["step"]))
        return _download_hf_artifact(
            repo_id, token, source_prefix, str(latest_rec["filename"]), dest_dir
        )


def _build_checkpoint_soup(
    ckpt_a_path: Path,
    ckpt_b_path: Path,
    alpha: float,
    out_path: Path,
) -> Path:
    """Blend floating-point EMA weights `(1 - alpha) * A + alpha * B` into a clean init ckpt."""
    import torch

    ck_a = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    ck_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    st_a = (
        ck_a["ema_model_state"]
        if isinstance(ck_a.get("ema_model_state"), dict)
        else ck_a["model_state"]
    )
    st_b = (
        ck_b["ema_model_state"]
        if isinstance(ck_b.get("ema_model_state"), dict)
        else ck_b["model_state"]
    )
    a = float(max(0.0, min(1.0, alpha)))
    blended: dict[str, torch.Tensor] = {}
    for k, va in st_a.items():
        if va.is_floating_point():
            blended[k] = ((1.0 - a) * va.float() + a * st_b[k].float()).to(va.dtype)
        else:
            blended[k] = va.clone()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": blended,
        "ema_model_state": {k: v.clone() for k, v in blended.items()},
        "model_config": ck_a.get("model_config"),
        "encoder_version": ck_a.get("encoder_version"),
    }
    torch.save(payload, out_path)
    return out_path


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


def main() -> int:
    hf_token, hf_repo_id = _setup_secrets()

    prebuilt_root = _locate_prebuilt_crforge()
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

    cfg_rel = os.environ.get("ROYALE_CONFIG", "configs/phase2b_hog26_2p4m.yaml")
    run_name = os.environ.get("ROYALE_RUN_NAME", "phase2b_hog26_2p4m_v21")
    sync_prefix = os.environ.get("ROYALE_SYNC_PREFIX", "royaleengine/phase2b_hog26_2p4m_v21")
    v20_source_prefix = os.environ.get(
        "ROYALE_V20_SOURCE_PREFIX", "royaleengine/phase2b_hog26_2p4m_v20"
    )
    v19_source_prefix = os.environ.get(
        "ROYALE_V19_SOURCE_PREFIX", "royaleengine/phase2b_hog26_2p4m_v19"
    )
    v18_source_prefix = os.environ.get(
        "ROYALE_V18_SOURCE_PREFIX", "royaleengine/phase2b_hog26_2p4m_v18"
    )
    v17_source_prefix = os.environ.get(
        "ROYALE_V17_SOURCE_PREFIX", "royaleengine/phase2b_hog26_2p4m_v17"
    )
    source_prefix = os.environ.get("ROYALE_SOURCE_PREFIX", "royaleengine/phase2b_hog26_2p4m_v15")
    soup_alpha = float(os.environ.get("ROYALE_SOUP_ALPHA", "0.00"))
    should_resume = os.environ.get("ROYALE_RESUME", "1").lower() in ("1", "true", "yes")
    hydrate_seeds = os.environ.get(
        "ROYALE_HYDRATE_SEEDS", os.environ.get("ROYALE_HYDRATE_V14_SEEDS", "1")
    ).lower() in (
        "1",
        "true",
        "yes",
    )
    updates_override = os.environ.get("ROYALE_UPDATES")
    wall_override = os.environ.get("ROYALE_MAX_WALL_MINUTES")
    everlight_dev_override = os.environ.get("ROYALE_EVERLIGHT_DEVICE", "").strip()
    use_ddp_env = os.environ.get("ROYALE_USE_DDP", "").strip().lower()
    use_ddp = (n_gpus >= 2) and (use_ddp_env not in ("0", "false", "no"))
    max_frames_per_micro = int(
        os.environ.get(
            "ROYALE_MAX_FRAMES_PER_MICROBATCH",
            os.environ.get("ROYALE_MAX_FRAMES_PER_MB", "512"),
        )
    )

    cfg_path = workdir / cfg_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg["device"] = "cuda" if n_gpus > 0 else "cpu"
    if everlight_dev_override:
        cfg["everlight_device"] = everlight_dev_override
    if wall_override:
        cfg["max_wall_minutes"] = float(wall_override)

    env_sec = dict(cfg.get("env") or {})
    ppo_sec = dict(cfg.get("ppo") or {})
    ranks = n_gpus if use_ddp else 1
    local_envs = max(1, int(env_sec.get("num_envs", 48)) // ranks)
    steps_per_rollout = int(ppo_sec.get("steps_per_rollout", 192))
    per_rank_frames = local_envs * steps_per_rollout
    existing_micro = int(ppo_sec.get("max_frames_per_microbatch", 0) or 0)
    if existing_micro > 0:
        ppo_sec["max_frames_per_microbatch"] = min(existing_micro, max_frames_per_micro)
    else:
        ppo_sec["max_frames_per_microbatch"] = max_frames_per_micro
    cfg["ppo"] = ppo_sec
    print(
        f"Microbatch guardrail: ranks={ranks}, local_envs={local_envs}, "
        f"nominal_frames/rank={per_rank_frames}, "
        f"num_minibatches={ppo_sec.get('num_minibatches', 4)}, "
        f"max_frames_per_microbatch={ppo_sec['max_frames_per_microbatch']}, "
        f"resume={should_resume}, "
        f"everlight_device={cfg.get('everlight_device', 'auto')}",
        flush=True,
    )

    sync_cfg = dict(cfg.get("checkpoint_sync") or {})
    sync_cfg["sync_backend"] = "hf"
    sync_cfg["sync_hf_repo_id"] = hf_repo_id
    sync_cfg["sync_prefix"] = sync_prefix
    sync_cfg["sync_interval_minutes"] = 10.0
    cfg["checkpoint_sync"] = sync_cfg

    if (
        hydrate_seeds
        and cfg_rel == "configs/phase2b_hog26_2p4m.yaml"
        and not str(cfg.get("init_checkpoint", "")).strip()
    ):
        seeds_dir = Path("/kaggle/working/v21_seeds")
        v20_u200_pt = _download_hf_artifact(
            hf_repo_id, hf_token, v20_source_prefix, "ckpt_u200.pt", seeds_dir / "v20"
        )
        v20_u279_pt = _download_hf_latest_checkpoint(
            hf_repo_id,
            hf_token,
            v20_source_prefix,
            seeds_dir / "v20",
            "latest.pt",
        )
        v19_u280_pt = _download_hf_latest_checkpoint(
            hf_repo_id,
            hf_token,
            v19_source_prefix,
            seeds_dir / "v19",
            "latest.pt",
        )
        v19_u50_pt = _download_hf_artifact(
            hf_repo_id, hf_token, v19_source_prefix, "best_det.pt", seeds_dir / "v19"
        )
        v18_u350_pt = _download_hf_latest_checkpoint(
            hf_repo_id,
            hf_token,
            v18_source_prefix,
            seeds_dir / "v18",
            "ckpt_u350.pt",
        )
        v17_u272_pt = _download_hf_latest_checkpoint(
            hf_repo_id,
            hf_token,
            v17_source_prefix,
            seeds_dir / "v17",
            "latest.pt",
        )
        init_pt = (
            _build_checkpoint_soup(
                v20_u200_pt, v19_u280_pt, soup_alpha, seeds_dir / "v21_soup_init.pt"
            )
            if soup_alpha > 0.0
            else v20_u200_pt
        )
        snap_paths = [
            v17_u272_pt,
            v18_u350_pt,
            v19_u50_pt,
            v19_u280_pt,
            v20_u200_pt,
            v20_u279_pt,
        ]
        cfg["init_checkpoint"] = str(init_pt)
        if float(cfg.get("frozen_bc_kl_coef", 0.0)) > 0.0:
            v15_u293_pt = _download_hf_latest_checkpoint(
                hf_repo_id,
                hf_token,
                source_prefix,
                seeds_dir / "v15",
                "checkpoint_step_002770902.tar.gz",
            )
            cfg["frozen_bc_checkpoint"] = str(v15_u293_pt)
        cfg["snapshot_seed_checkpoints"] = [str(p) for p in snap_paths]
        print(
            f"Hydrated v20_u200->v21 seeds from {v20_source_prefix}, {v19_source_prefix}, "
            f"{v18_source_prefix} & {v17_source_prefix}: init={init_pt.name} "
            f"(soup_alpha={soup_alpha:.2f}), frozen_bc={cfg.get('frozen_bc_checkpoint', '')}, "
            f"snaps={[p.name for p in snap_paths]}",
            flush=True,
        )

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
