#!/usr/bin/env python3
"""100% Offline Kaggle TPU v5e-8 kernel launcher for Phase B2 v3.2 training.

Strictly ZERO JVM, ZERO Java, ZERO `jpype1`, and ZERO `crforge_env`:
- Downloads pre-collected `v3.2` `.pt` shards from Hugging Face (or reads a local dir).
- Initializes `EntitySpatialZ2Net` from `configs/phase_b2_pretrain_v32.yaml` (or resumes HF).
- Launches `python -m training.tpu_xla_worker` in TPU BF16 static-shape mode over the shard dir.
- Uploads `latest.pt` and `metrics.json` back to Hugging Face.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REQUIRED_SECRET_KEYS = ("HF_TOKEN", "HF_REPO_ID")


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=True,
    )


def _load_secrets_from_dataset() -> dict[str, str]:
    candidates = [
        Path("/kaggle/input/royaleengine-secrets"),
        Path("/kaggle/input/datasets/izyghk/royaleengine-secrets"),
    ]
    dataset_dir = next((p for p in candidates if p.exists()), None)
    if dataset_dir is None:
        return {}
    values: dict[str, str] = {}
    dotenv_path = dataset_dir / ".env"
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip().removeprefix("export ").strip()
            val = v.strip().strip('"').strip("'")
            if key in _REQUIRED_SECRET_KEYS and val:
                values[key] = val
    for name in ("hf_secrets.json", "secrets.json"):
        p = dataset_dir / name
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in _REQUIRED_SECRET_KEYS:
                    if data.get(key):
                        values[key] = str(data[key]).strip()
    return values


def _setup_secrets(*, require: bool = True) -> tuple[str, str]:
    values: dict[str, str] = {
        k: os.environ[k].strip() for k in _REQUIRED_SECRET_KEYS if os.environ.get(k)
    }
    if not all(values.get(k) for k in _REQUIRED_SECRET_KEYS):
        try:
            from kaggle_secrets import UserSecretsClient

            secrets = UserSecretsClient()
            for k in _REQUIRED_SECRET_KEYS:
                v = secrets.get_secret(k)
                if v:
                    values[k] = str(v).strip()
        except Exception:
            pass
    if not all(values.get(k) for k in _REQUIRED_SECRET_KEYS):
        values.update(_load_secrets_from_dataset())

    hf_token = values.get("HF_TOKEN", "")
    hf_repo_id = values.get("HF_REPO_ID", "")
    if require and (not hf_token or not hf_repo_id):
        raise RuntimeError("Missing HF_TOKEN or HF_REPO_ID in environment / Kaggle secrets.")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    if hf_repo_id:
        os.environ["HF_REPO_ID"] = hf_repo_id
    return hf_token, hf_repo_id


def _ensure_offline_deps(workdir: Path) -> None:
    """Install royaleengine (--no-deps) and pure-Python deps only (never jpype/crforge)."""
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-q",
            "--no-deps",
            "-e",
            ".",
        ],
        cwd=workdir,
    )
    missing: list[str] = []
    for mod, pkg in (
        ("yaml", "pyyaml"),
        ("huggingface_hub", "huggingface_hub"),
        ("einops", "einops"),
        ("orjson", "orjson"),
        ("tqdm", "tqdm"),
    ):
        if importlib.util.find_spec(mod) is None:
            missing.append(pkg)
    if missing:
        _run(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", *missing],
            cwd=workdir,
        )


def _download_hf_shards(
    *,
    repo_id: str,
    shard_prefix: str,
    token: str,
    dst_dir: Path,
) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    prefix = shard_prefix.strip("/")
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    matched = sorted(
        f
        for f in files
        if f.startswith(f"{prefix}/") and (f.endswith(".pt") or f.endswith(".pt.gz"))
    )
    if not matched:
        raise FileNotFoundError(f"No .pt/.pt.gz shards found in {repo_id} under '{prefix}/'.")
    dst_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for remote in matched:
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote,
                repo_type="model",
                token=token,
            )
        )
        local_p = dst_dir / Path(remote).name
        shutil.copy2(cached, local_p)
        out.append(local_p)
    print(f"Downloaded {len(out)} v3.2 shards into {dst_dir}", flush=True)
    return out


def _download_hf_ckpt(
    *,
    repo_id: str,
    sync_prefix: str,
    token: str,
    dst_path: Path,
) -> Path | None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    prefix = sync_prefix.strip("/")
    remote = f"{prefix}/latest.pt" if prefix else "latest.pt"
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    if remote not in files:
        return None
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=remote,
            repo_type="model",
            token=token,
            force_download=True,
        )
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dst_path)
    print(f"Resumed checkpoint from HF: {remote} -> {dst_path}", flush=True)
    return dst_path


def _upload_hf_outputs(
    *,
    repo_id: str,
    sync_prefix: str,
    token: str,
    ckpt_path: Path,
    metrics_path: Path,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    prefix = sync_prefix.strip("/")
    for src, name in ((ckpt_path, "latest.pt"), (metrics_path, "metrics.json")):
        if not src.is_file():
            continue
        remote = f"{prefix}/{name}" if prefix else name
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=remote,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Phase B2 offline TPU upload {name}",
        )
        print(f"Uploaded {src} -> hf://{repo_id}/{remote}", flush=True)


def build_worker_command(
    *,
    python_exe: str,
    shard_dir: Path,
    ckpt_in: str,
    ckpt_out: Path,
    model_config_json: Path,
    metrics_out: Path,
    worker_cfg: dict[str, Any],
    init_ckpt: str = "",
    anchor_shard: str = "",
) -> list[str]:
    """Build the `python -m training.tpu_xla_worker` command from YAML `worker:` config."""
    use_tpu = int(bool(worker_cfg.get("use_tpu", True)))
    mirror_aug = int(bool(worker_cfg.get("mirror_augment", False)))
    cmd = [
        python_exe,
        "-u",
        "-m",
        "training.tpu_xla_worker",
        "--shard",
        str(shard_dir),
        "--ckpt-in",
        str(ckpt_in),
        "--ckpt-out",
        str(ckpt_out),
        "--shard-group-size",
        str(int(worker_cfg.get("shard_group_size", 8))),
        "--model-config-json",
        str(model_config_json),
        "--metrics-out",
        str(metrics_out),
        "--epochs",
        str(int(worker_cfg.get("epochs", 4))),
        "--batch-seqs",
        str(int(worker_cfg.get("batch_seqs", 16))),
        "--grad-accum-steps",
        str(int(worker_cfg.get("grad_accum_steps", 1))),
        "--lr",
        str(float(worker_cfg.get("lr", 3.0e-4))),
        "--lr-end",
        str(float(worker_cfg.get("lr_end", 5.0e-5))),
        "--weight-decay",
        str(float(worker_cfg.get("weight_decay", 1.0e-4))),
        "--ema-decay",
        str(float(worker_cfg.get("ema_decay", 0.995))),
        "--burn-in",
        str(int(worker_cfg.get("burn_in", 8))),
        "--type-loss-weight",
        str(float(worker_cfg.get("type_loss_weight", 1.0))),
        "--slot-loss-weight",
        str(float(worker_cfg.get("slot_loss_weight", 1.0))),
        "--tile-loss-weight",
        str(float(worker_cfg.get("tile_loss_weight", 1.0))),
        "--value-coef",
        str(float(worker_cfg.get("value_coef", 0.5))),
        "--v-obs-coef",
        str(float(worker_cfg.get("v_obs_coef", 0.25))),
        "--p-win-coef",
        str(float(worker_cfg.get("p_win_coef", 0.25))),
        "--type-play-pos-weight",
        str(float(worker_cfg.get("type_play_pos_weight", 1.5))),
        "--type-ability-pos-weight",
        str(float(worker_cfg.get("type_ability_pos_weight", 3.5))),
        "--slot-label-smoothing",
        str(float(worker_cfg.get("slot_label_smoothing", 0.02))),
        "--spell-weight",
        str(float(worker_cfg.get("spell_weight", 1.5))),
        "--eq-weight",
        str(float(worker_cfg.get("eq_weight", 2.0))),
        "--wb-weight",
        str(float(worker_cfg.get("wb_weight", 1.5))),
        "--ability-weight",
        str(float(worker_cfg.get("ability_weight", 1.5))),
        "--alpha-stage",
        str(float(worker_cfg.get("alpha_stage", 1.0))),
        "--beta-hp",
        str(float(worker_cfg.get("beta_hp", 0.20))),
        "--contrastive-eq-coef",
        str(float(worker_cfg.get("contrastive_eq_coef", 0.25))),
        "--critic-warmup-epochs",
        str(int(worker_cfg.get("critic_warmup_epochs", 1))),
        "--max-grad-norm",
        str(float(worker_cfg.get("max_grad_norm", 1.0))),
        "--mirror-augment",
        str(mirror_aug),
        "--use-tpu",
        str(use_tpu),
        "--grad-checkpoint",
        str(int(bool(worker_cfg.get("grad_checkpoint", False)))),
        "--filter-stall-chunks",
        str(int(bool(worker_cfg.get("filter_stall_chunks", True)))),
        "--anchor-only-value-loss",
        str(int(bool(worker_cfg.get("anchor_only_value_loss", False)))),
        "--high-elixir-wait-weight",
        str(float(worker_cfg.get("high_elixir_wait_weight", 0.0))),
        "--high-elixir-play-min-elixir",
        str(float(worker_cfg.get("high_elixir_play_min_elixir", 0.985))),
        "--high-elixir-play-margin",
        str(float(worker_cfg.get("high_elixir_play_margin", 1.5))),
        "--high-elixir-play-margin-coef",
        str(float(worker_cfg.get("high_elixir_play_margin_coef", 0.5))),
        "--seed",
        str(int(worker_cfg.get("seed", 42))),
    ]
    if init_ckpt:
        cmd.extend(["--init-ckpt", str(init_ckpt)])
    if anchor_shard:
        cmd.extend(
            [
                "--anchor-shard",
                str(anchor_shard),
                "--anchor-shards-per-group",
                str(int(worker_cfg.get("anchor_shards_per_group", 2))),
            ]
        )
    return cmd


def resolve_stage_settings(
    stage: str,
    sync_cfg: dict[str, Any],
    worker_cfg: dict[str, Any],
) -> dict[str, str]:
    """Resolve HF prefixes and stage-specific worker overrides cleanly."""
    st = str(stage).strip().lower()
    if st == "pretrain_b":
        return {
            "shard_prefix": str(sync_cfg.get("shard_prefix_b", "royaleengine/shards_v32_b")),
            "sync_prefix": str(sync_cfg.get("sync_prefix_b", "royaleengine/phase_b2_v32_b")),
            "init_prefix": "",
            "anchor_prefix": "",
        }
    if st == "pretrain_a":
        return {
            "shard_prefix": str(sync_cfg.get("shard_prefix_a", "royaleengine/shards_v32_a")),
            "sync_prefix": str(sync_cfg.get("sync_prefix_a", "royaleengine/phase_b2_v32_a")),
            "init_prefix": str(sync_cfg.get("sync_prefix_b", "royaleengine/phase_b2_v32_b")),
            "anchor_prefix": "",
        }
    if st == "ghost_distill_a":
        worker_cfg["critic_warmup_epochs"] = 0
        worker_cfg["lr"] = float(worker_cfg.get("ghost_lr", 1.5e-4))
        worker_cfg["lr_end"] = float(worker_cfg.get("ghost_lr_end", 3.0e-5))
        worker_cfg["contrastive_eq_coef"] = float(
            worker_cfg.get("ghost_contrastive_eq_coef", 0.35)
        )
        worker_cfg["epochs"] = int(worker_cfg.get("ghost_epochs", 4))
        worker_cfg["anchor_shards_per_group"] = int(
            worker_cfg.get("ghost_anchor_shards_per_group", 2)
        )
        worker_cfg["anchor_only_value_loss"] = bool(
            worker_cfg.get("ghost_anchor_only_value_loss", True)
        )
        return {
            "shard_prefix": str(
                sync_cfg.get("shard_prefix_ghost", "royaleengine/shards_v32_ghost")
            ),
            "sync_prefix": str(
                sync_cfg.get("sync_prefix_a_ghost", "royaleengine/phase_b2_v32_a_ghost")
            ),
            "init_prefix": str(sync_cfg.get("sync_prefix_a", "royaleengine/phase_b2_v32_a")),
            "anchor_prefix": str(sync_cfg.get("shard_prefix_a", "royaleengine/shards_v32_a")),
        }
    if st:
        raise ValueError(
            f"Unknown --stage {stage!r}; expected pretrain_b/pretrain_a/ghost_distill_a"
        )
    return {
        "shard_prefix": str(sync_cfg.get("shard_prefix", "royaleengine/shards_v32")),
        "sync_prefix": str(sync_cfg.get("sync_prefix", "royaleengine/phase_b2_v32")),
        "init_prefix": "",
        "anchor_prefix": "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="100% Offline Kaggle TPU v5e-8 Phase B2 v3.2 trainer (zero JVM)."
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("ROYALE_CONFIG", "configs/phase_b2_pretrain_v32.yaml"),
    )
    parser.add_argument(
        "--branch",
        default=os.environ.get("ROYALE_BRANCH", "phase-b2"),
    )
    parser.add_argument(
        "--stage",
        default=os.environ.get("ROYALE_STAGE", ""),
        help="Optional stage preset: pretrain_b, pretrain_a, ghost_distill_a",
    )
    parser.add_argument("--workdir", default="")
    parser.add_argument("--shard-dir", default="")
    parser.add_argument("--anchor-shard-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--ckpt-in", default="")
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument(
        "--hf-shard-prefix",
        default=os.environ.get("ROYALE_HF_SHARD_PREFIX", ""),
    )
    parser.add_argument(
        "--sync-prefix",
        default=os.environ.get("ROYALE_SYNC_PREFIX", ""),
    )
    parser.add_argument(
        "--prefix-suffix",
        default=os.environ.get("ROYALE_PREFIX_SUFFIX", ""),
    )
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--use-tpu", type=int, default=-1)
    parser.add_argument("--batch-seqs", type=int, default=0)
    parser.add_argument("--grad-accum-steps", type=int, default=0)
    parser.add_argument("--shard-group-size", type=int, default=-1)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--critic-warmup-epochs", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--lr-end", type=float, default=0.0)
    parser.add_argument("--grad-checkpoint", type=int, default=-1)
    parser.add_argument("--filter-stall-chunks", type=int, default=-1)
    parser.add_argument("--anchor-only-value-loss", type=int, default=-1)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--high-elixir-wait-weight", type=float, default=-1.0)
    parser.add_argument("--high-elixir-play-min-elixir", type=float, default=0.0)
    parser.add_argument("--high-elixir-play-margin", type=float, default=-1.0)
    parser.add_argument("--high-elixir-play-margin-coef", type=float, default=-1.0)
    parser.add_argument("--type-ability-pos-weight", type=float, default=0.0)
    args = parser.parse_args(argv)

    is_kaggle = Path("/kaggle/working").is_dir()
    hf_token = ""
    hf_repo_id = ""
    if not args.no_hf:
        hf_token, hf_repo_id = _setup_secrets(require=is_kaggle)

    if args.workdir:
        workdir = Path(args.workdir)
    elif is_kaggle:
        workdir = Path("/kaggle/working/royaleengine")
        repo_url = os.environ.get(
            "ROYALE_REPO_URL", "https://github.com/misterissac/royaleengine.git"
        )
        branch = str(args.branch or "phase-b2").strip()
        if not (workdir / ".git").is_dir():
            _run(["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(workdir)])
        else:
            _run(["git", "-C", str(workdir), "fetch", "--depth", "1", "origin", branch])
            _run(["git", "-C", str(workdir), "checkout", "-B", branch, f"origin/{branch}"])
        _ensure_offline_deps(workdir)
    else:
        workdir = Path(__file__).resolve().parents[2]

    import yaml

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = workdir / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    sync_cfg = dict(cfg.get("checkpoint_sync") or {})
    worker_cfg = dict(cfg.get("worker") or {})
    model_cfg = dict(cfg.get("model") or {})
    stage_info = resolve_stage_settings(args.stage, sync_cfg, worker_cfg)
    suf = str(args.prefix_suffix or "").strip()
    if suf:
        for key in ("shard_prefix", "sync_prefix", "init_prefix", "anchor_prefix"):
            if stage_info.get(key):
                stage_info[key] = f"{stage_info[key].rstrip('/')}{suf}"
    if args.use_tpu in (0, 1):
        worker_cfg["use_tpu"] = bool(args.use_tpu)
    if args.batch_seqs > 0:
        worker_cfg["batch_seqs"] = int(args.batch_seqs)
    if args.grad_accum_steps > 0:
        worker_cfg["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.shard_group_size >= 0:
        worker_cfg["shard_group_size"] = int(args.shard_group_size)
    if args.epochs > 0:
        worker_cfg["epochs"] = int(args.epochs)
    if args.critic_warmup_epochs >= 0:
        worker_cfg["critic_warmup_epochs"] = int(args.critic_warmup_epochs)
    if args.lr > 0.0:
        worker_cfg["lr"] = float(args.lr)
    if args.lr_end > 0.0:
        worker_cfg["lr_end"] = float(args.lr_end)
    if args.grad_checkpoint in (0, 1):
        worker_cfg["grad_checkpoint"] = bool(args.grad_checkpoint)
    if args.filter_stall_chunks in (0, 1):
        worker_cfg["filter_stall_chunks"] = bool(args.filter_stall_chunks)
    if args.anchor_only_value_loss in (0, 1):
        worker_cfg["anchor_only_value_loss"] = bool(args.anchor_only_value_loss)
    if args.ema_decay > 0.0:
        worker_cfg["ema_decay"] = float(args.ema_decay)
    if args.high_elixir_wait_weight >= 0.0:
        worker_cfg["high_elixir_wait_weight"] = float(args.high_elixir_wait_weight)
    if args.high_elixir_play_min_elixir > 0.0:
        worker_cfg["high_elixir_play_min_elixir"] = float(args.high_elixir_play_min_elixir)
    if args.high_elixir_play_margin >= 0.0:
        worker_cfg["high_elixir_play_margin"] = float(args.high_elixir_play_margin)
    if args.high_elixir_play_margin_coef >= 0.0:
        worker_cfg["high_elixir_play_margin_coef"] = float(args.high_elixir_play_margin_coef)
    if args.type_ability_pos_weight > 0.0:
        worker_cfg["type_ability_pos_weight"] = float(args.type_ability_pos_weight)

    stage_tag = str(args.stage or "default").strip().lower() or "default"
    run_base = (
        Path(args.out_dir)
        if args.out_dir
        else (
            Path(f"/kaggle/working/runs/phase_b2_v32_{stage_tag}")
            if is_kaggle
            else workdir / "runs" / f"phase_b2_v32_{stage_tag}"
        )
    )
    run_base.mkdir(parents=True, exist_ok=True)
    shard_dir = (
        Path(args.shard_dir)
        if args.shard_dir
        else (
            Path(f"/tmp/royale_shards_v32/{stage_tag}")
            if is_kaggle
            else (run_base / "shards")
        )
    )
    shard_prefix = args.hf_shard_prefix or stage_info["shard_prefix"]
    sync_prefix = args.sync_prefix or stage_info["sync_prefix"]
    repo_id = hf_repo_id or str(sync_cfg.get("sync_hf_repo_id", ""))

    if not args.no_hf and repo_id and hf_token:
        existing_shards = (
            [p for p in shard_dir.iterdir() if p.name.endswith(".pt") or p.name.endswith(".pt.gz")]
            if shard_dir.is_dir()
            else []
        )
        if not existing_shards:
            _download_hf_shards(
                repo_id=repo_id,
                shard_prefix=shard_prefix,
                token=hf_token,
                dst_dir=shard_dir,
            )

    anchor_shard_arg = ""
    anchor_prefix = stage_info["anchor_prefix"]
    if args.anchor_shard_dir:
        anchor_shard_arg = str(args.anchor_shard_dir)
    elif anchor_prefix and not args.no_hf and repo_id and hf_token:
        anchor_dir = (
            Path("/tmp/royale_shards_v32/anchor") if is_kaggle else (run_base / "anchor_shards")
        )
        existing_anc = (
            [p for p in anchor_dir.iterdir() if p.name.endswith(".pt") or p.name.endswith(".pt.gz")]
            if anchor_dir.is_dir()
            else []
        )
        if not existing_anc:
            _download_hf_shards(
                repo_id=repo_id,
                shard_prefix=anchor_prefix,
                token=hf_token,
                dst_dir=anchor_dir,
            )
        anchor_shard_arg = str(anchor_dir)

    ckpt_in = args.ckpt_in.strip()
    init_ckpt = args.init_ckpt.strip()
    if not ckpt_in:
        if not args.no_hf and repo_id and hf_token:
            resumed = _download_hf_ckpt(
                repo_id=repo_id,
                sync_prefix=sync_prefix,
                token=hf_token,
                dst_path=run_base / "resume_latest.pt",
            )
            if resumed is not None:
                ckpt_in = str(resumed)
            else:
                ckpt_in = "none"
                if not init_ckpt and stage_info["init_prefix"]:
                    init_dl = _download_hf_ckpt(
                        repo_id=repo_id,
                        sync_prefix=stage_info["init_prefix"],
                        token=hf_token,
                        dst_path=run_base / "init_latest.pt",
                    )
                    if init_dl is not None:
                        init_ckpt = str(init_dl)
        else:
            ckpt_in = "none"

    model_cfg_path = run_base / "model_config.json"
    model_cfg_path.write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")
    ckpt_out = run_base / "latest.pt"
    metrics_out = run_base / "metrics.json"

    cmd = build_worker_command(
        python_exe=os.path.abspath(sys.executable),
        shard_dir=shard_dir,
        ckpt_in=ckpt_in,
        ckpt_out=ckpt_out,
        model_config_json=model_cfg_path,
        metrics_out=metrics_out,
        worker_cfg=worker_cfg,
        init_ckpt=init_ckpt,
        anchor_shard=anchor_shard_arg,
    )
    if not args.no_hf and repo_id and hf_token and not worker_cfg.get("use_tpu", True):
        cmd.extend(
            [
                "--hf-upload-repo",
                str(repo_id),
                "--hf-upload-prefix",
                str(sync_prefix),
            ]
        )

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if worker_cfg.get("use_tpu", True):
        env.setdefault("PJRT_DEVICE", "TPU")
    else:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _run(cmd, cwd=workdir, env=env)

    if not args.no_hf and repo_id and hf_token:
        _upload_hf_outputs(
            repo_id=repo_id,
            sync_prefix=sync_prefix,
            token=hf_token,
            ckpt_path=ckpt_out,
            metrics_path=metrics_out,
        )
    if is_kaggle and metrics_out.is_file():
        shutil.copy2(metrics_out, Path("/kaggle/working/metrics.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
