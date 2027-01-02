#!/usr/bin/env python3
"""Headless Colab L4 runner for Phase B2 (executed via `google-colab-cli`).

Supports `--stage check_hf | collect_b | collect_a | ghost_review | eval_gate` (or
`ROYALE_L4_STAGE` env var) with streamed stdout, automatic JDK 21 + crforge +
Everlight v15 setup, resumable Hugging Face shard streaming, and zero printed secrets.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_URL = "https://github.com/misterissac/royaleengine.git"
WORKDIR = Path("/content/royaleengine")
ASSETS = Path("/content/assets")


def _run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> int:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def _ensure_java21() -> None:
    has_java21 = False
    if shutil.which("java"):
        proc = subprocess.run(["java", "-version"], capture_output=True, text=True)
        has_java21 = 'version "21.' in (proc.stderr + proc.stdout)
    if not has_java21:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "openjdk-21-jdk-headless"])
    java_21 = Path("/usr/lib/jvm/java-21-openjdk-amd64")
    if java_21.is_dir():
        os.environ["JAVA_HOME"] = str(java_21)
    elif not os.environ.get("JAVA_HOME") and shutil.which("java"):
        os.environ["JAVA_HOME"] = str(Path(shutil.which("java")).resolve().parent.parent)
    print("JAVA_HOME =", os.environ.get("JAVA_HOME", ""), flush=True)


def _ensure_repo_and_deps(branch: str, *, need_sim: bool) -> None:
    if not (WORKDIR / ".git").is_dir():
        _run(["git", "clone", "--depth", "1", "--branch", branch, REPO_URL, str(WORKDIR)])
    else:
        _run(["git", "-C", str(WORKDIR), "fetch", "--depth", "1", "origin", branch])
        _run(["git", "-C", str(WORKDIR), "checkout", "-B", branch, f"origin/{branch}"])

    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=WORKDIR)
    deps: list[tuple[str, str]] = [
        ("yaml", "pyyaml"),
        ("huggingface_hub", "huggingface_hub"),
        ("einops", "einops"),
        ("orjson", "orjson"),
        ("tqdm", "tqdm"),
        ("kaggle", "kaggle"),
    ]
    if need_sim:
        deps.extend(
            [
                ("jpype", "jpype1"),
                ("gymnasium", "gymnasium"),
                ("pettingzoo", "pettingzoo"),
            ]
        )
    missing = [pkg for mod, pkg in deps if importlib.util.find_spec(mod) is None]
    if missing:
        _run([sys.executable, "-m", "pip", "install", "-q", *missing], cwd=WORKDIR)


def _setup_secrets_and_assets(repo_id: str, *, need_sim: bool) -> tuple[str, str]:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    hf_repo = os.environ.get("HF_REPO_ID", "").strip() or repo_id

    if os.environ.get("KAGGLE_API_TOKEN"):
        _run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], cwd=WORKDIR)

    uploaded_kaggle = Path("/content/kaggle.json")
    if uploaded_kaggle.is_file():
        dst_kaggle = Path("/root/.kaggle/kaggle.json")
        dst_kaggle.parent.mkdir(parents=True, exist_ok=True)
        os.replace(uploaded_kaggle, dst_kaggle)
        os.chmod(dst_kaggle, 0o600)

    has_kaggle = (
        bool(os.environ.get("KAGGLE_API_TOKEN"))
        or (Path.home() / ".kaggle" / "kaggle.json").is_file()
        or Path("/root/.kaggle/kaggle.json").is_file()
        or (
            bool(os.environ.get("KAGGLE_USERNAME"))
            and bool(os.environ.get("KAGGLE_KEY"))
        )
    )

    ASSETS.mkdir(parents=True, exist_ok=True)
    crforge_dir = ASSETS / "crforge"
    everlight_dir = ASSETS / "everlight"
    secrets_dir = ASSETS / "secrets"

    if has_kaggle:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        if not hf_token:
            secrets_dir.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(
                "izyghk/royaleengine-secrets", path=str(secrets_dir), unzip=True
            )
            for name in ("secrets.json", "hf_secrets.json"):
                p = secrets_dir / name
                if p.is_file():
                    data = json.loads(p.read_text(encoding="utf-8"))
                    hf_token = str(data.get("HF_TOKEN", "")).strip() or hf_token
                    hf_repo = str(data.get("HF_REPO_ID", "")).strip() or hf_repo
        if need_sim and not (crforge_dir / "env" / "lib").is_dir():
            crforge_dir.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(
                "izyghk/crforge-prebuilt-17456-261210", path=str(crforge_dir), unzip=True
            )
            tgz = crforge_dir / "crforge-prebuilt-17456-261210.tar.gz"
            if tgz.is_file():
                with tarfile.open(tgz, "r:gz") as tf:
                    tf.extractall(crforge_dir)
        if need_sim and not (everlight_dir / "native_runner").is_dir():
            everlight_dir.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(
                "izyghk/firstlight-everlight-v15", path=str(everlight_dir), unzip=True
            )
            tgz = everlight_dir / "firstlight-everlight-v15.tar.gz"
            if tgz.is_file():
                with tarfile.open(tgz, "r:gz") as tf:
                    tf.extractall(everlight_dir)
    elif need_sim and hf_token:
        from huggingface_hub import hf_hub_download

        if not (crforge_dir / "env" / "lib").is_dir():
            crforge_dir.mkdir(parents=True, exist_ok=True)
            p = hf_hub_download(
                repo_id=hf_repo,
                filename="royaleengine/assets/crforge-prebuilt-17456-261210.tar.gz",
                repo_type="model",
                token=hf_token,
            )
            with tarfile.open(p, "r:gz") as tf:
                tf.extractall(crforge_dir)
        if not (everlight_dir / "native_runner").is_dir():
            everlight_dir.mkdir(parents=True, exist_ok=True)
            p = hf_hub_download(
                repo_id=hf_repo,
                filename="royaleengine/assets/firstlight-everlight-v15.tar.gz",
                repo_type="model",
                token=hf_token,
            )
            with tarfile.open(p, "r:gz") as tf:
                tf.extractall(everlight_dir)

    if not hf_token:
        raise RuntimeError(
            "Missing HF_TOKEN (upload ~/.kaggle/kaggle.json to /root/.kaggle/kaggle.json "
            "or pass HF_TOKEN env var)."
        )

    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_REPO_ID"] = hf_repo

    if need_sim:
        os.environ["CRFORGE_INSTALL"] = str(crforge_dir / "env")
        os.environ["CRFORGE_TABLES"] = str(crforge_dir / "tables")
        os.environ["CRFORGE_PYTHON"] = str(crforge_dir / "python")
        os.environ["FIRSTLIGHT_DIR"] = str(everlight_dir)
        os.environ["EVERLIGHT_CHECKPOINT"] = str(
            everlight_dir / "checkpoints" / "Everlight" / "v15-general-il100-kl5e-2-v80.pt"
        )
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                os.environ["CRFORGE_PYTHON"],
            ],
            cwd=WORKDIR,
        )
        print("EVERLIGHT_CKPT ok =", Path(os.environ["EVERLIGHT_CHECKPOINT"]).is_file(), flush=True)

    return hf_token, hf_repo


def _check_hf(repo_id: str, token: str, suffix: str = "") -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    suf = str(suffix or "").strip()
    prefixes = (
        f"royaleengine/shards_v32_b{suf}/",
        f"royaleengine/shards_v32_a{suf}/",
        f"royaleengine/shards_v32_ghost{suf}/",
        f"royaleengine/phase_b2_v32_b{suf}/",
        f"royaleengine/phase_b2_v32_a{suf}/",
        f"royaleengine/phase_b2_v32_a_ghost{suf}/",
        f"royaleengine/phase_b2_eval{suf}/",
    )
    print(f"=== HF Repo Snapshot: {repo_id} ===", flush=True)
    for pref in prefixes:
        matched = sorted(f for f in files if f.startswith(pref))
        shards = [f for f in matched if f.endswith(".pt") or f.endswith(".pt.gz")]
        others = [Path(f).name for f in matched if f not in shards]
        print(
            f"  {pref:<34} total={len(matched):3d} shards={len(shards):3d} others={others}",
            flush=True,
        )
        if shards:
            print(f"    first={Path(shards[0]).name}  last={Path(shards[-1]).name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Headless Colab L4 Phase B2 runner")
    parser.add_argument(
        "--stage",
        default=os.environ.get("ROYALE_L4_STAGE", "check_hf"),
        choices=(
            "check_hf",
            "collect_b",
            "collect_a",
            "pretrain_b",
            "pretrain_a",
            "ghost_distill_a",
            "ghost_review",
            "eval_gate",
        ),
    )
    parser.add_argument("--branch", default=os.environ.get("ROYALE_BRANCH", "phase-b2"))
    parser.add_argument(
        "--prefix-suffix",
        default=os.environ.get("ROYALE_PREFIX_SUFFIX", ""),
    )
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", "misterissac/royaleengine-ckpts"),
    )
    parser.add_argument(
        "--b-episodes",
        type=int,
        default=int(os.environ.get("ROYALE_B_EPISODES", "3000")),
    )
    parser.add_argument(
        "--a-episodes",
        type=int,
        default=int(os.environ.get("ROYALE_A_EPISODES", "3000")),
    )
    parser.add_argument("--episodes-per-shard", type=int, default=50)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=int(os.environ.get("ROYALE_NUM_WORKERS", "4")),
    )
    parser.add_argument(
        "--train-batch-seqs",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_BATCH_SEQS", "32")),
    )
    parser.add_argument(
        "--train-grad-accum",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_GRAD_ACCUM", "4")),
    )
    parser.add_argument(
        "--train-shard-group-size",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_SHARD_GROUP_SIZE", "6")),
    )
    parser.add_argument(
        "--train-epochs",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_EPOCHS", "0")),
    )
    parser.add_argument(
        "--train-critic-warmup",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_CRITIC_WARMUP", "-1")),
    )
    parser.add_argument(
        "--train-lr",
        type=float,
        default=float(os.environ.get("ROYALE_TRAIN_LR", "0")),
    )
    parser.add_argument(
        "--train-lr-end",
        type=float,
        default=float(os.environ.get("ROYALE_TRAIN_LR_END", "0")),
    )
    parser.add_argument(
        "--train-grad-checkpoint",
        type=int,
        default=int(os.environ.get("ROYALE_TRAIN_GRAD_CHECKPOINT", "0")),
    )
    parser.add_argument(
        "--train-ema-decay",
        type=float,
        default=float(os.environ.get("ROYALE_TRAIN_EMA_DECAY", "0")),
    )
    parser.add_argument(
        "--ghost-max-matches",
        type=int,
        default=int(os.environ.get("ROYALE_GHOST_MAX_MATCHES", "600")),
    )
    parser.add_argument(
        "--ghost-max-episodes",
        type=int,
        default=int(os.environ.get("ROYALE_GHOST_MAX_EPISODES", "2400")),
    )
    parser.add_argument(
        "--ghost-matches-per-shard",
        type=int,
        default=int(os.environ.get("ROYALE_GHOST_MATCHES_PER_SHARD", "50")),
    )
    parser.add_argument(
        "--ghost-threads",
        type=int,
        default=int(os.environ.get("ROYALE_GHOST_THREADS", "2")),
    )
    parser.add_argument(
        "--ghost-device",
        default=os.environ.get("ROYALE_GHOST_DEVICE", "cuda"),
    )
    parser.add_argument(
        "--ghost-everlight-device",
        default=os.environ.get("ROYALE_GHOST_EVERLIGHT_DEVICE", "cuda"),
    )
    parser.add_argument("--eval-games", type=int, default=152)
    parser.add_argument(
        "--eval-tags",
        default=os.environ.get("ROYALE_EVAL_TAGS", "b,a,a_ghost,b_multideck"),
    )
    args, _ = parser.parse_known_args(argv)

    os.environ["PYTHONUNBUFFERED"] = "1"
    need_sim = args.stage in ("collect_b", "collect_a", "ghost_review", "eval_gate")
    need_gpu = args.stage != "check_hf"
    has_tpu = False
    sys_ram_gb = 0.0
    if need_gpu:
        import torch

        has_cuda = torch.cuda.is_available()
        sys_ram_gb = (
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
            if hasattr(os, "sysconf")
            else 0.0
        )
        if need_sim:
            assert has_cuda, "CUDA GPU required! Provision with --gpu L4."
        else:
            has_tpu = (not has_cuda) and (
                importlib.util.find_spec("torch_xla") is not None
                or bool(
                    os.environ.get("COLAB_TPU_ADDR")
                    or os.environ.get("TPU_NAME")
                    or os.environ.get("XRT_TPU_CONFIG")
                )
                or Path("/dev/accel0").exists()
                or Path("/dev/vfio/0").exists()
            )
            assert has_cuda or has_tpu, (
                "CUDA GPU or TPU required! Provision with --tpu V6E1 / --gpu L4."
            )

        if has_cuda:
            print(
                f"Active GPU: {torch.cuda.get_device_name(0)}, "
                f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB, "
                f"RAM: {sys_ram_gb:.1f} GB",
                flush=True,
            )
        else:
            print(f"Active accelerator: TPU (PJRT), RAM: {sys_ram_gb:.1f} GB", flush=True)
    if need_sim:
        _ensure_java21()

    _ensure_repo_and_deps(args.branch, need_sim=need_sim)
    hf_token, hf_repo = _setup_secrets_and_assets(args.repo_id, need_sim=need_sim)
    suf = str(args.prefix_suffix or "").strip()

    if args.stage == "check_hf":
        _check_hf(hf_repo, hf_token, suffix=suf)
        return 0

    if args.stage in ("pretrain_b", "pretrain_a", "ghost_distill_a"):
        shard_dir = Path(f"/content/shards_{args.stage}{suf}")
        out_dir = Path(f"/content/runs/phase_b2_v32_{args.stage}{suf}")
        eff_shard_group = int(args.train_shard_group_size)
        if 0 < sys_ram_gb < 20:
            eff_shard_group = min(eff_shard_group, 2)
        elif 0 < sys_ram_gb < 40:
            eff_shard_group = min(eff_shard_group, 3)
        print(
            f"[Colab-Runner] stage={args.stage} batch={args.train_batch_seqs} "
            f"accum={args.train_grad_accum} shard_group_size={eff_shard_group} "
            f"(sys_ram={sys_ram_gb:.1f} GB)",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-u",
            "scripts/kaggle_tpu_kernel/train_tpu_v32_offline.py",
            "--config",
            "configs/phase_b2_pretrain_v32.yaml",
            "--branch",
            args.branch,
            "--stage",
            args.stage,
            "--workdir",
            str(WORKDIR),
            "--use-tpu",
            "1" if has_tpu else "0",
            "--shard-dir",
            str(shard_dir),
            "--out-dir",
            str(out_dir),
            "--batch-seqs",
            str(args.train_batch_seqs),
            "--grad-accum-steps",
            str(args.train_grad_accum),
            "--shard-group-size",
            str(eff_shard_group),
        ]
        if suf:
            cmd.extend(["--prefix-suffix", suf])
        if args.train_epochs > 0:
            cmd.extend(["--epochs", str(args.train_epochs)])
        if args.train_critic_warmup >= 0:
            cmd.extend(["--critic-warmup-epochs", str(args.train_critic_warmup)])
        if args.train_lr > 0.0:
            cmd.extend(["--lr", str(args.train_lr)])
        if args.train_lr_end > 0.0:
            cmd.extend(["--lr-end", str(args.train_lr_end)])
        if args.train_grad_checkpoint > 0:
            cmd.extend(["--grad-checkpoint", "1"])
        if args.train_ema_decay > 0.0:
            cmd.extend(["--ema-decay", str(args.train_ema_decay)])
        _run(cmd, cwd=WORKDIR)

        metrics_p = out_dir / "metrics.json"
        if metrics_p.is_file():
            print(f"\n=== {args.stage} metrics.json ===", flush=True)
            print(metrics_p.read_text(encoding="utf-8"), flush=True)

        verify_code = "\n".join(
            [
                "from pathlib import Path",
                "import numpy as np",
                "import torch",
                "from features.mirror import mirror_actions_torch, mirror_dict_torch",
                "from models import build_model_from_config",
                (
                    "from training.tpu_xla_worker import "
                    "(_ACTOR_SHARD_KEYS, _INT64_ID_KEYS, _load_shard_file, _non_stall_chunk_mask)"
                ),
                f"ckpt_p = Path({str(out_dir / 'latest.pt')!r})",
                "ck = torch.load(ckpt_p, map_location='cpu', weights_only=False)",
                "print(",
                "    'Verified ckpt:',",
                "    'encoder_version=' + str(ck.get('encoder_version')),",
                (
                    "    'grad_checkpoint_blocks=' + "
                    "str(bool(ck.get('model_config', {}).get('grad_checkpoint_blocks', False))),"
                ),
                ")",
                "ms, es = ck['model_state'], ck['ema_model_state']",
                (
                    "diffs = [float((ms[k].float() - es[k].float()).abs().mean()) "
                    "for k in ms if k in es and ms[k].is_floating_point()]"
                ),
                "max_diff = max(diffs) if diffs else 0.0",
                "mean_diff = float(np.mean(diffs)) if diffs else 0.0",
                (
                    "print(f'EMA vs model_state mean_abs_diff={mean_diff:.6f} "
                    "max={max_diff:.6f} tensors={len(diffs)}')"
                ),
                f"shards = sorted(Path({str(shard_dir)!r}).glob('*.pt*'))",
                f"anchor_dir = Path({str(out_dir / 'anchor_shards')!r})",
                "def _pick_hi_and_stall_idx(sh_d):",
                "    keep_m = _non_stall_chunk_mask(sh_d)",
                "    gs_all = torch.as_tensor(sh_d['global_scalars']).float()",
                "    val_all = torch.as_tensor(sh_d['valid']).bool()",
                "    tm_all = torch.as_tensor(sh_d['type_mask']).bool()",
                "    pend_all = gs_all[..., 33:49:4].sum(dim=-1)",
                (
                    "    hi_any = (keep_m[:, None] & val_all & tm_all[..., 0] & tm_all[..., 1] "
                    "& (gs_all[..., 7] >= 0.985) & (pend_all < 0.5)).any(dim=1)"
                ),
                "    hi_idx = torch.nonzero(hi_any, as_tuple=False).squeeze(1)[:8]",
                (
                    "    k_i = hi_idx if int(hi_idx.numel()) > 0 "
                    "else torch.nonzero(keep_m, as_tuple=False).squeeze(1)[:8]"
                ),
                "    s_i = torch.nonzero(~keep_m, as_tuple=False).squeeze(1)[:4]",
                "    return k_i, s_i",
                "sh = _load_shard_file(shards[1 if len(shards) > 1 else 0])",
                "k_idx, st_idx = _pick_hi_and_stall_idx(sh)",
                "csm = np.asarray(ck['card_stats_matrix'], dtype=np.float32)",
                "m = build_model_from_config(csm, ck['model_config'], es)",
                "m.load_state_dict_compat(es, zero_init_new_branches=False)",
                "m.eval()",
                "def _eval_chunks(sh_d, idx_t):",
                "    obs = {}",
                "    for k in _ACTOR_SHARD_KEYS:",
                "        if k in sh_d:",
                "            t = torch.as_tensor(sh_d[k])[idx_t, :32]",
                (
                    "            t = t.long() if k in _INT64_ID_KEYS else "
                    "(t.float() if t.dtype == torch.float16 else t)"
                ),
                "            obs[k] = t.transpose(0, 1).contiguous()",
                (
                    "    dones = torch.as_tensor(sh_d['dones'])[idx_t, :32]"
                    ".float().transpose(0, 1).contiguous()"
                ),
                (
                    "    val = torch.as_tensor(sh_d['valid'])[idx_t, :32]"
                    ".bool().transpose(0, 1).contiguous()"
                ),
                (
                    "    acts = torch.as_tensor(sh_d['actions'])[idx_t, :32]"
                    ".long().transpose(0, 1).contiguous()"
                ),
                "    n_b = int(idx_t.shape[0])",
                "    with torch.no_grad():",
                "        hx = m.init_hidden(n_b, torch.device('cpu'))",
                "        d1, v1, _, _ = m.forward_sequence(obs, hx, dones)",
                "        d2, v2, _, _ = m.forward_sequence(mirror_dict_torch(obs), hx, dones)",
                "        p1 = m.action_head.flat_log_probs(d1).exp()",
                "        p2 = m.action_head.flat_log_probs(d2).exp()",
                "        idx = torch.arange(p1.shape[-1], dtype=torch.long)",
                "        perm = mirror_actions_torch(idx)",
                "        tv = float(0.5 * (p1[..., perm] - p2).abs().sum(dim=-1).mean())",
                "        vd = float((v1 - v2).abs().max())",
                "        lp_t, _, _ = m.action_head._log_probs(d1)",
                "        p_pl = lp_t[:, 1].exp().reshape(32, n_b)",
                "        g_a = m.action_head.greedy(d1).reshape(32, n_b)",
                "        tm_p = obs['type_mask'][:, :, 1] & val",
                "        tm_ab = (obs['type_mask'][:, :, 2] | obs['type_mask'][:, :, 3]) & val",
                "        g_pl = (g_a >= 1) & (g_a < 2305) & tm_p",
                "        g_ab = (g_a >= 2305) & tm_ab",
                "        is_pl = (acts >= 1) & (acts < 2305) & tm_p",
                "        is_ab = (acts >= 2305) & tm_ab",
                "        rec_pl = float((g_pl & is_pl).sum()) / float(max(1, int(is_pl.sum())))",
                "        rec_ab = float((g_ab & is_ab).sum()) / float(max(1, int(is_ab.sum())))",
                "        ab_pr = float(g_ab.sum()) / float(max(1, int(tm_ab.sum())))",
                "        pw = m.last_p_win().reshape(32, n_b)",
                (
                    "        outs = torch.as_tensor(sh_d['outcomes'])"
                    "[idx_t, :32].float().transpose(0, 1)"
                ),
                (
                    "        pw_br = float(((pw[val] - outs[val]).pow(2)).mean()) "
                    "if val.any() else 0.0"
                ),
                "        p_c = obs['global_scalars'][:, :, 33:49:4].sum(dim=-1) < 0.5",
                (
                    "        a10 = ((obs['global_scalars'][:, :, 7] >= 0.985) "
                    "& p_c & tm_p & obs['type_mask'][:, :, 0])"
                ),
                "        p10_mean = float(p_pl[a10].mean()) if a10.any() else 0.0",
                "        g10 = int((g_pl & a10).sum())",
                (
                    "        return tv, vd, rec_pl, rec_ab, ab_pr, int(is_ab.sum()), "
                    "int(tm_ab.sum()), pw_br, g10, int(a10.sum()), p10_mean"
                ),
                (
                    "tv, vd, rec_pl, rec_ab, ab_pr, n_ab, l_ab, pw_br, g10, n10, p10_mean = "
                    "_eval_chunks(sh, k_idx)"
                ),
                "if int(st_idx.numel()) > 0:",
                "    _, _, _, _, _, _, _, _, sg10, sn10, sp10_mean = _eval_chunks(sh, st_idx)",
                "else:",
                "    sg10, sn10, sp10_mean = 0, 0, 0.0",
                "if n10 == 0 and anchor_dir.is_dir():",
                "    anc_shards = sorted(anchor_dir.glob('*.pt*'))",
                "    if anc_shards:",
                "        sh_anc = _load_shard_file(anc_shards[1 if len(anc_shards) > 1 else 0])",
                "        ak_idx, ast_idx = _pick_hi_and_stall_idx(sh_anc)",
                (
                    "        _, _, _, rec_ab, ab_pr, n_ab, l_ab, pw_br, g10, n10, p10_mean = "
                    "_eval_chunks(sh_anc, ak_idx)"
                ),
                "        if int(ast_idx.numel()) > 0:",
                (
                    "            _, _, _, _, _, _, _, _, sg10, sn10, sp10_mean = "
                    "_eval_chunks(sh_anc, ast_idx)"
                ),
                (
                    "print(f'Verified mir_tv={tv:.6f} v_obs_mir_max_diff={vd:.6f} "
                    "play_recall={rec_pl:.3f} ab_recall={rec_ab:.3f}(n={n_ab}) "
                    "ab_pred={ab_pr:.3f}(leg={l_ab}) pw_brier={pw_br:.4f} "
                    "at10_clean_gplay={g10}/{n10} p10_clean_mean={p10_mean:.3f} "
                    "at10_stall_gplay={sg10}/{sn10} p10_stall_mean={sp10_mean:.3f}')"
                ),
            ]
        )
        _run([sys.executable, "-c", verify_code], cwd=WORKDIR)
        _check_hf(hf_repo, hf_token, suffix=suf)
        return 0

    if args.stage in ("collect_b", "collect_a"):
        is_b = args.stage == "collect_b"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "training.shard_collector",
            "--config",
            "configs/phase_b2_pretrain_v32.yaml",
            "--mode",
            "generalist_b" if is_b else "specialist_a",
            "--episodes",
            str(args.b_episodes if is_b else args.a_episodes),
            "--episodes-per-shard",
            str(args.episodes_per_shard),
            "--num-workers",
            str(args.num_workers),
            "--num-envs",
            "8",
            "--threads",
            "2",
            "--everlight-device",
            "cuda",
            "--compress",
            "--out-dir",
            f"/content/shards_b{suf}" if is_b else f"/content/shards_a{suf}",
            "--hf-repo-id",
            hf_repo,
            "--hf-shard-prefix",
            f"royaleengine/shards_v32_b{suf}" if is_b else f"royaleengine/shards_v32_a{suf}",
            "--delete-after-upload",
            "--resume",
        ]
        _run(cmd, cwd=WORKDIR)
        _check_hf(hf_repo, hf_token, suffix=suf)
        return 0

    if args.stage == "ghost_review":
        from huggingface_hub import hf_hub_download

        ckpt_dir = Path(f"/content/ckpts{suf}")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        a_ckpt = ckpt_dir / "a_latest.pt"
        b_ckpt = ckpt_dir / "b_latest.pt"
        shutil.copy2(
            hf_hub_download(
                repo_id=hf_repo,
                filename=f"royaleengine/phase_b2_v32_a{suf}/latest.pt",
                repo_type="model",
                token=hf_token,
                force_download=True,
            ),
            a_ckpt,
        )
        shutil.copy2(
            hf_hub_download(
                repo_id=hf_repo,
                filename=f"royaleengine/phase_b2_v32_b{suf}/latest.pt",
                repo_type="model",
                token=hf_token,
                force_download=True,
            ),
            b_ckpt,
        )
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "training.ghost_review",
            "--config",
            "configs/phase_b2_pretrain_v32.yaml",
            "--ckpt-in",
            str(a_ckpt),
            "--generalist-ckpt",
            str(b_ckpt),
            "--everlight-sample",
            "--max-ticks",
            "0",
            "--device",
            args.ghost_device,
            "--everlight-device",
            args.ghost_everlight_device,
            "--threads",
            str(args.ghost_threads),
            "--num-workers",
            str(args.num_workers),
            "--max-matches",
            str(args.ghost_max_matches),
            "--max-episodes",
            str(args.ghost_max_episodes),
            "--matches-per-shard",
            str(args.ghost_matches_per_shard),
            "--compress",
            "--out-dir",
            f"/content/shards_ghost{suf}",
            "--hf-repo-id",
            hf_repo,
            "--hf-shard-prefix",
            f"royaleengine/shards_v32_ghost{suf}",
            "--delete-after-upload",
            "--resume",
        ]
        _run(cmd, cwd=WORKDIR)
        _check_hf(hf_repo, hf_token, suffix=suf)
        return 0

    if args.stage == "eval_gate":
        from huggingface_hub import HfApi, hf_hub_download

        eval_dir = Path(f"/content/eval_b2{suf}")
        eval_dir.mkdir(parents=True, exist_ok=True)
        api = HfApi(token=hf_token)
        remote_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="model"))
        eval_prefix = f"royaleengine/phase_b2_eval{suf}"
        tag_specs: dict[str, dict[str, object]] = {
            "b": {
                "remote": f"royaleengine/phase_b2_v32_b{suf}/latest.pt",
                "ckpt_file": "b_latest.pt",
                "deck_pool": "core",
                "multi_deck_own": False,
                "baseline_tag": None,
                "run_micro": True,
            },
            "a": {
                "remote": f"royaleengine/phase_b2_v32_a{suf}/latest.pt",
                "ckpt_file": "a_latest.pt",
                "deck_pool": "core",
                "multi_deck_own": False,
                "baseline_tag": "b",
                "run_micro": True,
            },
            "a_ghost": {
                "remote": f"royaleengine/phase_b2_v32_a_ghost{suf}/latest.pt",
                "ckpt_file": "a_ghost_latest.pt",
                "deck_pool": "core",
                "multi_deck_own": False,
                "baseline_tag": "a",
                "run_micro": True,
            },
            "b_multideck": {
                "remote": f"royaleengine/phase_b2_v32_b{suf}/latest.pt",
                "ckpt_file": "b_latest.pt",
                "deck_pool": "expanded",
                "multi_deck_own": True,
                "baseline_tag": None,
                "run_micro": False,
            },
        }
        requested_tags = [t.strip() for t in str(args.eval_tags).split(",") if t.strip()]
        unknown = [t for t in requested_tags if t not in tag_specs]
        if unknown:
            raise ValueError(
                f"Unknown --eval-tags={unknown!r}; expected subset of {tuple(tag_specs)}"
            )

        gate_summaries: list[tuple[str, dict[str, object], dict[str, object] | None]] = []
        for tag in requested_tags:
            spec = tag_specs[tag]
            remote = str(spec["remote"])
            if remote not in remote_files:
                print(f"Skipping {tag}: {remote} not on HF yet.", flush=True)
                continue
            ckpt_p = eval_dir / str(spec["ckpt_file"])
            if not ckpt_p.is_file():
                shutil.copy2(
                    hf_hub_download(
                        repo_id=hf_repo,
                        filename=remote,
                        repo_type="model",
                        token=hf_token,
                        force_download=True,
                    ),
                    ckpt_p,
                )

            base_tag = spec["baseline_tag"]
            base_rec_p: Path | None = None
            if isinstance(base_tag, str) and base_tag:
                cand_base = eval_dir / f"records_{base_tag}.json"
                if not cand_base.is_file():
                    remote_base = f"{eval_prefix}/records_{base_tag}.json"
                    if remote_base in remote_files:
                        shutil.copy2(
                            hf_hub_download(
                                repo_id=hf_repo,
                                filename=remote_base,
                                repo_type="model",
                                token=hf_token,
                                force_download=True,
                            ),
                            cand_base,
                        )
                if cand_base.is_file():
                    base_rec_p = cand_base

            out_json = eval_dir / f"rl_gate_{tag}.json"
            rec_json = eval_dir / f"records_{tag}.json"
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "eval.rl_gate",
                "--candidate",
                str(ckpt_p),
                "--opponent",
                "everlight",
                "--games",
                str(args.eval_games),
                "--min-games",
                "150",
                "--device",
                "cuda",
                "--everlight-device",
                "cuda",
                "--no-mirror-average",
                "--batch-envs",
                "8",
                "--threads",
                "4",
                "--deck-pool",
                str(spec["deck_pool"]),
                "--records-out",
                str(rec_json),
                "--out-json",
                str(out_json),
            ]
            if bool(spec["multi_deck_own"]):
                cmd.append("--multi-deck-own")
            if base_rec_p is not None:
                cmd.extend(["--baseline-records", str(base_rec_p)])

            print(
                f"\n=== Evaluating {tag} ({args.eval_games}g vs Everlight v15, "
                f"pool={spec['deck_pool']}, multi_own={spec['multi_deck_own']}, "
                f"baseline={base_tag}) ===",
                flush=True,
            )
            _run(cmd, cwd=WORKDIR, check=False)

            gate_data: dict[str, object] | None = None
            if not out_json.is_file():
                raise RuntimeError(f"eval.rl_gate failed to produce {out_json}")
            gate_data = json.loads(out_json.read_text(encoding="utf-8"))
            for up_p in (out_json, rec_json):
                if up_p.is_file():
                    api.upload_file(
                        path_or_fileobj=str(up_p),
                        path_in_repo=f"{eval_prefix}/{up_p.name}",
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Upload {up_p.name}",
                    )

            micro_data: dict[str, object] | None = None
            if bool(spec["run_micro"]):
                micro_json = eval_dir / f"micro_tests_{tag}.json"
                probe_code = "\n".join(
                    [
                        "import json",
                        "from dataclasses import asdict",
                        "from pathlib import Path",
                        "from eval.gauntlet import PolicyWrapper",
                        "from eval.micro_tests import MicroTestSuite",
                        (
                            f"pw = PolicyWrapper.from_checkpoint({str(ckpt_p)!r}, "
                            "device='cuda', deterministic=True, mirror_average=False)"
                        ),
                        "res = MicroTestSuite().run(pw)",
                        (
                            "print('MicroTests:', f'{res.passed}/{res.total} "
                            "({res.pass_rate:.1%})', res.by_category, flush=True)"
                        ),
                        "fails = [o for o in res.outcomes if not o.passed]",
                        "for o in fails:",
                        "    print(f'  FAIL {o.drill_id} ({o.category}): {o.reason}', flush=True)",
                        (
                            "payload = {'passed': res.passed, 'total': res.total, "
                            "'pass_rate': res.pass_rate, "
                            "'by_category': {k: list(v) for k, v in res.by_category.items()}, "
                            "'outcomes': [asdict(o) for o in res.outcomes]}"
                        ),
                        (
                            f"Path({str(micro_json)!r}).write_text("
                            "json.dumps(payload, indent=2) + '\\n', encoding='utf-8')"
                        ),
                    ]
                )
                _run([sys.executable, "-c", probe_code], cwd=WORKDIR)
                if micro_json.is_file():
                    micro_data = json.loads(micro_json.read_text(encoding="utf-8"))
                    api.upload_file(
                        path_or_fileobj=str(micro_json),
                        path_in_repo=f"{eval_prefix}/{micro_json.name}",
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Upload {micro_json.name}",
                    )
            if gate_data is not None:
                gate_summaries.append((tag, gate_data, micro_data))

        if gate_summaries:
            print("\n=== Phase B2 Exit Gate Consolidated Summary ===", flush=True)
            for tag, gd, md in gate_summaries:
                audit = dict(gd.get("audit") or {})
                tac = dict(gd.get("tactical") or {})
                paired = gd.get("paired")
                paired_s = ""
                if isinstance(paired, dict):
                    paired_s = (
                        f" | delta={paired.get('delta_score'):+.4f} "
                        f"ci=[{paired.get('ci_low'):+.4f},{paired.get('ci_high'):+.4f}] "
                        f"p={paired.get('mcnemar_p'):.4g}"
                    )
                micro_s = (
                    f" | micro={md.get('passed')}/{md.get('total')}"
                    if isinstance(md, dict)
                    else ""
                )
                print(
                    f"  [{tag:11s}] games={gd.get('n_games')} score={gd.get('score_rate'):.4f} "
                    f"win={gd.get('win_rate'):.4f} cd={gd.get('avg_crown_diff'):+.3f} "
                    f"w10={audit.get('wait10_clean_rate'):.4f} "
                    f"opp_cpg={audit.get('opp_mean_cpg'):.2f} "
                    f"ppm={audit.get('cand_mean_ppm'):.2f} faults={audit.get('total_faults')} "
                    f"hi_can={tac.get('high_anti_eq_cannon_rate')} "
                    f"ot_eq_fin={tac.get('ot_lethal_eq_finish_rate')}{paired_s}{micro_s}",
                    flush=True,
                )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
