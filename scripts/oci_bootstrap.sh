#!/usr/bin/env bash
set -euo pipefail

# One-command Phase 0 bootstrap for Oracle Cloud Always Free ARM64 (4 Ampere A1 OCPUs, 24 GB RAM, Ubuntu 22.04/24.04)
# Usage:
#   REPO_URL="https://github.com/<you>/royaleengine.git" bash oci_bootstrap.sh

WORKDIR="${WORKDIR:-$HOME/royaleengine}"
CRFORGE_CACHE="${CRFORGE_CACHE:-$HOME/.crforge}"
DATA_VERSION="17.456.261206"

echo "=== [1/5] Installing OpenJDK 21, Python 3.12, and build utilities (Ubuntu ARM64) ==="
sudo apt-get update -qq
sudo apt-get install -y -qq openjdk-21-jdk-headless git curl build-essential software-properties-common

if ! command -v python3.12 >/dev/null 2>&1; then
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12 python3.12-venv python3.12-dev
fi

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-arm64}"
echo "JAVA_HOME=$JAVA_HOME"

echo "=== [2/5] Preparing RoyaleEngine repository ==="
if [ ! -d "$WORKDIR/.git" ]; then
  if [ -n "${REPO_URL:-}" ]; then
    git clone "$REPO_URL" "$WORKDIR"
  else
    echo "Set REPO_URL to clone RoyaleEngine into $WORKDIR (or run inside existing repo)." >&2
    exit 1
  fi
fi
cd "$WORKDIR"

echo "=== [3/5] Cloning & building crforge + game tables ($DATA_VERSION) ==="
if [ ! -d third_party/crforge/.git ]; then
  git clone --depth 1 https://github.com/voonhous/crforge.git third_party/crforge
fi
(
  cd third_party/crforge
  ./gradlew :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn -Dorg.gradle.jvmargs=-Xmx4g
  ./gradlew --stop
)

echo "=== [4/5] Creating Python 3.12 venv and installing RoyaleEngine + crforge-env ==="
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e third_party/crforge/python -e ".[dev,fl]"

echo "=== [5/5] Verifying parity tests and OCI ARM throughput ==="
.venv/bin/pytest tests/test_phase0_crforge_parity.py tests/test_crforge_snapshot.py tests/test_checkpoint_sync.py -v
.venv/bin/python scripts/bench_phase0.py \
  --install "$WORKDIR/third_party/crforge/env/build/install/env" \
  --tables "$CRFORGE_CACHE/tables/$DATA_VERSION" \
  --threads "$(nproc)" \
  --out "$WORKDIR/docs/phase0_bench_oci_arm.json"

echo "OCI Always Free ARM Phase 0 bootstrap complete!"
