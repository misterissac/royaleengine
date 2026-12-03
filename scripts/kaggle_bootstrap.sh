#!/usr/bin/env bash
set -euo pipefail

# One-command Phase 0 bootstrap & verification for Kaggle Notebooks (4 vCPUs, T4/P100 GPU)
# Usage:
#   REPO_URL="https://github.com/<you>/royaleengine.git" bash kaggle_bootstrap.sh
# Optional cloud checkpoint smoke test env vars:
#   HF_TOKEN + HF_REPO_ID   (Hugging Face private model repo)
#   or R2_ENDPOINT_URL + R2_ACCESS_KEY_ID + R2_SECRET_ACCESS_KEY + R2_BUCKET

WORKDIR="${WORKDIR:-/kaggle/working/royaleengine}"
CRFORGE_CACHE="${CRFORGE_CACHE:-$HOME/.crforge}"
DATA_VERSION="17.456.261206"

echo "=== [1/6] Checking system tools & JDK 21 ==="
if ! java -version 2>&1 | grep -q 'version "21\.'; then
  echo "Installing OpenJDK 21..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq openjdk-21-jdk-headless git
fi
export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"
echo "JAVA_HOME=$JAVA_HOME"

echo "=== [2/6] Preparing RoyaleEngine workspace ==="
if [ ! -d "$WORKDIR/.git" ]; then
  if [ -n "${REPO_URL:-}" ]; then
    git clone "$REPO_URL" "$WORKDIR"
  elif [ -d "/kaggle/input/royaleengine" ]; then
    cp -r /kaggle/input/royaleengine "$WORKDIR"
  else
    mkdir -p "$WORKDIR"
  fi
fi
cd "$WORKDIR"

echo "=== [3/6] Cloning & building crforge + game tables ($DATA_VERSION) ==="
if [ ! -d third_party/crforge/.git ]; then
  git clone --depth 1 https://github.com/voonhous/crforge.git third_party/crforge
fi
(
  cd third_party/crforge
  ./gradlew :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn -Dorg.gradle.jvmargs=-Xmx2g
  ./gradlew --stop
)

echo "=== [4/6] Installing Python dependencies ==="
python3 -m pip install -q --upgrade pip
python3 -m pip install -q -e third_party/crforge/python -e ".[dev,fl]"

echo "=== [5/6] Running Phase 0 crforge benchmark on Kaggle CPUs ==="
python3 scripts/bench_phase0.py \
  --install "$WORKDIR/third_party/crforge/env/build/install/env" \
  --tables "$CRFORGE_CACHE/tables/$DATA_VERSION" \
  --threads "$(nproc)" \
  --out "$WORKDIR/docs/phase0_bench_kaggle.json"

echo "=== [6/6] Running checkpoint sync smoke test ==="
if [ -n "${HF_TOKEN:-}" ] && [ -n "${HF_REPO_ID:-}" ]; then
  python3 -m infra.checkpoint_sync smoke-test --backend hf --hf-repo "$HF_REPO_ID"
elif [ -n "${R2_BUCKET:-}" ] && [ -n "${R2_ENDPOINT_URL:-}" ]; then
  python3 -m infra.checkpoint_sync smoke-test --backend r2 --r2-bucket "$R2_BUCKET"
else
  python3 -m infra.checkpoint_sync smoke-test --backend local
fi

echo "Kaggle Phase 0 bootstrap & verification complete!"
