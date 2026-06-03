#!/bin/bash

set -e

# ==========================================================
# Setup official / widely used baseline repositories
# for traffic forecasting comparison experiments.
#
# Root project:
#   /home/zhangqun/PDFormer
#
# Output directory:
#   /home/zhangqun/PDFormer/baseline_official
# ==========================================================

ROOT="/home/zhangqun/PDFormer"
BASELINE_DIR="${ROOT}/baseline_official"

mkdir -p "${BASELINE_DIR}"

echo "=========================================================="
echo "Project root: ${ROOT}"
echo "Baseline directory: ${BASELINE_DIR}"
echo "=========================================================="

cd "${BASELINE_DIR}"

# ----------------------------------------------------------
# Function: clone repo if not exists
# ----------------------------------------------------------
clone_if_not_exists () {
    local repo_url=$1
    local target_dir=$2

    echo ""
    echo "----------------------------------------------------------"
    echo "Checking ${target_dir}"
    echo "----------------------------------------------------------"

    if [ -d "${target_dir}/.git" ]; then
        echo "[SKIP] ${target_dir} already exists as a git repository."
    elif [ -d "${target_dir}" ]; then
        echo "[WARN] ${target_dir} exists but is not a git repository."
        echo "       Please check it manually."
    else
        echo "[CLONE] ${repo_url} -> ${target_dir}"
        git clone "${repo_url}" "${target_dir}"
    fi
}

echo ""
echo "=========================================================="
echo "Cloning official / commonly used repositories"
echo "=========================================================="

# 1. DCRNN
clone_if_not_exists "https://github.com/liyaguang/DCRNN.git" "DCRNN"

# 2. STGCN, original IJCAI-18 implementation
clone_if_not_exists "https://github.com/VeritasYin/STGCN_IJCAI-18.git" "STGCN_IJCAI-18"

# 3. Graph WaveNet, original PyTorch implementation
clone_if_not_exists "https://github.com/nnzhan/Graph-WaveNet.git" "Graph-WaveNet"

# 4. AGCRN
clone_if_not_exists "https://github.com/LeiBAI/AGCRN.git" "AGCRN"

# 5. MTGNN
clone_if_not_exists "https://github.com/nnzhan/MTGNN.git" "MTGNN"

# 6. STID
clone_if_not_exists "https://github.com/GestaltCogTeam/STID.git" "STID"

# 7. STAEformer, optional
# You already have:
#   /home/zhangqun/PDFormer/baseline/STAEformer
# So we do not force clone it here.
# If you want to download another clean official copy, uncomment below.
#
# clone_if_not_exists "https://github.com/XDZhelheim/STAEformer.git" "STAEformer"

echo ""
echo "=========================================================="
echo "Repository setup finished."
echo "=========================================================="

echo ""
echo "Current baseline_official structure:"
find "${BASELINE_DIR}" -maxdepth 2 -type d | sort

echo ""
echo "Useful files preview:"
find "${BASELINE_DIR}" -maxdepth 3 -type f | grep -Ei "README|readme|train|main|run|config|yaml|yml|json|requirements" | head -200 || true

echo ""
echo "=========================================================="
echo "Next step:"
echo "Please run:"
echo ""
echo "  find baseline_official -maxdepth 3 -type f | grep -Ei \"README|readme|train|main|run|config|yaml|yml|json|requirements\" | head -200"
echo ""
echo "Then send the output to ChatGPT."
echo "=========================================================="
