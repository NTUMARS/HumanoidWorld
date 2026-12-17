#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
commit="43b1d3d36ce4f669e2682bf16c5aba2f307dd4d7"
checkout="${ISAACLAB_CHECKOUT:-${repo_root}/upstream/IsaacLab}"

if [[ ! -e "$checkout/.git" ]]; then
    mkdir -p "$(dirname "$checkout")"
    git clone --filter=blob:none --no-checkout \
        https://github.com/isaac-sim/IsaacLab.git "$checkout"
fi

# Skip the network when the pinned commit is already there (an offline copy of the checkout, or a re-run).
if ! git -C "$checkout" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    git -C "$checkout" fetch --depth=1 https://github.com/isaac-sim/IsaacLab.git "$commit"
fi
git -C "$checkout" checkout --detach "$commit"
PYTHONPATH="${repo_root}/src" python3 -m humanoid_newton.runtime.source_checkout "$checkout"
