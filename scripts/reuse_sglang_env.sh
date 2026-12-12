#!/usr/bin/env bash
# Reuse installed packages without changing the source environment or downloading wheels.
set -euo pipefail
runtime=${1:?Usage: bash scripts/reuse_sglang_env.sh /path/to/existing/sglang/environment [target-venv]}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
target=${2:-"$repo/.venv-serving"}
"$runtime/bin/python" - <<'PY'
import importlib.util
from importlib.metadata import version
v1 = importlib.util.find_spec('sglang.srt.mem_cache.kv_cache_configurator') is not None
assert v1 or version('sglang') == '0.5.12', 'SGLang 0.5.12 or SGLang >= 1.0 (Qwen4-capable) is required'
PY
site_path=$("$runtime/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$runtime/bin/python" -m venv "$target"
local_site=$("$target/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$runtime/bin/python" -c 'import sys; print("\n".join(p for p in sys.path if p.endswith("site-packages") or "sglang" in p))' > "$local_site/reused-sglang-runtime.pth"
"$target/bin/python" -m pip install -e "$repo" --no-deps --no-build-isolation --no-index --disable-pip-version-check
if [[ -x "$runtime/bin/ninja" ]]; then
    ln -sfn "$(cd -- "$runtime" && pwd)/bin/ninja" "$target/bin/ninja"
fi
# The CUDA wheel uses lib/, while SGLang's JIT expects a toolkit with lib64/.
if [[ -x "$site_path/nvidia/cu13/bin/nvcc" ]]; then
    mkdir -p "$repo/artifacts/cuda13"
    for part in bin include nvvm; do
        ln -sfn "$site_path/nvidia/cu13/$part" "$repo/artifacts/cuda13/$part"
    done
    if [[ -L "$repo/artifacts/cuda13/lib64" ]]; then
        unlink "$repo/artifacts/cuda13/lib64"
    fi
    mkdir -p "$repo/artifacts/cuda13/lib64"
    for library in "$site_path/nvidia/cu13/lib/"*; do
        ln -sfn "$library" "$repo/artifacts/cuda13/lib64/$(basename -- "$library")"
    done
    ln -sfn libcudart.so.13 "$repo/artifacts/cuda13/lib64/libcudart.so"
    printf 'export CUDA_HOME=%q\n' "$repo/artifacts/cuda13"
fi
printf 'source %q\n' "$target/bin/activate"
