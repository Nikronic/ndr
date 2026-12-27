#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/ndr-uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/tmp/ndr-uv-python}

variant=${1:-cpu}
case "$variant" in
    cpu) channel=cpu ;;
    cuda) channel=cu110 ;;
    *) echo "Expected cpu or cuda" >&2; exit 2 ;;
esac
environment=${NDR_VENV:-/tmp/ndr-paper-$variant}
wheel="https://download.pytorch.org/whl/$channel/torch-1.7.0%2B$channel-cp37-cp37m-linux_x86_64.whl"

uv python install 3.7.9
uv venv --python 3.7.9 "$environment"
uv pip install --python "$environment/bin/python" -r reproduction/setup/requirements.txt "torch @ $wheel"
uv pip check --python "$environment/bin/python"
