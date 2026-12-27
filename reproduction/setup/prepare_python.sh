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
torch_source=${NDR_TORCH_WHEEL:-$wheel}
if [[ -n ${NDR_TORCH_WHEEL:-} ]]; then
    wheel_name="torch-1.7.0+$channel-cp37-cp37m-linux_x86_64.whl"
    expected=$(awk -v name="$wheel_name" '$2 == name {print $1}' reproduction/setup/torch-wheels.sha256)
    digest=$(sha256sum -- "$NDR_TORCH_WHEEL")
    if [[ -z $expected || ${digest%% *} != "$expected" ]]; then
        echo "NDR_TORCH_WHEEL must match the pinned $wheel_name checksum" >&2
        exit 2
    fi
fi

uv python install 3.7.9
uv venv --python 3.7.9 "$environment"
uv pip install --python "$environment/bin/python" -r reproduction/setup/requirements.txt "torch @ $torch_source"
uv pip install --python "$environment/bin/python" --no-deps --editable .
uv pip check --python "$environment/bin/python"
