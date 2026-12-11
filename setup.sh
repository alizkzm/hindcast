#!/usr/bin/env bash
# Create .venv with Python 3.11 and every package (no conda, no root).
set -euo pipefail
cd "$(dirname "$0")"
if ! python3 -m uv --version >/dev/null 2>&1; then
  if python3 -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)'; then
    python3 -m pip install -q uv
  else
    python3 -m pip install -q --user uv
  fi
fi
UV="python3 -m uv"
rm -rf .venv
$UV venv --python 3.11 .venv
if [ -n "${TORCH_INDEX:-}" ]; then
  $UV pip install --python .venv/bin/python torch --index-url "$TORCH_INDEX"
fi
$UV pip install --python .venv/bin/python -r requirements.txt
$UV pip install --python .venv/bin/python --no-deps uni2ts momentfm
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| GPUs visible:', torch.cuda.device_count())"
echo "done. Next:  python run.py smoke   (run.py uses .venv by itself)"
