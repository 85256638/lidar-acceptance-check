#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================"
echo "  激光雷达来料精度验收工具 - 一键启动器 (Linux / macOS)"
echo "================================================================"

if [[ -x ".venv/bin/python" ]]; then
  echo "[OK] 检测到本地环境 .venv，正在启动..."
  exec ".venv/bin/python" "run.py" "$@"
fi

BASE_PY=""
for cand in python3.12 python3.11 python3.13 python3.10 python3.9 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; raise SystemExit(0 if (3,9)<=sys.version_info[:2]<=(3,14) else 1)" 2>/dev/null; then
      BASE_PY="$(command -v "$cand")"
      break
    fi
  fi
done

if [[ -z "$BASE_PY" ]] && command -v python3 >/dev/null 2>&1; then
  BASE_PY="$(command -v python3)"
fi

if [[ -z "$BASE_PY" ]]; then
  echo "[错误] 未找到 Python 3.9+，请先安装 Python 3（例如 sudo apt install python3 python3-venv python3-tk）。"
  exit 1
fi

echo "[首次初始化] 已找到 Python: $BASE_PY"
echo "[首次初始化] 正在创建独立虚拟环境 .venv..."
if "$BASE_PY" -m venv .venv; then
  exec ".venv/bin/python" "run.py" "$@"
else
  echo "[警告] 创建 .venv 失败（Ubuntu 可先执行 sudo apt install python3-venv），尝试直接启动..."
  exec "$BASE_PY" "run.py" "$@"
fi
