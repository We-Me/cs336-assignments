#!/usr/bin/env bash
# 顺序执行 batch_lr_scan 下的全部网格脚本（5 lr × 4 batch = 20 个 run）
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/batch_lr_scan"

pass=0
fail=0
failed=()

# batch 升序执行：先跑小 batch，最后再碰最容易 OOM 的 128
for batch in 16 32 64 128; do
  for script in train_lm_batch_${batch}_lr_*.sh; do
    echo "===== $(date '+%F %T') START $script ====="
    if bash "$script"; then
      echo "===== $(date '+%F %T') OK    $script ====="
      pass=$((pass + 1))
    else
      echo "!!!!! $(date '+%F %T') FAIL  $script (exit ${PIPESTATUS[0]})"
      fail=$((fail + 1))
      failed+=("$script")
    fi
  done
done

echo
echo "===== Summary: $pass succeeded, $fail failed ====="
if [ "$fail" -gt 0 ]; then
  echo "Failed runs:"
  printf '  %s\n' "${failed[@]}"
fi
