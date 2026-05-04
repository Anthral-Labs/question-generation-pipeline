#!/usr/bin/env bash
# Smoke 5 question-generation runs over the GDELT corpus, varied seed topics
# and date windows. Run on VM1 (where /data/cleaned + /mnt/data2 live).
set -euo pipefail
set -x

source ~/.skyrl_env 2>/dev/null || true
set -a; source /data/.env 2>/dev/null; set +a
export PATH=/home/ubuntu/.local/bin:$PATH

OUT=/home/ubuntu/vllm-work/q3_smoke.jsonl
LOG_DIR=/home/ubuntu/vllm-work/logs
mkdir -p "$LOG_DIR"

# Wipe + regenerate fresh
> "$OUT"

# 5 seed prompts: varied topics, all from the early window so we have post-resolution
# coverage in the corpus to derive ground truth where possible.
declare -a SEEDS=(
  "Ukraine-Russia conflict|2025-08-15|2025-09-15"
  "South Asian politics|2025-08-15|2025-09-15"
  "Middle East security|2025-09-01|2025-10-01"
  "European elections|2025-08-15|2025-09-30"
  "African political crises|2025-09-01|2025-10-01"
)

for spec in "${SEEDS[@]}"; do
  IFS='|' read -r TOPIC DMIN DMAX <<< "$spec"
  LOG="$LOG_DIR/q3_$(echo "$TOPIC" | tr ' /' '__').log"
  echo "[seed] topic=$TOPIC date_window=[$DMIN, $DMAX) -> $LOG"
  uv run --no-project \
    --with openai --with faiss-cpu --with 'numpy<2' --with scipy --with scikit-learn --with pydantic \
    python /home/ubuntu/vllm-work/agent_gen_react.py \
      --seed-topic "$TOPIC" \
      --seed-date-min "$DMIN" \
      --seed-date-max "$DMAX" \
      --output "$OUT" \
      --model gpt-5 \
      --reasoning-effort medium \
      2>&1 | tee "$LOG"
done

echo "Done. Output at $OUT"
echo "Generated questions:"
python3 -c "
import json
for line in open('$OUT'):
    r = json.loads(line)
    q = r.get('question') or {}
    print(f\"  {r['qid']:>20} | {r['terminated_reason']:>10} | turns={r['num_turns']:>2} | {(q.get('question_title') or '(none)')[:100]}\")
"
