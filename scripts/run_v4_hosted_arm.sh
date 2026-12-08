#!/bin/bash
# One v4 hosted arm: Stage A, a spend check, then Stage B committed per service.
#   bash scripts/run_v4_hosted_arm.sh <model yaml under configs/> <tag> <in USD/Mtok> <out USD/Mtok> <max USD after Stage A, 0 = no limit>
# Reasoning tokens are priced as output tokens. Both stages resume, so rerunning the same
# command with the same tag continues an interrupted run without paying twice.
set -uo pipefail
REF="$1"; TAG="$2"; PIN="$3"; POUT="$4"; LIMIT="$5"
REPO=./; PY=HOME/.conda/envs/legallens/bin/python
RUN_ID="v4_${TAG}-zs_1112"; D=DATA_ROOT/experiments_v4/zero_shot/${RUN_ID}
LOG=DATA_ROOT/logs/v4_hosted; mkdir -p "$LOG"; cd "$REPO"
RES=""; [ -d "$D" ] && RES="--resume"
$PY scripts/run_stage_a.py configs/v4/v4_zeroshot.yaml "model._ref=${REF}" --arm zero_shot --run-id "${RUN_ID}" $RES >> "$LOG/${TAG}_A.log" 2>&1
echo "stage A exit=$?"
COST=$($PY - <<E
import json
u=json.load(open("$D/stage_a_report.json"))["api_usage"]
print(round((u["prompt_tokens"]*$PIN+(u["completion_tokens"]+(u.get("reasoning_tokens") or 0))*$POUT)/1e6,3))
E
)
echo "stage A list-price estimate USD: $COST"
if [ "$LIMIT" != "0" ] && $PY -c "import sys; sys.exit(0 if $COST > $LIMIT else 1)"; then
  echo "STOP: Stage A spend $COST exceeds $LIMIT, Stage B not run"; exit 3
fi
RESB=""; [ -f "$D/stage_b_progress.jsonl" ] && RESB="--resume"
$PY scripts/consolidate.py --run-dir "$D" --group-size 1 $RESB >> "$LOG/${TAG}_B.log" 2>&1
echo "stage B exit=$?"
