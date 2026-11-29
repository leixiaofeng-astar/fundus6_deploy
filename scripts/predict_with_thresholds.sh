#!/usr/bin/env bash
# Seven thresholds in one persistent upload/prediction request. TOKEN is optional.
set -euo pipefail
: "${API_BASE:=http://127.0.0.1:5050}"
image_path="${1:-samples/FOJ-1000_L.jpg}"
headers=()
if [[ -n "${TOKEN:-}" ]]; then headers=(-H "Authorization: Bearer $TOKEN"); fi
curl --fail-with-body -sS --max-time 120 "${API_BASE%/}/api/v1/predict" \
  ${headers[@]+"${headers[@]}"} -F "file=@$image_path" \
  -F 'thresholds={"dr":0.377,"glaucoma":0.458,"amd":0.052,"myopia":0.063,"cataract":0.670,"dme":0.177}' \
  -F 'iqa_threshold=0.67'
