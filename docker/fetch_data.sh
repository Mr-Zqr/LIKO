#!/bin/bash
# Download the LIKO rosbags (Google Drive folder 1tK65gU_lPM_HGoSTMXppqyoMq6ejWbsH, linked from the README).
# Usage: docker/fetch_data.sh <dir> [square_walk|forward_backward|square_walk_long|walk_in_place|up_slope|all ...]
set -e
DIR=${1:?usage: fetch_data.sh <dir> [names|all]}; shift
NAMES=${*:-square_walk}
declare -A ID=(
  [forward_backward]=1MhEcg6yfR0EnkPNUGfXcF1DrsN2zIDDJ
  [square_walk]=1WIN043c4o_tXv2AdPYAQQ4RsoRk5dk3T
  [square_walk_long]=14a330w3pLz-UBh5nVEPVq6CFWDl6XrtM
  [up_slope]=1epotzJGdjiAAaDY5FK8y0HwbmB6qcrAJ
  [walk_in_place]=1ak_I9ObT9_FYwjMdcjdTd5gGzbRoaT4r
)
[ "$NAMES" = all ] && NAMES="${!ID[*]}"
mkdir -p "$DIR"
for n in $NAMES; do
  f="$DIR/$n.bag"
  if [ -s "$f" ] && head -c 13 "$f" | grep -q '#ROSBAG V2.0'; then echo "[fetch] $f present"; continue; fi
  echo "[fetch] $n -> $f"
  curl -L --fail "https://drive.usercontent.google.com/download?id=${ID[$n]}&confirm=t" -o "$f"
  head -c 13 "$f" | grep -q '#ROSBAG V2.0' || { echo "[fetch] $f is not a rosbag (Drive quota page?)"; exit 1; }
done
