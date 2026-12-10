#!/bin/bash
# Headless LIKO demo: for each dataset name, play /dataset/<name>.bag at 1x into liko_se, record /Odometry,
# and evaluate it with evo against the VICON ground truth in the same bag.
# PASS per bag: APE RMSE < APE_MAX and /Odometry poses >= 90% of the LiDAR scans.
# Env: ROS_PORT (default 11311), APE_MAX (PASS threshold on APE RMSE in m, default 0.10),
#      RETRIES (restarts when liko_se dies with heap corruption, a known nondeterministic upstream crash; default 3),
#      LAUNCH (launch file [+ args], unquoted; default: headless launch in docker/), OUT (default /output).
set -u
NAMES=${*:-square_walk}
PORT=${ROS_PORT:-11311}
APE_MAX=${APE_MAX:-0.10}
OUT=${OUT:-/output}
HERE=$(cd "$(dirname "$0")" && pwd)
LAUNCH=${LAUNCH:-$HERE/liko_headless.launch}
mkdir -p "$OUT"
export ROS_MASTER_URI=http://localhost:$PORT ROS_HOSTNAME=localhost ROS_LOG_DIR=$OUT/ros_log
roscore -p "$PORT" > "$OUT/roscore.log" 2>&1 &
CORE=$!
until rostopic list > /dev/null 2>&1; do sleep 0.5; done
FAIL=0
CRASHES=0
RETRIES=${RETRIES:-3}
SUMMARY=""
for N in $NAMES; do
  BAG=/dataset/$N.bag
  if [ ! -f "$BAG" ]; then echo "[demo] missing $BAG (docker/fetch_data.sh <data> $N)"; FAIL=1; continue; fi
  echo "[demo] === $N ==="
  SCANS=$(python3 -c "import rosbag,sys; print(rosbag.Bag(sys.argv[1]).get_message_count('/velodyne_points'))" "$BAG")
  for TRY in $(seq "$RETRIES"); do
    rosparam delete /laserMapping > /dev/null 2>&1
    roslaunch $LAUNCH > "$OUT/${N}_liko.log" 2>&1 &
    LP=$!
    for i in $(seq 120); do rosnode list 2>/dev/null | grep -q laserMapping && break; kill -0 $LP 2>/dev/null || break; sleep 0.5; done
    rosbag record -O "$OUT/${N}_liko.bag" /Odometry __name:=rec > /dev/null 2>&1 &
    RP=$!
    sleep 2
    T0=$(date +%s)
    rosbag play -q "$BAG" > /dev/null &
    PP=$!
    # roslaunch exits as soon as liko_se dies: abort the playback early in that case
    while kill -0 $PP 2>/dev/null; do kill -0 $LP 2>/dev/null || kill $PP 2>/dev/null; sleep 1; done
    wait $PP
    echo "[demo] played $N ($SCANS scans) for $(( $(date +%s) - T0 )) s"
    sleep 3
    ALIVE=0; kill -0 $LP 2>/dev/null && rosnode ping -c 1 /laserMapping > /dev/null 2>&1 && ALIVE=1
    rosnode kill /rec > /dev/null 2>&1; wait $RP
    kill -INT $LP 2>/dev/null; wait $LP
    if [ $ALIVE = 1 ]; then break; fi
    echo "[demo] attempt $TRY: liko_se died during the run:"; grep -m3 -E "malloc|corrupted|free\(\)|has died|terminate" "$OUT/${N}_liko.log"
    CRASHES=$((CRASHES + 1))
  done
  cd "$OUT"
  python3 "$HERE/bag_to_tum.py" "$BAG" "${N}_liko.bag" "${N}_gt.tum" "${N}_liko.tum"
  rm -f "${N}_ape.zip" "${N}_rpe.zip"
  evo_ape tum "${N}_gt.tum" "${N}_liko.tum" -a --t_max_diff 0.01 --save_results "${N}_ape.zip" | tee "${N}_ape.txt"
  evo_rpe tum "${N}_gt.tum" "${N}_liko.tum" -a --t_max_diff 0.01 --delta 1 --delta_unit m --save_results "${N}_rpe.zip" | tee "${N}_rpe.txt"
  APE=$(awk '$1=="rmse"{print $2}' "${N}_ape.txt")
  RPE=$(awk '$1=="rmse"{print $2}' "${N}_rpe.txt")
  NP=$(wc -l < "${N}_liko.tum")
  OK=$(python3 -c "print(1 if '$APE' and float('$APE') < $APE_MAX and $NP >= 0.9 * $SCANS else 0)")
  [ "$OK" = 1 ] || FAIL=1
  SUMMARY+="[demo] $N: poses=$NP/$SCANS attempts=$TRY APE_rmse=${APE} m RPE_rmse(1 m)=${RPE} m $([ "$OK" = 1 ] && echo ok || echo FAIL)"$'\n'
  cd - > /dev/null
done
kill $CORE; wait $CORE 2>/dev/null
printf "%s" "$SUMMARY"
echo "[demo] liko_se crashes (restarted): $CRASHES"
if [ $FAIL = 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
