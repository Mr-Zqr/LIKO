---
venue: ICRA
year: 2024
repo: Mr-Zqr__LIKO
url: https://github.com/Mr-Zqr/LIKO
commit: 7f250ec
paper: "LIKO: LiDAR, Inertial, and Kinematic Odometry for Bipedal Robots"
languages: C++
ros: ROS 1 Noetic
upstream_docker: "none upstream; one-click copy ICRA-2024/Mr-Zqr_LIKO has a prebuilt image whose :latest tag no longer pulls (manifest unknown)"
replication_files: Dockerfile, docker/run_demo.sh, docker/liko_headless.launch, docker/bag_to_tum.py, docker/fetch_data.sh, docker/entrypoint.sh
base_image: osrf/ros:noetic-desktop-full-focal
gpu_required: "no"
data: downloaded 5 LIKO rosbags with VICON ground truth from Google Drive (square_walk 0.8 GB, all 5 4.4 GB)
demo: "headless liko_se on the authors' rosbags played at 1x, /Odometry recorded and scored with evo APE/RPE against the VICON ground truth"
run_command: docker build -t osrr/mr-zqr__liko:demo . && docker/fetch_data.sh <data> all && docker run --rm --cpus=3 -v <data>:/dataset -v <out>:/output osrr/mr-zqr__liko:demo /catkin_ws/src/LIKO/docker/run_demo.sh square_walk forward_backward square_walk_long walk_in_place up_slope
result: success
result_detail: "all 5 published datasets: APE RMSE 0.012-0.034 m vs paper 0.009-0.025 m (square_walk 0.025 vs 0.0198 m); [demo] RESULT: PASS; one-click :latest image no longer pulls, older digest works"
fixes: "add Livox-SDK + livox_ros_driver; build message targets before catkin_make -j3 (missing add_dependencies race); create Log/ and PCD/ under the source dir; headless launch without RViz/PCD save; pin evo 1.26.1 + numpy>=1.20 + packaging for Python 3.8; restart liko_se when it aborts (heap-buffer-overflow in Preprocess::give_feature)"
image_size: 5.19 GB
build_minutes: 6
work_minutes: 120
date: "2026-12-09"
---

## Summary

LIKO is a FAST-LIO2-based iterated EKF that fuses Velodyne VLP-16 LiDAR, IMU and leg kinematics for the BHR-B3 biped. The repo is a single catkin package. There is no Dockerfile and no evaluation script. The README links a Google Drive folder with 5 rosbags that carry VICON ground truth.

I did both tasks from the brief:

1. **Original README workflow, in a clean Noetic container.** It builds after small fixes (livox driver + SDK, a parallel-build race, missing `Log/` and `PCD/` directories). LIKO ran on all 5 datasets. The APE RMSE (evo, SE(3)-aligned, against VICON) is in the same range as Table II of the paper: 0.012-0.034 m here vs 0.009-0.025 m in the paper. On walk_in_place it is better than the paper, on the other four it is 1.2-1.4x higher.
2. **One-click copy (ICRA-2024/Mr-Zqr_LIKO).** The dataset still downloads with the RUNME.sh curl line (792 MB). `RUNME.sh` is not executable in git, so `./RUNME.sh` fails with "Permission denied" and has to be run as `bash RUNME.sh`. The prerequisite checks pass on this host. `docker compose up` then fails: `ghcr.io/icra-2024/mr-zqr_liko:latest` returns **manifest unknown**. The tag points to an image index whose amd64 manifest has been deleted from the package. An older untagged build from 2024-11-20 can still be pulled by digest. Run headless (no RViz, no GPU), it produces the expected trajectory: APE 0.024 m on square_walk. It also shows the same upstream crash described below. The Melodic `Dockerfile` of the one-click repo still builds.

I also found an upstream memory bug. With the shipped Velodyne config (`feature_extract_enable=1`), `Preprocess::give_feature` writes past a vector (AddressSanitizer: heap-buffer-overflow at `src/preprocess.cpp:505`). `liko_se` then aborts at random with glibc heap-corruption messages. This happened in 3 of 13 bag runs, in both the prebuilt image and my own build. The demo script detects the crash and replays the bag. In the final 5-bag run no crash happened.

## Repository

- `src/laserMapping.cpp` contains the node `liko_se`: the IEKF with LiDAR point-to-plane and kinematic updates, the ikd-Tree map and the publishers. `src/IMU_Processing.hpp`, `src/preprocess.*` and `include/IKFoM_toolkit` come from FAST-LIO2. `include/ikd-Tree` is a git submodule.
- Inputs: `/velodyne_points`, `/bhr_b3/imu`, `/bhr_b3/foot_state` (foot position and velocity in the IMU frame), and `/bhr_b3/{l,r}_foot_force`. Outputs: `/Odometry` (10 Hz, LiDAR time stamps), `/path`, and `/liko`. `/liko` is the 1 kHz state, but it is stamped with wall time and sets `orientation.w = geoQuat.x`, so it is not usable for evaluation. Ground truth is `/vicon/bhr_b3`. The Drive `readme.md` gives the IMU-to-marker offset [0.047, 0.018, 0.484].
- `launch/mapping_velodyne.launch` always loads `velodyne.yaml`, which has `pcd_save_en: true`. The node writes `Log/` and `PCD/` under the compile-time source dir. Neither directory exists in the repo (both are git-ignored).
- Paper (arXiv 2404.18047), Table II: APE/RPE RMSE computed with evo. LIKO APE: forward_backward 0.0091, square_walk 0.0198, square_walk_long 0.0180, walk_in_place 0.0215, up_slope 0.0245 m. All 5 datasets are on Drive.

## Steps

1. **README workflow (clean container).** README: ROS >= Melodic, default PCL/Eigen, livox_ros_driver, `git submodule update --init`, `catkin_make`. I used `osrf/ros:noetic-desktop-full-focal`.
   - The livox_ros_driver section of the README needs Livox-SDK. I built and installed it from GitHub, then cloned livox_ros_driver into the workspace. Both still build with gcc 9.
   - The first `catkin_make -j3` happened to work. The rebuild failed with `fatal error: liko/Pose6D.h: No such file or directory` and `livox_ros_driver/CustomMsg.h: No such file`. CMakeLists.txt has no `add_dependencies` on the generated messages, so parallel builds race. Fix: build `liko_generate_messages_cpp livox_ros_driver_generate_messages_cpp` first, then `catkin_make -j3`.
   - I create `Log/` and `PCD/` under the source dir. Without `PCD/`, shutdown ends in `terminate called after throwing an instance of 'pcl::IOException' ... writeBinary Error during open!` (I saw this in the prebuilt image).
   - The README gives no playback or evaluation instructions. I added `docker/run_demo.sh`: roscore, then `liko_se` through `docker/liko_headless.launch` (the same params as mapping_velodyne.launch, but no RViz and no PCD map accumulation), `rosbag play` at 1x, and `rosbag record /Odometry`. `docker/bag_to_tum.py` moves the estimate to the VICON marker. Then `evo_ape`/`evo_rpe` run with `-a --t_max_diff 0.01`, and RPE uses a delta of 1 m.
   - evo: `evo==1.26.1` on Python 3.8 needed `packaging` and numpy >= 1.20 (it failed with `ModuleNotFoundError: No module named 'packaging'` and a SciPy/NumPy version warning).
   - Crashes: in early runs `liko_se` died with `corrupted double-linked list`, `malloc(): mismatching next->prev_size (unsorted)` or `free(): invalid next size (fast)`. This happened at startup (square_walk_long: 4 poses) or after about 17 s (square_walk: 169 poses). At first my demo still printed "ok" because of the few-pose APE. I added a coverage check (at least 90% of scans must produce a pose) and a restart: roslaunch exits when the node dies, the playback is aborted and the bag replays (`RETRIES=3`).
   - AddressSanitizer build (wrapper compiler `g++ -fsanitize=address`): `heap-buffer-overflow ... WRITE of size 4 in Preprocess::give_feature preprocess.cpp:505`, past the `types` vector resized at preprocess.cpp:382. This is FAST-LIO's feature-extraction path. FAST-LIO itself sets `feature_extract_enable=0` for Velodyne, but LIKO's launch sets 1. I kept the authors' setting.
2. **One-click workflow (ICRA-2024/Mr-Zqr_LIKO @ ef0cd5b, 2025-04-03).**
   - `./RUNME.sh` gives `Permission denied`, because the git mode is 100644 while the paper says to run `./RUNME.sh`. With `bash RUNME.sh`, the curl, docker and `nvidia-container-toolkit` checks pass (toolkit 1.20.2 is installed here). The paper's Listing 1 also has a 6 GB disk-space check, but the current RUNME.sh has none. The dataset curl (`drive.usercontent.google.com/download?id={$FILEID}&confirm`; the braces are harmless curl globbing) still downloads the 792 MB square_walk.bag in 1m44s.
   - `docker compose up`: `Image ghcr.io/icra-2024/mr-zqr_liko:latest Pulling ... manifest unknown`. Through the registry API, the tag resolves to OCI index sha256:2c15080d (pushed 2025-04-03 by the build.yaml Action). Its amd64 manifest sha256:8434c3c5 returns 404 and is missing from the package's 14 versions, so it was probably deleted as an "untagged" version. The Actions run history is empty. No container started.
   - Following the brief, I did not run the compose file itself: it requires `runtime: nvidia`, X11 (`DISPLAY=:0`) and a hard-coded `/tmp/.docker.xauth.rztmz1sw` mount. Instead I pulled the surviving platform manifest `@sha256:51668d37...` (2024-11-20, 3.7 GB, Noetic, docker-ros layout `/docker-ros/ws/install`). I ran it with `--cpus=3`, no GPU and no RViz, using the upstream `mapping_velodyne.launch rviz:=false` through my run_demo.sh. In run 1 the node aborted at startup with `corrupted double-linked list`. Run 2 went through to the end: 1314 poses, APE RMSE 0.0236 m, RPE (1 m) 0.031 m (evo in my image). At shutdown it hit the pcl::IOException above, because `ROOT_DIR=/docker-ros/ws/src/target/` does not exist (`~~~~/docker-ros/ws/src/target/ doesn't exist`).
   - The Dockerfile of the one-click repo (paper Listing 3, `osrf/ros:melodic-desktop-full`, clones from GitHub at build time) still builds today: `Built target liko_se`, 3.1 GB. I used the legacy builder limited to 3 CPUs, because its `catkin_make` runs `make -j16`. It worked there without the race, by luck. I did not run that image (it has no evaluation tools) and removed it afterwards.

## Result

Final run, all 5 bags, my image, `--cpus=3`, real-time playback (12 min):

```
[demo] square_walk: poses=1314/1317 attempts=1 APE_rmse=0.025492 m RPE_rmse(1 m)=0.031373 m ok
[demo] forward_backward: poses=848/851 attempts=1 APE_rmse=0.011762 m RPE_rmse(1 m)=0.012422 m ok
[demo] square_walk_long: poses=1688/1733 attempts=1 APE_rmse=0.021285 m RPE_rmse(1 m)=0.020928 m ok
[demo] walk_in_place: poses=1978/1981 attempts=1 APE_rmse=0.013436 m RPE_rmse(1 m)=0.010778 m ok
[demo] up_slope: poses=1184/1188 attempts=1 APE_rmse=0.034412 m RPE_rmse(1 m)=0.048308 m ok
[demo] liko_se crashes (restarted): 0
[demo] RESULT: PASS
```

| dataset | paper APE (m) | this run APE (m) | earlier runs |
|---|---|---|---|
| forward_backward | 0.0091 | 0.0118 | 0.0115 |
| square_walk | 0.0198 | 0.0255 | 0.0236 (prebuilt one-click image) |
| square_walk_long | 0.0180 | 0.0213 | crashed after 4 poses |
| walk_in_place | 0.0215 | 0.0134 | 0.0136 |
| up_slope | 0.0245 | 0.0344 | 0.0302 |

The results have the same magnitude and ordering as Table II. All runs stay at the 1-3 cm level and beat the paper's LIO-SAM/LINS figures on up_slope (1.7 m). The paper's RPE "(%)" values (0.0006-0.0021) cannot be compared directly, because the evo delta and units are not stated. Here the translational RPE per 1 m is 1-5 cm (1-5%).

## How to reproduce

```
git clone --recursive -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Mr-Zqr__LIKO.git
cd Mr-Zqr__LIKO        # if not cloned --recursive: git submodule update --init (include/ikd-Tree)
docker build --progress=plain -t osrr/mr-zqr__liko:demo .
docker/fetch_data.sh <data> all          # or: square_walk (792 MB)
docker run --rm --cpus=3 -v <data>:/dataset -v <out>:/output osrr/mr-zqr__liko:demo      # square_walk only
docker run --rm --cpus=3 -v <data>:/dataset -v <out>:/output osrr/mr-zqr__liko:demo \
    /catkin_ws/src/LIKO/docker/run_demo.sh square_walk forward_backward square_walk_long walk_in_place up_slope
```

`<out>` gets `<bag>_liko.bag`, the TUM files, and the evo `.txt`/`.zip` results. The one-click check: `git clone https://github.com/ICRA-2024/Mr-Zqr_LIKO.git && cd Mr-Zqr_LIKO && bash RUNME.sh` (currently fails at the image pull). The older image is `ghcr.io/icra-2024/mr-zqr_liko@sha256:51668d37762ad2cfb09e100c3a4e55fc2c03d2f0f2c5779d2db0a4b705bce35b`.

## Limitations / notes

- I evaluated `/Odometry` (10 Hz, after each LiDAR update). The paper's 1 kHz output `/liko` is stamped with `ros::Time::now()` and has an orientation bug, so it cannot be evaluated against VICON without timestamp remapping. I did not reproduce the velocity comparison with InEKF (Fig. 4), the ablation (Fig. 3) or the contact-position plot (Fig. 5).
- The paper does not give its evo options (alignment, marker offset). I used SE(3) Umeyama alignment and the marker offset from the Drive readme. Results vary by about 10% between runs because of real-time playback under CPU limits.
- The heap-buffer-overflow is an upstream bug (FAST-LIO feature extraction enabled for Velodyne). The retry in run_demo.sh only works around it. Setting `feature_extract_enable=0` would probably avoid it, but I did not test that, to stay faithful to the authors' config.
- The Drive download link still works today without a cookie or confirm page. If Google adds a virus-scan or quota page, fetch_data.sh detects the non-rosbag file and stops.

## Comparison with One-Click Reproducibility (case study)

- **Still the same:** The original README workflow still requires the same 7 manual steps, and it still has no playback or evaluation instructions. The Drive dataset (same file ID) and the RUNME.sh curl download still work. The prerequisite checks work, and the Melodic Dockerfile of Listing 3 still builds from GitHub sources, including livox_ros_driver, which fetches Livox-SDK itself. The upstream repo has had no commits since 2024-08-06, so the source has not rotted.
- **Changed / new problems:** (1) The core promise, "no need to build, only download", is broken. The `:latest` tag on GHCR points to an image index whose amd64 manifest is gone (`manifest unknown`). The Action history is empty, and nothing re-triggers a rebuild. An older untagged digest still works but is not discoverable from the repo. (2) `RUNME.sh` is not executable in git, so `./RUNME.sh`, as printed in the paper, fails. (3) The current RUNME.sh no longer has the disk-space check from Listing 1. (4) RUNME.sh and compose.yaml require the NVIDIA toolkit, `runtime: nvidia` and X11 (with a hard-coded xauth file name), although LIKO needs no GPU, and there is no headless option. (5) The `build.yaml` Action builds a Noetic image (docker-ros), while the paper's Dockerfile uses Melodic. The prebuilt image has `ROOT_DIR` pointing to a non-existent dir, so it crashes on exit when saving the PCD. (6) Both the prebuilt and the source builds show a nondeterministic heap-corruption crash (upstream bug in `Preprocess::give_feature`), so a single "one click" sometimes produces an aborted run. (7) The source build has a parallel-build race (missing `add_dependencies`).
- **Does the one-click workflow still work today?** No, not as published: `RUNME.sh` downloads the data and then `docker compose up` fails at the image pull. It works again if you pull the older image by digest, or build the repo's Dockerfile locally, and run headless. That run gives the expected trajectory (square_walk APE 0.024 m vs 0.0198 m in the paper).
