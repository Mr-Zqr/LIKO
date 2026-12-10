# LIKO (LiDAR-Inertial-Kinematic Odometry, ICRA 2024) -- README workflow in a clean ROS Noetic container.
#
# Follows the upstream README literally: ROS (>= Melodic) + default PCL/Eigen, Livox-SDK + livox_ros_driver
# (section 1.3), the ikd-Tree submodule, catkin_make. Adds evo (the paper's evaluation tool) and a headless demo.
#
# Build:   docker build --progress=plain -t osrr/mr-zqr__liko:demo .
#
# Data:    the LIKO rosbags (Google Drive folder in the README, VICON ground truth included). Fetch one or all:
#          docker/fetch_data.sh <data> square_walk           # 792 MB, the dataset used by the one-click workflow
#          docker/fetch_data.sh <data> all                   # 5 bags, ~6 GB
#
# Run the headless demo (roscore + liko_se without RViz + rosbag play at 1x + rosbag record, then evo APE/RPE
# of /Odometry against /vicon/bhr_b3; prints "[demo] RESULT: PASS|FAIL"):
#          docker run --rm --cpus=3 -v <data>:/dataset -v <out>:/output osrr/mr-zqr__liko:demo
#          docker run --rm --cpus=3 -v <data>:/dataset -v <out>:/output osrr/mr-zqr__liko:demo \
#              /catkin_ws/src/LIKO/docker/run_demo.sh forward_backward up_slope   # any subset of the 5 bags
#
# With RViz (X11 host): xhost +local:docker; docker run --rm -it -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
#          -v <data>:/dataset osrr/mr-zqr__liko:demo bash -c "roslaunch liko mapping_velodyne.launch & sleep 5; rosbag play /dataset/square_walk.bag"
#
# No GPU needed.

FROM osrf/ros:noetic-desktop-full-focal

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake libpcl-dev libeigen3-dev python3-dev python3-pip \
        ros-noetic-pcl-ros ros-noetic-eigen-conversions \
    && rm -rf /var/lib/apt/lists/*

# evo (the paper evaluates APE/RPE with evo); last releases supporting Python 3.8
RUN pip3 install "evo==1.26.1" "numpy>=1.20,<1.25" "scipy<1.11" "matplotlib<3.8" packaging \
    && evo_ape --help > /dev/null

# 1.3 livox_ros_driver (needs Livox-SDK installed first)
RUN git clone --depth 1 https://github.com/Livox-SDK/Livox-SDK.git /opt/Livox-SDK \
    && cmake -S /opt/Livox-SDK -B /opt/Livox-SDK/build \
    && make -C /opt/Livox-SDK/build -j3 install \
    && mkdir -p /catkin_ws/src \
    && git clone --depth 1 https://github.com/Livox-SDK/livox_ros_driver.git /catkin_ws/src/livox_ros_driver

# 2. Build: the repository (ikd-Tree submodule already present in the build context)
COPY . /catkin_ws/src/LIKO
# laserMapping writes Log/ and PCD/ under the source dir (ROOT_DIR); both are git-ignored and absent upstream.
# CMakeLists.txt lacks add_dependencies() on the generated messages (liko/Pose6D.h, livox_ros_driver/CustomMsg.h):
# a parallel catkin_make races and fails intermittently, so the message targets are built first.
RUN mkdir -p /catkin_ws/src/LIKO/Log /catkin_ws/src/LIKO/PCD \
    && test -f /catkin_ws/src/LIKO/include/ikd-Tree/ikd_Tree.cpp \
    && /bin/bash -c "source /opt/ros/noetic/setup.bash && cd /catkin_ws \
        && catkin_make -j3 -DCMAKE_BUILD_TYPE=Release liko_generate_messages_cpp livox_ros_driver_generate_messages_cpp \
        && catkin_make -j3" \
    && echo "source /catkin_ws/devel/setup.bash" >> /root/.bashrc

WORKDIR /catkin_ws
ENTRYPOINT ["/catkin_ws/src/LIKO/docker/entrypoint.sh"]
CMD ["/catkin_ws/src/LIKO/docker/run_demo.sh", "square_walk"]
