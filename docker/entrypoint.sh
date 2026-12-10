#!/bin/bash
set -e
source /opt/ros/noetic/setup.bash
[ -f /catkin_ws/devel/setup.bash ] && source /catkin_ws/devel/setup.bash
[ -f /docker-ros/ws/install/setup.bash ] && source /docker-ros/ws/install/setup.bash
exec "$@"
