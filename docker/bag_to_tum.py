#!/usr/bin/env python3
"""Extract TUM trajectories: VICON ground truth (/vicon/bhr_b3, TransformStamped) from the dataset bag and the
LIKO estimate (/Odometry, nav_msgs/Odometry of the IMU/body frame) from the recorded bag.
The estimate is moved to the VICON marker (IMU->marker offset from the dataset readme: t = [0.047, 0.018, 0.484],
identity rotation) so both trajectories describe the same point."""
import sys
import numpy as np
import rosbag
from scipy.spatial.transform import Rotation as R

MARKER = np.array([0.047, 0.018, 0.484])


def main(dataset_bag, est_bag, gt_out, est_out):
    with open(gt_out, "w") as f, rosbag.Bag(dataset_bag) as b:
        n = 0
        for _, m, _ in b.read_messages(topics=["/vicon/bhr_b3"]):
            t, q = m.transform.translation, m.transform.rotation
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % (m.header.stamp.to_sec(), t.x, t.y, t.z, q.x, q.y, q.z, q.w))
            n += 1
    print("[tum] ground truth poses:", n)
    with open(est_out, "w") as f, rosbag.Bag(est_bag) as b:
        n = 0
        for _, m, _ in b.read_messages(topics=["/Odometry"]):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            pm = np.array([p.x, p.y, p.z]) + R.from_quat([q.x, q.y, q.z, q.w]).apply(MARKER)
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % (m.header.stamp.to_sec(), *pm, q.x, q.y, q.z, q.w))
            n += 1
    print("[tum] estimated poses:", n)


if __name__ == "__main__":
    main(*sys.argv[1:5])
