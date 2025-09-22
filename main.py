import utils

from single_object_tracker import SingleObjectTracker
from yolo_tracker import YOLOTracker
import plotting

import argparse
import sys
import pandas as pd
import numpy as np



# calculate light UV
# get light XYZ
# convert to BEV frame
# if --required:
    # plot and save
    # animate and save
# if --extra:
    # track single object throughout frames
    # track traffic lights
    # track people
    # sanitize MULTI data
    # convert to bev frame
    # compile trajectories, label
    # convert and save



# Calculates the BEV trajectory based on observed 3D traffic light positions, 
# assuming the light is fixed at the origin
def calculate_BEV_trajectory(traffic_light_xyz: np.ndarray) -> np.ndarray:
    trajectory = []

    # For t = 0, define world frame - car starts somewhere along +X axis
    x_prev, y_prev = -traffic_light_xyz[0][0], -traffic_light_xyz[0][1]
    trajectory.append([x_prev, y_prev])


    # Yaw calculations - need relative change in rotation for each frame
    yaw_abs = []
    delta_yaw = []

    for frame in range(len(traffic_light_xyz)):
        Xc, Yc = traffic_light_xyz[frame][:2]
        yaw_abs.append(np.arctan2(Yc, Xc))

    for frame in range(1, len(yaw_abs)):
        delta_yaw.append(yaw_abs[frame] - yaw_abs[frame - 1])

    for t in range(1, len(traffic_light_xyz)):
        # traffic light in camera frame
        # Project to ground plan
        # Compute ego translation in world frame

        # distance from car to traffic light along X axis
        dist = np.linalg.norm([traffic_light_xyz[t][0], traffic_light_xyz[t][1]])

        # Rotate car position in world frame: traffic light at (0,0)
        x_car = -dist * np.cos(delta_yaw[t - 1])
        y_car = -dist * np.sin(delta_yaw[t - 1])

        trajectory.append([x_car, y_car])

    # rudimentary error correction
    trajectory = np.array(trajectory) * -1
    trajectory = trajectory[1:]

    trajectory[:, 1] = -(trajectory[:, 1] - trajectory[0, 1])

    trajectory = utils.smooth(trajectory, 4)
    return trajectory


def calculate_cart_trajectory():
    cart_tracker = SingleObjectTracker("dataset/masks/cart.png")
    cart_uvs = cart_tracker.track_center_uvs()
    cart_XYZ = utils.uv_to_XYZ(cart_uvs)
    return cart_XYZ[:, :2]


def part_a(animate=False):
    print("\tCalculating traffic light (u, v)...")
    light_uv = utils.calc_light_uv()                                # Calculate (u, v) center coordinates given bbox_light.csv

    print("\tConverting (u, v) -> camera (X, Y, Z)...")
    XYZ = utils.uv_to_XYZ(light_uv)                                 # Convert (u, v) -> camera (X, Y, Z) using depth maps
    XYZ = utils.smooth(XYZ, window_size=10)                         # Aggressive smoothing

    print("\tConverting camera (X, Y, Z) -> ground-frame BEV...")
    ego_trajectory = calculate_BEV_trajectory(XYZ)                  # Convert camera (X, Y, Z) -> ground-frame BEV (see above)

    print("\tPlotting & saving...")
    plotting.plot_part_A(ego_trajectory,                            # Plot & save to file (with GIF animation, if set to do so)   
        "output/trajectory.png",
        "BEV Trajectory: Ego Only",
        animate=animate)

    print("Done!")


def part_b():
    print("\tCalculating cart trajectory...")
    cart_trajectory = utils.smooth(calculate_cart_trajectory(), 12)[:, :2]

    yolo_tracker = YOLOTracker((9, 0)) # Detect traffic lights (COCO class 9) and people (COCO class 0)
    tracked_objects_by_class = yolo_tracker.track_objects()

    all_trajectories = [cart_trajectory]
    all_labels = ["Cart"]

    # Process traffic light trajectories (class_id 9)
    if 9 in tracked_objects_by_class:
        for i, light_traj in enumerate(tracked_objects_by_class[9]):
            real_trajectory =utils.uv_to_XYZ(light_traj)[:,:2]
            all_trajectories.append(real_trajectory)
            all_labels.append(f"Traffic Light {i+1}")

    # Process person trajectories (class_id 0)
    if 0 in tracked_objects_by_class:
        for i, person_traj in enumerate(tracked_objects_by_class[0]):
            real_trajectory = utils.uv_to_XYZ(person_traj)[:,:2]
            all_trajectories.append(real_trajectory)
            all_labels.append(f"Person {i+1}")

    print("\tPlotting & saving multiple trajectories...")
    plotting.plot_part_B(trajectories=all_trajectories,
                        labels=all_labels,
                        save_path="output/partB_tracked_objects.png",
                        plot_title="Tracked Objects Trajectories (Traffic Lights & People)",
                        animate=True)
    print("Part B plotting complete.")

def main():
    parser = argparse.ArgumentParser(description="Run perception challenge tasks.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--part-A-only", action="store_true", help="Run only part A (required).")
    group.add_argument("--extra", action="store_true", help="Run ALL tasks.")

    args = parser.parse_args()

    if args.part_A_only:
        print("Running part A:")
        part_a(animate=False)
        pass
    elif args.extra:
        print("Running part A (w/ animation):")
        part_a(animate=True)
        print("\nRunning extra tasks:")
        part_b()

    else:
        # This case should not be reached due to required=True and mutually_exclusive_group
        print("Error: No valid option selected. Use --required-only or --extra.")
        sys.exit(1)

if __name__ == "__main__":
    main()