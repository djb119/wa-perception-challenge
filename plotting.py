import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np


def plot_part_A(ego_trajectory: np.ndarray, save_path: str, plot_title: str, animate: bool):
    x_data = ego_trajectory[:, 0]
    y_data = ego_trajectory[:, 1]

    fig, ax = plt.subplots(figsize=(8, 6)) # Use fig, ax for better control

    # Set the figure and axes facecolor to black
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    
    ax.plot(x_data, y_data, label='Ego Trajectory', linewidth=2)

    ax.scatter([x_data[0]], [y_data[0]], color='red', marker='x', s=150, label='Start', zorder=5)
    ax.scatter([x_data[-1]], [y_data[-1]], color='limegreen', marker='o', s=150, label='End', zorder=5)
    ax.scatter([0], [0], color='white', marker='*', s=200, label='Traffic light (origin)', zorder=5)
    ax.annotate('Origin', xy=(0.1, 0.5), color='white')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.spines['bottom'].set_position('zero')
    ax.spines['left'].set_position('zero')

    ax.set_xlabel('Forward (X, m)', fontsize=12, color='white')
    ax.set_ylabel('Lateral (Y, m)', fontsize=12, color='white')
    ax.set_title(plot_title, fontsize=16, color='white')

    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    # Set axis limits
    ax.set_xlim(-1, 40)
    ax.set_ylim(-4, 4)

    # Add incremental labels to each axis
    x_ticks = np.arange(int(ax.get_xlim()[0]), int(ax.get_xlim()[1]) + 1, max(1, int((ax.get_xlim()[1] - ax.get_xlim()[0]) / 5)))
    y_ticks = np.arange(int(ax.get_ylim()[0]), int(ax.get_ylim()[1]) + 1, max(1, int((ax.get_ylim()[1] - ax.get_ylim()[0]) / 5)))
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)

    ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='upper right', labelcolor='white')

    plt.savefig(save_path, facecolor=fig.get_facecolor())

    if animate:
        # Create a point that will move along the trajectory
        (dot,) = ax.plot([], [], 'o', color='cyan', markersize=8, zorder=6)

        # Create text overlay for time
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white', fontsize=12)
        num_frames = len(x_data)

        if num_frames <= 1:
            print("Warning: Trajectory has 0 or 1 points, animation will not be created.")
            plt.close(fig)
            return

        total_animation_duration_seconds = 5 # Total duration of the animation in seconds
        interval_ms = (total_animation_duration_seconds * 1000) / (num_frames - 1)

        def update(frame):
            dot.set_data([x_data[frame]], [y_data[frame]])

            current_time_s = frame * (total_animation_duration_seconds / (num_frames - 1))
            time_text.set_text(f"t={current_time_s:.2f}s")

            return dot, time_text

        # Create the animation
        ani = animation.FuncAnimation(
            fig, # Use the figure object
            update,
            frames=num_frames,
            interval=interval_ms,
            blit=True,
            repeat=False
        )

        # Save the animation as a GIF
        gif_path = save_path.rsplit('.', 1)[0] + '.gif'
        
        # Calculate actual fps for saving based on the interval
        actual_fps = 1000 / interval_ms if interval_ms > 0 else 1
        print(f"Saving animation to {gif_path} with {actual_fps:.2f} FPS...")
        ani.save(gif_path, writer='pillow', fps=actual_fps)
        print("Animation saved.")
    plt.close(fig)


def plot_part_B(trajectories: list[np.ndarray], labels: list[str],
                    save_path: str, plot_title: str, animate: bool):
    """
    Generates a plot given multiple 2D trajectories, with an optional animation.

    Args:
        trajectories (list[np.ndarray]): A list of NumPy arrays, where each array
                                            represents a trajectory (N, 2) for (X, Y) coordinates.
        labels (list[str]): A list of strings, providing a label for each trajectory.
                            Must be the same length as 'trajectories'.
        save_path (str): The file path to save the static plot (e.g., "output/partB.png").
        plot_title (str): The title of the plot.
        animate (bool): If True, an animated GIF will be saved.
    """
    if len(trajectories) != len(labels):
        raise ValueError("The number of trajectories must match the number of labels.")

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('black') # Set figure background to black
    ax.set_facecolor('black')       # Set axes background to black

    # Store valid (trajectory, label) pairs after processing
    valid_trajectories_with_labels = []
    max_frames = 0 # To determine the total frames for animation

    for i, ego_trajectory in enumerate(trajectories):
        # Ensure trajectory is a NumPy array
        if not isinstance(ego_trajectory, np.ndarray):
            try:
                ego_trajectory = np.array(ego_trajectory)
            except Exception:
                print(f"Warning: Trajectory '{labels[i]}' could not be converted to numpy array. Skipping.")
                continue

        # Validate trajectory shape and size
        if ego_trajectory.size == 0 or ego_trajectory.ndim != 2 or ego_trajectory.shape[1] != 2:
            print(f"Warning: Trajectory '{labels[i]}' is empty or has invalid shape. Skipping.")
            continue
        
        valid_trajectories_with_labels.append((ego_trajectory, labels[i]))
        max_frames = max(max_frames, len(ego_trajectory))

    if not valid_trajectories_with_labels:
        print("Warning: No valid trajectory data to plot after filtering.")
        plt.close(fig)
        return

    # Collect all x and y data from valid trajectories to determine overall limits
    all_x_data = np.concatenate([traj[:, 0] for traj, _ in valid_trajectories_with_labels])
    all_y_data = np.concatenate([traj[:, 1] for traj, _ in valid_trajectories_with_labels])

    # Determine overall plot limits with some padding
    x_min, x_max = all_x_data.min() - 5, all_x_data.max() + 5
    y_min, y_max = all_y_data.min() - 5, all_y_data.max() + 5
    
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    lines = [] # To store line objects for animation
    dots = []  # To store dot objects for animation

    # Plot each valid trajectory
    for ego_trajectory, label in valid_trajectories_with_labels:
        x_data = ego_trajectory[:, 0]
        y_data = ego_trajectory[:, 1]

        # Plot the main trajectory line
        line, = ax.plot(x_data, y_data, label=label, linewidth=2)
        lines.append(line)
        
        # Create a dot for animation
        dot, = ax.plot([], [], 'o', color=line.get_color(), markersize=8, zorder=6)
        dots.append(dot)

    # Plot the Traffic light (origin)
    ax.scatter([0], [0], color='white', marker='*', s=200, label='Traffic light (origin)', zorder=5)
    ax.annotate('Origin', xy=(0.1, 0.5), color='white')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_position('zero')
    ax.spines['left'].set_position('zero')

    ax.set_xlabel('Forward (X, m)', fontsize=12, color='white')
    ax.set_ylabel('Lateral (Y, m)', fontsize=12, color='white')
    ax.set_title(plot_title, fontsize=16, color='white')

    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')

    # Add incremental labels to each axis
    x_ticks = np.arange(int(x_min), int(x_max) + 1, max(1, int((x_max - x_min) / 5)))
    y_ticks = np.arange(int(y_min), int(y_max) + 1, max(1, int((y_max - y_min) / 5)))
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)

    ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='upper right', labelcolor='white')

    if animate:
        if max_frames <= 1:
            print("Warning: Not enough trajectory points for animation. Saving static plot.")
            plt.savefig(save_path, facecolor=fig.get_facecolor())
            plt.close(fig)
            return

        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white', fontsize=12)
        
        total_animation_duration_seconds = 10 # Total duration of the animation in seconds
        interval_ms = (total_animation_duration_seconds * 1000) / (max_frames - 1) if max_frames > 1 else 1

        def update(frame):
            updated_artists = []
            for j, (trajectory_data, _) in enumerate(valid_trajectories_with_labels):
                if trajectory_data.size > 0:
                    # Ensure frame index does not exceed trajectory length
                    current_frame_idx = min(frame, len(trajectory_data) - 1)
                    dots[j].set_data([trajectory_data[current_frame_idx, 0]],
                                        [trajectory_data[current_frame_idx, 1]])
                    updated_artists.append(dots[j])
            
            current_time_s = frame * (total_animation_duration_seconds / (max_frames - 1)) if max_frames > 1 else 0
            time_text.set_text(f"t={current_time_s:.2f}s")
            updated_artists.append(time_text)
            
            return updated_artists

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=max_frames,
            interval=interval_ms,
            blit=True,
            repeat=False
        )

        gif_path = save_path.rsplit('.', 1)[0] + '.gif'
        actual_fps = 1000 / interval_ms if interval_ms > 0 else 1
        print(f"Saving animation to {gif_path} with {actual_fps:.2f} FPS...")
        ani.save(gif_path, writer='pillow', fps=actual_fps)
        print("Animation saved.")
    else:
        plt.savefig(save_path, facecolor=fig.get_facecolor())

    plt.close(fig)