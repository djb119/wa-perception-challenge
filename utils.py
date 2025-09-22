# Utility functions (shared between files during development, but now separated for clarity)

import numpy as np
import pandas as pd


# Performs a rolling mean smooth over sampled XYZ array
def smooth(data: np.ndarray, window_size: int) -> np.ndarray:
    smoothed_data = data.copy()
    for dim in range(smoothed_data[0].size):
        smoothed_data[:, dim] = pd.Series(data[:, dim]).rolling(
            window=window_size, min_periods=1, center=True
        ).mean().values
    return smoothed_data


# Tracks & returns camera XYZ coordinates sampled over time at given u,v array
def uv_to_XYZ(uv: np.ndarray) -> np.ndarray:
    XYZ = np.zeros([len(uv), 3], dtype=np.float32)

    for frame in range(0, len(uv)):
        sample = _sample_uv(uv, frame)
        if sample is None:
            # Skip frames of invalid samples for filtering later
            continue
        XYZ[frame] = sample
        print(f"\t\t[Frame {frame} of {len(uv) - 1}]", end='\r')

    # Remove all invalid (0,0,0) / NaN / inf positions
    # Note: np.nan_to_num in _sample_uv() converts NaNs/infs to 0.0, so checking for all zeros is important
    valid_mask = ~(np.all(np.isnan(XYZ), axis=1) | np.all(np.isinf(XYZ), axis=1) | np.all(XYZ == 0, axis=1))
    XYZ = XYZ[valid_mask]
    
    return XYZ


def _sample_uv(light_uv: np.ndarray, frame: int) -> np.ndarray:
    data = np.load(f'dataset/xyz/depth{frame:06d}.npz') # Shape (H, W, 3) with NaNs for missing data
    xyz = data['xyz']
    
    u,v = light_uv[frame]
    
    # Sampling (0, 0) presumed to be invalid
    if(u <= 0 or v <= 0 or u >= xyz.shape[1] or v >= xyz.shape[0]):
        return None

    # Sanitize and return XYZ as float64 array
    return np.nan_to_num(xyz[v, u, :3], nan=0.0, posinf=0.0, neginf=0.0)


def calc_light_uv() -> np.ndarray:
    data_frame = pd.read_csv('dataset/bbox_light.csv')

    centerX = (data_frame['x2'] - data_frame['x1']) / 2 + data_frame['x1']
    centerY = (data_frame['y2'] - data_frame['y1']) / 2 + data_frame['y1']

    # Combine centerX and centerY into a numpy array, stacked horizontally
    light_uv_float = np.stack((centerX.to_numpy(), centerY.to_numpy()), axis=1)
    
    # Fill NaNs with 0.0 before converting to int
    light_uv_float = np.nan_to_num(light_uv_float, nan=0.0, posinf=0.0, neginf=0.0)
    light_uv = light_uv_float.astype(int)

    return light_uv