"""
Kinematic Feature Engine
────────────────────────
Calculates multi-order movement features from raw 3D pose sequences:
1.  Positional (P): Raw coordinates [T, 33, 3]
2.  Velocity (V): P_t - P_{t-1}
3.  Acceleration (A): V_t - V_{t-1}
4.  Bilateral Symmetry (S): P_left - P_right for major joints
5.  Relative Distances (D): Euclidean distances between key landmarks

Total features per frame: 324
"""
import torch
import numpy as np

class KinematicProcessor:
    def __init__(self):
        # MediaPipe Landmark pairs for symmetry (Left, Right)
        self.symmetry_pairs = [
            (11, 12),  # Shoulders
            (13, 14),  # Elbows
            (15, 16),  # Wrists
            (23, 24),  # Hips
            (25, 26),  # Knees
            (27, 28),  # Ankles
            (29, 30),  # Feet
            (31, 32),  # Heels
            (7, 8),    # Ears (postural tilt)
        ]

    def compute_features(self, pose):
        """
        Input: [T, 33, 3] tensor
        Output: [T, 324] tensor
        """
        T, J, D = pose.shape
        
        # 1. Velocity (First derivative)
        # Pad with zeros at the beginning to maintain T
        vel = torch.zeros_like(pose)
        vel[1:] = pose[1:] - pose[:-1]
        
        # 2. Acceleration (Second derivative)
        acc = torch.zeros_like(vel)
        acc[1:] = vel[1:] - vel[:-1]
        
        # 3. Bilateral Symmetry
        # (Left - Right) for each symmetry pair
        sym = []
        for left_idx, right_idx in self.symmetry_pairs:
            diff = pose[:, left_idx, :] - pose[:, right_idx, :]
            sym.append(diff)
        sym = torch.cat(sym, dim=-1)  # [T, 9 * 3 = 27]
        
        # 4. Flatten Pos, Vel, Acc
        pos_flat = pose.view(T, -1)  # [T, 99]
        vel_flat = vel.view(T, -1)  # [T, 99]
        acc_flat = acc.view(T, -1)  # [T, 99]
        
        # 5. Concatenate everything
        # Features: Pos (99) + Vel (99) + Acc (99) + Sym (27) = 324
        combined = torch.cat([pos_flat, vel_flat, acc_flat, sym], dim=-1)
        
        return combined

    @staticmethod
    def get_feature_dim():
        return 99 + 99 + 99 + 27  # 324
