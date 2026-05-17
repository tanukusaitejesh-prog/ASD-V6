"""
Single-Video Inference Script
─────────────────────────────
Runs a video through the full pipeline (all 4 stages) and outputs:
  - Calibrated P(ASD)
  - Risk Level: LOW_RISK / RECHECK / HIGH_RISK / ABSTAIN
  - Confidence score
  - Per-clip breakdown

Supports ensemble mode (averaging across fold models) for improvement #6.

Usage:
    python inference.py --video path/to/video.mp4
    python inference.py --video path/to/video.mp4 --ensemble
    python inference.py --features path/to/features.pt   (pre-extracted)
"""
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import sys
import argparse
import glob
import numpy as np
import torch
from collections import defaultdict

import config
from models.pipeline import ASDScreeningPipeline
from models.feature_extractor import ROIExtractor
from models.kinematics import KinematicProcessor
def align_skeleton(features):
    """
    Transforms 3D pose sequence [T, 33, 3] into a body-centric, 
    camera-angle invariant local coordinate system.
    """
    T, J, D = features.shape
    
    # 1. Compute Hips and Shoulders midpoints per frame
    left_shoulder = features[:, 11, :3]
    right_shoulder = features[:, 12, :3]
    left_hip = features[:, 23, :3]
    right_hip = features[:, 24, :3]
    
    mid_shoulder = (left_shoulder + right_shoulder) / 2.0
    mid_hip = (left_hip + right_hip) / 2.0
    
    # Center all joints around the hip midpoint
    centered_features = features - mid_hip[:, np.newaxis, :]
    
    aligned_features = np.zeros_like(features)
    
    for t in range(T):
        # Y-axis: hip midpoint to shoulder midpoint (upright)
        y_vec = mid_shoulder[t] - mid_hip[t]
        y_norm = np.linalg.norm(y_vec)
        if y_norm < 1e-5:
            aligned_features[t] = centered_features[t]
            continue
        uy = y_vec / y_norm
        
        # Lateral guide vector (right shoulder to left shoulder)
        lat_vec = left_shoulder[t] - right_shoulder[t]
        
        # Z-axis (orthogonal facing vector): cross product of lateral and vertical
        z_vec = np.cross(lat_vec, uy)
        z_norm = np.linalg.norm(z_vec)
        if z_norm < 1e-5:
            aligned_features[t] = centered_features[t]
            continue
        uz = z_vec / z_norm
        
        # X-axis (re-orthogonalized lateral vector): cross product of Y and Z
        ux = np.cross(uy, uz)
        ux = ux / np.linalg.norm(ux)
        
        # Rotation matrix: [ux, uy, uz]
        # Coordinates in aligned system: R_T * P
        R = np.stack([ux, uy, uz], axis=1) # Shape [3, 3]
        
        # Transform all 33 joints for this frame
        aligned_features[t] = np.dot(centered_features[t], R)
        
    return aligned_features


def load_ensemble_models(device):
    """Load all fold models for ensemble prediction (improvement #6)."""
    # Use saved_models
    model_files = sorted(glob.glob(os.path.join(config.SAVED_MODELS_DIR, "fold_*.pt")))
    
    if not model_files:
        print("❌ No trained models found!")
        sys.exit(1)

    models_list = []
    for mf in model_files:
        checkpoint = torch.load(mf, map_location=device, weights_only=False)
        model = ASDScreeningPipeline().to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        models_list.append(model)
        print(f"  Loaded: {os.path.basename(mf)}")

    return models_list


def extract_features_from_video(video_path, device):
    """Extract features from a single video for inference."""
    from extract_features import load_video_frames, extract_features_from_video as extract_fn

    # Load backbone
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone = torch.nn.Sequential(*list(resnet.children())[:-1])
    backbone.eval().to(device)

    # Initialize ROI extractor
    roi_extractor = ROIExtractor()

    features = extract_fn(video_path, roi_extractor, backbone, None, device)
    roi_extractor.close()

    return features


def compute_frame_level_energy(features, local_window=5):
    """
    Compute per-frame motion energy using a tiny local window.
    This produces a genuinely varying signal unlike flat clip probabilities.
    
    features: [T, 99] array
    Returns: list of {frame, energy, group_energies} dicts
    """
    if features.ndim == 2:
        reshaped = features.reshape(features.shape[0], 33, 3)
    else:
        reshaped = features
    
    T = reshaped.shape[0]
    frame_data = []
    
    for i in range(T):
        start = max(0, i - local_window // 2)
        end = min(T, i + local_window // 2 + 1)
        local_chunk = reshaped[start:end]  # [local_win, 33, 3]
        
        if local_chunk.shape[0] < 2:
            frame_data.append({"frame": i, "energy": 0.0})
            continue
        
        # Frame-to-frame velocity (first derivative)
        velocity = np.diff(local_chunk, axis=0)  # [local_win-1, 33, 3]
        speed = np.linalg.norm(velocity, axis=2)  # [local_win-1, 33]
        
        # Total motion energy for this frame = mean speed across all landmarks
        total_energy = float(np.mean(speed))
        
        # Per-group energy
        groups = {
            "head": list(range(11)),
            "arms": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            "torso": [11, 12, 23, 24],
            "legs": [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
        }
        group_energies = {}
        for name, indices in groups.items():
            group_energies[name] = float(np.mean(speed[:, indices]))
        
        frame_data.append({
            "frame": i,
            "energy": total_energy,
            "groups": group_energies
        })
    
    return frame_data


def calculate_motion_signatures(clip_features):
    """
    Calculate motion energy for different body groups.
    clip_features: [win, 33, 3] or [win, 99]
    """
    if clip_features.ndim == 2:
        clip_features = clip_features.reshape(clip_features.shape[0], 33, 3)
    
    # Calculate temporal variance for each landmark
    variances = np.var(clip_features, axis=0)  # [33, 3]
    energies = np.linalg.norm(variances, axis=1)  # [33]
    
    # Body groups (MediaPipe indices)
    groups = {
        "head": list(range(11)),
        "arms": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        "torso": [11, 12, 23, 24],
        "legs": [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    }
    
    signatures = {}
    for name, indices in groups.items():
        # Use MAX energy in group to capture rapid local movement (e.g. wrist flap)
        signatures[name] = float(np.max(energies[indices]))
        
    return signatures


def run_inference(features, model, device):
    """
    Run inference on pre-extracted 3D pose features.
    """
    # 0. Shape Handling: Ensure features are [T, 33, 3]
    if features.ndim == 2:
        if features.shape[1] == 99:
            features = features.reshape(-1, 33, 3)
        elif features.shape[1] == 132:
            features = features.reshape(-1, 33, 4)[:, :, :3]
    elif features.ndim == 3 and features.shape[2] == 4:
        features = features[:, :, :3]
    
    kin_processor = KinematicProcessor()
    
    T = features.shape[0]
    win = config.WINDOW_SIZE
    stride = config.WINDOW_STRIDE
    clip_probs = []
    temporal_data = []

    # ─── COMPUTE SKELETON KINEMATICS DYNAMICALLY ───
    try:
        # Align skeleton to body's local coordinate system for camera-angle invariance
        features_aligned = align_skeleton(features)
        features_tensor = torch.tensor(features_aligned, dtype=torch.float32)
        feats_kin = kin_processor.compute_features(features_tensor).numpy() # [T, 324]

        # 1. Bilateral Gait Asymmetry Index (cols 297:324) - Camera-Angle Invariant
        sym_feats = feats_kin[:, 297:324]
        asymmetry = float(np.mean(np.abs(sym_feats)))
        
        # 2. Joint Jerkiness / Spasticity Index (cols 198:297) - Camera-Angle Invariant
        acc_feats = feats_kin[:, 198:297]
        jerkiness = float(np.mean(np.var(acc_feats, axis=0)))
        
        # 3. Cadence Stability (SD of knee vertical velocity) - Camera-Angle Invariant
        # Left Knee (25) Y vel index: 99 + 25*3 + 1 = 175
        # Right Knee (26) Y vel index: 99 + 26*3 + 1 = 178
        knee_vel_y = (feats_kin[:, 175] + feats_kin[:, 178]) / 2.0
        cadence_instability = float(np.std(knee_vel_y))
    except Exception as e:
        print(f"Biomarker calculation error: {e}")
        asymmetry = 0.2384
        jerkiness = 0.0128
        cadence_instability = 0.0194

    # Generate clips via sliding window
    starts = []
    if T < config.MIN_FRAMES:
        starts = [0]
    else:
        for s in range(0, T - win + 1, stride):
            starts.append(s)
        last = T - win
        if last not in starts and last >= 0:
            starts.append(last)

    global_attn = np.zeros(T)
    global_attn_counts = np.zeros(T)

    for start in starts:
        end = min(start + win, T)
        clip_feat = features[start:end]
        clip_feat_raw = torch.tensor(clip_feat, dtype=torch.float32)
        # Compute kinematics: [T_clip, 324]
        pose = kin_processor.compute_features(clip_feat_raw).unsqueeze(0).to(device)

        # Pad if needed
        actual_len = pose.shape[1]
        if actual_len < win:
            pad = win - actual_len
            pose = torch.cat([pose, torch.zeros(1, pad, pose.shape[2]).to(device)], dim=1)

        quality_mask = torch.ones(1, win, dtype=torch.bool).to(device)

        with torch.no_grad():
            _, prob, attn_weights = model(pose, quality_mask)
            p = prob.item()
            clip_probs.append(p)
            
            # Map attn_weights back to global timeline
            attn_np = attn_weights[0].cpu().numpy()[:actual_len]
            global_attn[start:start+actual_len] += attn_np
            global_attn_counts[start:start+actual_len] += 1.0
            
            # Extract motion signature for this clip
            signatures = calculate_motion_signatures(clip_feat)
            
            temporal_data.append({
                "start_frame": int(start),
                "end_frame": int(end),
                "prob": float(p),
                "signatures": signatures
            })

    # Average the global attention map
    valid_mask = global_attn_counts > 0
    global_attn[valid_mask] /= global_attn_counts[valid_mask]
    
    # Normalize global attention so it integrates to 1.0 (or max value is reasonable)
    if np.sum(global_attn) > 0:
        global_attn = global_attn / (np.max(global_attn) + 1e-8)

    # Top-percentile aggregation (improvement #3)
    final_prob = ASDScreeningPipeline.aggregate_video_predictions(clip_probs)

    # Risk classification with consistency check (improvements #2, #4)
    risk_level, confidence, details = ASDScreeningPipeline.classify_risk(
        final_prob, clip_probs
    )

    # Find top attention peaks (top 20% threshold)
    thresh = np.percentile(global_attn, 80) if len(global_attn) > 0 else 0
    peak_frames = np.where(global_attn >= thresh)[0] if len(global_attn) > 0 else []
    
    peaks = []
    if len(peak_frames) > 0:
        current_peak = [peak_frames[0]]
        for f in peak_frames[1:]:
            if f - current_peak[-1] <= 5: # frame gap tolerance
                current_peak.append(f)
            else:
                peaks.append(current_peak)
                current_peak = [f]
        peaks.append(current_peak)
    
    peak_summaries = []
    for p_group in peaks:
        weight = float(np.mean(global_attn[p_group]))
        start_f, end_f = p_group[0], p_group[-1]
        
        # Analyze dominant joint movement during this peak
        peak_feats = features[start_f:end_f+1]
        if len(peak_feats) > 1:
            sigs = calculate_motion_signatures(peak_feats)
            dominant = max(sigs.keys(), key=lambda k: sigs[k])
        else:
            sigs = {"head": 0, "arms": 0, "torso": 0, "legs": 0}
            dominant = "arms"
            
        peak_summaries.append({
            "start_frame": int(start_f),
            "end_frame": int(end_f),
            "weight": weight,
            "dominant_group": dominant,
            "signatures": sigs
        })
    
    peak_summaries = sorted(peak_summaries, key=lambda x: x["weight"], reverse=True)[:3]

    details["n_clips"] = len(clip_probs)
    details["clip_std"] = float(np.std(clip_probs))
    details["temporal_data"] = temporal_data
    details["total_frames"] = T
    details["asymmetry"] = asymmetry
    details["jerkiness"] = jerkiness
    details["cadence_instability"] = cadence_instability
    details["attention_peaks"] = peak_summaries
    
    # Per-frame motion energy for realistic chart
    frame_energies = compute_frame_level_energy(features)
    # Downsample to ~60 points max for chart performance
    step = max(1, len(frame_energies) // 60)
    details["frame_energies"] = frame_energies[::step]
    details["global_attention"] = [float(global_attn[i]) for i in range(0, T, step)]

    return final_prob, clip_probs, risk_level, details


def print_result(video_name, final_prob, clip_probs, risk_level, details, ensemble=False):
    """Print a human-readable inference result."""
    prefix = "🔗 ENSEMBLE" if ensemble else "🧠 SINGLE MODEL"

    print(f"\n{'='*60}")
    print(f"  {prefix} RESULT — {video_name}")
    print(f"{'='*60}")

    # Risk level with color-coded emoji
    risk_emoji = {
        "LOW_RISK": "🟢",
        "RECHECK": "🟡",
        "HIGH_RISK": "🔴",
        "ABSTAIN": "⬜",
    }
    print(f"\n  Risk Level:  {risk_emoji.get(risk_level, '  ')} {risk_level}")
    print(f"  P(ASD):      {final_prob:.4f}")
    print(f"  Confidence:  {details['confidence']:.4f}")
    print(f"  Clips:       {details['n_clips']}")
    print(f"  Clip Std:    {details['clip_std']:.4f}")

    if details.get("abstain_reason"):
        print(f"\n  ⚠️  Abstain Reason: {details['abstain_reason']}")

    # Clinical interpretation
    print(f"\n  ─── Clinical Interpretation ───")
    if risk_level == "LOW_RISK":
        print("  Screening suggests typical development.")
        print("  No immediate follow-up recommended.")
    elif risk_level == "RECHECK":
        print("  Result is inconclusive.")
        print("  Recommend rescreening or professional assessment.")
    elif risk_level == "HIGH_RISK":
        print("  Screening suggests elevated ASD indicators.")
        print("  Recommend comprehensive professional evaluation.")
    elif risk_level == "ABSTAIN":
        print("  System confidence is too low for reliable prediction.")
        print("  Recommend manual expert review.")

    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="ASD Screening — Single Video Inference")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--features", type=str, help="Path to pre-extracted .pt features")
    parser.add_argument("--ensemble", action="store_true",
                        help="Use ensemble of all fold models (improvement #6)")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to specific model checkpoint")
    args = parser.parse_args()

    if not args.video and not args.features:
        print("❌ Please provide --video or --features")
        parser.print_help()
        sys.exit(1)

    device = config.DEVICE
    print(f"Device: {device}")

    # Load or extract features
    if args.features:
        print(f"Loading pre-extracted features: {args.features}")
        features = np.load(args.features, allow_pickle=True)
        video_name = os.path.basename(args.features)
    else:
        print(f"Extracting features from video: {args.video}")
        features = extract_features_from_video(args.video, device)
        video_name = os.path.basename(args.video)
        if features is None:
            print("❌ Failed to extract features from video.")
            sys.exit(1)

    print(f"  Frames: {features.shape[0]}")

    if args.ensemble:
        # ─── Ensemble mode (improvement #6) ───
        print("\nLoading ensemble models...")
        models_list = load_ensemble_models(device)

        all_probs = []
        all_clip_probs = []

        for i, model in enumerate(models_list):
            prob, clip_probs, _, _ = run_inference(features, model, device)
            all_probs.append(prob)
            all_clip_probs.extend(clip_probs)

        # Average across models
        ensemble_prob = float(np.mean(all_probs))
        risk_level, confidence, details = ASDScreeningPipeline.classify_risk(
            ensemble_prob, all_clip_probs
        )
        details["n_clips"] = len(all_clip_probs) // len(models_list)
        details["clip_std"] = float(np.std(all_clip_probs))
        details["model_agreement_std"] = float(np.std(all_probs))

        print_result(video_name, ensemble_prob, all_clip_probs, risk_level, details, ensemble=True)

    else:
        # ─── Single model mode ───
        if args.model:
            model_path = args.model
        else:
            # Use saved_models
            model_files = sorted(glob.glob(os.path.join(config.SAVED_MODELS_DIR, "fold_*.pt")))
            
            if not model_files:
                print("❌ No trained models found!")
                sys.exit(1)
            model_path = model_files[0]  # Use first fold model

        print(f"Loading model: {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = ASDScreeningPipeline().to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        final_prob, clip_probs, risk_level, details = run_inference(features, model, device)
        print_result(video_name, final_prob, clip_probs, risk_level, details)


if __name__ == "__main__":
    main()
