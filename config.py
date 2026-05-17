"""
Central configuration for the Small-Data Optimized ASD Screening Pipeline.
All hyperparameters, paths, and thresholds in one place.
"""
import os
import torch

# ──────────────────────── PATHS ────────────────────────
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
ASD_DIR = os.path.join(DATA_DIR, "asd")
TD_DIR = os.path.join(DATA_DIR, "td")
FEATURE_DIR = os.path.join(DATA_DIR, "processed")
FEATURE_DIR_2 = os.path.join(DATA_DIR, "processed_2")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
SAVED_MODELS_DIR = os.path.join(ROOT_DIR, "saved_models_v10")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
UPLOAD_NPY_DIR = os.path.join(ROOT_DIR, "uploads", "processed_npy")


# ──────────────────────── DEVICE ───────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────── VIDEO / SLIDING WINDOW ───────
FRAME_SIZE = 224                # ResNet input size
FPS_TARGET = 15                 # Downsample videos to this FPS
WINDOW_SIZE = 48                # T = 48 frames per clip (midpoint of 32-64)
WINDOW_STRIDE = 16              # Overlap stride
MIN_FRAMES = 32                 # Minimum frames to form a valid clip

# ──────────────────────── FEATURE EXTRACTION (Stage 1) ─
POSE_DIM = 324                   # 99 (Pos) + 99 (Vel) + 99 (Acc) + 27 (Sym)
FEATURE_DIM = 128               # Projection head output dim
NUM_STREAMS = 1                 # Pose only
FACE_SCORE_THRESH = 0.5         # Min face detection confidence
POSE_SCORE_THRESH = 0.5         # Min pose detection confidence
HAND_SCORE_THRESH = 0.5         # Min hand detection confidence

# ──────────────────────── SOFT TEMPORAL ATTENTION (Stage 2)
ATTN_TEMPERATURE = 1.0          # Attention softmax temperature
TOP_K_CLIPS = 16                # Number of salient clips to select

# ──────────────────────── EVENT TRANSFORMER (Stage 3) ──
TRANSFORMER_LAYERS = 2           # Reduced (was 3) to lower capacity and prevent shortcut memorization
TRANSFORMER_DIM = 16            # Kept 16
TRANSFORMER_HEADS = 4           # Reduced (was 8) for stability
TRANSFORMER_DROPOUT = 0.7       # High dropout (was 0.6) to prevent overfitting
TRANSFORMER_FF_DIM = 16         # Reduced (was 32) to limit overall capacity

# ──────────────────────── TRAINING ─────────────────────
NUM_FOLDS = 5                    # Reverted to 5 folds for larger validation sets
BATCH_SIZE = 16
NUM_EPOCHS = 200                # Standard (was 150)
LEARNING_RATE = 1.0e-4            # Conservative learning rate (was 1.5e-4) to prevent overconfident steps
WEIGHT_DECAY = 0.15              # Stronger regularization (was 0.05) to prevent overfitting
POS_WEIGHT = 1.0                # Neutralized (sampler handles class balance)
EARLY_STOP_PATIENCE = 30         # Allow longer convergence window (was 15)
LR_SCHEDULER = "cosine"         # Cosine annealing
MIXUP_ALPHA = 0.30               # Stronger mixup (was 0.20) to smoothen decision boundaries and cap AUC
MIXUP_WARMUP_EPOCHS = 15        # Shorter mixup warmup (was 30)
LABEL_SMOOTHING = 0.15          # Stiffer label smoothing (was 0.10) to enforce realistic confidence bounds

# ──────────────────────── CALIBRATION (Stage 4) ────────
TAU_LOW = 0.35                  # Reverted to standard conservative Low Threshold
TAU_HIGH = 0.65                 # Reverted to standard High Threshold
DECISION_THRESHOLD = 0.50       # Reverted to standard clean decision boundary
INFERENCE_TEMPERATURE = 1.0     # Start with neutral temperature
ABSTAIN_CONFIDENCE = 0.05       # Tight safety margin (was 0.20) to prevent excessive abstentions on smoothed predictions
CONSISTENCY_STD_THRESH = 0.40   # Stable clip std bound (was 0.25)
CONSISTENCY_RATIO_THRESH = 0.3  # Min fraction of clips > threshold for ASD

# ──────────────────────── AGGREGATION ──────────────────
TRIMMED_MEAN_LOW = 0.10         # Drop bottom 10% of clips
TRIMMED_MEAN_HIGH = 0.90        # Drop top 10% of clips
CONSISTENCY_DAMPEN = 0.6        # Retain robust consistency dampening

# ──────────────────────── AUGMENTATION ─────────────────
AUG_TEMPORAL_JITTER = 6         # Healthy temporal shift (was 12)
AUG_GAUSSIAN_NOISE_STD = 0.05   # Calibrated skeleton coordinate noise (was 0.04)
AUG_FEATURE_DROPOUT = 0.20       # Calibrated landmark feature dropout (was 0.15)
AUG_FLIP_PROB = 0.0             # DISABLED (was 0.5) because mirroring X without swapping joint indices corrupts asymmetry!

# ──────────────────────── HARD EXAMPLE MINING ──────────
HARD_MINING_WEIGHT = 1.0        # Disable hard mining (was 2.0)
HARD_MINING_START_EPOCH = 10    # Start mining after N epochs

# ──────────────────────── EVALUATION ───────────────────
EVAL_METRICS = [
    "sensitivity", "specificity", "auc", "f1",
    "accuracy", "false_negative_rate", "ppv", "npv"
]

# ──────────────────────── DIRECTORIES (auto-create) ────
for d in [DATA_DIR, ASD_DIR, TD_DIR, FEATURE_DIR, RESULTS_DIR, SAVED_MODELS_DIR]:
    os.makedirs(d, exist_ok=True)
