# ============================================================
# presets.py — Preset Datasets for the Kernel Playground
# ============================================================
# This file generates 3 classic 2D datasets used to demonstrate
# why different SVM kernels exist.
#
# Each function returns:
#   X → numpy array of shape (n_samples, 2)  — the 2D coordinates
#   y → numpy array of shape (n_samples,)    — class labels (0 or 1)
#
# WHY THESE 3 DATASETS?
#   Together they tell a story:
#   1. Linear   → "Sometimes data is easy, a straight line works"
#   2. Moons    → "Sometimes it's not. A straight line fails here."
#   3. Circles  → "The kernel trick solves what no straight line can."
# ============================================================

import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles


# ─────────────────────────────────────────────────────────────
# DATASET 1: Linearly Separable (Two Blobs)
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Two clearly separated clusters — Class 0 on the left,
#   Class 1 on the right. A straight line can perfectly separate them.
#
# USE THIS TO SHOW:
#   - Linear kernel working perfectly
#   - What a clean margin looks like
#   - How support vectors sit right on the margin edge
#
# make_blobs() generates isotropic Gaussian blobs.
#   n_samples  → total number of points (split equally between classes)
#   centers    → where each cluster is centered
#   cluster_std → how spread out each cluster is (higher = more overlap)
#   random_state → fixes the random seed so you get the same data every run
# ─────────────────────────────────────────────────────────────

def load_linear():
    X, y = make_blobs(
        n_samples=80,
        centers=[[-2, -1], [2, 1]],   # Class 0 center, Class 1 center
        cluster_std=0.7,               # moderate spread — clearly separable
        random_state=42
    )
    return X, y


# ─────────────────────────────────────────────────────────────
# DATASET 2: Moon Shaped (Two Interleaving Crescents)
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Two crescent-shaped clusters that interleave each other.
#   No straight line can separate them — you need a curved boundary.
#
# USE THIS TO SHOW:
#   - Linear kernel FAILING (boundary looks wrong, many misclassifications)
#   - RBF kernel succeeding with a smooth curved boundary
#   - Why the kernel trick is necessary — we need to "lift" data into
#     higher dimensions where it becomes linearly separable
#
# make_moons() generates two interleaving half circles.
#   noise → how much randomness to add to the points (0 = perfect crescents)
#           0.15 gives realistic slightly noisy data
# ─────────────────────────────────────────────────────────────

def load_moons():
    X, y = make_moons(
        n_samples=100,
        noise=0.15,       # slight noise makes it realistic
        random_state=42
    )
    return X, y


# ─────────────────────────────────────────────────────────────
# DATASET 3: Concentric Circles (The Classic Kernel Trick Demo)
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   One class forms an inner circle, the other forms an outer ring.
#   This is the most famous example of why kernels exist —
#   it is 100% impossible to separate with any straight line.
#
# USE THIS TO SHOW:
#   - Linear kernel completely failing
#   - RBF kernel drawing a perfect circular boundary
#   - The power of the kernel trick: RBF implicitly computes
#     a dot product in infinite-dimensional space, where this
#     data becomes linearly separable
#
# make_circles() generates two concentric circles.
#   factor → ratio of inner circle radius to outer circle radius
#             0.4 means the inner circle is 40% the size of the outer
#   noise  → randomness added to point positions
# ─────────────────────────────────────────────────────────────

def load_circles():
    X, y = make_circles(
        n_samples=100,
        factor=0.4,       # inner circle is 40% radius of outer circle
        noise=0.08,       # small noise — too much and circles merge
        random_state=42
    )
    return X, y


# ─────────────────────────────────────────────────────────────
# HELPER: get_preset()
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Single function that app.py calls to load any preset by name.
#   This way app.py doesn't need to import all three functions —
#   it just calls get_preset("Moons") and gets back X, y.
#
# Also returns a description string shown in the Streamlit UI
# so the user understands what they're looking at.
# ─────────────────────────────────────────────────────────────

def get_preset(name):

    presets = {

        "Linear (Blobs)": {
            "loader": load_linear,
            "description": (
                "Two well-separated clusters. A **linear kernel** handles this perfectly. "
                "Notice how few support vectors are needed — the margin is wide and clean. "
                "Try switching to RBF — it should give the same result (RBF can also learn linear boundaries)."
            ),
            "recommended_kernel": "linear"
        },

        "Moons": {
            "loader": load_moons,
            "description": (
                "Two interleaving crescents — no straight line can separate these. "
                "Watch the **linear kernel struggle**, then switch to **RBF** to see it "
                "draw a smooth curved boundary. This is the classic motivation for the kernel trick."
            ),
            "recommended_kernel": "rbf"
        },

        "Circles": {
            "loader": load_circles,
            "description": (
                "One class forms an inner circle, the other an outer ring. "
                "The **ultimate kernel trick demo** — geometrically impossible to separate linearly. "
                "RBF kernel finds a perfect circular boundary by mapping data into higher dimensions."
            ),
            "recommended_kernel": "rbf"
        }
    }

    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {list(presets.keys())}")

    preset = presets[name]
    X, y = preset["loader"]()

    return X, y, preset["description"], preset["recommended_kernel"]


# ─────────────────────────────────────────────────────────────
# PRESET NAMES LIST
# ─────────────────────────────────────────────────────────────
# app.py uses this to populate the dropdown/radio buttons
# without hardcoding the names in two places.
# ─────────────────────────────────────────────────────────────

PRESET_NAMES = ["Linear (Blobs)", "Moons", "Circles"]