# ============================================================
# svm_utils.py — SVM Training + Decision Boundary Plotting
# ============================================================
# This file contains two main functions:
#   1. train_svm()  → trains the SVM model on given points
#   2. plot_boundary() → draws the decision boundary + margin + support vectors
#
# We keep all ML logic here so app.py stays clean (just UI).
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────
# FUNCTION 1: train_svm()
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Takes the points the user drew (or a preset dataset),
#   trains an SVM with the chosen kernel and parameters,
#   and returns the trained model + scaler.
#
# PARAMETERS:
#   X      → 2D numpy array of shape (n_points, 2) — the coordinates
#   y      → 1D numpy array of shape (n_points,)   — class labels (0 or 1)
#   kernel → 'linear', 'rbf', or 'poly'
#   C      → regularization strength (higher = less margin, fits data tighter)
#   gamma  → only used by RBF/poly. Controls how far influence of one point reaches.
#             'scale' means sklearn auto-calculates it from your data.
#   degree → only used by polynomial kernel. Degree of the polynomial (2=quadratic, 3=cubic)
#
# RETURNS:
#   clf    → trained SVC model
#   scaler → fitted StandardScaler (we need it later when plotting the meshgrid)
# ─────────────────────────────────────────────────────────────

def train_svm(X, y, kernel='rbf', C=1.0, gamma='scale', degree=3):

    # STEP 1: Scale the data
    # SVMs are sensitive to feature scale. If x-coordinates range 0–400 (pixels)
    # and we don't scale, the model behaves unpredictably.
    # StandardScaler transforms data to mean=0, std=1.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # STEP 2: Create the SVM classifier
    # SVC = Support Vector Classifier (sklearn's SVM implementation)
    # probability=False → we don't need probability estimates, faster this way
    clf = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        degree=degree,
        probability=False
    )

    # STEP 3: Train the model
    # This is where the magic happens — sklearn finds the optimal hyperplane
    clf.fit(X_scaled, y)

    return clf, scaler


# ─────────────────────────────────────────────────────────────
# FUNCTION 2: plot_boundary()
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Creates a matplotlib figure showing:
#     - The data points (colored by class)
#     - The decision boundary (the line/curve where SVM is "unsure")
#     - The margin bands (±1 in SVM's decision space)
#     - The support vectors (the critical points that define the boundary)
#
# HOW DECISION BOUNDARY PLOTTING WORKS:
#   We can't draw the boundary directly — SVMs don't give us an equation.
#   Instead we create a dense grid of points covering the whole plot area,
#   ask the SVM to classify EVERY point on that grid,
#   then use matplotlib's contourf() to color regions and contour() to draw the line.
#   This technique is called "meshgrid plotting" — very common in ML visualization.
#
# PARAMETERS:
#   clf     → trained SVC model (from train_svm)
#   scaler  → fitted StandardScaler (from train_svm)
#   X       → original (unscaled) coordinates
#   y       → class labels
#   kernel  → kernel name string (just for the plot title)
#   C       → C value (just for the plot title)
#   gamma   → gamma value (just for the plot title)
# ─────────────────────────────────────────────────────────────

def plot_boundary(clf, scaler, X, y, kernel='rbf', C=1.0, gamma='scale'):

    # STEP 1: Define the grid boundaries
    # We go slightly beyond the data range (padding=0.5) so boundary looks complete
    padding = 0.5
    x_min, x_max = X[:, 0].min() - padding, X[:, 0].max() + padding
    y_min, y_max = X[:, 1].min() - padding, X[:, 1].max() + padding

    # np.linspace creates 400 evenly spaced values between min and max
    # np.meshgrid creates a full 2D grid — xx and yy are both 400×400
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400)
    )

    # STEP 2: Ask the SVM to score every grid point
    # np.c_ stacks xx and yy into a (160000, 2) array — one row per grid point
    # We must scale the grid with the SAME scaler used during training
    # decision_function() returns a score (not just 0 or 1):
    #   score =  0 → exactly on the decision boundary
    #   score >  0 → Class 1 side
    #   score <  0 → Class 0 side
    #   score = ±1 → on the margin lines
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_scaled = scaler.transform(grid_points)
    Z = clf.decision_function(grid_scaled)
    Z = Z.reshape(xx.shape)  # reshape back to 400×400

    # STEP 3: Set up the figure with dark theme
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')

    # STEP 4: Fill the margin regions with color
    # contourf fills between contour levels:
    #   between -999 and 0 → Class 0 region (blue tint)
    #   between    0 and 999 → Class 1 region (red tint)
    ax.contourf(xx, yy, Z, levels=[-999, 0, 999],
                colors=['#1a3a5c', '#5c1a1a'],
                alpha=0.5)

    # STEP 5: Draw the margin boundary lines (dashed, at score = ±1)
    # These show where the "margin" edges are — points beyond these are confident predictions
    ax.contour(xx, yy, Z, levels=[-1, 1],
               colors=['#4a9eff', '#ff6b6b'],
               linewidths=1.2,
               linestyles='dashed',
               alpha=0.8)

    # STEP 6: Draw the decision boundary (solid white line at score = 0)
    # This is THE line — where the model switches from predicting Class 0 to Class 1
    ax.contour(xx, yy, Z, levels=[0],
               colors=['#ffffff'],
               linewidths=2.5)

    # STEP 7: Plot the data points (blue = Class 0, red = Class 1)
    colors = np.where(y == 0, '#4a9eff', '#ff6b6b')
    ax.scatter(X[:, 0], X[:, 1],
               c=colors,
               s=60,
               edgecolors='white',
               linewidths=0.8,
               zorder=5)

    # STEP 8: Highlight the support vectors in gold
    # clf.support_vectors_ are stored in SCALED space
    # We inverse_transform to get back to original coordinate space for plotting
    # Support vectors are the ONLY points that matter to the SVM —
    # if you removed all other points, the boundary would stay exactly the same
    sv_original = scaler.inverse_transform(clf.support_vectors_)
    ax.scatter(sv_original[:, 0], sv_original[:, 1],
               s=200,
               facecolors='none',
               edgecolors='#ffd700',
               linewidths=2.2,
               zorder=6)

    # STEP 9: Styling — axis labels, title, ticks, legend
    gamma_display = f"{gamma:.3f}" if isinstance(gamma, float) else gamma

    ax.set_xlabel('Feature 1', color='#aaaaaa', fontsize=11)
    ax.set_ylabel('Feature 2', color='#aaaaaa', fontsize=11)
    ax.set_title(
        f'Kernel: {kernel.upper()}   |   C = {C}   |   γ = {gamma_display}',
        color='white', fontsize=12, pad=12
    )
    ax.tick_params(colors='#888888')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')

    # Legend — manually create colored patches
    class0_patch = mpatches.Patch(color='#4a9eff', label='Class 0')
    class1_patch = mpatches.Patch(color='#ff6b6b', label='Class 1')
    sv_patch     = mpatches.Patch(color='#ffd700', label=f'Support vectors ({len(clf.support_vectors_)})')
    ax.legend(
        handles=[class0_patch, class1_patch, sv_patch],
        facecolor='#1a1a2e', edgecolor='#333333',
        labelcolor='white', fontsize=9,
        loc='upper right'
    )

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# FUNCTION 3: get_kernel_explanation()
# ─────────────────────────────────────────────────────────────
# PURPOSE:
#   Returns plain-English explanations shown in the Streamlit info panel.
#   This is what makes the project educational, not just a pretty visual.
#
# RETURNS three separate strings:
#   kernel_text → explains what the current kernel is doing mathematically
#   c_note      → warns if C is extremely high or low
#   sv_note     → tells the user how many support vectors are active
# ─────────────────────────────────────────────────────────────

def get_kernel_explanation(kernel, C, gamma, n_support_vectors):

    explanations = {
        'linear': (
            "**Linear kernel** draws a straight line (flat hyperplane) between classes. "
            "Works perfectly when data is linearly separable. "
            "If the boundary looks wrong here, the data likely needs a curved boundary — try RBF."
        ),
        'rbf': (
            "**RBF (Radial Basis Function) kernel** maps data into infinite-dimensional space "
            "using Gaussian bumps centred on each point. This lets it draw curved, circular, "
            "or irregular boundaries. It's the most powerful general-purpose kernel. "
            f"γ = {gamma if isinstance(gamma, str) else round(gamma, 4)} controls how far each "
            "point's influence reaches — high γ fits tightly (risk of overfitting), "
            "low γ gives a smoother, broader boundary."
        ),
        'poly': (
            "**Polynomial kernel** computes similarity using polynomial combinations of features. "
            "Degree 2 gives parabolic boundaries, degree 3 gives cubic ones. "
            "Good when data has a clear polynomial structure."
        )
    }

    # Warn the user if C is at an extreme — helps them understand the C parameter
    if C >= 50:
        c_note = (
            "⚠️ **C is very high** — the model tolerates almost no misclassifications. "
            "The margin is narrow and the boundary hugs training data tightly. "
            "This can cause overfitting on noisy data."
        )
    elif C <= 0.1:
        c_note = (
            "ℹ️ **C is very low** — the model allows many points inside the margin. "
            "The boundary is smooth and wide but may misclassify some training points. "
            "This is a more regularized, forgiving model."
        )
    else:
        c_note = ""

    sv_note = (
        f"📌 **{n_support_vectors} support vectors** are defining this boundary (shown in gold). "
        "Only these points matter — removing all other points would not change the boundary at all."
    )

    return explanations.get(kernel, ""), c_note, sv_note