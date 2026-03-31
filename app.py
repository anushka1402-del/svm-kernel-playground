# ============================================================
# app.py — SVM Kernel Playground (Main Streamlit App)
# ============================================================
# This is the entry point of the project.
# Run it with:  streamlit run app.py
#
# WHAT THIS FILE DOES:
#   - Sets up the Streamlit page layout
#   - Shows a sidebar with all controls (kernel, C, gamma, presets)
#   - Lets the user load preset datasets
#   - Calls train_svm() and plot_boundary() from svm_utils.py
#   - Shows the plot + explanation panel
#
# STRUCTURE:
#   Section 1 → Page config + imports
#   Section 2 → Sidebar controls
#   Section 3 → Dataset loading (preset or session state)
#   Section 4 → Train SVM + show plot
#   Section 5 → Info / explanation panel
# ============================================================


# ─────────────────────────────────────────────────────────────
# SECTION 1: IMPORTS + PAGE CONFIG
# ─────────────────────────────────────────────────────────────
# We import our own modules (svm_utils, presets) along with
# standard libraries. Streamlit must be imported as 'st'.
# ─────────────────────────────────────────────────────────────

import streamlit as st
import numpy as np

# Our own files — make sure they are in the same folder as app.py
from svm_utils import train_svm, plot_boundary, get_kernel_explanation
from presets import get_preset, PRESET_NAMES

# st.set_page_config() MUST be the first Streamlit call in the file.
# layout="wide" gives us more horizontal space for the plot.
st.set_page_config(
    page_title="SVM Kernel Playground",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS — removes default Streamlit padding and styles the info boxes
st.markdown("""
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .info-box {
            background-color: #1a1a2e;
            border-left: 3px solid #4a9eff;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.9rem;
            color: #cccccc;
            line-height: 1.6;
        }
        .warn-box {
            background-color: #2a1a00;
            border-left: 3px solid #ffd700;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.9rem;
            color: #cccccc;
        }
        .sv-box {
            background-color: #1a2a1a;
            border-left: 3px solid #44ff88;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            font-size: 0.9rem;
            color: #cccccc;
        }
    </style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SECTION 2: SIDEBAR CONTROLS
# ─────────────────────────────────────────────────────────────
# The sidebar holds all the controls:
#   - Preset dataset selector
#   - Kernel selector (Linear / RBF / Poly)
#   - C slider
#   - Gamma slider (only shown for RBF/Poly)
#   - Degree slider (only shown for Poly)
#
# st.sidebar.* puts widgets in the left sidebar panel.
# Every time the user changes a widget, Streamlit re-runs
# the entire script from top to bottom automatically.
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 SVM Controls")
    st.markdown("---")

    # ── PRESET SELECTOR ──
    # st.selectbox gives a dropdown menu
    # PRESET_NAMES comes from presets.py: ["Linear (Blobs)", "Moons", "Circles"]
    st.subheader("📊 Dataset")
    selected_preset = st.selectbox(
        "Choose a preset dataset",
        options=PRESET_NAMES,
        index=1,          # default to "Moons" — most interesting for demos
        help="Each dataset is designed to show a different SVM behaviour"
    )

    st.markdown("---")

    # ── KERNEL SELECTOR ──
    # Radio buttons so user can switch kernel with one click
    st.subheader("⚙️ Kernel")
    kernel = st.radio(
        "Kernel type",
        options=["linear", "rbf", "poly"],
        index=1,          # default to RBF — the most powerful general kernel
        help="The kernel defines what kind of boundary SVM can draw"
    )

    st.markdown("---")

    # ── C PARAMETER ──
    # C controls the regularization strength.
    # We use a log scale (0.01 to 100) because C's effect is exponential.
    # st.slider returns the value the user selects.
    st.subheader("🎛️ Parameters")
    C = st.slider(
        "C — Regularization",
        min_value=0.01,
        max_value=100.0,
        value=1.0,
        step=0.01,
        help=(
            "High C → narrow margin, fits training data tightly (risk of overfitting)\n"
            "Low C  → wide margin, allows some misclassification (more generalized)"
        )
    )

    # ── GAMMA PARAMETER (RBF and Poly only) ──
    # Gamma controls how far each training point's influence reaches.
    # We only show this slider when the selected kernel actually uses it.
    # st.empty() is not needed — we just use an if block.
    gamma_value = 'scale'   # default — sklearn auto-computes gamma

    if kernel in ['rbf', 'poly']:
        use_custom_gamma = st.checkbox(
            "Set gamma manually",
            value=False,
            help="By default sklearn computes gamma automatically ('scale'). Enable this to set it manually."
        )
        if use_custom_gamma:
            gamma_value = st.slider(
                "Gamma",
                min_value=0.001,
                max_value=10.0,
                value=1.0,
                step=0.001,
                help=(
                    "High gamma → each point has very local influence (complex, tight boundary)\n"
                    "Low gamma  → each point influences a wider area (smoother boundary)"
                )
            )

    # ── DEGREE PARAMETER (Poly only) ──
    degree = 3   # default degree for polynomial kernel
    if kernel == 'poly':
        degree = st.slider(
            "Polynomial degree",
            min_value=2,
            max_value=6,
            value=3,
            step=1,
            help=(
                "Degree 2 → quadratic (parabolic boundary)\n"
                "Degree 3 → cubic\n"
                "Higher degrees = more complex boundary but risk of overfitting"
            )
        )

    st.markdown("---")
    st.caption("Built with scikit-learn + Streamlit")
    st.caption("🟡 Gold circles = support vectors")
    st.caption("--- = margin boundaries")
    st.caption("─── = decision boundary")


# ─────────────────────────────────────────────────────────────
# SECTION 3: PAGE HEADER + LOAD DATASET
# ─────────────────────────────────────────────────────────────
# We load the dataset chosen in the sidebar.
# get_preset() returns X, y, a description, and the recommended kernel.
# We show the description under the dataset name.
# ─────────────────────────────────────────────────────────────

st.title("SVM Kernel Playground")
st.markdown(
    "Draw your intuition for how **Support Vector Machines** work. "
    "Switch kernels and tune parameters — watch the decision boundary update instantly."
)

# Load the selected preset
# get_preset() is defined in presets.py
X, y, dataset_description, recommended_kernel = get_preset(selected_preset)

# Show dataset info
st.info(f"**{selected_preset}** — {dataset_description}")

# Tip if user is not on the recommended kernel
if kernel != recommended_kernel:
    st.warning(
        f"💡 This dataset is best demonstrated with the **{recommended_kernel.upper()}** kernel. "
        f"Try switching to it and see how the boundary changes!"
    )


# ─────────────────────────────────────────────────────────────
# SECTION 4: TRAIN SVM + DISPLAY PLOT
# ─────────────────────────────────────────────────────────────
# We wrap training in a try/except because:
#   - SVM can fail if all points are the same class
#   - SVM can fail with extreme parameter values
#
# st.columns() splits the page into side-by-side sections.
# col1 gets the plot (wider), col2 gets the explanation panel.
# ─────────────────────────────────────────────────────────────

# Create two columns: plot on the left (60%), info on the right (40%)
col1, col2 = st.columns([6, 4])

with col1:
    try:
        # Check that we have at least 2 points from each class
        # (SVM needs both classes to train)
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            st.error("Dataset must contain at least 2 classes. This should not happen with presets — please reload.")
        else:
            # TRAIN THE SVM
            # train_svm() is imported from svm_utils.py
            # Returns the trained classifier and the scaler
            clf, scaler = train_svm(
                X, y,
                kernel=kernel,
                C=C,
                gamma=gamma_value,
                degree=degree
            )

            # PLOT THE DECISION BOUNDARY
            # plot_boundary() returns a matplotlib figure
            # st.pyplot() renders it in Streamlit
            fig = plot_boundary(
                clf, scaler, X, y,
                kernel=kernel,
                C=C,
                gamma=gamma_value
            )
            st.pyplot(fig)

            # Show quick stats below the plot
            n_sv = len(clf.support_vectors_)
            total_points = len(X)

            stats_col1, stats_col2, stats_col3 = st.columns(3)
            stats_col1.metric("Total points", total_points)
            stats_col2.metric("Support vectors", n_sv)
            stats_col3.metric(
                "SV ratio",
                f"{(n_sv / total_points * 100):.1f}%",
                help="Percentage of training points that are support vectors. Lower = cleaner separation."
            )

    except Exception as e:
        st.error(f"SVM training failed: {str(e)}")
        st.info("This can happen with extreme parameter values. Try adjusting C or gamma.")


# ─────────────────────────────────────────────────────────────
# SECTION 5: EXPLANATION PANEL (right column)
# ─────────────────────────────────────────────────────────────
# get_kernel_explanation() from svm_utils.py returns three strings:
#   kernel_text → what the kernel is doing
#   c_note      → warning if C is at extreme
#   sv_note     → how many support vectors and what they mean
#
# We show these in styled info boxes using HTML (unsafe_allow_html=True)
# ─────────────────────────────────────────────────────────────

with col2:
    st.subheader("📖 What's happening?")

    try:
        kernel_text, c_note, sv_note = get_kernel_explanation(
            kernel=kernel,
            C=C,
            gamma=gamma_value,
            n_support_vectors=len(clf.support_vectors_)
        )

        # Kernel explanation box
        st.markdown(
            f'<div class="info-box">{kernel_text}</div>',
            unsafe_allow_html=True
        )

        # C warning box (only shown if C is extreme)
        if c_note:
            st.markdown(
                f'<div class="warn-box">{c_note}</div>',
                unsafe_allow_html=True
            )

        # Support vector info box
        st.markdown(
            f'<div class="sv-box">{sv_note}</div>',
            unsafe_allow_html=True
        )

    except Exception:
        # clf may not exist if training failed — skip explanation panel gracefully
        st.info("Train the model first to see explanations.")

    # ── WHAT TO TRY SECTION ──
    # Guide the user on what to experiment with next.
    # This is what makes the app educational, not just visual.
    st.markdown("---")
    st.subheader("🧪 Try this")

    if kernel == 'linear':
        st.markdown("""
        1. Load the **Moons** dataset — watch the linear kernel fail
        2. Switch to **RBF** — boundary curves to fit the data
        3. Come back to Linear + **increase C** — see the margin narrow
        """)
    elif kernel == 'rbf':
        st.markdown("""
        1. Load **Circles** — RBF draws a perfect circular boundary
        2. Drag **gamma** high (5–10) — boundary hugs each point tightly
        3. Drag **gamma** low (0.01) — boundary becomes very smooth
        4. Try **C = 0.01** — wide margin, some misclassifications allowed
        """)
    elif kernel == 'poly':
        st.markdown("""
        1. Try **degree = 2** on Moons — parabolic boundary
        2. Try **degree = 5** — very complex, likely overfitting
        3. Compare with RBF on the same dataset — which fits better?
        """)

    # ── CONCEPT REMINDER ──
    st.markdown("---")
    st.subheader("💡 Key concept")
    st.markdown("""
    **Support vectors** (gold circles) are the only training points
    that actually define the boundary. If you removed every other point,
    the boundary would stay exactly the same.

    This is what makes SVMs powerful — they ignore most of the data
    and focus only on the hardest, most informative points.
    """)