"""
CNN Visualizer Module - Neural Network Lab (Bonus)
Interactive CNN architecture builder and layer-by-layer visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st
import pandas as pd


def relu(x): return np.maximum(0, x)
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def max_pool2d(x, size=2):
    h, w = x.shape
    ph, pw = h//size*size, w//size*size
    return x[:ph, :pw].reshape(h//size, size, w//size, size).max(axis=(1,3))


def conv2d(x, kernel):
    kh, kw = kernel.shape
    ph, pw = kh//2, kw//2
    h, w = x.shape
    out = np.zeros_like(x, dtype=float)
    padded = np.pad(x.astype(float), ((ph,ph),(pw,pw)), mode='edge')
    for i in range(h):
        for j in range(w):
            out[i,j] = (padded[i:i+kh, j:j+kw] * kernel).sum()
    return out


CNN_FILTER_BANK = {
    "edge_v": np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float),
    "edge_h": np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float),
    "blur":   np.ones((3,3))/9,
    "sharp":  np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=float),
    "diag1":  np.array([[2,1,0],[1,0,-1],[0,-1,-2]], dtype=float),
    "diag2":  np.array([[0,1,2],[-1,0,1],[-2,-1,0]], dtype=float),
    "emboss": np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=float),
    "laplace":np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=float),
}


def generate_input(kind="stripes", size=32):
    img = np.zeros((size, size), dtype=float)
    h, w = size, size
    if kind == "stripes":
        for i in range(h): img[i, :] = (i//4) % 2
    elif kind == "checkerboard":
        for i in range(h):
            for j in range(w): img[i,j] = ((i//4 + j//4) % 2) * 0.9
    elif kind == "circle":
        Y, X = np.ogrid[:h, :w]
        img[(X-w//2)**2 + (Y-h//2)**2 < (min(h,w)//3)**2] = 1.0
    elif kind == "cross":
        img[h//2-2:h//2+2, :] = 1.0
        img[:, w//2-2:w//2+2] = 1.0
    elif kind == "diagonal":
        for i in range(h): img[i, min(i, w-1)] = 1.0
    elif kind == "random":
        np.random.seed(7)
        img = np.random.rand(h, w)
    return img


def run(example=False):
    st.markdown("## 🔭 CNN Architecture Visualizer")
    st.markdown("Build and visualize a CNN pipeline layer by layer.")

    tabs = st.tabs(["CNN Pipeline", "Feature Map Gallery", "Architecture Designer", "Theory"])

    # ── Tab 1: CNN Pipeline ───────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### Input Image")
            kind = st.selectbox("Image type", ["stripes", "checkerboard", "circle", "cross", "diagonal", "random"])
            size = st.select_slider("Size", options=[16, 32, 64], value=32)
            st.markdown("### Layers")
            n_conv = st.slider("Conv layers", 1, 4, 2)
            do_pool = st.checkbox("Add MaxPool after each Conv", value=True)
            act_fn  = st.selectbox("Activation", ["relu", "sigmoid"])

        with col2:
            inp = generate_input(kind, size)
            filter_names = list(CNN_FILTER_BANK.keys())

            # Build pipeline stages
            stages = [("Input", inp.copy())]
            current = inp.copy()
            for l in range(n_conv):
                fname = filter_names[l % len(filter_names)]
                K = CNN_FILTER_BANK[fname]
                fm = conv2d(current, K)
                fm = relu(fm) if act_fn == "relu" else sigmoid(fm)
                stages.append((f"Conv{l+1} ({fname})", fm.copy()))
                if do_pool and fm.shape[0] >= 2 and fm.shape[1] >= 2:
                    fm_pool = max_pool2d(fm)
                    stages.append((f"MaxPool{l+1}", fm_pool.copy()))
                    current = fm_pool
                else:
                    current = fm

            n_stages = len(stages)
            cols = min(n_stages, 4)
            rows = (n_stages + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
            fig.patch.set_facecolor('#0A0F1E')
            if rows == 1 and cols == 1:
                axes = [[axes]]
            elif rows == 1:
                axes = [axes]
            elif cols == 1:
                axes = [[a] for a in axes]
            ax_flat = [a for row in axes for a in (row if hasattr(row,'__iter__') else [row])]

            cmaps = ['gray', 'plasma', 'inferno', 'viridis', 'magma', 'cividis']
            for i, (name, feat) in enumerate(stages):
                feat_norm = (feat - feat.min()) / (feat.max() - feat.min() + 1e-9)
                ax_flat[i].imshow(feat_norm, cmap=cmaps[i % len(cmaps)])
                ax_flat[i].set_title(f"{name}\n{feat.shape[0]}×{feat.shape[1]}",
                                     color='#E0E8F0', fontsize=8)
                ax_flat[i].axis('off')
            for j in range(n_stages, len(ax_flat)):
                ax_flat[j].axis('off')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown(f"""
<div style="background:rgba(150,100,255,0.05);border:1px solid rgba(150,100,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#9664FF;">The CNN Processing Pipeline (Step-by-Step):</b><br>
1. <b>Input Generation</b> — A {size}x{size} grayscale image is generated. This serves as the raw signal for the network.<br>
2. <b>Feature Extraction (Conv)</b> — A 3x3 kernel slides over the image. It performs a dot product between the kernel weights and the pixel values to detect spatial features like edges.<br>
3. <b>Activation ({act_fn})</b> — The output is passed through a non-linear function to "activate" neurons that found a match.<br>
4. <b>Spatial Reduction (Pooling)</b> — To simplify the data, the AI picks the maximum value in every 2x2 area. This reduces the image resolution while preserving the core features.<br>
5. <b>Hierarchical Depth</b> — As data flows deeper, the resolution decreases but the "conceptual depth" increases. The AI starts seeing shapes instead of just lines.
</div>
""", unsafe_allow_html=True)

            # Show size reduction table
            st.markdown("### Spatial Dimension Reduction")
            size_data = [(name, f"{feat.shape[0]}×{feat.shape[1]}",
                          feat.shape[0]*feat.shape[1]) for name, feat in stages]
            df_sz = pd.DataFrame(size_data, columns=["Layer", "Size", "Total Pixels"])
            st.dataframe(df_sz, use_container_width=True, hide_index=True)

    # ── Tab 2: Feature Map Gallery ────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### All 8 CNN Filter Responses")
        base = generate_input("circle", 48)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        fig.patch.set_facecolor('#0A0F1E')
        axes_flat = axes.flatten()
        for i, (fname, K) in enumerate(CNN_FILTER_BANK.items()):
            fm = conv2d(base, K)
            fm = relu(fm)
            fm_n = (fm - fm.min()) / (fm.max() - fm.min() + 1e-9)
            axes_flat[i].imshow(fm_n, cmap='plasma')
            axes_flat[i].set_title(fname, color='#E0E8F0', fontsize=9)
            axes_flat[i].axis('off')
        plt.suptitle("CNN Filter Responses on Circle Input", color='#E0E8F0', fontsize=12, y=1.01)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown(f"""
<div style="background:rgba(255,107,157,0.05);border:1px solid rgba(255,107,157,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FF6B9D;">Internal Feature Map Analysis (Step-by-Step):</b><br>
1. <b>Filter Selectivity</b> — Each of the 8 boxes represents a different filter's output. Notice how some highlight vertical lines while others highlight horizontal ones.<br>
2. <b>Thresholding (ReLU)</b> — We apply a rule that zeros out all negative signals. This ensures the AI only "sees" the features that it is looking for.<br>
3. <b>Information Compression</b> — Notice that the background is mostly dark. The AI has successfully ignored the "noise" and kept only the important shape data.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Architecture Designer ──────────────────────────────────────────
    with tabs[2]:
        st.markdown("### CNN Architecture Block Diagram")
        n_blocks = st.slider("Number of Conv blocks", 1, 5, 3)
        filters_per_block = st.slider("Filters per block", 8, 128, 32, 8)

        fig, ax = plt.subplots(figsize=(n_blocks*3 + 2, 4))
        fig.patch.set_facecolor('#0A0F1E')
        ax.set_facecolor('#0A0F1E')
        ax.set_xlim(-0.5, n_blocks*3 + 1.5)
        ax.set_ylim(-1, 3)
        ax.axis('off')

        x = 0
        colors = ['#1E3A5F', '#2A4A7F', '#3A5A9F', '#4A6ABF', '#5A7ACF']
        block_labels = []

        # Input
        rect = patches.FancyBboxPatch((x, 0.5), 1.5, 1.5, boxstyle="round,pad=0.1",
                                       facecolor='#0D2137', edgecolor='#00BFFF', linewidth=2)
        ax.add_patch(rect)
        ax.text(x+0.75, 1.25, "Input\nImage", ha='center', va='center',
                color='#E0E8F0', fontsize=9, fontweight='bold')
        x += 2

        for i in range(n_blocks):
            # Arrow
            ax.annotate('', xy=(x+0.1, 1.25), xytext=(x-0.5, 1.25),
                        arrowprops=dict(arrowstyle='->', color='#00BFFF', lw=2))

            # Conv block
            for j in range(2):
                rect = patches.FancyBboxPatch((x+j*0.15, 0.3+j*0.1), 1.2, 1.7,
                                               boxstyle="round,pad=0.05",
                                               facecolor=colors[i % len(colors)],
                                               edgecolor='#FFD700', linewidth=1.5,
                                               alpha=0.9-j*0.2)
                ax.add_patch(rect)

            ax.text(x+0.75, 1.25, f"Conv{i+1}\n{filters_per_block*(2**min(i,3))}f\n3×3",
                    ha='center', va='center', color='white', fontsize=8, fontweight='bold')
            x += 1.5

            # MaxPool
            ax.annotate('', xy=(x+0.1, 1.25), xytext=(x-0.2, 1.25),
                        arrowprops=dict(arrowstyle='->', color='#8899AA', lw=1.5))
            rect = patches.FancyBboxPatch((x, 0.7), 0.7, 1.1, boxstyle="round,pad=0.05",
                                           facecolor='#1a2a1a', edgecolor='#00FF88', linewidth=1.5)
            ax.add_patch(rect)
            ax.text(x+0.35, 1.25, "Pool\n2×2", ha='center', va='center',
                    color='#00FF88', fontsize=7)
            x += 1.1

        # FC output
        ax.annotate('', xy=(x+0.1, 1.25), xytext=(x-0.3, 1.25),
                    arrowprops=dict(arrowstyle='->', color='#00BFFF', lw=2))
        rect = patches.FancyBboxPatch((x, 0.5), 1.3, 1.5, boxstyle="round,pad=0.1",
                                       facecolor='#2a1a3a', edgecolor='#FF6B9D', linewidth=2)
        ax.add_patch(rect)
        ax.text(x+0.65, 1.25, "FC\nOutput", ha='center', va='center',
                color='#FF6B9D', fontsize=9, fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Tab 4: Theory ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
### CNN Deep Dive

**Convolutional Layer**
- Applies learned filters (kernels) across the spatial dimension
- Detects local patterns: edges, textures, shapes
- Parameters shared across spatial positions → very efficient!

**Pooling Layer**
- Reduces spatial dimensions (typically by 2×)
- MaxPool: takes maximum in each window
- AvgPool: takes average
- Builds **translation invariance**

**Deep CNN Stack**
- Layer 1: Edges, colors
- Layer 2: Textures, corners
- Layer 3: Object parts
- Layer 4+: Object concepts

**Key CNN Hyperparameters**
| Param | Effect |
|-------|--------|
| Kernel size | Receptive field |
| Stride | Output spatial size |
| Padding | Preserve spatial size |
| Filters | Number of feature maps |
| Depth | Complexity of representations |
""")