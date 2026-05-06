"""
Computer Vision Hub Module - Neural Network Lab
Edge detection, filters, and CNN feature visualization
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageEnhance
import io


# ── Image filters (pure numpy + PIL) ─────────────────────────────────────────
def to_grayscale(img_array):
    if img_array.ndim == 3:
        return np.dot(img_array[..., :3], [0.299, 0.587, 0.114])
    return img_array


def convolve2d(img, kernel):
    """Manual 2D convolution."""
    kh, kw = kernel.shape
    ph, pw = kh//2, kw//2
    h, w = img.shape
    out = np.zeros_like(img, dtype=float)
    padded = np.pad(img.astype(float), ((ph,ph),(pw,pw)), mode='edge')
    for i in range(h):
        for j in range(w):
            out[i, j] = (padded[i:i+kh, j:j+kw] * kernel).sum()
    return out


def sobel_edges(gray):
    Kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float)
    Ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float)
    Gx = convolve2d(gray, Kx)
    Gy = convolve2d(gray, Ky)
    mag = np.hypot(Gx, Gy)
    return mag / mag.max()


def gaussian_blur(gray, sigma=1.5):
    size = int(6 * sigma + 1) | 1
    ax = np.arange(-(size//2), size//2 + 1)
    kernel_1d = np.exp(-ax**2 / (2*sigma**2))
    kernel_1d /= kernel_1d.sum()
    kernel = np.outer(kernel_1d, kernel_1d)
    return convolve2d(gray, kernel)


def sharpen(gray):
    K = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=float)
    out = convolve2d(gray, K)
    return np.clip(out, 0, 255) / 255.0


def emboss(gray):
    K = np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=float)
    out = convolve2d(gray, K) + 128
    return np.clip(out, 0, 255) / 255.0


# ── CNN feature map simulation ────────────────────────────────────────────────
CNN_KERNELS = {
    "Vertical Edges":    np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float),
    "Horizontal Edges":  np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float),
    "Diagonal (/)":      np.array([[0,1,2],[-1,0,1],[-2,-1,0]], dtype=float),
    "Diagonal (\\)":     np.array([[2,1,0],[1,0,-1],[0,-1,-2]], dtype=float),
    "Blur":              np.ones((3,3)) / 9,
    "Sharpen":           np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=float),
    "Laplacian":         np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=float),
    "Emboss":            np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=float),
}


def make_sample_image(shape=(64, 64), kind="geometric"):
    """Generate a synthetic test image."""
    img = np.zeros(shape, dtype=float)
    h, w = shape
    if kind == "geometric":
        img[h//4:3*h//4, w//4:3*w//4] = 0.8
        cy, cx = h//2, w//2
        Y, X = np.ogrid[:h, :w]
        mask = (X-cx)**2 + (Y-cy)**2 < (min(h,w)//4)**2
        img[mask] = 0.4
        img[10:20, :] = 1.0
        img[:, 10:20] = 0.6
    elif kind == "gradient":
        img = np.tile(np.linspace(0, 1, w), (h, 1))
    elif kind == "checkerboard":
        for i in range(h):
            for j in range(w):
                img[i,j] = ((i//8 + j//8) % 2) * 0.9
    return img


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## 👁️ Computer Vision Hub")
    st.markdown("Explore image filters, edge detection, and CNN feature maps.")

    tabs = st.tabs(["Image Filters", "CNN Feature Maps", "Kernel Explorer", "Theory"])

    # ── Tab 1: Image Filters ──────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### Image Source")
            source = st.radio("Source", ["Generated", "Upload your own"])
            if source == "Generated":
                kind   = st.selectbox("Pattern", ["geometric", "gradient", "checkerboard"])
                size   = st.slider("Size", 32, 128, 64, 8)
                gray_img = make_sample_image((size, size), kind)
            else:
                uploaded = st.file_uploader("Upload image", type=["png","jpg","jpeg"])
                if uploaded:
                    pil_img = Image.open(uploaded).convert("RGB").resize((128, 128))
                    gray_img = to_grayscale(np.array(pil_img)) / 255.0
                else:
                    gray_img = make_sample_image((64, 64), "geometric")

            filters_to_apply = st.multiselect(
                "Apply Filters",
                ["Original", "Gaussian Blur", "Sobel Edges", "Sharpen", "Emboss"],
                default=["Original", "Sobel Edges", "Gaussian Blur"]
            )

        with col2:
            filter_map = {
                "Original":      lambda g: g / g.max() if g.max() > 0 else g,
                "Gaussian Blur": lambda g: gaussian_blur(g * 255, sigma=2.0) / 255.0,
                "Sobel Edges":   sobel_edges,
                "Sharpen":       lambda g: sharpen(g * 255),
                "Emboss":        lambda g: emboss(g * 255),
            }
            n = len(filters_to_apply)
            if n > 0:
                cols = min(n, 3)
                rows = (n + cols - 1) // cols
                fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
                fig.patch.set_facecolor('#0A0F1E')
                if n == 1:
                    axes = [[axes]]
                elif rows == 1:
                    axes = [axes]
                ax_flat = [a for row in axes for a in (row if hasattr(row,'__iter__') else [row])]

                for i, fname in enumerate(filters_to_apply):
                    result = filter_map[fname](gray_img)
                    ax_flat[i].imshow(result, cmap='plasma', vmin=0, vmax=1)
                    ax_flat[i].set_title(fname, color='#E0E8F0', fontsize=9)
                    ax_flat[i].axis('off')
                for j in range(n, len(ax_flat)):
                    ax_flat[j].axis('off')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                st.markdown(f"""
<div style="background:rgba(255,215,0,0.05);border:1px solid rgba(255,215,0,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FFD700;">Mathematical Image Filtering (Step-by-Step):</b><br>
1. <b>Grayscale Conversion</b> — The image is simplified by removing color data, leaving a 2D grid of brightness values (0-255).<br>
2. <b>Kernel Application</b> — The selected filter uses a tiny matrix (Kernel). This grid slides across every pixel of the image.<br>
3. <b>Weighted Averaging (Convolution)</b> — For every pixel, the AI looks at the surrounding neighbors and calculates a new value based on the kernel's rules.<br>
4. <b>Smoothing (Blur)</b> — Blurring filters average out local pixels to reduce "noise" or sharp details.<br>
5. <b>Gradient Analysis (Edges)</b> — Edge filters look for sudden changes in brightness. Where the change is sharpest, the AI draws an edge.
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: CNN Feature Maps ───────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### CNN Layer 1 Feature Maps")
        st.markdown("See what different convolutional kernels detect in your image.")

        selected_kernels = st.multiselect(
            "Select kernels to visualize:",
            list(CNN_KERNELS.keys()),
            default=["Vertical Edges", "Horizontal Edges", "Blur", "Sharpen"]
        )

        if selected_kernels:
            base_img = make_sample_image((64, 64), "geometric")
            cols = 4
            rows = (len(selected_kernels) + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(12, rows*3))
            fig.patch.set_facecolor('#0A0F1E')
            if rows == 1:
                axes = [axes] if cols == 1 else [axes]
            ax_flat = [a for row in axes for a in (row if hasattr(row,'__iter__') else [row])]

            for i, kname in enumerate(selected_kernels):
                K = CNN_KERNELS[kname]
                fm = convolve2d(base_img * 255, K)
                fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-9)
                ax_flat[i].imshow(fm, cmap='inferno')
                ax_flat[i].set_title(kname, color='#E0E8F0', fontsize=8)
                ax_flat[i].axis('off')
            for j in range(len(selected_kernels), len(ax_flat)):
                ax_flat[j].axis('off')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown(f"""
<div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00FF88;">How CNN Layers Process Images (Step-by-Step):</b><br>
1. <b>Filter Banks</b> — In a real CNN, hundreds of different kernels run in parallel. Each kernel is trained to "see" a specific feature (like a curve or a line).<br>
2. <b>Feature Map Generation</b> — The results shown above are "Feature Maps." They represent the image after being filtered by the AI's internal detectors.<br>
3. <b>Pattern Activation</b> — Brighter areas in the feature map indicate that the specific filter has found a strong match in that part of the image.<br>
4. <b>Hierarchical Assembly</b> — Deep learning works by stacking these layers. The first layer finds lines, the next finds shapes, and the final layers recognize objects like faces or cars.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Kernel Explorer ────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Custom Kernel Designer")
        st.markdown("Design your own 3×3 convolution kernel and see the result:")

        default_kernel = [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
        kernel_vals = []
        for r in range(3):
            cols_k = st.columns(3)
            row_vals = []
            for c in range(3):
                v = cols_k[c].number_input(f"[{r},{c}]", value=float(default_kernel[r][c]),
                                            step=0.5, format="%.1f",
                                            key=f"k_{r}_{c}", label_visibility="collapsed")
                row_vals.append(v)
            kernel_vals.append(row_vals)

        K_custom = np.array(kernel_vals, dtype=float)
        base_img = make_sample_image((64, 64), "geometric")
        result = convolve2d(base_img * 255, K_custom)
        norm = (result - result.min()) / (result.max() - result.min() + 1e-9)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
        fig.patch.set_facecolor('#0A0F1E')
        ax1.imshow(base_img, cmap='gray')
        ax1.set_title("Original", color='#E0E8F0')
        ax1.axis('off')
        ax2.imshow(norm, cmap='plasma')
        ax2.set_title("After Custom Kernel", color='#E0E8F0')
        ax2.axis('off')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("**Kernel Matrix:**")
        st.dataframe(pd.DataFrame(K_custom, columns=["Col 0","Col 1","Col 2"],
                                  index=["Row 0","Row 1","Row 2"]),
                     use_container_width=True)

    # ── Tab 4: Theory ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
### Convolutional Neural Networks

CNNs are specialized for **grid-structured data** like images. They use:

**Convolutional layers** — apply learned filters to detect features:
$$\\text{output}[i,j] = \\sum_{m,n} \\text{input}[i+m, j+n] \\cdot \\text{kernel}[m,n]$$

**Pooling layers** — reduce spatial size, increase receptive field

**Fully connected layers** — make final predictions

### What Do Different Kernels Detect?
| Kernel | Detects |
|--------|---------|
| Sobel X | Vertical edges |
| Sobel Y | Horizontal edges |
| Gaussian | Smooth/blur (noise removal) |
| Laplacian | All edges |
| Sharpen | Edge enhancement |
""")

import pandas as pd