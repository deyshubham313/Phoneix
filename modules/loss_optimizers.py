"""
Loss Functions & Optimizers Module - Neural Network Lab (Bonus)
Interactive comparison of loss functions and gradient descent optimizers
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd


# ── Loss Functions ────────────────────────────────────────────────────────────
def mse(y, yhat):      return np.mean((y - yhat)**2)
def mae(y, yhat):      return np.mean(np.abs(y - yhat))
def huber(y, yhat, d=1.0):
    e = y - yhat
    return np.where(np.abs(e) <= d, 0.5*e**2, d*(np.abs(e) - 0.5*d)).mean()
def bce(y, yhat):
    yhat = np.clip(yhat, 1e-7, 1-1e-7)
    return -np.mean(y*np.log(yhat) + (1-y)*np.log(1-yhat))
def focal(y, yhat, gamma=2.0):
    yhat = np.clip(yhat, 1e-7, 1-1e-7)
    pt = np.where(y==1, yhat, 1-yhat)
    return -np.mean((1-pt)**gamma * np.log(pt))


# ── Optimizers ────────────────────────────────────────────────────────────────
def beale_function(x, y):
    return ((1.5 - x + x*y)**2 + (2.25 - x + x*y**2)**2 + (2.625 - x + x*y**3)**2)

def grad_beale(x, y):
    a = 1.5 - x + x*y
    b = 2.25 - x + x*y**2
    c = 2.625 - x + x*y**3
    dx = 2*a*(-1+y) + 2*b*(-1+y**2) + 2*c*(-1+y**3)
    dy = 2*a*x + 2*b*2*x*y + 2*c*3*x*y**2
    return dx, dy


def run_optimizer(name, x0, y0, lr=0.01, steps=200):
    x, y = x0, y0
    path = [(x, y)]
    m_x = m_y = v_x = v_y = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps+1):
        dx, dy = grad_beale(x, y)
        if name == "SGD":
            x -= lr * dx; y -= lr * dy
        elif name == "Momentum":
            m_x = 0.9*m_x + lr*dx; m_y = 0.9*m_y + lr*dy
            x -= m_x; y -= m_y
        elif name == "RMSProp":
            v_x = 0.9*v_x + 0.1*dx**2; v_y = 0.9*v_y + 0.1*dy**2
            x -= lr * dx / (np.sqrt(v_x)+eps)
            y -= lr * dy / (np.sqrt(v_y)+eps)
        elif name == "Adam":
            m_x = beta1*m_x + (1-beta1)*dx; m_y = beta1*m_y + (1-beta1)*dy
            v_x = beta2*v_x + (1-beta2)*dx**2; v_y = beta2*v_y + (1-beta2)*dy**2
            mxc = m_x/(1-beta1**t); myc = m_y/(1-beta1**t)
            vxc = v_x/(1-beta2**t); vyc = v_y/(1-beta2**t)
            x -= lr * mxc / (np.sqrt(vxc)+eps)
            y -= lr * myc / (np.sqrt(vyc)+eps)
        path.append((x, y))
    return np.array(path)


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## 📉 Loss Functions & Optimizers")
    st.markdown("Understand how different losses and optimizers behave.")

    tabs = st.tabs(["Loss Functions", "Optimizer Comparison", "Loss Landscape", "Theory"])

    # ── Tab 1: Loss Functions ─────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            task = st.radio("Task Type", ["Regression", "Classification"])
            noise = st.slider("Noise level", 0.0, 1.0, 0.2, 0.05)
            np.random.seed(42)
            n = 100
            x_data = np.linspace(-3, 3, n)

            if task == "Regression":
                y_true = np.sin(x_data) + noise * np.random.randn(n)
                y_pred = np.sin(x_data) + 0.3 * noise * np.random.randn(n)
                losses = {
                    "MSE":   mse(y_true, y_pred),
                    "MAE":   mae(y_true, y_pred),
                    "Huber": huber(y_true, y_pred),
                }
            else:
                y_true = (x_data > 0).astype(float)
                y_pred = sigmoid(x_data + noise * np.random.randn(n))
                losses = {
                    "BCE":        bce(y_true, y_pred),
                    "Focal (γ=2)": focal(y_true, y_pred, 2.0),
                    "Focal (γ=5)": focal(y_true, y_pred, 5.0),
                }

            st.markdown("### Loss Values")
            for name, val in losses.items():
                st.metric(name, f"{val:.4f}")

        with col2:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            fig.patch.set_facecolor('#0A0F1E')
            for ax in axes:
                ax.set_facecolor('#0D1424')
                ax.tick_params(colors='#8899AA')
                for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')

            if task == "Regression":
                axes[0].scatter(x_data, y_true, s=8, alpha=0.6, color='#00BFFF', label='True')
                axes[0].scatter(x_data, y_pred, s=8, alpha=0.6, color='#FF6B9D', label='Pred')
                axes[0].legend(facecolor='#0D1424', labelcolor='#E0E8F0')
                axes[0].set_title("Predictions vs Truth", color='#E0E8F0')

                errors = np.linspace(-3, 3, 300)
                axes[1].plot(errors, errors**2, color='#00BFFF', lw=2, label='MSE')
                axes[1].plot(errors, np.abs(errors), color='#FF6B9D', lw=2, label='MAE')
                d = 1.0
                huber_vals = np.where(np.abs(errors)<=d, 0.5*errors**2, d*(np.abs(errors)-0.5*d))
                axes[1].plot(errors, huber_vals, color='#FFD700', lw=2, label='Huber')
                axes[1].legend(facecolor='#0D1424', labelcolor='#E0E8F0')
                axes[1].set_title("Loss Function Shapes", color='#E0E8F0')
            else:
                axes[0].plot(x_data, y_true, color='#00BFFF', lw=2, label='True labels')
                axes[0].plot(x_data, y_pred, color='#FF6B9D', lw=2, label='Predicted prob')
                axes[0].legend(facecolor='#0D1424', labelcolor='#E0E8F0')
                axes[0].set_title("Probabilities", color='#E0E8F0')

                p = np.linspace(0.01, 0.99, 300)
                bce_v = -(np.log(p))
                focal2 = -((1-p)**2 * np.log(p))
                focal5 = -((1-p)**5 * np.log(p))
                axes[1].plot(p, bce_v, color='#00BFFF', lw=2, label='BCE')
                axes[1].plot(p, focal2, color='#FF6B9D', lw=2, label='Focal γ=2')
                axes[1].plot(p, focal5, color='#FFD700', lw=2, label='Focal γ=5')
                axes[1].set_ylim(0, 5)
                axes[1].legend(facecolor='#0D1424', labelcolor='#E0E8F0')
                axes[1].set_title("Loss vs Predicted Probability (y=1)", color='#E0E8F0')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown(f"""
<div style="background:rgba(255,107,157,0.05);border:1px solid rgba(255,107,157,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FF6B9D;">Mathematical Loss Measurement (Step-by-Step):</b><br>
1. <b>Prediction Mapping</b> — The AI's continuous predictions (pink) are compared against the ground truth data (blue).<br>
2. <b>Loss Function Calculation</b> — We use a formula like <b>MSE</b> (Mean Squared Error) to calculate the "Distance" between the guess and the truth.<br>
3. <b>Penalization Strategy</b> — Large errors are penalized much more heavily than small ones in MSE. This forces the AI to fix big mistakes first.<br>
4. <b>Optimization Target</b> — The AI's ultimate goal is to find the set of weights that reduces this "Loss" value to zero.
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: Optimizer Comparison ───────────────────────────────────────────
    with tabs[1]:
        col1, col2 = st.columns([1, 2])
        with col1:
            lr = st.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001, key="opt_lr")
            steps = st.slider("Steps", 50, 500, 200, 50, key="opt_steps")
            selected_opts = st.multiselect("Optimizers", ["SGD", "Momentum", "RMSProp", "Adam"],
                                           default=["SGD", "Adam"])
            x0, y0 = st.slider("Start X", -4.0, 4.0, 3.0, 0.1), st.slider("Start Y", -4.0, 4.0, 0.5, 0.1)

        with col2:
            if selected_opts:
                xr = np.linspace(-4.5, 4.5, 200)
                yr = np.linspace(-4.5, 4.5, 200)
                XX, YY = np.meshgrid(xr, yr)
                ZZ = beale_function(XX, YY)
                ZZ_log = np.log1p(np.clip(ZZ, 0, 1e5))

                fig, ax = plt.subplots(figsize=(8, 7))
                fig.patch.set_facecolor('#0A0F1E')
                ax.set_facecolor('#0A0F1E')
                ax.contourf(XX, YY, ZZ_log, levels=30, cmap='inferno', alpha=0.8)
                ax.contour(XX, YY, ZZ_log, levels=15, colors='white', alpha=0.2, linewidths=0.5)
                ax.scatter([3.0], [0.5], color='white', s=80, zorder=10, marker='*', label='Start')
                ax.scatter([3.0], [0.5], color='#00FF88', s=200, zorder=10, marker='*', label='Minimum (3, 0.5)')

                colors_map = {"SGD":"#00BFFF","Momentum":"#FF6B9D","RMSProp":"#FFD700","Adam":"#00FF88"}
                for opt in selected_opts:
                    path = run_optimizer(opt, x0, y0, lr=lr, steps=steps)
                    ax.plot(path[:,0], path[:,1], '-o', color=colors_map[opt],
                            markersize=2, linewidth=2, alpha=0.9, label=opt)
                    ax.scatter(path[-1,0], path[-1,1], color=colors_map[opt], s=100, zorder=8, marker='X')

                ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5)
                ax.set_title("Optimizer Paths on Beale Function", color='#E0E8F0', fontsize=12)
                ax.tick_params(colors='#8899AA')
                for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')
                ax.legend(facecolor='#0A0F1E', labelcolor='#E0E8F0', fontsize=9)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                st.markdown(f"""
<div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00FF88;">Optimizer Convergence Analysis (Step-by-Step):</b><br>
1. <b>Initial State</b> — Multiple optimizers (SGD, Adam, etc.) start at the same random point on the mathematical landscape.<br>
2. <b>Gradient Traversal</b> — Each algorithm calculates the "Slope" (gradient) of the error function and moves "Downhill."<br>
3. <b>Momentum & Speed</b> — <b>Adam</b> uses a moving average of previous steps to build speed and avoid getting stuck in small local pits.<br>
4. <b>Final Destination</b> — The goal is to reach the global minimum (the gold star). The path lines show how efficiently each method reached the target.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Loss Landscape ─────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### 3D Loss Landscape")
        func_name = st.selectbox("Function", ["Beale", "Rosenbrock", "Himmelblau"])
        res = st.slider("Resolution", 20, 100, 50, 10)

        xr = np.linspace(-4, 4, res)
        yr = np.linspace(-4, 4, res)
        XX, YY = np.meshgrid(xr, yr)

        if func_name == "Beale":
            ZZ = np.log1p(np.clip(beale_function(XX, YY), 0, 1e5))
            title = "Beale Function (log scale)"
        elif func_name == "Rosenbrock":
            ZZ = np.log1p((1-XX)**2 + 100*(YY-XX**2)**2)
            title = "Rosenbrock Function (log scale)"
        else:
            ZZ = (XX**2 + YY - 11)**2 + (XX + YY**2 - 7)**2
            title = "Himmelblau Function"

        fig = plt.figure(figsize=(10, 6))
        fig.patch.set_facecolor('#0A0F1E')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('#0A0F1E')
        surf = ax.plot_surface(XX, YY, ZZ, cmap='plasma', alpha=0.85, linewidth=0)
        ax.set_title(title, color='#E0E8F0', pad=15)
        ax.tick_params(colors='#8899AA')
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
        fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown(f"""
<div style="background:rgba(150,100,255,0.05);border:1px solid rgba(150,100,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#9664FF;">Understanding the Loss Landscape (Step-by-Step):</b><br>
1. <b>Mathematical Terrain</b> — This 3D surface represents every possible error level for different weight combinations. "Hills" are high error, "Valleys" are low error.<br>
2. <b>Global vs. Local Minima</b> — The deepest valley is the perfect solution. Shallow valleys are "Traps" where the AI might stop learning too early.<br>
3. <b>The Gradient Signal</b> — At any point, the AI calculates the "Slope" (the Gradient). It uses this direction to decide where to take its next step.<br>
4. <b>High-Dimensional Reality</b> — While we see 3D here, a real neural network has millions of dimensions, making this landscape incredibly complex.
</div>
""", unsafe_allow_html=True)

    # ── Tab 4: Theory ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
### Loss Functions

| Loss | Formula | Best For |
|------|---------|---------|
| MSE | $\\frac{1}{n}\\sum(y-\\hat{y})^2$ | Regression, normal errors |
| MAE | $\\frac{1}{n}\\sum\\|y-\\hat{y}\\|$ | Regression, outlier-robust |
| Huber | Mix of MSE+MAE | Regression with outliers |
| BCE | $-[y\\log\\hat{p} + (1-y)\\log(1-\\hat{p})]$ | Binary classification |
| Focal | $(1-p_t)^\\gamma BCE$ | Imbalanced datasets |

### Optimizers

**SGD:** Vanilla gradient descent. Simple but slow.

**Momentum:** Accumulates velocity. Faster, escapes local minima.

**RMSProp:** Adapts learning rate per parameter. Good for non-stationary.

**Adam:** Combines momentum + RMSProp. Usually best default choice.
$$\\theta \\leftarrow \\theta - \\frac{\\alpha \\hat{m}}{\\sqrt{\\hat{v}} + \\epsilon}$$
""")


def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500)))