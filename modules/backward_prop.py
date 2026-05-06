"""
Backward Propagation Module - Neural Network Lab
Interactive backpropagation with gradient visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd


# ── Math helpers ──────────────────────────────────────────────────────────────
def sigmoid(x):    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def sig_deriv(x):  s = sigmoid(x); return s * (1 - s)
def relu(x):       return np.maximum(0, x)
def relu_d(x):     return (x > 0).astype(float)
def mse(y_hat, y): return np.mean((y_hat - y) ** 2)
def mse_d(y_hat, y): return 2 * (y_hat - y) / y.size


# ── Full backprop network ─────────────────────────────────────────────────────
class BackpropNet:
    def __init__(self, layer_sizes, lr=0.01):
        self.sizes = layer_sizes
        self.lr = lr
        self.weights = [np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.5
                        for i in range(len(layer_sizes)-1)]
        self.biases  = [np.zeros(layer_sizes[i+1])
                        for i in range(len(layer_sizes)-1)]
        self.history = {"loss": [], "grad_norms": []}

    def forward(self, X):
        self._activations = [X]
        self._zs = []
        a = X
        for W, b in zip(self.weights, self.biases):
            z = a @ W + b
            self._zs.append(z)
            a = sigmoid(z)
            self._activations.append(a)
        return a

    def backward(self, y):
        y_hat = self._activations[-1]
        delta = mse_d(y_hat, y) * sig_deriv(self._zs[-1])
        grads_w, grads_b = [], []
        for i in reversed(range(len(self.weights))):
            gw = self._activations[i].T @ delta / len(y)
            gb = delta.mean(axis=0)
            grads_w.insert(0, gw)
            grads_b.insert(0, gb)
            if i > 0:
                delta = (delta @ self.weights[i].T) * sig_deriv(self._zs[i-1])
        return grads_w, grads_b

    def step(self, X, y):
        y_hat = self.forward(X)
        loss = mse(y_hat, y.reshape(-1, 1) if y.ndim == 1 else y)
        gw, gb = self.backward(y.reshape(-1, 1) if y.ndim == 1 else y)
        gnorm = sum(np.linalg.norm(g) for g in gw)
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * gw[i]
            self.biases[i]  -= self.lr * gb[i]
        self.history["loss"].append(loss)
        self.history["grad_norms"].append(gnorm)
        return loss, gnorm, gw

    def train(self, X, y, epochs):
        for _ in range(epochs):
            self.step(X, y)


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## 🔄 Backpropagation Explorer")
    st.markdown("Understand how gradients flow backwards to train neural networks.")

    tabs = st.tabs(["Live Training", "Gradient Inspector", "Chain Rule Walkthrough", "Theory"])

    # ── Tab 1: Live Training ──────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### Setup")
            task   = st.selectbox("Task", ["XOR", "Regression (sine)", "Circle"], key="bp_task")
            h_size = st.slider("Hidden neurons", 4, 32, 8, key="bp_h")
            lr     = st.slider("Learning Rate", 0.001, 0.5, 0.01, 0.001, key="bp_lr")
            epochs = st.slider("Epochs", 100, 5000, 1000, 100, key="bp_ep")

        with col2:
            if st.button("▶  Run Backprop Training", use_container_width=True):
                from ui.components import phoenix_speak
                phoenix_speak(f"Running backpropagation for the {task} task. Backpropagation is the core algorithm for training neural networks. First, we calculate the error at the output. Then, we propagate this error backward through the layers, computing the gradient of the loss with respect to each weight. Finally, we adjust the weights using gradient descent to improve predictions.")
                
                np.random.seed(0)
                if task == "XOR":
                    X = np.array([[0,0],[0,1],[1,0],[1,1]] * 50
                                  + (np.random.randn(200, 2) * 0.1).tolist())
                    y = np.array([0,1,1,0] * 50 + [0,1,1,0] * 50)
                    net = BackpropNet([2, h_size, h_size, 1], lr)
                elif task == "Regression (sine)":
                    X = np.linspace(-np.pi, np.pi, 200).reshape(-1, 1)
                    y = np.sin(X).flatten()
                    net = BackpropNet([1, h_size, h_size, 1], lr)
                else:
                    t = np.linspace(0, 2*np.pi, 100)
                    X = np.vstack([
                        np.c_[0.5*np.cos(t)+np.random.randn(100)*0.05,
                              0.5*np.sin(t)+np.random.randn(100)*0.05],
                        np.c_[1.5*np.cos(t)+np.random.randn(100)*0.05,
                              1.5*np.sin(t)+np.random.randn(100)*0.05]])
                    y = np.array([0]*100 + [1]*100)
                    net = BackpropNet([2, h_size, h_size, 1], lr)

                with st.spinner("Training…"):
                    net.train(X, y, epochs)

                loss_hist = net.history["loss"]
                gnorm_hist = net.history["grad_norms"]

                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                fig.patch.set_facecolor('#0A0F1E')
                for ax in axes:
                    ax.set_facecolor('#0D1424')
                    ax.tick_params(colors='#8899AA')
                    for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')

                axes[0].plot(loss_hist, color='#FF6B9D', lw=2, label='MSE Loss')
                axes[0].fill_between(range(len(loss_hist)), loss_hist, alpha=0.2, color='#FF6B9D')
                axes[0].set_title("Training Loss", color='#E0E8F0')
                axes[0].set_xlabel("Epoch", color='#8899AA')
                axes[0].set_ylabel("Loss", color='#8899AA')
                axes[0].legend(facecolor='#0D1424', labelcolor='#E0E8F0')

                axes[1].plot(gnorm_hist, color='#FFD700', lw=2, label='Gradient Norm')
                axes[1].fill_between(range(len(gnorm_hist)), gnorm_hist, alpha=0.2, color='#FFD700')
                axes[1].set_title("Gradient Norm", color='#E0E8F0')
                axes[1].set_xlabel("Epoch", color='#8899AA')
                axes[1].set_ylabel("‖∇W‖", color='#8899AA')
                axes[1].legend(facecolor='#0D1424', labelcolor='#E0E8F0')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                final_loss = loss_hist[-1]
                init_loss  = loss_hist[0]
                improvement = (1 - final_loss/init_loss) * 100 if init_loss > 0 else 0
                st.info(f"**Final Loss:** {final_loss:.5f} | **Improvement:** {improvement:.1f}%")

                st.markdown(f"""
<div style="background:rgba(255,107,157,0.05);border:1px solid rgba(255,107,157,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FF6B9D;">The Backpropagation Algorithm (Step-by-Step):</b><br>
1. <b>Forward Prediction</b> — The AI takes the input and calculates a predicted value based on current weights.<br>
2. <b>Error Quantification</b> — We calculate the "Loss" (the mathematical difference between the guess and the truth).<br>
3. <b>Gradient Calculation</b> — The AI works backward from the output layer. It calculates how much each specific weight contributed to the final error.<br>
4. <b>Weight Optimization</b> — Every connection is adjusted slightly in the direction that reduces the error. This is called "Gradient Descent."<br>
5. <b>Training Convergence</b> — This process repeats {epochs} times. The "Loss Curve" (left) shows the error dropping from {init_loss:.5f} to {final_loss:.5f}.
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: Gradient Inspector ─────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Weight Gradient Magnitudes After One Backward Pass")
        np.random.seed(1)
        Xg = np.random.randn(10, 3)
        yg = (np.random.randn(10) > 0).astype(float)
        net2 = BackpropNet([3, 6, 4, 1], lr=0.01)
        loss2, gnorm2, gw2 = net2.step(Xg, yg)

        for i, g in enumerate(gw2):
            fig, ax = plt.subplots(figsize=(max(2, g.shape[1]), max(1, g.shape[0]//2 + 1)))
            fig.patch.set_facecolor('#0A0F1E')
            im = ax.imshow(np.abs(g), cmap='plasma', aspect='auto')
            plt.colorbar(im, ax=ax)
            ax.set_title(f"Layer {i+1} |∂L/∂W|", color='#E0E8F0', pad=8)
            ax.set_xlabel("Neurons out", color='#8899AA')
            ax.set_ylabel("Neurons in", color='#8899AA')
            ax.tick_params(colors='#8899AA')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown(f"""
<div style="background:rgba(255,215,0,0.05);border:1px solid rgba(255,215,0,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FFD700;">What are these maps showing? (The Power of Change)</b><br>
These heatmaps show which connections have the <b>most power</b> to fix the AI's mistakes. <br>
🔥 <b>Bright colors</b>: These connections are very important! Changing them even a little bit will dramatically improve the AI's score.<br>
🌑 <b>Dark colors</b>: These connections are doing fine or don't have much impact on the current mistake.<br>
By looking at these, we can see exactly where the "learning" is happening most intensely in the network's brain.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Chain Rule ─────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Chain Rule Step-by-Step")
        st.latex(r"\frac{\partial L}{\partial W^{[1]}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z^{[2]}} \cdot \frac{\partial z^{[2]}}{\partial a^{[1]}} \cdot \frac{\partial a^{[1]}}{\partial z^{[1]}} \cdot \frac{\partial z^{[1]}}{\partial W^{[1]}}")
        st.markdown("---")
        st.markdown("""
**Breaking it down:**

1. $\\frac{\\partial L}{\\partial \\hat{y}} = 2(\\hat{y} - y)$ — derivative of MSE loss

2. $\\frac{\\partial \\hat{y}}{\\partial z^{[2]}} = \\sigma'(z^{[2]}) = \\sigma(z^{[2]})(1 - \\sigma(z^{[2]}))$ — sigmoid derivative

3. $\\frac{\\partial z^{[2]}}{\\partial a^{[1]}} = W^{[2]}$ — linear layer, gradient is just weights

4. $\\frac{\\partial a^{[1]}}{\\partial z^{[1]}} = \\sigma'(z^{[1]})$ — sigmoid derivative (hidden layer)

5. $\\frac{\\partial z^{[1]}}{\\partial W^{[1]}} = x^T$ — linear layer, gradient is just inputs

These multiply together via the **chain rule** to get the final gradient.
""")

    # ── Tab 4: Theory ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
### Backpropagation Theory

**Goal:** Compute $\\frac{\\partial L}{\\partial W}$ for every weight in the network.

**Algorithm:**
1. **Forward pass** — compute all $z^{[l]}$ and $a^{[l]}$
2. **Compute loss** $L(\\hat{y}, y)$
3. **Backward pass** — propagate gradients from output to input
4. **Update weights** using gradient descent

### Gradient Descent Update
$$W^{[l]} \\leftarrow W^{[l]} - \\alpha \\frac{\\partial L}{\\partial W^{[l]}}$$

### Common Pitfalls
| Problem | Cause | Fix |
|---------|-------|-----|
| Vanishing gradients | Deep sigmoids | Use ReLU, batch norm |
| Exploding gradients | Large weights | Gradient clipping |
| Slow convergence | Bad LR | Learning rate scheduling |
| Overfitting | Too many params | Dropout, regularization |
""")