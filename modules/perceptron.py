"""
Perceptron Module - Neural Network Lab
Single-layer and multi-layer perceptron implementations
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import streamlit as st
import pandas as pd
import io, base64


# ── Activation functions ──────────────────────────────────────────────────────
def step(x):       return np.where(x >= 0, 1, 0)
def sigmoid(x):    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def relu(x):       return np.maximum(0, x)
def tanh(x):       return np.tanh(x)

ACTIVATIONS = {"Step": step, "Sigmoid": sigmoid, "ReLU": relu, "Tanh": tanh}


class Perceptron:
    """Classic single-layer perceptron with configurable activation."""

    def __init__(self, lr=0.1, epochs=100, activation="Step"):
        self.lr = lr
        self.epochs = epochs
        self.activation = ACTIVATIONS.get(activation, step)
        self.weights = None
        self.bias = 0.0
        self.errors_ = []

    def fit(self, X, y):
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.errors_ = []
        for _ in range(self.epochs):
            errs = 0
            for xi, yi in zip(X, y):
                pred = self.activation(np.dot(xi, self.weights) + self.bias)
                delta = self.lr * (yi - pred)
                self.weights += delta * xi
                self.bias    += delta
                errs += int(delta != 0)
            self.errors_.append(errs)
        return self

    def predict(self, X):
        return self.activation(np.dot(X, self.weights) + self.bias)

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


class MLP:
    """Simple multi-layer perceptron (numpy only, no external DL libs)."""

    def __init__(self, layer_sizes, lr=0.01, epochs=500):
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.epochs = epochs
        self.weights = []
        self.biases = []
        self.loss_history = []

    def _init_params(self, n_input):
        sizes = [n_input] + self.layer_sizes
        self.weights = [np.random.randn(sizes[i], sizes[i+1]) * 0.1
                        for i in range(len(sizes)-1)]
        self.biases  = [np.zeros(sizes[i+1]) for i in range(len(sizes)-1)]

    def _sigmoid(self, x):  return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    def _sig_d(self, x):    s = self._sigmoid(x); return s * (1 - s)

    def _forward(self, X):
        activations, zs = [X], []
        for W, b in zip(self.weights, self.biases):
            z = activations[-1] @ W + b
            zs.append(z)
            activations.append(self._sigmoid(z))
        return activations, zs

    def _backward(self, activations, zs, y):
        m = y.shape[0]
        delta = (activations[-1] - y) * self._sig_d(zs[-1])
        grads_w, grads_b = [], []
        for i in reversed(range(len(self.weights))):
            gw = activations[i].T @ delta / m
            gb = delta.mean(axis=0)
            grads_w.insert(0, gw)
            grads_b.insert(0, gb)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self._sig_d(zs[i-1])
        return grads_w, grads_b

    def fit(self, X, y):
        if y.ndim == 1: y = y.reshape(-1, 1)
        self._init_params(X.shape[1])
        self.loss_history = []
        for _ in range(self.epochs):
            acts, zs = self._forward(X)
            loss = np.mean((acts[-1] - y) ** 2)
            self.loss_history.append(loss)
            gw, gb = self._backward(acts, zs, y)
            for i in range(len(self.weights)):
                self.weights[i] -= self.lr * gw[i]
                self.biases[i]  -= self.lr * gb[i]
        return self

    def predict(self, X):
        acts, _ = self._forward(X)
        return acts[-1]

    def predict_class(self, X):
        return (self.predict(X) >= 0.5).astype(int).flatten()


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## 🧠 Perceptron Lab")
    st.markdown("Explore single-layer and multi-layer perceptrons with live training.")

    tabs = st.tabs(["Single Perceptron", "Multi-Layer Perceptron (MLP)", "Theory"])

    # ── Tab 1: Single Perceptron ──────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### Parameters")
            dataset  = st.selectbox("Dataset", ["AND Gate", "OR Gate", "XOR Gate", "Custom"])
            activ    = st.selectbox("Activation", list(ACTIVATIONS.keys()))
            lr       = st.slider("Learning Rate", 0.001, 1.0, 0.1, 0.001)
            epochs   = st.slider("Epochs", 10, 500, 100, 10)

            if dataset == "AND Gate":
                X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
                y = np.array([0,0,0,1], dtype=float)
            elif dataset == "OR Gate":
                X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
                y = np.array([0,1,1,1], dtype=float)
            elif dataset == "XOR Gate":
                X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
                y = np.array([0,1,1,0], dtype=float)
            else:
                n = st.slider("Samples", 20, 200, 60, 10)
                np.random.seed(42)
                X = np.random.randn(n, 2)
                y = (X[:,0] + X[:,1] > 0).astype(float)

        with col2:
            if st.button("▶  Train Perceptron", use_container_width=True):
                from ui.components import phoenix_speak
                phoenix_speak(f"Starting single-layer perceptron training on the {dataset} dataset. A perceptron is the simplest form of an artificial neuron. It takes inputs, multiplies them by weights, adds a bias, and passes the result through an {activ} activation function. Watch the decision boundary update as it learns to separate the classes.")
                
                p = Perceptron(lr=lr, epochs=epochs, activation=activ)
                p.fit(X, y)
                acc = p.score(X, y)
                st.success(f"Training Accuracy: **{acc*100:.1f}%**")

                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                fig.patch.set_facecolor('#0A0F1E')
                for ax in axes:
                    ax.set_facecolor('#0D1424')
                    ax.tick_params(colors='#8899AA')
                    for spine in ax.spines.values():
                        spine.set_edgecolor('#1E2D40')

                # Decision boundary
                ax = axes[0]
                if X.shape[1] == 2:
                    x_min, x_max = X[:, 0].min()-0.5, X[:, 0].max()+0.5
                    y_min, y_max = X[:, 1].min()-0.5, X[:, 1].max()+0.5
                    xx, yy = np.meshgrid(np.linspace(x_min,x_max,200),
                                         np.linspace(y_min,y_max,200))
                    Z = p.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.4, cmap=ListedColormap(['#1a3a5c','#5c1a3a']))
                scatter = ax.scatter(X[:,0], X[:,1], c=y, cmap=ListedColormap(['#00BFFF','#FF6B9D']),
                                     s=80, edgecolors='white', linewidth=0.5, zorder=5)
                ax.set_title("Decision Boundary", color='#E0E8F0', fontsize=11)

                # Error curve
                axes[1].plot(p.errors_, color='#00BFFF', linewidth=2)
                axes[1].fill_between(range(len(p.errors_)), p.errors_, alpha=0.2, color='#00BFFF')
                axes[1].set_title("Misclassifications per Epoch", color='#E0E8F0', fontsize=11)
                axes[1].set_xlabel("Epoch", color='#8899AA')
                axes[1].set_ylabel("Errors", color='#8899AA')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                st.markdown(f"**Weights:** `{p.weights}` | **Bias:** `{p.bias:.4f}`")

                st.markdown(f"""
<div style="background:rgba(0,191,255,0.05);border:1px solid rgba(0,191,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00BFFF;">The AI Training Process (Step-by-Step):</b><br>
1. <b>Data Input</b> — The <b>{dataset}</b> dataset is fed into the Perceptron. Each point has two coordinates (X and Y).<br>
2. <b>Initial Guess</b> — The AI starts with random weights (connections). It calculates a score: <code>sum(Weight * Input) + Bias</code>.<br>
3. <b>Error Detection</b> — The AI compares its guess to the actual answer. If it made a mistake, it calculates the "Error" value.<br>
4. <b>Weight Adjustment</b> — The AI slightly nudges its weights to reduce that specific mistake. This is where the actual "learning" happens.<br>
5. <b>Repetition</b> — This cycle repeats for {epochs} epochs. Each round, the "Decision Boundary" line (left) shifts to better separate the Blue and Pink groups.
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: MLP ────────────────────────────────────────────────────────────
    with tabs[1]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### MLP Architecture")
            h1   = st.slider("Hidden Layer 1 neurons", 2, 32, 8)
            h2   = st.slider("Hidden Layer 2 neurons", 0, 32, 4)
            lr2  = st.slider("Learning Rate", 0.001, 0.5, 0.01, 0.001, key="mlp_lr")
            ep2  = st.slider("Epochs", 100, 2000, 500, 100, key="mlp_ep")
            task = st.selectbox("Task", ["XOR Classification", "Circle Dataset", "Spiral Dataset"])

        with col2:
            if st.button("▶  Train MLP", use_container_width=True):
                from ui.components import phoenix_speak
                phoenix_speak(f"Initiating Multi-Layer Perceptron training for {task}. Unlike a single perceptron, this network has hidden layers of neurons. These hidden layers allow it to combine features and learn complex, non-linear boundaries. Notice how the network forms curved decision regions to correctly classify the data.")
                np.random.seed(0)
                if task == "XOR Classification":
                    X2 = np.array([[0,0],[0,1],[1,0],[1,1]]*25 + np.random.randn(100,2)*0.2)
                    y2 = np.array([0,1,1,0]*25)
                elif task == "Circle Dataset":
                    t = np.linspace(0, 2*np.pi, 100)
                    X2 = np.vstack([np.c_[np.cos(t)*r + np.random.randn(100)*0.1,
                                          np.sin(t)*r + np.random.randn(100)*0.1]
                                    for r in [0.5, 1.5]])
                    y2 = np.array([0]*100 + [1]*100)
                else:  # Spiral
                    n = 100
                    theta = np.sqrt(np.random.rand(n)) * 2 * np.pi
                    r1 = 2*theta + np.pi; r2 = -2*theta - np.pi
                    X2 = np.vstack([np.c_[r1*np.sin(theta)+np.random.randn(n)*0.5,
                                          r1*np.cos(theta)+np.random.randn(n)*0.5],
                                    np.c_[r2*np.sin(theta)+np.random.randn(n)*0.5,
                                          r2*np.cos(theta)+np.random.randn(n)*0.5]])
                    y2 = np.array([0]*n + [1]*n)

                layers = [h1] + ([h2] if h2 > 0 else []) + [1]
                mlp = MLP(layers, lr=lr2, epochs=ep2)
                with st.spinner("Training MLP…"):
                    mlp.fit(X2, y2)
                acc2 = np.mean(mlp.predict_class(X2) == y2)
                st.success(f"Training Accuracy: **{acc2*100:.1f}%**")

                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                fig.patch.set_facecolor('#0A0F1E')
                for ax in axes:
                    ax.set_facecolor('#0D1424')
                    ax.tick_params(colors='#8899AA')
                    for spine in ax.spines.values():
                        spine.set_edgecolor('#1E2D40')

                xmin, xmax = X2[:,0].min()-1, X2[:,0].max()+1
                ymin, ymax = X2[:,1].min()-1, X2[:,1].max()+1
                xx, yy = np.meshgrid(np.linspace(xmin,xmax,150), np.linspace(ymin,ymax,150))
                Z = mlp.predict_class(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
                axes[0].contourf(xx,yy,Z,alpha=0.4,cmap=ListedColormap(['#1a3a5c','#5c1a3a']))
                axes[0].scatter(X2[:,0],X2[:,1],c=y2,cmap=ListedColormap(['#00BFFF','#FF6B9D']),
                                s=30,edgecolors='white',linewidth=0.3)
                axes[0].set_title("MLP Decision Boundary", color='#E0E8F0')

                axes[1].plot(mlp.loss_history, color='#FFD700', linewidth=2)
                axes[1].fill_between(range(len(mlp.loss_history)), mlp.loss_history, alpha=0.2, color='#FFD700')
                axes[1].set_title("Loss over Epochs", color='#E0E8F0')
                axes[1].set_xlabel("Epoch", color='#8899AA')
                axes[1].set_ylabel("MSE Loss", color='#8899AA')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                h2_text = f" -> Hidden({h2})" if h2 > 0 else ""
                st.markdown(f"""
<div style="background:rgba(255,107,157,0.05);border:1px solid rgba(255,107,157,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FF6B9D;">How the MLP Solves Complex Shapes (Step-by-Step):</b><br>
1. <b>Layered Architecture</b> — Unlike the simple Perceptron, this network has "Hidden Layers." This allows the AI to learn multiple rules at once.<br>
2. <b>Forward Propagation</b> — Data flows from the input neurons through the hidden layers to the output. Each layer adds a layer of "reasoning."<br>
3. <b>Non-Linear Mapping</b> — Because of the hidden layers, the AI can draw **curves** and complex shapes (like the {task} pattern) instead of just straight lines.<br>
4. <b>Error Feedback</b> — The AI calculates how far off its final guess was and sends a correction signal back through every neuron.<br>
5. <b>Optimization</b> — Over {ep2} epochs, the AI refines these curves until it reaches <b>{acc2*100:.1f}%</b> accuracy.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Theory ─────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
### What is a Perceptron?
A **perceptron** is the simplest neural network unit, inspired by biological neurons. It:
1. Takes multiple inputs $x_1, x_2, \\ldots, x_n$
2. Multiplies each by a weight $w_i$
3. Sums them with a bias $b$
4. Passes through an activation function $f$

$$\\hat{y} = f\\left(\\sum_{i=1}^{n} w_i x_i + b\\right)$$

### Learning Rule (Perceptron Update)
$$w_i \\leftarrow w_i + \\alpha (y - \\hat{y}) x_i$$
$$b   \\leftarrow b   + \\alpha (y - \\hat{y})$$

### Multi-Layer Perceptron (MLP)
MLP stacks multiple layers to learn **non-linear** decision boundaries using **backpropagation** and gradient descent.

| Layer | Role |
|-------|------|
| Input | Raw features |
| Hidden | Non-linear transformations |
| Output | Final prediction |

> **Note:** XOR is NOT linearly separable — a single perceptron fails, but an MLP solves it!
""")