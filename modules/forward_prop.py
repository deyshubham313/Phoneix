"""
Forward Propagation Module - Neural Network Lab
Step-by-step visualization of forward pass in neural networks
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
import pandas as pd


# ── Core Forward Pass ─────────────────────────────────────────────────────────
def relu(x):       return np.maximum(0, x)
def sigmoid(x):    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def tanh_f(x):     return np.tanh(x)
def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

ACTS = {"relu": relu, "sigmoid": sigmoid, "tanh": tanh_f}


def forward_pass(X, weights, biases, activations):
    """
    Full forward pass through a network.
    Returns list of (z, a) per layer.
    """
    results = []
    a = X
    for W, b, act_name in zip(weights, biases, activations):
        z = a @ W + b
        a = ACTS.get(act_name, relu)(z)
        results.append({"z": z.copy(), "a": a.copy(), "activation": act_name})
    return results


def build_random_network(input_size, layer_sizes, seed=42):
    np.random.seed(seed)
    sizes = [input_size] + layer_sizes
    weights = [np.random.randn(sizes[i], sizes[i+1]) * 0.5
               for i in range(len(sizes)-1)]
    biases  = [np.random.randn(sizes[i+1]) * 0.1
               for i in range(len(sizes)-1)]
    return weights, biases


# ── Visualization ─────────────────────────────────────────────────────────────
def draw_network(weights, biases, activations_out, fig_size=(12, 6)):
    """Draw a neural network architecture with activations shown."""
    n_layers = len(weights) + 1
    layer_sizes = [weights[0].shape[0]] + [w.shape[1] for w in weights]
    max_neurons = max(layer_sizes)

    fig, ax = plt.subplots(figsize=fig_size)
    fig.patch.set_facecolor('#0A0F1E')
    ax.set_facecolor('#0A0F1E')
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.set_ylim(-0.5, max_neurons + 0.5)
    ax.axis('off')

    node_positions = {}
    cmap = plt.cm.plasma

    for l_idx, n_neurons in enumerate(layer_sizes):
        offset = (max_neurons - n_neurons) / 2
        for n_idx in range(n_neurons):
            y_pos = offset + n_idx
            node_positions[(l_idx, n_idx)] = (l_idx, y_pos)

            # Node color: use activation value if available
            color = '#1E3A5F'
            if l_idx > 0 and activations_out:
                a_val = activations_out[l_idx-1]["a"].flatten()
                if n_idx < len(a_val):
                    v = float(np.clip(a_val[n_idx], 0, 1))
                    color = plt.cm.plasma(v)

            circle = plt.Circle((l_idx, y_pos), 0.18, color=color,
                                 ec='#00BFFF', linewidth=1.2, zorder=5)
            ax.add_patch(circle)

            if l_idx > 0 and activations_out:
                a_val = activations_out[l_idx-1]["a"].flatten()
                if n_idx < len(a_val):
                    ax.text(l_idx, y_pos, f"{a_val[n_idx]:.2f}",
                            ha='center', va='center', fontsize=6,
                            color='white', fontweight='bold', zorder=6)

    # Draw connections
    for l_idx in range(n_layers - 1):
        n_from = layer_sizes[l_idx]
        n_to   = layer_sizes[l_idx + 1]
        W = weights[l_idx]
        w_max = np.abs(W).max() + 1e-9
        for fi in range(n_from):
            for ti in range(n_to):
                x0, y0 = node_positions[(l_idx, fi)]
                x1, y1 = node_positions[(l_idx+1, ti)]
                w_val = W[fi, ti]
                alpha = min(abs(w_val) / w_max, 1.0) * 0.7 + 0.1
                color = '#00BFFF' if w_val >= 0 else '#FF6B9D'
                ax.plot([x0, x1], [y0, y1], color=color, alpha=alpha,
                        linewidth=0.6, zorder=2)

    # Layer labels
    labels = ["Input"] + [f"Hidden {i+1}" for i in range(n_layers-2)] + ["Output"]
    for l_idx, label in enumerate(labels):
        ax.text(l_idx, max_neurons + 0.3, label, ha='center', va='bottom',
                color='#8899AA', fontsize=9, fontweight='bold')

    return fig


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## ⚡ Forward Propagation Explorer")
    st.markdown("Visualize how data flows through a neural network layer by layer.")

    tabs = st.tabs(["Interactive Demo", "Step-by-Step", "Theory"])

    # ── Tab 1: Interactive Demo ───────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### Network Design")
            input_size = st.slider("Input Neurons", 2, 8, 3, key="fp_in")
            h1 = st.slider("Hidden Layer 1", 2, 10, 4, key="fp_h1")
            h2 = st.slider("Hidden Layer 2", 0, 10, 3, key="fp_h2")
            out = st.slider("Output Neurons", 1, 5, 2, key="fp_out")
            act = st.selectbox("Activation", ["relu", "sigmoid", "tanh"])
            seed = st.slider("Random Seed", 0, 99, 42)

            layers = [h1] + ([h2] if h2 > 0 else []) + [out]
            st.markdown("### Input Values")
            x_vals = [st.slider(f"x{i+1}", -3.0, 3.0, float(np.random.randn()),
                                0.01, key=f"fp_x{i}") for i in range(input_size)]

        with col2:
            X_input = np.array([x_vals])
            W, B = build_random_network(input_size, layers, seed)
            acts = [act] * len(layers)
            fwd = forward_pass(X_input, W, B, acts)

            fig = draw_network(W, B, fwd)
            st.pyplot(fig)
            plt.close()

            st.markdown("### Layer Activations")
            for i, layer_out in enumerate(fwd):
                vals = layer_out["a"].flatten()
                label = "Hidden" if i < len(fwd)-1 else "Output"
                df = pd.DataFrame({
                    "Neuron": [f"N{j+1}" for j in range(len(vals))],
                    "Pre-activation (z)": layer_out["z"].flatten().round(4),
                    "Activation (a)":     vals.round(4)
                })
                st.markdown(f"**{label} Layer {i+1}** ({layer_out['activation']})")
                st.dataframe(df, use_container_width=True, hide_index=True)

            st.markdown(f"""
<div style="background:rgba(0,191,255,0.05);border:1px solid rgba(0,191,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00BFFF;">Forward Signal Propagation (Step-by-Step):</b><br>
1. <b>Input Initialization</b> — The selected values <code>{x_vals}</code> are fed into the input layer of the network.<br>
2. <b>Weighted Summation (z)</b> — For every neuron, the network calculates a weighted sum of all incoming signals plus a bias term: <code>z = Σ(w·i) + b</code>.<br>
3. <b>Activation Filtering ({act})</b> — The raw sum <code>z</code> is passed through the <b>{act}</b> activation function. This converts the linear signal into a non-linear activation value (0 to 1).<br>
4. <b>Signal Transmission</b> — This processed signal then travels to the next layer, acting as the "input" for those neurons. This repeats until the Output Layer is reached.<br>
5. <b>Visual Interpretation</b> — In the diagram, <b>Node Brightness</b> shows the activation level, and <b>Line Thickness</b> shows the strength (magnitude) of the weights.
</div>
""", unsafe_allow_html=True)

    # ── Tab 2: Step-by-Step ───────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Manual Step-by-Step Computation")
        st.markdown("Follow the math for a simple 2→3→1 network:")

        st.latex(r"""
\textbf{Step 1: Input} \quad \mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
""")
        st.latex(r"""
\textbf{Step 2: Hidden Layer} \quad \mathbf{z}^{[1]} = W^{[1]}\mathbf{x} + \mathbf{b}^{[1]}
""")
        st.latex(r"""
\textbf{Step 3: Activation} \quad \mathbf{a}^{[1]} = \text{ReLU}(\mathbf{z}^{[1]}) = \max(0, \mathbf{z}^{[1]})
""")
        st.latex(r"""
\textbf{Step 4: Output} \quad \hat{y} = \sigma(W^{[2]}\mathbf{a}^{[1]} + b^{[2]})
""")

        # Numerical example
        np.random.seed(7)
        W1 = np.array([[0.5, -0.3, 0.8], [0.2, 0.7, -0.4]])
        b1 = np.array([0.1, -0.1, 0.2])
        W2 = np.array([[0.6], [-0.5], [0.3]])
        b2 = np.array([0.0])

        x_in = np.array([[1.0, 2.0]])
        z1 = x_in @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        st.markdown("---")
        st.markdown("**Numerical Example with x = [1.0, 2.0]:**")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**z¹** = {z1.flatten().round(3)}")
            st.markdown(f"**a¹** (ReLU) = {a1.flatten().round(3)}")
        with col_b:
            st.markdown(f"**z²** = {z2.flatten().round(3)}")
            st.markdown(f"**ŷ** (Sigmoid) = {a2.flatten().round(3)}")

    # ── Tab 3: Theory ─────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
### Forward Propagation Theory

In a neural network with $L$ layers, forward propagation computes:

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = g^{[l]}(z^{[l]})$$

where $g^{[l]}$ is the activation function for layer $l$.

### Common Activation Functions

| Function | Formula | Range | Use Case |
|----------|---------|-------|----------|
| ReLU | $\\max(0, x)$ | $[0, \\infty)$ | Hidden layers |
| Sigmoid | $\\frac{1}{1+e^{-x}}$ | $(0, 1)$ | Binary output |
| Tanh | $\\tanh(x)$ | $(-1, 1)$ | Hidden layers |
| Softmax | $\\frac{e^{x_i}}{\\sum e^{x_j}}$ | $(0,1)$ sum=1 | Multi-class output |

### Why Do We Need Activation Functions?
Without activations, stacking linear layers is still just a linear transformation. Activations introduce **non-linearity**, allowing the network to learn complex patterns.
""")