"""
Hopfield Network Module - ModelOps Workspace
Memory-based recall using Hebbian learning and energy minimization.
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time

# ── Pattern definitions ────────────────────────────────────────────────────────
LETTERS = {
    "A": [
        0,1,1,1,0,
        1,0,0,0,1,
        1,1,1,1,1,
        1,0,0,0,1,
        1,0,0,0,1,
    ],
    "H": [
        1,0,0,0,1,
        1,0,0,0,1,
        1,1,1,1,1,
        1,0,0,0,1,
        1,0,0,0,1,
    ],
    "T": [
        1,1,1,1,1,
        0,0,1,0,0,
        0,0,1,0,0,
        0,0,1,0,0,
        0,0,1,0,0,
    ],
    "X": [
        1,0,0,0,1,
        0,1,0,1,0,
        0,0,1,0,0,
        0,1,0,1,0,
        1,0,0,0,1,
    ],
    "O": [
        0,1,1,1,0,
        1,0,0,0,1,
        1,0,0,0,1,
        1,0,0,0,1,
        0,1,1,1,0,
    ],
}

GRID = 5  # 5x5


def binarize(pattern):
    """Convert 0/1 pattern to -1/+1 bipolar."""
    return np.array([1 if v else -1 for v in pattern], dtype=float)


class HopfieldNetwork:
    """
    Discrete Hopfield Network with Hebbian weight update.
    Stores and recalls binary patterns via energy minimization.
    """

    def __init__(self, n_neurons):
        self.n = n_neurons
        self.W = np.zeros((n_neurons, n_neurons))
        self.stored_patterns = []
        self.energy_history = []

    def train(self, patterns):
        """Hebbian rule: W += (1/N) * p * p^T, diagonal 0."""
        self.W = np.zeros((self.n, self.n))
        for p in patterns:
            self.W += np.outer(p, p)
        self.W /= self.n
        np.fill_diagonal(self.W, 0)
        self.stored_patterns = [p.copy() for p in patterns]

    def energy(self, state):
        return -0.5 * state @ self.W @ state

    def recall(self, noisy, max_iter=20, async_update=True):
        """Iterate until convergence or max_iter; return state history."""
        state = noisy.copy()
        history = [state.copy()]
        energies = [self.energy(state)]

        for _ in range(max_iter):
            prev = state.copy()
            if async_update:
                order = np.random.permutation(self.n)
                for i in order:
                    state[i] = np.sign(self.W[i] @ state)
                    if state[i] == 0:
                        state[i] = 1
            else:
                net = self.W @ state
                state = np.sign(net)
                state[state == 0] = 1

            history.append(state.copy())
            energies.append(self.energy(state))

            if np.array_equal(state, prev):
                break

        self.energy_history = energies
        return history


def add_noise(pattern, noise_level=0.2, seed=None):
    """Flip bits randomly."""
    if seed is not None:
        np.random.seed(seed)
    noisy = pattern.copy()
    mask = np.random.rand(len(pattern)) < noise_level
    noisy[mask] *= -1
    return noisy


def draw_pattern(ax, pattern, title="", color_on="#00BFFF", color_off="#0A1628"):
    grid = pattern.reshape(GRID, GRID)
    for r in range(GRID):
        for c in range(GRID):
            val = grid[r, c]
            fc = color_on if val > 0 else color_off
            rect = plt.Rectangle([c, GRID - 1 - r], 1, 1,
                                  facecolor=fc,
                                  edgecolor="#111",
                                  linewidth=0.5)
            ax.add_patch(rect)
    ax.set_xlim(0, GRID)
    ax.set_ylim(0, GRID)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8, color="#E0E8F0", pad=4, fontfamily="monospace")


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run():
    st.markdown("""
<div style="background:linear-gradient(135deg,rgba(150,100,255,0.08),rgba(80,40,180,0.12));
  border:1px solid rgba(150,100,255,0.3);border-radius:12px;padding:16px;margin-bottom:1.5rem;">
  <div style="font-family:'Orbitron',sans-serif;color:#9664FF;font-size:1rem;font-weight:700;">
    🔮 Hopfield Network — Associative Memory
  </div>
  <div style="color:rgba(200,185,255,0.8);font-size:0.78rem;margin-top:6px;line-height:1.6;">
    A Hopfield network is a recurrent neural network that acts as <b>content-addressable memory</b>.
    Patterns are stored via Hebbian weights. Given a noisy or partial input, the network
    iteratively minimizes its energy function to <b>recall the closest stored pattern</b>.
  </div>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### ⚙️ Configuration")
        available = list(LETTERS.keys())
        stored_keys = st.multiselect(
            "Patterns to store",
            available,
            default=["A", "H", "T"],
            max_selections=4,
            help="Select up to 4 patterns (Hopfield capacity ≈ 0.14N)"
        )

        if not stored_keys:
            st.warning("Select at least one pattern.")
            return

        recall_key = st.selectbox("Pattern to recall (with noise)", stored_keys)
        noise_level = st.slider("Noise level", 0.0, 0.6, 0.25, 0.05,
                                help="Fraction of bits flipped in the query")
        max_iter = st.slider("Max iterations", 5, 50, 20, 5)
        seed = st.number_input("Random seed", 0, 999, 42)
        run_recall = st.button("⚡ Run Recall", use_container_width=True, type="primary")

    with col2:
        patterns = [binarize(LETTERS[k]) for k in stored_keys]
        net = HopfieldNetwork(GRID * GRID)
        net.train(patterns)

        st.markdown("#### 📦 Stored Patterns")
        fig_store, axes_store = plt.subplots(1, len(stored_keys), figsize=(2.2 * len(stored_keys), 2.5))
        fig_store.patch.set_facecolor("#050A14")
        if len(stored_keys) == 1:
            axes_store = [axes_store]
        for ax, key, pat in zip(axes_store, stored_keys, patterns):
            draw_pattern(ax, pat, title=key)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig_store, use_container_width=True)
        plt.close(fig_store)

    if run_recall:
        from ui.components import phoenix_speak
        phoenix_speak("Running the Hopfield recall process. A Hopfield network is a type of associative memory where every neuron is connected to every other neuron. As I iteratively update the network states, the energy of the system decreases, settling into a stable state to reconstruct the original pattern from the noisy input.")
        query_pat = binarize(LETTERS[recall_key])
        noisy_pat = add_noise(query_pat, noise_level=noise_level, seed=int(seed))
        history = net.recall(noisy_pat, max_iter=max_iter)

        st.markdown("---")
        st.markdown("#### 🔁 Recall Process")

        steps_to_show = min(5, len(history))
        idxs = np.linspace(0, len(history) - 1, steps_to_show, dtype=int)

        fig_rec, axes_rec = plt.subplots(1, steps_to_show + 1, figsize=(2.5 * (steps_to_show + 1), 2.8))
        fig_rec.patch.set_facecolor("#050A14")

        draw_pattern(axes_rec[0], noisy_pat, title="Input\n(noisy)", color_on="#FF6B9D")
        for i, idx in enumerate(idxs):
            label = f"Step {idx}" if idx > 0 else "Step 0"
            if idx == idxs[-1]:
                label = f"Recalled\n(iter {idx})"
            draw_pattern(axes_rec[i + 1], history[idx], title=label)

        plt.tight_layout(pad=0.5)
        st.pyplot(fig_rec, use_container_width=True)
        plt.close(fig_rec)

        # Accuracy
        recalled = history[-1]
        correct = int(np.array_equal(recalled, query_pat))
        accuracy = np.mean(recalled == query_pat) * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Pattern Match", "✅ Exact" if correct else "⚠️ Partial")
        c2.metric("Bit Accuracy", f"{accuracy:.1f}%")
        c3.metric("Iterations Used", len(history) - 1)

        st.markdown(f"""
<div style="background:rgba(150,100,255,0.05);border:1px solid rgba(150,100,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#9664FF;">Associative Memory Recovery (Step-by-Step):</b><br>
1. <b>Pattern Encoding</b> — Several patterns were stored in the weight matrix. The AI creates strong links between pixels that appear together in the same pattern.<br>
2. <b>Input Corruption</b> — We provided a "Noisy" version of a pattern. Some bits were randomly flipped to simulate partial or damaged information.<br>
3. <b>Iterative Update</b> — Each neuron in the network checks its neighbors. It updates its value to match the majority "vote" based on the stored connections.<br>
4. <b>Energy Minimization</b> — The system naturally moves toward a state of lower "Energy." Stored patterns are the points of lowest energy (Attractors).<br>
5. <b>Stable Convergence</b> — After {len(history)-1} steps, the network reaches a stable state that matches the closest original memory.
</div>
""", unsafe_allow_html=True)


        # Energy chart
        st.markdown("#### ⚡ Energy Convergence")
        fig_e, ax_e = plt.subplots(figsize=(8, 2.5))
        fig_e.patch.set_facecolor("#050A14")
        ax_e.set_facecolor("#050A14")
        ax_e.plot(net.energy_history, color="#9664FF", linewidth=2, marker="o", markersize=4)
        ax_e.fill_between(range(len(net.energy_history)), net.energy_history,
                          alpha=0.2, color="#9664FF")
        ax_e.set_xlabel("Iteration", color="#88AABB", fontsize=9)
        ax_e.set_ylabel("Energy E(s)", color="#88AABB", fontsize=9)
        ax_e.tick_params(colors="#88AABB")
        for spine in ax_e.spines.values():
            spine.set_color("#1a2535")
        ax_e.grid(True, alpha=0.1, color="#88AABB")
        ax_e.set_title("Energy decreases monotonically → network converges to attractor",
                       color="#E0E8F0", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_e, use_container_width=True)
        plt.close(fig_e)

        # Weights heatmap
        with st.expander("🔬 Weight Matrix Visualization"):
            fig_w, ax_w = plt.subplots(figsize=(6, 5))
            fig_w.patch.set_facecolor("#050A14")
            im = ax_w.imshow(net.W, cmap="RdBu_r", aspect="auto")
            plt.colorbar(im, ax=ax_w)
            ax_w.set_title("Hebbian Weight Matrix W", color="#E0E8F0", fontsize=9)
            ax_w.tick_params(colors="#88AABB")
            plt.tight_layout()
            st.pyplot(fig_w, use_container_width=True)
            plt.close(fig_w)
