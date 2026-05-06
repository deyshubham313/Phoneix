"""
RNN Sequence Module - ModelOps Workspace
Genuine RNN forward pass with BPTT, hidden state visualization,
and time-series / text sequence tasks.
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd


# ── Core RNN ──────────────────────────────────────────────────────────────────
class VanillaRNN:
    """
    Single-layer vanilla RNN trained with BPTT (truncated).
    Supports character-level sequence modeling and numeric time-series.
    """

    def __init__(self, input_size, hidden_size=32, output_size=None, lr=0.01, seed=0):
        np.random.seed(seed)
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size or input_size
        self.lr = lr

        scale = 0.1
        self.Wxh = np.random.randn(input_size, hidden_size) * scale
        self.Whh = np.random.randn(hidden_size, hidden_size) * scale
        self.bh  = np.zeros(hidden_size)
        self.Why = np.random.randn(hidden_size, self.output_size) * scale
        self.by  = np.zeros(self.output_size)

        # Adagrad accumulators
        self.mWxh = np.zeros_like(self.Wxh)
        self.mWhh = np.zeros_like(self.Whh)
        self.mbh  = np.zeros_like(self.bh)
        self.mWhy = np.zeros_like(self.Why)
        self.mby  = np.zeros_like(self.by)

    def forward(self, xs, h0=None):
        """
        xs: list of one-hot or float vectors, shape (T, input_size)
        Returns hs (hidden states), ys (pre-softmax), ps (softmax probs).
        """
        T = len(xs)
        h = h0 if h0 is not None else np.zeros(self.hidden_size)
        hs, ys, ps = [None] * (T + 1), [], []
        hs[-1] = h

        for t, x in enumerate(xs):
            h = np.tanh(x @ self.Wxh + h @ self.Whh + self.bh)
            hs[t] = h
            y = h @ self.Why + self.by
            p = self._softmax(y)
            ys.append(y)
            ps.append(p)

        return hs, ys, ps

    def loss_and_grads(self, xs, targets):
        """
        xs: one-hot inputs, targets: int indices
        Returns scalar loss and gradient dict.
        """
        hs, ys, ps = self.forward(xs)
        T = len(xs)

        loss = -sum(np.log(ps[t][targets[t]] + 1e-9) for t in range(T))

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh  = np.zeros_like(self.bh)
        dWhy = np.zeros_like(self.Why)
        dby  = np.zeros_like(self.by)
        dh_next = np.zeros(self.hidden_size)

        for t in reversed(range(T)):
            dy = ps[t].copy()
            dy[targets[t]] -= 1
            dWhy += np.outer(hs[t], dy)
            dby  += dy

            dh = dy @ self.Why.T + dh_next
            dh_raw = (1 - hs[t] ** 2) * dh  # tanh derivative

            dWxh += np.outer(xs[t], dh_raw)
            dWhh += np.outer(hs[t - 1] if t > 0 else np.zeros(self.hidden_size), dh_raw)
            dbh  += dh_raw
            dh_next = dh_raw @ self.Whh.T

        # Clip to prevent exploding gradients
        for grad in [dWxh, dWhh, dbh, dWhy, dby]:
            np.clip(grad, -5, 5, out=grad)

        return loss / T, {"Wxh": dWxh, "Whh": dWhh, "bh": dbh, "Why": dWhy, "by": dby}

    def update(self, grads):
        """Adagrad update."""
        eps = 1e-8
        for name, g in grads.items():
            m = getattr(self, "m" + name)
            m += g * g
            param = getattr(self, name)
            param -= self.lr * g / np.sqrt(m + eps)

    def _softmax(self, x):
        e = np.exp(x - x.max())
        return e / e.sum()

    def sample(self, seed_idx, vocab_size, n=80, h0=None):
        """Generate n characters given a seed index."""
        h = h0 if h0 is not None else np.zeros(self.hidden_size)
        idx = seed_idx
        result = []
        for _ in range(n):
            x = np.zeros(vocab_size)
            x[idx] = 1
            h = np.tanh(x @ self.Wxh + h @ self.Whh + self.bh)
            y = h @ self.Why + self.by
            p = self._softmax(y)
            idx = np.random.choice(vocab_size, p=p)
            result.append(idx)
        return result


# ── Time-Series RNN ───────────────────────────────────────────────────────────
class TimeSeriesRNN:
    """Regression RNN for univariate time series, using MSE loss."""

    def __init__(self, hidden_size=16, lr=0.005, seed=1):
        np.random.seed(seed)
        self.hidden_size = hidden_size
        self.lr = lr
        self.Wxh = np.random.randn(1, hidden_size) * 0.1
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.1
        self.bh  = np.zeros(hidden_size)
        self.Why = np.random.randn(hidden_size, 1) * 0.1
        self.by  = np.zeros(1)
        self.losses = []

    def forward_step(self, x_scalar, h):
        x = np.array([[x_scalar]])
        h_new = np.tanh(x @ self.Wxh + h.reshape(1, -1) @ self.Whh + self.bh)
        y = h_new @ self.Why + self.by
        return h_new.flatten(), y.flatten()[0]

    def train_sequence(self, sequence, epochs=60):
        """Train on overlapping windows."""
        self.losses = []
        seq = np.array(sequence)
        # Normalize
        self.mu, self.sigma = seq.mean(), seq.std() + 1e-8
        seq_n = (seq - self.mu) / self.sigma

        window = 10
        for ep in range(epochs):
            total_loss = 0
            h = np.zeros(self.hidden_size)
            for i in range(len(seq_n) - 1):
                x_in  = seq_n[i]
                x_out = seq_n[i + 1]
                h, pred = self.forward_step(x_in, h)
                err = pred - x_out
                total_loss += err ** 2
                # Simple gradient: update Why, by with MSE grad
                dy = np.array([err])
                self.Why -= self.lr * np.outer(h, dy)
                self.by  -= self.lr * dy
                # Backprop into h (single-step approx)
                dh = dy @ self.Why.T * (1 - h ** 2)
                self.Wxh -= self.lr * np.outer([x_in], dh)
                self.bh  -= self.lr * dh
            self.losses.append(total_loss / (len(seq_n) - 1))
        return self.losses

    def predict_sequence(self, seed, steps):
        """Autoregressively predict future steps from seed."""
        seq = (np.array(seed) - self.mu) / self.sigma
        preds = []
        h = np.zeros(self.hidden_size)
        for v in seq:
            h, _ = self.forward_step(v, h)
        for _ in range(steps):
            h, y = self.forward_step(y if preds else seq[-1], h)
            preds.append(y * self.sigma + self.mu)
        return np.array(preds)


# ── Helpers ───────────────────────────────────────────────────────────────────
def build_char_dataset(text):
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    V = len(chars)
    one_hot = lambda idx: (lambda v: (v.__setitem__(idx, 1), v)[1])(np.zeros(V))
    return chars, c2i, i2c, V


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run():
    st.markdown("""
<div style="background:linear-gradient(135deg,rgba(0,255,136,0.06),rgba(0,180,80,0.1));
  border:1px solid rgba(0,255,136,0.25);border-radius:12px;padding:16px;margin-bottom:1.5rem;">
  <div style="font-family:'Orbitron',sans-serif;color:#00FF88;font-size:1rem;font-weight:700;">
    🔁 Recurrent Neural Network — Sequence Modeling
  </div>
  <div style="color:rgba(180,255,220,0.8);font-size:0.78rem;margin-top:6px;line-height:1.6;">
    Real RNN with <b>BPTT training</b>, hidden state dynamics, and two tasks:
    <b>character-level text modeling</b> and <b>time-series forecasting</b>.
  </div>
</div>
""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📝 Character-Level RNN", "📈 Time-Series Forecasting"])

    # ── TAB 1: Char-level ─────────────────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns([1, 2])
        with col1:
            sample_texts = {
                "Neural Networks": "neural network learns patterns from data. deep learning uses multiple layers to extract features from input data. training optimizes weights using backpropagation algorithm.",
                "AI & ML": "artificial intelligence machine learning deep learning natural language processing computer vision reinforcement learning neural network training optimization gradient descent",
                "Custom": ""
            }
            text_choice = st.selectbox("Sample corpus", list(sample_texts.keys()))
            if text_choice == "Custom":
                corpus = st.text_area("Enter your text", "hello world neural network", height=100)
            else:
                corpus = sample_texts[text_choice]
                st.text_area("Corpus preview", corpus[:200] + "...", height=80, disabled=True)

            hidden_sz = st.slider("Hidden size", 8, 64, 24, 8)
            lr        = st.select_slider("Learning rate", [0.001, 0.005, 0.01, 0.05], value=0.01)
            seq_len   = st.slider("Sequence length", 5, 20, 10, 5)
            n_epochs  = st.slider("Training steps", 50, 500, 150, 50)
            train_btn = st.button("🚀 Train RNN", use_container_width=True, type="primary")

        with col2:
            if train_btn and corpus.strip():
                from ui.components import phoenix_speak
                phoenix_speak("Starting Sequence RNN training. A Recurrent Neural Network has an internal memory state. As I feed the characters one by one, the network updates its memory, allowing it to understand the context of the sequence and learn underlying patterns to predict the next character.")
                chars, c2i, i2c, V = build_char_dataset(corpus.lower())
                rnn = VanillaRNN(V, hidden_sz, V, lr)

                data = [c2i[c] for c in corpus.lower() if c in c2i]
                losses = []
                prog = st.progress(0, text="Training…")
                status = st.empty()

                for step in range(n_epochs):
                    start = (step * seq_len) % max(1, len(data) - seq_len - 1)
                    xs = [np.eye(V)[data[start + t]] for t in range(seq_len)]
                    ts = [data[start + t + 1] for t in range(seq_len)]
                    loss, grads = rnn.loss_and_grads(xs, ts)
                    rnn.update(grads)
                    losses.append(loss)
                    prog.progress((step + 1) / n_epochs, text=f"Step {step+1}/{n_epochs} | Loss: {loss:.4f}")

                prog.empty()

                # Loss plot
                fig, ax = plt.subplots(figsize=(8, 2.8))
                fig.patch.set_facecolor("#050A14")
                ax.set_facecolor("#050A14")
                smooth = pd.Series(losses).rolling(10, min_periods=1).mean()
                ax.plot(losses, color="#00FF88", alpha=0.3, linewidth=1)
                ax.plot(smooth, color="#00FF88", linewidth=2)
                ax.set_xlabel("Step", color="#88AABB", fontsize=9)
                ax.set_ylabel("Cross-Entropy Loss", color="#88AABB", fontsize=9)
                ax.tick_params(colors="#88AABB")
                ax.grid(True, alpha=0.1, color="#88AABB")
                for s in ax.spines.values(): s.set_color("#1a2535")
                ax.set_title("RNN Training Loss (BPTT)", color="#E0E8F0", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                # Sample text generation
                st.markdown("#### 🎲 Generated Text")
                seed_char = corpus[0].lower() if corpus else "n"
                seed_idx  = c2i.get(seed_char, 0)
                sampled   = rnn.sample(seed_idx, V, n=120)
                gen_text  = seed_char + "".join(i2c.get(i, "?") for i in sampled)
                st.code(gen_text, language=None)

                # Hidden state heatmap
                st.markdown("#### 🧠 Hidden State Dynamics")
                xs_vis = [np.eye(V)[data[i]] for i in range(min(40, len(data) - 1))]
                hs_vis, _, _ = rnn.forward(xs_vis)
                H_mat = np.array([h for h in hs_vis if h is not None])
                fig2, ax2 = plt.subplots(figsize=(10, 3))
                fig2.patch.set_facecolor("#050A14")
                ax2.set_facecolor("#050A14")
                im = ax2.imshow(H_mat.T[:16, :], aspect="auto", cmap="RdBu_r",
                                vmin=-1, vmax=1, interpolation="nearest")
                ax2.set_xlabel("Time step (characters)", color="#88AABB", fontsize=9)
                ax2.set_ylabel("Hidden unit", color="#88AABB", fontsize=9)
                ax2.tick_params(colors="#88AABB")
                plt.colorbar(im, ax=ax2)
                ax2.set_title("Hidden state activations over input sequence", color="#E0E8F0", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)

                st.success(f"Training complete. Final loss: {losses[-1]:.4f} | Vocab: {V} chars")

                st.markdown(f"""
<div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00FF88;">Character-Level RNN Training (Step-by-Step):</b><br>
1. <b>Vocabulary Mapping</b> — The AI found {V} unique characters in your text. Each character is converted into a numeric vector.<br>
2. <b>Sequential Processing</b> — The RNN reads the text one character at a time. It updates its "Hidden State" (memory) at every step.<br>
3. <b>Pattern Recognition</b> — For {n_epochs} epochs, the AI learns to predict the <i>next</i> character based on the previous sequence. This is called "Backpropagation Through Time."<br>
4. <b>Autoregressive Generation</b> — To write new text, we give the AI a starting letter. It predicts the next one, feeds it back as input, and repeats the process 120 times.<br>
5. <b>Hidden Activations</b> — The heatmap below shows the "firing" of neurons over time. Different neurons specialize in tracking spaces, vowels, or word endings.
</div>
""", unsafe_allow_html=True)
            else:
                st.info("Configure options on the left and click **Train RNN** to begin.")

    # ── TAB 2: Time-Series ────────────────────────────────────────────────────
    with tab2:
        col1, col2 = st.columns([1, 2])
        with col1:
            series_type = st.selectbox("Time series type", [
                "Sine wave", "Noisy sine", "Sawtooth", "Composite"
            ])
            n_points  = st.slider("Data points", 80, 300, 150, 20)
            hidden_ts = st.slider("Hidden size (TS)", 8, 48, 16, 8)
            epochs_ts = st.slider("Training epochs", 20, 150, 60, 10)
            predict_n = st.slider("Predict ahead", 10, 60, 25, 5)
            train_ts  = st.button("📈 Fit & Forecast", use_container_width=True, type="primary")

        with col2:
            t = np.linspace(0, 4 * np.pi, n_points)
            if series_type == "Sine wave":
                series = np.sin(t)
            elif series_type == "Noisy sine":
                series = np.sin(t) + 0.2 * np.random.randn(n_points)
            elif series_type == "Sawtooth":
                series = (t % (2 * np.pi)) / (2 * np.pi) * 2 - 1
            else:
                series = np.sin(t) + 0.5 * np.sin(3 * t) + 0.2 * np.cos(5 * t)

            if train_ts:
                from ui.components import phoenix_speak
                phoenix_speak("Fitting the time-series RNN. Time-series data depends on previous values. The RNN uses its hidden memory state to remember past inputs in the sequence. Watch how it captures the periodic nature of the signal and uses this learned pattern to forecast future values.")
                rnn_ts = TimeSeriesRNN(hidden_size=hidden_ts, lr=0.01)
                prog = st.progress(0, text="Training time-series RNN…")
                losses_ts = []
                # Mini-epoch reporting
                step_size = max(1, epochs_ts // 20)
                for ep in range(0, epochs_ts, step_size):
                    actual = min(step_size, epochs_ts - ep)
                    ls = rnn_ts.train_sequence(series, epochs=actual)
                    losses_ts.extend(ls)
                    prog.progress((ep + actual) / epochs_ts)
                prog.empty()

                preds = rnn_ts.predict_sequence(series, steps=predict_n)
                full_t = np.arange(n_points + predict_n)

                fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
                fig.patch.set_facecolor("#050A14")

                # Forecast plot
                ax = axes[0]
                ax.set_facecolor("#050A14")
                ax.plot(range(n_points), series, color="#00BFFF", linewidth=2, label="Training data")
                ax.plot(range(n_points, n_points + predict_n), preds,
                        color="#FF6B9D", linewidth=2, linestyle="--", label="RNN Forecast")
                ax.axvline(n_points, color="#FFD700", linestyle=":", alpha=0.6)
                ax.set_xlabel("Time", color="#88AABB", fontsize=9)
                ax.set_ylabel("Value", color="#88AABB", fontsize=9)
                ax.tick_params(colors="#88AABB")
                ax.legend(fontsize=8, facecolor="#050A14", labelcolor="#E0E8F0")
                ax.grid(True, alpha=0.1, color="#88AABB")
                ax.set_title("Time-Series Forecast", color="#E0E8F0", fontsize=9)
                for s in ax.spines.values(): s.set_color("#1a2535")

                # Loss plot
                ax2 = axes[1]
                ax2.set_facecolor("#050A14")
                ax2.plot(losses_ts, color="#00FF88", linewidth=2)
                ax2.fill_between(range(len(losses_ts)), losses_ts, alpha=0.15, color="#00FF88")
                ax2.set_xlabel("Epoch", color="#88AABB", fontsize=9)
                ax2.set_ylabel("MSE Loss", color="#88AABB", fontsize=9)
                ax2.tick_params(colors="#88AABB")
                ax2.grid(True, alpha=0.1, color="#88AABB")
                ax2.set_title("Training Loss", color="#E0E8F0", fontsize=9)
                for s in ax2.spines.values(): s.set_color("#1a2535")


                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                st.success(f"Final MSE: {losses_ts[-1]:.5f} | Forecast: {predict_n} steps ahead")

                st.markdown(f"""
<div style="background:rgba(0,191,255,0.05);border:1px solid rgba(0,191,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00BFFF;">Time-Series Forecasting (Step-by-Step):</b><br>
1. <b>Signal Input</b> — A {series_type} pattern with {n_points} data points was generated as the training set.<br>
2. <b>Hidden State Evolution</b> — As the RNN sees each value, it encodes the "rhythm" and "trend" into its internal hidden state.<br>
3. <b>Loss Optimization</b> — The AI's prediction error (MSE) is shown in the green graph. As training progresses, the AI "tunes" its internal weights to match the wave pattern.<br>
4. <b>Future Extrapolation</b> — After the yellow line, the AI is no longer seeing the real data. It is predicting {predict_n} steps ahead using only its own previous guesses.<br>
5. <b>Forecast Analysis</b> — The pink dashed line represents the AI's "expected" future. The closer it stays to the original pattern, the better the temporal learning.
</div>
""", unsafe_allow_html=True)
            else:
                # Just show the raw series
                fig, ax = plt.subplots(figsize=(9, 3))
                fig.patch.set_facecolor("#050A14")
                ax.set_facecolor("#050A14")
                ax.plot(series, color="#00BFFF", linewidth=2)
                ax.set_title(f"Preview: {series_type}", color="#E0E8F0", fontsize=9)
                ax.tick_params(colors="#88AABB")
                ax.grid(True, alpha=0.1, color="#88AABB")
                for s in ax.spines.values(): s.set_color("#1a2535")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.info("Click **Fit & Forecast** to train the RNN and see predictions.")
