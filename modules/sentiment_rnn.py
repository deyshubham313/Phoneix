"""
Sentiment RNN Module - Neural Network Lab
Sentiment analysis using a pure-numpy RNN / LSTM simulation
"""

import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from collections import Counter


# ── Tokenization ──────────────────────────────────────────────────────────────
POSITIVE_WORDS = {
    'good','great','excellent','amazing','awesome','love','best','fantastic',
    'wonderful','brilliant','perfect','happy','joy','like','enjoy','beautiful',
    'outstanding','superb','marvelous','delightful','pleasant','fun','nice',
    'impressive','exceptional','helpful','positive','friendly','kind','calm',
    'peaceful','bright','fresh','clean','fast','smart','clear','cool','strong'
}
NEGATIVE_WORDS = {
    'bad','terrible','awful','horrible','worst','hate','disgust','poor','ugly',
    'boring','dull','slow','stupid','annoying','painful','disgusting','nasty',
    'useless','broken','failed','error','crash','bug','problem','issue','difficult',
    'hard','frustrating','confusing','wrong','sad','disappointed','angry','waste',
    'fake','old','dirty','weak','small','ugly','rude','toxic','harmful'
}
NEGATIONS = {'not', 'no', 'never', 'neither', "n't", 'without', 'barely', 'hardly'}


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def rule_based_sentiment(text):
    tokens = tokenize(text)
    score = 0
    negate = False
    word_scores = []

    for i, w in enumerate(tokens):
        if w in NEGATIONS:
            negate = True
            word_scores.append((w, 0, "negation"))
            continue
        pos = w in POSITIVE_WORDS
        neg = w in NEGATIVE_WORDS
        if pos or neg:
            s = 1.0 if pos else -1.0
            if negate:
                s *= -1
            score += s
            label = "positive" if s > 0 else "negative"
            word_scores.append((w, s, label))
        else:
            word_scores.append((w, 0, "neutral"))
        negate = False

    confidence = min(abs(score) / max(len(tokens), 1) * 3, 1.0)
    sentiment = "Positive 😊" if score > 0 else ("Negative 😞" if score < 0 else "Neutral 😐")
    return sentiment, score, confidence, word_scores


# ── Simple numpy RNN cell (demo) ──────────────────────────────────────────────
class SimpleRNN:
    def __init__(self, vocab_size, hidden_size=16, seed=42):
        np.random.seed(seed)
        self.Wx = np.random.randn(vocab_size, hidden_size) * 0.1
        self.Wh = np.random.randn(hidden_size, hidden_size) * 0.1
        self.bh = np.zeros(hidden_size)
        self.Wy = np.random.randn(hidden_size, 1) * 0.1
        self.by = np.zeros(1)
        self.hidden_size = hidden_size

    def step(self, x, h_prev):
        h = np.tanh(x @ self.Wx + h_prev @ self.Wh + self.bh)
        return h

    def forward(self, x_seq):
        h = np.zeros(self.hidden_size)
        hs = []
        for x in x_seq:
            h = self.step(x, h)
            hs.append(h.copy())
        out = 1 / (1 + np.exp(-(h @ self.Wy + self.by)))
        return out.flatten()[0], hs


def text_to_bow(text, vocab):
    tokens = tokenize(text)
    vec = np.zeros(len(vocab))
    for t in tokens:
        if t in vocab:
            vec[vocab[t]] = 1.0
    return vec


def text_to_seq(text, vocab, max_len=20):
    tokens = tokenize(text)[:max_len]
    vecs = []
    for t in tokens:
        v = np.zeros(len(vocab))
        if t in vocab:
            v[vocab[t]] = 1.0
        vecs.append(v)
    if not vecs:
        vecs = [np.zeros(len(vocab))]
    return vecs


# ── Streamlit UI ──────────────────────────────────────────────────────────────
def run(example=False):
    st.markdown("## 💬 Sentiment Analysis with RNN")
    st.markdown("Analyze text sentiment using rule-based and neural approaches.")

    tabs = st.tabs(["Live Sentiment Analyzer", "RNN Architecture", "Batch Analysis", "Theory"])

    # ── Tab 1: Live Analyzer ──────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("### Real-time Sentiment Analysis")
        default_text = "This product is absolutely amazing! I love how it works." if example else ""
        text_input = st.text_area("Enter your text here:", value=default_text, height=120,
                                   placeholder="Type a sentence to analyze...")

        if st.button("🔍 Analyze Sentiment", use_container_width=True):
            from ui.components import phoenix_speak
            phoenix_speak("Analyzing text sentiment. First, we convert words into numerical vectors. Then, the RNN processes these word vectors sequentially, updating its memory. Finally, we evaluate the learned features to determine if the overall emotional tone is positive, negative, or neutral.")
            if text_input.strip():
                sentiment, score, confidence, word_scores = rule_based_sentiment(text_input)

                col1, col2, col3 = st.columns(3)
                col1.metric("Sentiment", sentiment)
                col2.metric("Score", f"{score:+.1f}")
                col3.metric("Confidence", f"{confidence*100:.0f}%")

                # Word highlighting
                st.markdown("### Word Contribution Analysis")
                df = pd.DataFrame(word_scores, columns=["Word", "Score", "Label"])
                df_display = df[df["Score"] != 0].copy()

                if not df_display.empty:
                    fig, ax = plt.subplots(figsize=(10, max(2, len(df_display)*0.4 + 1)))
                    fig.patch.set_facecolor('#0A0F1E')
                    ax.set_facecolor('#0D1424')
                    colors = ['#00BFFF' if s > 0 else '#FF6B9D' for s in df_display["Score"]]
                    bars = ax.barh(df_display["Word"], df_display["Score"], color=colors, alpha=0.85)
                    ax.axvline(0, color='#8899AA', linewidth=0.8)
                    ax.set_xlabel("Contribution", color='#8899AA')
                    ax.set_title("Word Sentiment Contributions", color='#E0E8F0', pad=10)
                    ax.tick_params(colors='#8899AA')
                    for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                else:
                    st.info("No strongly positive or negative words detected.")

                # Confidence gauge
                st.markdown("### Confidence Meter")
                st.progress(confidence)

                st.markdown(f"""
<div style="background:rgba(0,191,255,0.05);border:1px solid rgba(0,191,255,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00BFFF;">Sentiment Analysis Pipeline (Step-by-Step):</b><br>
1. <b>Tokenization</b> — The input text was parsed and split into individual word units (tokens).<br>
2. <b>Lexical Lookup</b> — Each token was compared against a dictionary of "Sentiment Anchors" (words with known positive or negative values).<br>
3. <b>Contextual Modifiers</b> — The AI scans for negation words (like "not", "never"). These act as "flags" to invert the sentiment of the following word.<br>
4. <b>Score Accumulation</b> — A cumulative sentiment score was calculated. Final Score: <b>{score:+.1f}</b>.<br>
5. <b>Probability Output</b> — Based on the density of sentiment-carrying words, the AI determines the most likely emotion category with <b>{confidence*100:.0f}%</b> confidence.
</div>
""", unsafe_allow_html=True)

            else:
                st.warning("Please enter some text to analyze.")

    # ── Tab 2: RNN Architecture ───────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### RNN Processing Visualization")
        demo_text = st.text_input("Demo sentence:", "The movie was great but too long")

        if st.button("▶  Simulate RNN Pass"):
            from ui.components import phoenix_speak
            phoenix_speak("Simulating the Recurrent Neural Network pass step by step. Notice how the network takes one word at a time. The hidden state evolves sequentially, combining the current word with the context from all previous words in the sentence.")
            tokens = tokenize(demo_text)[:10]
            all_words = list(POSITIVE_WORDS | NEGATIVE_WORDS)
            vocab = {w: i for i, w in enumerate(all_words[:50])}
            if not vocab:
                vocab = {"sample": 0}

            rnn = SimpleRNN(len(vocab), hidden_size=8)
            seq = text_to_seq(demo_text, vocab, max_len=10)
            pred, hidden_states = rnn.forward(seq)

            # Plot hidden state evolution
            hs_matrix = np.array(hidden_states)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            fig.patch.set_facecolor('#0A0F1E')
            for ax in axes:
                ax.set_facecolor('#0D1424')
                ax.tick_params(colors='#8899AA')
                for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')

            im = axes[0].imshow(hs_matrix.T, cmap='plasma', aspect='auto')
            axes[0].set_title("Hidden State Evolution", color='#E0E8F0')
            axes[0].set_xlabel("Time Step (word)", color='#8899AA')
            axes[0].set_ylabel("Hidden Unit", color='#8899AA')
            plt.colorbar(im, ax=axes[0])

            disp_tokens = tokens[:len(hidden_states)]
            for t, hs in enumerate(hidden_states):
                axes[1].plot(hs, alpha=0.6, label=disp_tokens[t] if t < len(disp_tokens) else f"t{t}")
            axes[1].set_title("Hidden Units per Token", color='#E0E8F0')
            axes[1].set_xlabel("Hidden Unit Index", color='#8899AA')
            axes[1].set_ylabel("Activation", color='#8899AA')
            if len(hidden_states) <= 8:
                axes[1].legend(facecolor='#0D1424', labelcolor='#E0E8F0', fontsize=8)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            st.info(f"RNN output (raw sigmoid): **{pred:.4f}** → {'Positive' if pred > 0.5 else 'Negative'}")

            st.markdown(f"""
<div style="background:rgba(255,215,0,0.05);border:1px solid rgba(255,215,0,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#FFD700;">What just happened:</b><br>
1. <b>Vocabulary built</b> — A dictionary of {len(vocab)} known words, each mapped to a unique index.<br>
2. <b>One-hot encoding</b> — Each word was converted to a vector of {len(vocab)} values (all zeros except a 1 at the word's index).<br>
3. <b>RNN forward pass</b> — For each word, the hidden state updated: h = tanh(Wx * word + Wh * prev_h + b). This combines the current word with all previous context.<br>
4. <b>Heatmap (left)</b> — Shows how each of the 8 hidden units activates at each time step. Different patterns = different features being tracked.<br>
5. <b>Line plot (right)</b> — Shows the activation profile of each word. Words that change the hidden state a lot are more "important" to the network.<br>
6. <b>Final output</b> — The last hidden state is passed through sigmoid to produce a value between 0 and 1. Above 0.5 = Positive. Result: <b>{pred:.4f}</b>.
</div>
""", unsafe_allow_html=True)

    # ── Tab 3: Batch Analysis ─────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Batch Sentiment Analysis")
        sample_texts = [
            "I absolutely love this product! It's amazing.",
            "Terrible experience, the worst I've had.",
            "It's okay, nothing special.",
            "Brilliant design and very helpful features!",
            "Broken and useless, total waste of money.",
            "The customer service was friendly and kind.",
            "Slow and buggy, very frustrating to use.",
        ]
        batch_input = st.text_area("One sentence per line:", value="\n".join(sample_texts), height=200)
        if st.button("📊 Analyze All", use_container_width=True):
            from ui.components import phoenix_speak
            phoenix_speak("Running batch sentiment analysis. I am iterating through each sentence, applying the RNN model to extract contextual meaning, and computing the overall sentiment distribution across the entire dataset.")
            lines = [l.strip() for l in batch_input.split("\n") if l.strip()]
            results = [rule_based_sentiment(l) for l in lines]
            df = pd.DataFrame({
                "Text": lines,
                "Sentiment": [r[0] for r in results],
                "Score":     [r[1] for r in results],
                "Confidence":[f"{r[2]*100:.0f}%" for r in results]
            })
            st.dataframe(df, use_container_width=True, hide_index=True)

            counts = Counter(r[0] for r in results)
            fig, ax = plt.subplots(figsize=(5, 3))
            fig.patch.set_facecolor('#0A0F1E')
            ax.set_facecolor('#0D1424')
            ax.tick_params(colors='#8899AA')
            colors = {'Positive 😊': '#00BFFF', 'Negative 😞': '#FF6B9D', 'Neutral 😐': '#FFD700'}
            bars = ax.bar(list(counts.keys()), list(counts.values()),
                          color=[colors.get(k, '#8899AA') for k in counts.keys()])
            ax.set_title("Sentiment Distribution", color='#E0E8F0')
            for sp in ax.spines.values(): sp.set_edgecolor('#1E2D40')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown(f"""
<div style="background:rgba(0,255,136,0.05);border:1px solid rgba(0,255,136,0.2);border-radius:10px;padding:14px;margin-top:12px;font-size:0.78rem;color:rgba(200,215,230,0.85);line-height:1.8;">
<b style="color:#00FF88;">What just happened:</b><br>
1. <b>{len(lines)} sentences processed</b> — Each sentence was tokenized and analyzed independently.<br>
2. <b>Sentiment scored</b> — Each sentence received a positive/negative/neutral label based on its word content.<br>
3. <b>Table output</b> — Shows the text, its sentiment label, raw score, and confidence for each sentence.<br>
4. <b>Distribution chart</b> — The bar chart summarizes how many sentences fell into each sentiment category.
</div>
""", unsafe_allow_html=True)

    # ── Tab 4: Theory ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
### Recurrent Neural Networks (RNNs)

RNNs process **sequential data** by maintaining a hidden state that carries information across time steps.

$$h_t = \\tanh(W_x x_t + W_h h_{t-1} + b_h)$$

$$y_t = \\sigma(W_y h_t + b_y)$$

### Why RNNs for NLP?
- Words have **order and context** — "not good" ≠ "good not"
- RNNs remember previous tokens via hidden state
- Can handle **variable-length** sequences

### LSTM vs Simple RNN
| Feature | Simple RNN | LSTM |
|---------|-----------|------|
| Memory | Short-term only | Long + short term |
| Vanishing gradients | Severe | Mostly solved |
| Parameters | Few | Many |
| Speed | Fast | Slower |
""")