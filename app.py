"""
Rise — ModelOps Workspace
AI Voice Assistant + Neural Network Toolkit
Run: streamlit run app.py
"""

import streamlit as st
import sys, os, json, time, datetime

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
for folder in ["modules", "phoenix", "ui"]:
    p = os.path.join(ROOT, folder)
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Imports ────────────────────────────────────────────────────────────────────
from ui.components import (
    MAIN_CSS, HERO_3D_ANIMATION, RISE_ORB_HTML, VOICE_ENGINE_HTML,
    LOCK_SCREEN_HTML
)
from phoenix.rise_core import (
    match_command, is_wake_word, wants_example, wants_explanation,
    get_response, MODULE_INFO
)

import modules.perceptron        as mod_perceptron
import modules.forward_prop      as mod_forward_prop
import modules.backward_prop     as mod_backward_prop
import modules.sentiment_rnn     as mod_sentiment_rnn
import modules.opencv_hub        as mod_opencv_hub
import modules.cnn_visualizer    as mod_cnn_visualizer
import modules.loss_optimizers   as mod_loss_optimizers
import modules.hopfield_network  as mod_hopfield
import modules.rnn_sequence      as mod_rnn_sequence
import modules.hand_detection    as mod_hand_detection

import streamlit.components.v1 as stc

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Rise — ModelOps Workspace",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Always inject global CSS first (includes lock screen styles) ────────────────
st.markdown(MAIN_CSS, unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
defaults = {
    "app_unlocked":    False,
    "rise_active":     False,
    "active_module":   "home",
    "rise_messages":   [],
    "last_spoken_idx": 0,
    "interaction_log": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Voice-unlock via URL query param (set by JS mic when wake phrase detected) ──
try:
    _qp = st.query_params
    if _qp.get("phoenix_unlock") == "1":
        st.session_state.app_unlocked = True
        st.query_params.clear()
        st.rerun()
except Exception:
    pass  # Older Streamlit — skip; typed unlock still works

# ── Lock Screen Gate ────────────────────────────────────────────────────────────
if not st.session_state.app_unlocked:
    # Visual backdrop (orb, title, animations) — no JS needed here
    st.markdown(LOCK_SCREEN_HTML, unsafe_allow_html=True)

    # ── Mic button via Custom Component (The most robust approach) ──
    try:
        import streamlit.components.v1 as components
        phoenix_mic = components.declare_component("phoenix_mic", path=os.path.join(ROOT, "ui", "phoenix_mic"))
        mic_val = phoenix_mic()
        if mic_val == "phoenix":
            st.session_state.app_unlocked = True
            st.rerun()
    except Exception as e:
        st.error(f"Mic component error: {e}")



    # Streamlit form — Enter key OR button both submit
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown('<div class="lock-form-area">', unsafe_allow_html=True)
        with st.form("phoenix_lock", clear_on_submit=False):
            code = st.text_input(
                "Unlock Code",
                placeholder='type "phoenix" to unlock...',
                label_visibility="collapsed",
                key="lock_code",
            )
            auth_btn = st.form_submit_button("⚡  AUTHENTICATE", use_container_width=True)

        if auth_btn:
            t = code.strip().lower()
            if "phoenix" in t:
                st.session_state.app_unlocked = True
                st.rerun()
            else:
                st.error("❌ Access Denied — the code is: **phoenix**")
        st.markdown('</div>', unsafe_allow_html=True)

    st.stop()   # Nothing below renders while locked




# ── Module registry ────────────────────────────────────────────────────────────
MODULE_MAP = {
    "perceptron":       mod_perceptron,
    "forward_prop":     mod_forward_prop,
    "backward_prop":    mod_backward_prop,
    "sentiment_rnn":    mod_sentiment_rnn,
    "opencv_hub":       mod_opencv_hub,
    "cnn_visualizer":   mod_cnn_visualizer,
    "loss_optimizers":  mod_loss_optimizers,
    "hopfield_network": mod_hopfield,
    "rnn_sequence":     mod_rnn_sequence,
    "hand_detection":   mod_hand_detection,
}


def log_interaction(event_type, data=None):
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "type":      event_type,
        "data":      data or {}
    }
    st.session_state.interaction_log.append(entry)
    if len(st.session_state.interaction_log) > 500:
        st.session_state.interaction_log = st.session_state.interaction_log[-500:]


# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(RISE_ORB_HTML, unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

    nav_items = [("🏠  Home", "home")] + [
        (f"{info['icon']}  {info['name']}", key)
        for key, info in MODULE_INFO.items()
    ]
    for label, key in nav_items:
        active = st.session_state.active_module == key
        if st.button(label, key=f"nav_{key}", use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.active_module = key
            log_interaction("nav", {"module": key})
            st.rerun()

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    # Voice panel
    st.markdown('<div class="sidebar-section-label">Rise Voice</div>', unsafe_allow_html=True)

    is_active   = st.session_state.rise_active
    s_color     = "#00FF88" if is_active else "#FF4455"
    s_label     = "ONLINE" if is_active else "STANDBY"
    dot_cls     = "green" if is_active else "red"

    st.markdown(f"""
<div class="voice-status-bar">
  <div class="status-dot {dot_cls}"></div>
  <span style="color:{s_color};font-family:monospace;font-size:0.72rem;font-weight:700;">
    Phoenix: {s_label}
  </span>
</div>
""", unsafe_allow_html=True)

    if not is_active:
        st.markdown(
            '<div style="color:rgba(136,153,170,0.55);font-size:0.68rem;margin-bottom:8px;">'
            'Say <b style="color:#00BFFF;">Phoenix</b> to activate.</div>',
            unsafe_allow_html=True
        )

    user_text_to_process = ""
    try:
        import streamlit.components.v1 as components
        rise_voice = components.declare_component("rise_voice_engine", path=os.path.join(ROOT, "ui", "rise_voice_engine"))
        
        text_to_speak = ""
        if st.session_state.rise_messages:
            last_msg = st.session_state.rise_messages[-1]
            if last_msg["role"] == "rise":
                curr_idx = len(st.session_state.rise_messages)
                if st.session_state.last_spoken_idx != curr_idx:
                    st.session_state.last_spoken_idx = curr_idx
                    text_to_speak = last_msg["text"]

        voice_val = rise_voice(speech_text=text_to_speak)
        if voice_val and voice_val != st.session_state.get("last_voice_val"):
            st.session_state["last_voice_val"] = voice_val
            st.session_state["voice_text_input"] = ""
            user_text_to_process = voice_val.strip()
    except Exception as e:
        st.error(f"Voice component error: {e}")

    voice_input = st.text_input(
        "🎙️ Speak to Phoenix",
        placeholder="Type or use mic…",
        label_visibility="collapsed",
        key="voice_text_input"
    )

    col_a, col_b = st.columns(2)
    send_pressed  = col_a.button("⚡ Send",  use_container_width=True, key="voice_send")
    clear_pressed = col_b.button("🗑 Clear", use_container_width=True, key="voice_clear")

    if clear_pressed:
        st.session_state.rise_messages = []
        st.session_state["voice_text_input"] = ""
        st.rerun()

    if send_pressed and voice_input.strip():
        user_text_to_process = voice_input.strip()
        st.session_state["voice_text_input"] = ""

    if user_text_to_process:
        user_text = user_text_to_process
        st.session_state.rise_messages.append({"role": "user", "text": user_text})
        log_interaction("voice_input", {"text": user_text})

        if is_wake_word(user_text):
            st.session_state.rise_active = True
            response = get_response("wake")
            st.session_state.rise_messages.append({"role": "rise", "text": response})
        elif not st.session_state.rise_active:
            st.session_state.rise_messages.append({
                "role": "rise",
                "text": "I'm in standby. Say 'Phoenix' to activate me."
            })
        else:
            module_key = match_command(user_text)
            if module_key:
                if wants_example(user_text) and wants_explanation(user_text):
                    response = get_response("explain_and_demo", module_name=MODULE_INFO[module_key]["name"])
                elif wants_example(user_text):
                    response = get_response("example", module_name=MODULE_INFO[module_key]["name"])
                elif wants_explanation(user_text):
                    response = get_response("explain", module_name=MODULE_INFO[module_key]["name"])
                else:
                    response = get_response("open_module", module_name=MODULE_INFO[module_key]["name"])
                st.session_state.active_module = module_key
                st.session_state.rise_messages.append({"role": "rise", "text": response})
                log_interaction("module_open", {"module": module_key})
            elif any(w in user_text.lower() for w in ["sleep", "bye", "standby", "stop"]):
                st.session_state.rise_active = False
                st.session_state.rise_messages.append({"role": "rise", "text": get_response("sleep")})
            else:
                st.session_state.rise_messages.append({"role": "rise", "text": get_response("not_found")})
        st.rerun()

    # TTS handled by rise_voice_engine component

    # Chat display
    if st.session_state.rise_messages:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.rise_messages[-12:]:
            if msg["role"] == "user":
                chat_html += f'<div class="chat-bubble user-bubble">You: {msg["text"]}</div>'
            else:
                chat_html += f'<div class="chat-bubble rise-bubble">⚡ {msg["text"]}</div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    with st.expander("📋 Commands"):
        st.markdown("""
<div style="font-size:0.68rem;color:rgba(136,153,170,0.9);font-family:monospace;line-height:1.9;">
<b style="color:#00BFFF;">Activation:</b><br>
• Hey Rise / Rise start<br><br>
<b style="color:#00FF88;">New Modules:</b><br>
• Show RNN / time series<br>
• Open Hopfield network<br>
• Hand detection / webcam<br><br>
<b style="color:#FF6B9D;">Classic:</b><br>
• Show me perceptron<br>
• Open backpropagation<br>
• Launch CNN / sentiment<br><br>
<b style="color:#FFD700;">Control:</b><br>
• Rise sleep / standby
</div>
""", unsafe_allow_html=True)

    # Interaction log download
    if st.session_state.interaction_log:
        log_json = json.dumps(st.session_state.interaction_log, indent=2)
        st.download_button(
            "📥 Export Session Log",
            data=log_json,
            file_name=f"rise_session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )


# ════════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ════════════════════════════════════════════════════════════════════════════════
active_module = st.session_state.active_module

PALETTES = [
    ("#9664FF", "#00FF88"), ("#00FF88", "#00BFFF"), ("#FFD700", "#FF6B9D"),
    ("#FF6B9D", "#9664FF"), ("#00BFFF", "#FFD700"), ("#9664FF", "#FF6B9D"),
    ("#00FF88", "#FFD700"), ("#00BFFF", "#9664FF"), ("#FFD700", "#00FF88"),
    ("#FF6B9D", "#00BFFF"),
]
TAG_COLORS = {
    "New": "#00FF88", "Vision": "#FFD700", "NLP": "#FF6B9D",
    "Core": "#00BFFF", "Classic": "#9664FF", "Deep": "#FF6B9D", "Training": "#FFD700"
}

# ── HOME ────────────────────────────────────────────────────────────────────────
if active_module == "home":
    st.markdown(HERO_3D_ANIMATION, unsafe_allow_html=True)

    st.markdown("""
<div style="text-align:center;margin:0.8rem 0 2.2rem;">
  <div style="font-family:'Orbitron',sans-serif;font-size:2.8rem;font-weight:900;
    background:linear-gradient(90deg,#00BFFF 0%,#9664FF 35%,#FF6B9D 65%,#FFD700 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    letter-spacing:8px;line-height:1.1;margin-bottom:8px;">RISE</div>
  <div style="font-family:'Space Mono',monospace;font-size:0.68rem;
    color:rgba(136,153,170,0.55);letter-spacing:5px;text-transform:uppercase;margin-bottom:6px;">
    ModelOps Workspace
  </div>
  <div style="font-size:0.72rem;color:rgba(170,195,220,0.45);letter-spacing:3px;
    font-family:'Space Mono',monospace;">
    AI Voice · Neural Models · Computer Vision
  </div>
</div>
""", unsafe_allow_html=True)

    module_items = list(MODULE_INFO.items())
    new_modules  = [(k, v) for k, v in module_items if v.get("tag") in ("New", "Vision")]
    rest_modules = [(k, v) for k, v in module_items if v.get("tag") not in ("New", "Vision")]

    def render_grid(items, palette_start=0):
        cols = st.columns(3)
        for i, (key, info) in enumerate(items):
            col = cols[i % 3]
            with col:
                c1, c2 = PALETTES[(i + palette_start) % len(PALETTES)]
                tag       = info.get("tag", "")
                tag_color = TAG_COLORS.get(tag, "#88AABB")
                st.markdown(f"""
<div class="module-card" style="border-color:{c1}33;min-height:130px;">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px;">
    <div style="font-size:1.8rem;line-height:1;">{info['icon']}</div>
    <span style="font-size:0.55rem;font-family:monospace;color:{tag_color};
      background:{tag_color}18;border:1px solid {tag_color}44;
      padding:2px 7px;border-radius:10px;letter-spacing:1px;">{tag}</span>
  </div>
  <div style="font-family:'Orbitron',sans-serif;font-size:0.73rem;font-weight:700;
    color:{c1};margin-bottom:5px;line-height:1.3;">{info['name']}</div>
  <div style="font-size:0.68rem;color:rgba(136,153,170,0.78);line-height:1.55;">{info['description']}</div>
</div>
""", unsafe_allow_html=True)
                if st.button(f"Open {info['icon']}", key=f"hl_{key}", use_container_width=True):
                    st.session_state.active_module = key
                    log_interaction("module_open", {"module": key, "via": "card"})
                    st.rerun()

    st.markdown('<div class="section-label-new">✨ New in ModelOps</div>', unsafe_allow_html=True)
    render_grid(new_modules, 0)

    st.markdown('<div class="section-label-classic">Core Modules</div>', unsafe_allow_html=True)
    render_grid(rest_modules, 3)

    st.markdown("""
<div style="background:linear-gradient(135deg,rgba(0,191,255,0.04),rgba(150,100,255,0.04));
  border:1px solid rgba(0,191,255,0.12);border-radius:14px;padding:20px;margin-top:1.5rem;">
  <div style="font-family:'Orbitron',sans-serif;color:#00BFFF;font-size:0.85rem;
    font-weight:700;margin-bottom:14px;letter-spacing:2px;">⚡ RISE VOICE ASSISTANT</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
    <div style="font-size:0.74rem;color:rgba(200,215,230,0.75);line-height:1.85;">
      Type <code style="color:#00BFFF;background:rgba(0,191,255,0.1);
      padding:1px 6px;border-radius:3px;">Hey Rise</code> in the sidebar to activate.
      Rise will navigate, explain, and demonstrate any module on command.
      Voice output uses the Web Speech API for natural responses.
    </div>
    <div style="font-family:monospace;font-size:0.68rem;color:rgba(200,215,230,0.65);line-height:2.1;">
      → "Show me the Hopfield network"<br>
      → "Open RNN time series"<br>
      → "Launch hand detection"<br>
      → "Explain backpropagation"<br>
      → "Demonstrate CNN with example"
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── MODULE PAGES ───────────────────────────────────────────────────────────────
elif active_module in MODULE_MAP:
    mod  = MODULE_MAP[active_module]
    info = MODULE_INFO[active_module]
    tag  = info.get("tag", "")
    tag_color = TAG_COLORS.get(tag, "#88AABB")
    c1   = PALETTES[list(MODULE_INFO.keys()).index(active_module) % len(PALETTES)][0]

    st.markdown(f"""
<div style="display:flex;align-items:center;gap:14px;padding:14px 20px;
  background:linear-gradient(135deg,rgba(0,191,255,0.04),rgba(0,50,120,0.08));
  border:1px solid rgba(0,191,255,0.18);border-radius:14px;margin-bottom:1.5rem;">
  <div style="font-size:2.2rem;line-height:1;">{info['icon']}</div>
  <div style="flex:1;">
    <div style="font-family:'Orbitron',sans-serif;font-size:1rem;font-weight:800;
      color:#00BFFF;letter-spacing:2px;">{info['name'].upper()}</div>
    <div style="color:rgba(136,153,170,0.65);font-size:0.68rem;margin-top:3px;
      font-family:'Space Mono',monospace;">{info['description']}</div>
  </div>
  <div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">
    <span style="font-size:0.6rem;color:{tag_color};background:{tag_color}18;
      border:1px solid {tag_color}44;padding:3px 10px;border-radius:12px;
      font-family:monospace;letter-spacing:1px;">{tag}</span>
    <span style="font-family:monospace;font-size:0.58rem;color:#00FF88;
      background:rgba(0,255,136,0.07);border:1px solid rgba(0,255,136,0.22);
      padding:3px 10px;border-radius:12px;">● MODULE ACTIVE</span>
  </div>
</div>
""", unsafe_allow_html=True)

    if st.session_state.rise_active and st.session_state.rise_messages:
        last_rise_msg = next(
            (m["text"] for m in reversed(st.session_state.rise_messages) if m["role"] == "rise"),
            None
        )
        if last_rise_msg:
            st.markdown(f"""
<div style="padding:10px 16px;background:rgba(150,100,255,0.05);
  border:1px solid rgba(150,100,255,0.18);border-radius:10px;margin-bottom:1.2rem;
  display:flex;align-items:center;gap:10px;">
  <div style="width:7px;height:7px;border-radius:50%;background:#9664FF;
    flex-shrink:0;animation:pa 1.5s ease-in-out infinite;
    box-shadow:0 0 8px rgba(150,100,255,0.7);"></div>
  <div style="font-family:'Space Mono',monospace;font-size:0.7rem;
    color:rgba(200,185,255,0.85);font-style:italic;">⚡ {last_rise_msg}</div>
</div>
<style>@keyframes pa{{0%,100%{{opacity:1}}50%{{opacity:0.25}}}}</style>
""", unsafe_allow_html=True)

    mod.run()

else:
    st.session_state.active_module = "home"
    st.rerun()
