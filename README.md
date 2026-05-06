# ⚡ Rise — ModelOps Workspace v2.1

**Industry-grade AI Voice Assistant + Neural Network Toolkit + Face Attendance**

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or open `ui/neural_lab.html` directly in **Chrome** or **Edge** for the full web interface.

---

## 📁 Project Structure

```
rise_project/
├── app.py                        ← Main entry point (Streamlit)
├── requirements.txt
│
├── phoenix/
│   ├── phoenix_core.py           ← Phoenix voice assistant brain
│   ├── rise_core.py              ← Rise voice assistant brain
│   └── __init__.py
│
├── modules/
│   ├── perceptron.py             ← Single/multi-layer perceptrons
│   ├── forward_prop.py           ← Forward propagation visualizer
│   ├── backward_prop.py          ← Backpropagation explorer
│   ├── sentiment_rnn.py          ← Sentiment analysis
│   ├── opencv_hub.py             ← Computer vision filters
│   ├── cnn_visualizer.py         ← CNN architecture visualizer
│   ├── loss_optimizers.py        ← Loss functions & optimizers
│   ├── hopfield_network.py       ← Hopfield associative memory
│   ├── rnn_sequence.py           ← Real RNN with BPTT
│   ├── hand_detection.py         ← Webcam hand detection
│   └── __init__.py
│
└── ui/
    ├── neural_lab.html           ← ★ MAIN WEB INTERFACE (open in Chrome)
    └── components.py             ← Streamlit design system
```

---

## ✨ What's New in v2.1

| Feature | Details |
|---|---|
| **Face Attendance System** | Real-time face detection via webcam, register faces, auto-mark attendance, export CSV |
| **Fixed Voice Assistant** | Auto-starts mic after unlock greeting, Chrome TTS cutoff fix, better UK male voice |
| **Auto-start listening** | Mic activates automatically after "Phoenix arise" unlock — no click needed |
| **Callback-based TTS** | speak() now accepts onDone callback for chained voice actions |
| **face-api.js integration** | SSD MobileNet v1 + FaceLandmark68 + FaceRecognition — runs 100% in browser |

---

## 🎤 Voice Commands

| Command | Action |
|---|---|
| `phoenix arise` | Unlock + activate assistant |
| `show me perceptron` | Open Perceptron Lab |
| `explain backpropagation` | Open + theory tab |
| `open face attendance` | Open Face Attendance module |
| `open CNN visualizer` | Open CNN module |
| `explain sentiment` | Open Sentiment RNN |
| `phoenix sleep` | Deactivate assistant |

---

## 📷 Face Attendance — How to Use

1. Open `ui/neural_lab.html` in **Chrome** (required for camera + voice)
2. Say **"phoenix arise"** or type it to unlock
3. Navigate to **Face Attendance** module
4. Click **Start Camera** — models load automatically (~6MB, first time only)
5. Enter name + ID, look at camera, click **Register Face**
6. When face is visible and recognized (green box), click **Mark Attendance**
7. View log in **Attendance Log** tab — export as CSV anytime

---

## 🔒 Authentication

- **Unlock code:** `phoenix arise`  
- Supports both typing and voice recognition on the lock screen
- Works in Chrome/Edge (Web Speech API required for voice)

---

## 🌐 Browser Requirements

| Feature | Requirement |
|---|---|
| Voice recognition | Chrome 25+ or Edge 79+ |
| Text-to-speech | All modern browsers |
| Face detection | Chrome/Edge/Firefox (WebRTC + WebGL) |
| Camera access | HTTPS or localhost |

---

*Built with face-api.js · TensorFlow.js · Web Speech API*
