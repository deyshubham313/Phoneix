"""
Hand Detection & Face AI Module - ModelOps Workspace
Webcam-based hand detection, face recognition, and emotion tracking
via MediaPipe and face-api.js.
"""

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import json
import time
import datetime
import os


# ── Session-based log store ────────────────────────────────────────────────────
def _init_log():
    if "hand_log" not in st.session_state:
        st.session_state.hand_log = []


def _log_event(event_type, data=None):
    _init_log()
    entry = {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "event": event_type,
        "data": data or {}
    }
    st.session_state.hand_log.append(entry)
    if len(st.session_state.hand_log) > 200:
        st.session_state.hand_log = st.session_state.hand_log[-200:]


# ── MediaPipe availability check ──────────────────────────────────────────────
def _mediapipe_available():
    try:
        import mediapipe
        import cv2
        return True
    except ImportError:
        return False


# ── WebRTC-based hand detection component ─────────────────────────────────────
HAND_DETECTOR_HTML = """
<!DOCTYPE html>
<html>
<head>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #050A14; font-family: 'Courier New', monospace; }
  #container {
    width: 100%; padding: 12px; color: #E0E8F0;
    display: flex; flex-direction: column; gap: 10px;
  }
  #cam-wrap {
    position: relative; border-radius: 10px; overflow: hidden;
    border: 1px solid rgba(0,191,255,0.3); background: #0A1628;
    max-width: 480px; margin: 0 auto;
  }
  video, canvas { width: 100%; display: block; }
  canvas { position: absolute; top: 0; left: 0; }
  #status-bar {
    display: flex; gap: 12px; align-items: center;
    padding: 8px 12px; background: rgba(0,0,0,0.4);
    border-radius: 8px; border: 1px solid rgba(0,191,255,0.15);
    font-size: 0.72rem;
  }
  .indicator { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .green  { background: #00FF88; box-shadow: 0 0 6px #00FF88; }
  .yellow { background: #FFD700; box-shadow: 0 0 6px #FFD700; }
  .red    { background: #FF4455; box-shadow: 0 0 6px #FF4455; }
  #stats {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px;
  }
  .stat-card {
    background: rgba(0,191,255,0.05); border: 1px solid rgba(0,191,255,0.15);
    border-radius: 8px; padding: 8px 10px; text-align: center;
  }
  .stat-val { font-size: 1.2rem; color: #00BFFF; font-weight: bold; }
  .stat-lbl { font-size: 0.58rem; color: rgba(136,153,170,0.7); margin-top:2px; }
  #log-area {
    background: rgba(0,0,0,0.3); border: 1px solid rgba(0,191,255,0.1);
    border-radius: 8px; padding: 8px 10px; font-size: 0.66rem;
    color: rgba(136,200,255,0.8); max-height: 100px; overflow-y: auto;
    font-family: 'Courier New', monospace; line-height: 1.6;
  }
  button {
    padding: 8px 16px; border: none; border-radius: 6px; cursor: pointer;
    font-family: 'Courier New', monospace; font-size: 0.75rem; font-weight: bold;
    transition: all 0.2s;
  }
  #btn-start { background: linear-gradient(135deg, #00BFFF, #0080CC); color: white; }
  #btn-stop  { background: linear-gradient(135deg, #FF4455, #CC2233); color: white; display: none; }
  #btn-snap  { background: linear-gradient(135deg, #FFD700, #CC9900); color: #050A14; }
  .btn-row   { display: flex; gap: 8px; flex-wrap: wrap; }
</style>
</head>
<body>
<div id="container">
  <div class="btn-row">
    <button id="btn-start" onclick="startCam()">📷 Start Camera</button>
    <button id="btn-stop"  onclick="stopCam()">⏹ Stop</button>
    <button id="btn-snap"  onclick="takeSnapshot()" style="display:none">📸 Snapshot</button>
  </div>
  <div id="cam-wrap">
    <video id="vid" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
  </div>
  <div id="status-bar">
    <div class="indicator red" id="cam-dot"></div>
    <span id="cam-status">Camera offline</span>
    <div style="margin-left:auto;color:rgba(136,153,170,0.5);" id="fps-label">0 FPS</div>
  </div>
  <div id="stats">
    <div class="stat-card"><div class="stat-val" id="s-hands">0</div><div class="stat-lbl">HANDS</div></div>
    <div class="stat-card"><div class="stat-val" id="s-faces">0</div><div class="stat-lbl">FACES</div></div>
    <div class="stat-card"><div class="stat-val" style="font-size:0.85rem;line-height:1.2;" id="s-emotion">-</div><div class="stat-lbl">EMOTION</div></div>
    <div class="stat-card"><div class="stat-val" id="s-frames">0</div><div class="stat-lbl">FRAMES</div></div>
    <div class="stat-card"><div class="stat-val" id="s-events">0</div><div class="stat-lbl">EVENTS</div></div>
  </div>
  <div id="log-area">Waiting for camera...</div>
</div>

<script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/control_utils/control_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@vladmandic/face-api/dist/face-api.js" crossorigin="anonymous"></script>

<script>
let stream = null, animId = null;
let frameCount = 0, eventCount = 0, fpsCount = 0, lastFps = Date.now();
let mpHands = null, mpCamera = null;
let mpLoaded = false;
let faceModelsLoaded = false;
window.latestFaceDetections = null;
window.lastLoggedEmotion = "";

const vid     = document.getElementById('vid');
const overlay = document.getElementById('overlay');
const ctx     = overlay.getContext('2d');
const logArea = document.getElementById('log-area');

function addLog(msg) {
  const t = new Date().toLocaleTimeString('en',{hour12:false});
  logArea.innerHTML += `<div><span style="color:#FFD700">[${t}]</span> ${msg}</div>`;
  logArea.scrollTop = logArea.scrollHeight;
  eventCount++;
  document.getElementById('s-events').textContent = eventCount;
}

function setStatus(msg, color) {
  document.getElementById('cam-status').textContent = msg;
  document.getElementById('cam-dot').className = 'indicator ' + color;
}

async function startCam() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 } });
    vid.srcObject = stream;
    vid.onloadedmetadata = () => {
      overlay.width  = vid.videoWidth;
      overlay.height = vid.videoHeight;
      setStatus('Camera active — loading AI models…', 'yellow');
      addLog('📷 Camera stream started');
      document.getElementById('btn-start').style.display = 'none';
      document.getElementById('btn-stop').style.display  = 'inline-block';
      document.getElementById('btn-snap').style.display  = 'inline-block';
      tryLoadFaceApi();
      tryLoadMediaPipe();
    };
  } catch(e) {
    setStatus('Camera access denied — showing simulation', 'red');
    addLog('⚠️ Camera unavailable: ' + e.message);
    startSimulation();
  }
}

async function tryLoadFaceApi() {
  if (typeof faceapi === 'undefined') {
    addLog('⚠️ faceapi is undefined. CDN might be blocked.');
    return;
  }
  try {
    const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
    await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
    await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL);
    faceModelsLoaded = true;
    addLog('🧠 Face & Emotion AI loaded');
    detectFacesLoop();
  } catch(e) {
    console.error("Face API Error:", e);
    addLog('⚠️ Failed to load Face API: ' + e.message);
  }
}

async function detectFacesLoop() {
  if (!stream || !faceModelsLoaded || !vid.videoWidth) {
    if(stream) setTimeout(detectFacesLoop, 500);
    return;
  }
  
  try {
    const detections = await faceapi.detectAllFaces(vid, new faceapi.TinyFaceDetectorOptions()).withFaceExpressions();
    
    if (detections && detections.length > 0) {
      // Resize results without mutating the canvas dimensions
      const dims = { width: overlay.width, height: overlay.height };
      window.latestFaceDetections = faceapi.resizeResults(detections, dims);
    } else {
      window.latestFaceDetections = [];
    }
  } catch(e) {
    // ignore temporary detection errors
  }
  
  setTimeout(detectFacesLoop, 200); // ~5 fps for emotion tracking is smooth enough
}

function tryLoadMediaPipe() {
  try {
    if (typeof Hands === 'undefined') { throw new Error('Hands not loaded'); }
    const hands = new Hands({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}` });
    hands.setOptions({ maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.7, minTrackingConfidence: 0.5 });
    hands.onResults(onResults);

    const camera = new Camera(vid, {
      onFrame: async () => { try { await hands.send({ image: vid }); } catch(ex){} },
      width: 480, height: 360
    });
    camera.start();
    mpHands = hands;
    mpCamera = camera;
    mpLoaded = true;
    setStatus('AI Vision — active', 'green');
    addLog('🤖 MediaPipe Hands model loaded');
  } catch(e) {
    setStatus('Camera active — fallback detection mode', 'yellow');
    addLog('ℹ️ MediaPipe unavailable, using motion detection: ' + e.message);
    startMotionDetection();
  }
}

function onResults(results) {
  try {
    frameCount++;
    var frEl = document.getElementById('s-frames');
    if (frEl) frEl.textContent = frameCount;
    const n = (results.multiHandLandmarks || []).length;
    document.getElementById('s-hands').textContent = n;

    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (results.multiHandLandmarks) {
      for (const lm of results.multiHandLandmarks) {
        drawConnectors(ctx, lm, HAND_CONNECTIONS, { color: '#00BFFF', lineWidth: 2 });
        drawLandmarks(ctx, lm, { color: '#FF6B9D', lineWidth: 1, radius: 3 });
      }
      if (n > 0 && frameCount % 30 === 0) {
        var fc = 0; try { fc = countFingers(results.multiHandLandmarks[0]); } catch(x){}
        addLog(`✋ ${n} hand(s) — ${fc} fingers up`);
      }
    }

    // Draw Faces
    if (window.latestFaceDetections && window.latestFaceDetections.length > 0) {
      const nFaces = window.latestFaceDetections.length;
      document.getElementById('s-faces').textContent = nFaces;
      let maxEmotion = "-";
      for (const det of window.latestFaceDetections) {
        if (!det || !det.detection || !det.detection.box) continue;
        const box = det.detection.box;
        ctx.strokeStyle = '#FFD700'; ctx.lineWidth = 2;
        ctx.strokeRect(box.x, box.y, box.width, box.height);
        if (det.expressions) {
          let domE = "", maxP = 0;
          for (const [em, p] of Object.entries(det.expressions)) { if (p > maxP) { maxP = p; domE = em; } }
          if (domE) {
            maxEmotion = domE.toUpperCase();
            ctx.fillStyle = '#FFD700'; ctx.font = '14px monospace';
            ctx.fillText(maxEmotion + ' (' + Math.round(maxP*100) + '%)', box.x, box.y > 20 ? box.y - 5 : box.y + 15);
          }
        }
      }
      document.getElementById('s-emotion').textContent = maxEmotion;
      if (nFaces > 0 && maxEmotion !== '-' && maxEmotion !== window.lastLoggedEmotion && frameCount % 30 === 0) {
        window.lastLoggedEmotion = maxEmotion;
        addLog('👤 Face — Emotion: ' + maxEmotion);
      }
    } else {
      document.getElementById('s-faces').textContent = 0;
      document.getElementById('s-emotion').textContent = '-';
    }
  } catch(err) {
    console.error('onResults error:', err);
  }

  // FPS
  fpsCount++;
  const now = Date.now();
  if (now - lastFps > 1000) {
    document.getElementById('fps-label').textContent = fpsCount + ' FPS';
    fpsCount = 0; lastFps = now;
  }
}

function countFingers(lm) {
  const tips = [4, 8, 12, 16, 20];
  let count = 0;
  if (lm[4].x < lm[3].x) count++; // thumb
  for (let i = 1; i < 5; i++) if (lm[tips[i]].y < lm[tips[i]-2].y) count++;
  return count;
}

// ── Motion detection fallback ──────────────────────────────────────────────
let prevFrame = null;
function startMotionDetection() {
  const offscreen = document.createElement('canvas');
  offscreen.width = 80; offscreen.height = 60;
  const oc = offscreen.getContext('2d');

  function detect() {
    if (!stream || !vid.videoWidth) { animId = requestAnimationFrame(detect); return; }
    oc.drawImage(vid, 0, 0, 80, 60);
    const curr = oc.getImageData(0, 0, 80, 60).data;
    frameCount++;
    document.getElementById('s-frames').textContent = frameCount;

    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (prevFrame) {
      let diff = 0;
      for (let i = 0; i < curr.length; i += 4) {
        diff += Math.abs(curr[i] - prevFrame[i]) + Math.abs(curr[i+1] - prevFrame[i+1]) + Math.abs(curr[i+2] - prevFrame[i+2]);
      }
      const motion = diff / (80 * 60 * 3);
      const handsDetected = motion > 15 ? 1 : 0;
      document.getElementById('s-hands').textContent = handsDetected;
      if (handsDetected && frameCount % 40 === 0) {
        addLog(`🖐 Motion detected (score: ${motion.toFixed(1)})`);
        // Draw motion indicator
        ctx.strokeStyle = '#00BFFF'; ctx.lineWidth = 2;
        ctx.strokeRect(10, 10, overlay.width - 20, overlay.height - 20);
        ctx.fillStyle = 'rgba(0,191,255,0.05)';
        ctx.fillRect(10, 10, overlay.width - 20, overlay.height - 20);
      }
    }
    prevFrame = curr.slice();

    fpsCount++;
    const now = Date.now();
    if (now - lastFps > 1000) {
      document.getElementById('fps-label').textContent = fpsCount + ' FPS';
      fpsCount = 0; lastFps = now;
    }
    animId = requestAnimationFrame(detect);
  }
  detect();
}

// ── Simulation mode (no camera) ────────────────────────────────────────────
function startSimulation() {
  document.getElementById('btn-start').style.display = 'none';
  document.getElementById('btn-stop').style.display  = 'inline-block';
  setStatus('Simulation mode — no camera', 'yellow');
  addLog('🎲 Running hand simulation');

  const JOINTS = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20],
    [5,9],[9,13],[13,17],
  ];

  function randHand(cx, cy, t) {
    const pts = [];
    const wrist = [cx, cy];
    pts.push(wrist);
    // simplified pseudo-hand
    const dirs = [
      [-0.12,0],[0.08,-0.3],[0.06,-0.52],[0.04,-0.68],[0.02,-0.80],
      [0.12,-0.32],[0.16,-0.58],[0.18,-0.74],[0.20,-0.86],
      [0.25,-0.30],[0.32,-0.56],[0.34,-0.72],[0.36,-0.84],
      [0.36,-0.28],[0.44,-0.50],[0.46,-0.64],[0.48,-0.76],
      [0.45,-0.22],[0.56,-0.40],[0.58,-0.52],[0.60,-0.62],
    ];
    for (const [dx, dy] of dirs) {
      const jitter = (Math.sin(t * 1.3 + dx * 10) * 0.02);
      pts.push([cx + dx * overlay.width + jitter * 30, cy + dy * overlay.height]);
    }
    return pts;
  }

  function drawSim(ts) {
    if (!stream) { // still running in sim
      const t = ts * 0.001;
      ctx.clearRect(0, 0, overlay.width || 480, overlay.height || 360);
      overlay.width = overlay.width || 480; overlay.height = overlay.height || 360;

      // Fake camera bg
      ctx.fillStyle = '#0A1628';
      ctx.fillRect(0, 0, overlay.width, overlay.height);
      ctx.fillStyle = 'rgba(0,191,255,0.03)';
      ctx.fillRect(0, 0, overlay.width, overlay.height);

      // Grid
      ctx.strokeStyle = 'rgba(0,191,255,0.05)'; ctx.lineWidth = 1;
      for (let x = 0; x < overlay.width; x += 40) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,overlay.height); ctx.stroke(); }
      for (let y = 0; y < overlay.height; y += 40) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(overlay.width,y); ctx.stroke(); }

      const cx = overlay.width * (0.35 + 0.12 * Math.sin(t * 0.4));
      const cy = overlay.height * (0.55 + 0.08 * Math.sin(t * 0.3));
      const hand = randHand(cx, cy, t);

      for (const [a, b] of JOINTS) {
        if (!hand[a] || !hand[b]) continue;
        ctx.strokeStyle = `rgba(0,191,255,0.7)`; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(...hand[a]); ctx.lineTo(...hand[b]); ctx.stroke();
      }
      for (const [x, y] of hand) {
        ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fillStyle = '#FF6B9D'; ctx.fill();
      }

      frameCount++;
      document.getElementById('s-frames').textContent = frameCount;
      document.getElementById('s-hands').textContent  = '1 (sim)';
      if (frameCount % 90 === 0) addLog('✋ Simulated hand at (' + Math.round(cx) + ',' + Math.round(cy) + ')');

      fpsCount++;
      const now = Date.now();
      if (now - lastFps > 1000) { document.getElementById('fps-label').textContent = fpsCount + ' FPS'; fpsCount = 0; lastFps = now; }
    }
    animId = requestAnimationFrame(drawSim);
  }
  animId = requestAnimationFrame(drawSim);
}

function stopCam() {
  if (animId) cancelAnimationFrame(animId);
  if (mpCamera) mpCamera.stop();
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  vid.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  setStatus('Camera stopped', 'red');
  document.getElementById('btn-start').style.display = 'inline-block';
  document.getElementById('btn-stop').style.display  = 'none';
  document.getElementById('btn-snap').style.display  = 'none';
  addLog('⏹ Camera stopped. Total frames: ' + frameCount);
}

function takeSnapshot() {
  const snap = document.createElement('canvas');
  snap.width = overlay.width; snap.height = overlay.height;
  const sc = snap.getContext('2d');
  if (vid.videoWidth) sc.drawImage(vid, 0, 0);
  sc.drawImage(overlay, 0, 0);
  const link = document.createElement('a');
  link.download = 'hand_snapshot_' + Date.now() + '.png';
  link.href = snap.toDataURL();
  link.click();
  addLog('📸 Snapshot saved');
}
</script>
</body>
</html>
"""


def run():
    _init_log()

    st.markdown("""
<div style="background:linear-gradient(135deg,rgba(255,215,0,0.06),rgba(200,150,0,0.1));
  border:1px solid rgba(255,215,0,0.25);border-radius:12px;padding:16px;margin-bottom:1.5rem;">
  <div style="font-family:'Orbitron',sans-serif;color:#FFD700;font-size:1rem;font-weight:700;">
    👁️ AI Vision Hub — Computer Vision Diagnostics
  </div>
  <div style="color:rgba(255,240,180,0.8);font-size:0.78rem;margin-top:6px;line-height:1.6;">
    This module uses <b>Real-Time Computer Vision</b> to analyze video frames directly in your browser.<br>
    🖐️ <b>Hand Landmark Detection</b>: Identifies 21 key points on your hand to track movement and gestures.<br>
    👤 <b>Face Detection</b>: Uses a lightweight neural network to locate faces and draw bounding boxes.<br>
    🎭 <b>Emotion Classification</b>: Analyzes facial features to predict emotions like happiness, sadness, or surprise.
  </div>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("#### 📹 Live Vision Stream")
        st.markdown("""
<div style="font-size:0.72rem;color:rgba(200,215,230,0.6);margin-bottom:8px;line-height:1.5;">
<b>How the Vision Hub Starts (Step-by-Step):</b><br>
1️⃣ <b>Webcam Activation</b>: The browser requests secure access to your camera stream.<br>
2️⃣ <b>Model Loading</b>: Pre-trained AI "weights" (the knowledge) are loaded into your browser's memory.<br>
3️⃣ <b>Frame Analysis</b>: Every 30 milliseconds, the AI scans the current frame for specific patterns (eyes, fingers, etc.).<br>
4️⃣ <b>Overlay Rendering</b>: The detected points and boxes are drawn onto the screen using high-speed GPU graphics.
</div>
""", unsafe_allow_html=True)
        components.html(HAND_DETECTOR_HTML, height=580, scrolling=False)

    with col2:
        st.markdown("#### 📊 Session Log")

        if st.button("🗑️ Clear Log", use_container_width=True):
            from ui.components import phoenix_speak
            phoenix_speak("Clearing the AI Vision session log.")
            st.session_state.hand_log = []
            st.rerun()

        if st.session_state.hand_log:
            log_html = '<div style="max-height:380px;overflow-y:auto;font-family:monospace;font-size:0.68rem;line-height:1.8;">'
            for entry in reversed(st.session_state.hand_log[-50:]):
                log_html += f'<div style="color:rgba(136,200,255,0.7);">[{entry["timestamp"]}] <span style="color:#E0E8F0">{entry["event"]}</span></div>'
            log_html += '</div>'
            st.markdown(log_html, unsafe_allow_html=True)
        else:
            st.info("No events logged yet. Start the camera above.")

        st.markdown("#### How Each Feature Works")
        st.markdown("""
<div style="font-size:0.72rem;color:rgba(200,215,230,0.8);line-height:1.8;background:rgba(0,0,0,0.2);
  border-radius:8px;padding:12px;border:1px solid rgba(0,191,255,0.1);">
<b style="color:#00BFFF">✋ Hand Detection (MediaPipe)</b><br>
<i>What:</i> Detects your hand and draws 21 landmark points (wrist + 4 joints per finger).<br>
<i>How:</i> A neural network locates the palm first, then refines each finger joint in 3D space. Finger counting compares tip vs knuckle positions.<br><br>
<b style="color:#FFD700">👤 Face Recognition (face-api.js)</b><br>
<i>What:</i> Draws a gold bounding box around every face in the camera.<br>
<i>How:</i> TinyFaceDetector, a MobileNet-based CNN, scans the image at multiple scales to find faces.<br><br>
<b style="color:#FF6B9D">😊 Emotion Tracking</b><br>
<i>What:</i> Shows your expression: Happy, Sad, Angry, Surprised, Disgusted, Fearful, or Neutral.<br>
<i>How:</i> A second neural net analyzes facial features (eyebrows, mouth, eyes) and outputs a probability for each of 7 emotions.<br><br>
<b style="color:#9664FF">⚡ Browser Execution</b><br>
All models are cached and run on your GPU via WebGL. No data leaves your machine.
</div>
""", unsafe_allow_html=True)

        if st.button("📥 Export Log (JSON)", use_container_width=True):
            if st.session_state.hand_log:
                from ui.components import phoenix_speak
                phoenix_speak("Exporting the AI Vision log as a JSON file.")
                import json
                log_json = json.dumps(st.session_state.hand_log, indent=2)
                st.download_button(
                    "⬇️ Download hand_log.json",
                    data=log_json,
                    file_name=f"hand_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            else:
                st.warning("No log data yet.")

