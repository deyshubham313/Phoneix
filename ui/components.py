"""
UI Components — Rise / ModelOps Workspace
Professional, industry-grade design system with 3D effects and animations.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════════
MAIN_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">

<style>
:root {
  --bg-0:#020810; --bg-1:#050A14; --bg-2:#0A1628;
  --accent-b:#00BFFF; --accent-p:#9664FF; --accent-g:#00FF88;
  --accent-r:#FF6B9D; --accent-y:#FFD700;
  --text-0:#E0E8F0; --text-1:rgba(200,215,230,0.8); --text-2:rgba(136,153,170,0.6);
  --border:rgba(0,191,255,0.12); --radius:14px;
  --font-mono:'Space Mono',monospace; --font-hd:'Orbitron',sans-serif;
}

html,body,.stApp{background:var(--bg-0)!important;color:var(--text-0)!important;}

.stApp{
  background:
    radial-gradient(ellipse 80% 40% at 20% 10%,rgba(0,100,200,0.06) 0%,transparent 60%),
    radial-gradient(ellipse 60% 40% at 80% 80%,rgba(100,50,200,0.05) 0%,transparent 60%),
    var(--bg-0)!important;
}

[data-testid="stSidebar"]{
  background:linear-gradient(180deg,rgba(0,80,160,0.07) 0%,transparent 30%),rgba(5,10,20,0.98)!important;
  border-right:1px solid rgba(0,191,255,0.08)!important;
}
[data-testid="stSidebar"]>div{padding-top:0.5rem!important;}

.stButton>button{
  background:rgba(0,191,255,0.06)!important;
  border:1px solid rgba(0,191,255,0.18)!important;
  color:var(--text-1)!important;border-radius:8px!important;
  font-family:var(--font-mono)!important;font-size:0.72rem!important;
  letter-spacing:0.5px!important;transition:all 0.25s ease!important;
  padding:6px 12px!important;
}
.stButton>button:hover{
  background:rgba(0,191,255,0.12)!important;border-color:rgba(0,191,255,0.4)!important;
  color:#00BFFF!important;box-shadow:0 0 16px rgba(0,191,255,0.15)!important;
  transform:translateY(-1px)!important;
}
.stButton>button[kind="primary"]{
  background:linear-gradient(135deg,rgba(0,191,255,0.18),rgba(0,100,200,0.22))!important;
  border-color:rgba(0,191,255,0.5)!important;color:#00BFFF!important;
  box-shadow:0 0 14px rgba(0,191,255,0.12),inset 0 1px 0 rgba(255,255,255,0.05)!important;
}

.stTextInput>div>div>input{
  background:rgba(10,22,40,0.8)!important;border:1px solid rgba(0,191,255,0.2)!important;
  border-radius:8px!important;color:var(--text-0)!important;
  font-family:var(--font-mono)!important;font-size:0.75rem!important;
  transition:border-color 0.2s,box-shadow 0.2s!important;
}
.stTextInput>div>div>input:focus{
  border-color:rgba(0,191,255,0.5)!important;box-shadow:0 0 12px rgba(0,191,255,0.12)!important;
}

.stTabs [data-baseweb="tab-list"]{
  background:rgba(5,10,20,0.6)!important;border-bottom:1px solid rgba(0,191,255,0.12)!important;gap:4px!important;
}
.stTabs [data-baseweb="tab"]{
  color:var(--text-2)!important;font-family:var(--font-mono)!important;
  font-size:0.72rem!important;letter-spacing:0.5px!important;border-radius:8px 8px 0 0!important;
}
.stTabs [aria-selected="true"]{
  color:var(--accent-b)!important;background:rgba(0,191,255,0.08)!important;
  border-bottom:2px solid var(--accent-b)!important;
}

[data-testid="metric-container"]{
  background:rgba(10,22,40,0.6)!important;border:1px solid rgba(0,191,255,0.1)!important;
  border-radius:10px!important;padding:10px 14px!important;
}
[data-testid="metric-container"] label{
  color:var(--text-2)!important;font-family:var(--font-mono)!important;
  font-size:0.65rem!important;letter-spacing:1px!important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"]{
  color:var(--accent-b)!important;font-family:var(--font-hd)!important;font-size:1.2rem!important;
}

[data-testid="stSelectbox"]>div>div{
  background:rgba(10,22,40,0.8)!important;border:1px solid rgba(0,191,255,0.18)!important;
  border-radius:8px!important;color:var(--text-0)!important;
}
[data-testid="stProgressBar"]>div>div{
  background:linear-gradient(90deg,var(--accent-b),var(--accent-p))!important;
}

.stCode,pre,code{
  background:rgba(5,10,20,0.9)!important;border:1px solid rgba(0,191,255,0.12)!important;
  border-radius:8px!important;font-family:var(--font-mono)!important;
  font-size:0.72rem!important;color:#7EC8E3!important;
}
hr{border:none!important;border-top:1px solid rgba(0,191,255,0.08)!important;margin:1rem 0!important;}

.streamlit-expanderHeader{
  background:rgba(10,22,40,0.5)!important;border:1px solid rgba(0,191,255,0.1)!important;
  border-radius:8px!important;color:var(--text-1)!important;
  font-family:var(--font-mono)!important;font-size:0.72rem!important;
}

.sidebar-section-label{font-family:var(--font-mono);font-size:0.6rem;color:rgba(136,153,170,0.4);
  letter-spacing:3px;text-transform:uppercase;margin:10px 0 6px 2px;}
.sidebar-divider{height:1px;background:linear-gradient(90deg,transparent,rgba(0,191,255,0.12),transparent);margin:10px 0;}

.voice-status-bar{display:flex;align-items:center;gap:8px;padding:7px 10px;
  background:rgba(0,0,0,0.3);border:1px solid rgba(0,191,255,0.1);
  border-radius:8px;margin-bottom:8px;}
.status-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
.status-dot.green{background:#00FF88;box-shadow:0 0 6px #00FF88;animation:blink 2s infinite;}
.status-dot.red{background:#FF4455;box-shadow:0 0 6px #FF4455;}
.status-dot.yellow{background:#FFD700;box-shadow:0 0 6px #FFD700;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0.35}}

.chat-container{max-height:280px;overflow-y:auto;padding:4px 2px;margin-top:8px;
  scrollbar-width:thin;scrollbar-color:rgba(0,191,255,0.2) transparent;}
.chat-bubble{display:inline-block;max-width:92%;word-wrap:break-word;
  padding:6px 10px;border-radius:10px;font-size:0.68rem;margin:3px 0;line-height:1.5;}
.user-bubble{background:rgba(0,191,255,0.1);border:1px solid rgba(0,191,255,0.18);
  color:#C8E8F8;float:right;clear:both;border-radius:10px 10px 2px 10px;}
.rise-bubble{background:rgba(150,100,255,0.08);border:1px solid rgba(150,100,255,0.18);
  color:#D8C8FF;float:left;clear:both;border-radius:10px 10px 10px 2px;}

.module-card{padding:16px;background:linear-gradient(145deg,rgba(10,22,40,0.7),rgba(5,12,25,0.9));
  border:1px solid rgba(0,191,255,0.15);border-radius:var(--radius);margin-bottom:10px;
  position:relative;overflow:hidden;}
.module-card::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,rgba(0,191,255,0.2),transparent);}

.section-label-new{font-family:var(--font-mono);font-size:0.62rem;color:rgba(0,255,136,0.5);
  letter-spacing:3px;text-transform:uppercase;margin:0 0 12px 2px;}
.section-label-classic{font-family:var(--font-mono);font-size:0.62rem;color:rgba(136,153,170,0.35);
  letter-spacing:3px;text-transform:uppercase;margin:20px 0 12px 2px;}

::-webkit-scrollbar{width:4px;height:4px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:rgba(0,191,255,0.2);border-radius:2px;}
::-webkit-scrollbar-thumb:hover{background:rgba(0,191,255,0.4);}

.stAlert{border-radius:10px!important;border:1px solid rgba(0,191,255,0.15)!important;
  background:rgba(10,22,40,0.6)!important;}
[data-testid="stDownloadButton"]>button{
  background:rgba(0,255,136,0.07)!important;border-color:rgba(0,255,136,0.25)!important;
  color:#00FF88!important;font-size:0.7rem!important;}

/* ─── LOCK SCREEN ─── */
.lock-wrap{display:flex;flex-direction:column;align-items:center;
  padding-top:12vh;padding-bottom:2rem;user-select:none;}

#lockOrb{width:110px;height:110px;border-radius:50%;
  background:radial-gradient(circle at 35% 30%,#4fc3f7,#0040ff 60%,#000050);
  box-shadow:0 0 40px rgba(0,191,255,.6),0 0 80px rgba(0,80,255,.3),0 0 120px rgba(0,60,200,.15);
  animation:orbFloat 3s ease-in-out infinite,orbPulse 2s ease-in-out infinite;
  margin-bottom:2rem;position:relative;}
#lockOrb::after{content:'';position:absolute;inset:-8px;border-radius:50%;
  border:2px solid rgba(0,191,255,.4);animation:orbRing 4s linear infinite;}
#lockOrb::before{content:'';position:absolute;inset:-18px;border-radius:50%;
  border:1px solid rgba(0,191,255,.15);animation:orbRing 7s linear infinite reverse;}

@keyframes orbFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-12px)}}
@keyframes orbPulse{
  0%,100%{box-shadow:0 0 40px rgba(0,191,255,.6),0 0 80px rgba(0,80,255,.3)}
  50%{box-shadow:0 0 60px rgba(0,191,255,.9),0 0 120px rgba(0,150,255,.5),0 0 180px rgba(0,100,255,.2)}}
@keyframes orbRing{from{transform:rotate(0)}to{transform:rotate(360deg)}}

#lockTitle{font-family:'Orbitron',monospace,sans-serif;font-size:2.2rem;font-weight:900;
  letter-spacing:6px;background:linear-gradient(90deg,#00BFFF,#9B59FF,#FF6B9D);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
#lockSub{font-family:'Space Mono',monospace;font-size:0.68rem;letter-spacing:4px;
  color:rgba(136,170,200,.55);margin:0.4rem 0 2rem;text-transform:uppercase;}
#lockHint{color:rgba(136,170,200,.5);font-family:'Space Mono',monospace;
  font-size:0.68rem;margin-bottom:1.2rem;letter-spacing:1px;}

/* Lock screen — style the Streamlit input & button */
.lock-form-area .stTextInput > div > div > input{
  background:rgba(0,191,255,.06)!important;border:1px solid rgba(0,191,255,.35)!important;
  border-radius:8px!important;color:#D0E8FF!important;
  font-family:'Space Mono',monospace!important;font-size:0.88rem!important;
  text-align:center!important;letter-spacing:2px!important;padding:12px 20px!important;}
.lock-form-area .stTextInput > div > div > input:focus{
  border-color:#00BFFF!important;box-shadow:0 0 20px rgba(0,191,255,.3)!important;}
.lock-form-area .stFormSubmitButton > button,
.lock-form-area .stButton > button{
  width:100%!important;padding:10px 32px!important;
  background:linear-gradient(135deg,rgba(0,191,255,.2),rgba(0,80,255,.3))!important;
  border:1px solid rgba(0,191,255,.5)!important;border-radius:8px!important;
  color:#00BFFF!important;font-family:'Orbitron',monospace,sans-serif!important;
  font-size:0.75rem!important;letter-spacing:2px!important;margin-top:0.5rem!important;}
.lock-form-area .stFormSubmitButton > button:hover,
.lock-form-area .stButton > button:hover{
  box-shadow:0 0 20px rgba(0,191,255,.5)!important;background:rgba(0,191,255,.3)!important;}
</style>
"""





# ═══════════════════════════════════════════════════════════════════════════════
# HERO 3D ANIMATION
# ═══════════════════════════════════════════════════════════════════════════════
HERO_3D_ANIMATION = """
<div id="hero-wrap" style="width:100%;height:240px;position:relative;overflow:hidden;
  border-radius:16px;background:linear-gradient(135deg,#020810 0%,#040C1A 50%,#020810 100%);
  border:1px solid rgba(0,191,255,0.1);margin-bottom:0.5rem;">
  <canvas id="hero-canvas" style="position:absolute;inset:0;width:100%;height:100%;display:block;"></canvas>
  <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none;z-index:2;">
    <div style="font-family:'Orbitron',sans-serif;font-size:2.2rem;font-weight:900;
      background:linear-gradient(90deg,#00BFFF,#9664FF,#FF6B9D,#FFD700);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
      letter-spacing:8px;margin-bottom:6px;filter:drop-shadow(0 0 20px rgba(0,191,255,0.3));">RISE</div>
    <div style="font-family:'Space Mono',monospace;font-size:0.6rem;letter-spacing:4px;
      color:rgba(0,191,255,0.4);text-transform:uppercase;">ModelOps Workspace</div>
  </div>
  <div id="scan-line" style="position:absolute;top:0;left:0;width:100%;height:1px;
    background:linear-gradient(90deg,transparent,rgba(0,191,255,0.4),transparent);
    animation:scan 4s linear infinite;z-index:1;pointer-events:none;"></div>
  <div style="position:absolute;top:12px;left:12px;width:20px;height:20px;
    border-top:1px solid rgba(0,191,255,0.4);border-left:1px solid rgba(0,191,255,0.4);pointer-events:none;"></div>
  <div style="position:absolute;top:12px;right:12px;width:20px;height:20px;
    border-top:1px solid rgba(0,191,255,0.4);border-right:1px solid rgba(0,191,255,0.4);pointer-events:none;"></div>
  <div style="position:absolute;bottom:12px;left:12px;width:20px;height:20px;
    border-bottom:1px solid rgba(0,191,255,0.4);border-left:1px solid rgba(0,191,255,0.4);pointer-events:none;"></div>
  <div style="position:absolute;bottom:12px;right:12px;width:20px;height:20px;
    border-bottom:1px solid rgba(0,191,255,0.4);border-right:1px solid rgba(0,191,255,0.4);pointer-events:none;"></div>
</div>
<style>@keyframes scan{0%{top:0%}100%{top:100%}}</style>
<script>
(function(){
  const canvas=document.getElementById('hero-canvas');
  if(!canvas)return;
  const ctx=canvas.getContext('2d');
  let W,H,nodes=[],pulses=[],t0=performance.now();
  const COLORS=['#00BFFF','#9664FF','#FF6B9D','#FFD700','#00FF88'];
  const LAYERS=[3,5,7,7,5,3];
  function resize(){
    W=canvas.offsetWidth||700;H=canvas.offsetHeight||240;
    canvas.width=W;canvas.height=H;buildNet();
  }
  function buildNet(){
    nodes=[];
    const lw=W/(LAYERS.length+1);
    LAYERS.forEach((n,li)=>{
      const lh=H/(n+1);
      for(let ni=0;ni<n;ni++){
        nodes.push({x:lw*(li+1)+(Math.random()-0.5)*8,y:lh*(ni+1),
          layer:li,r:3+Math.random()*3,phase:Math.random()*Math.PI*2,
          speed:0.008+Math.random()*0.015,color:COLORS[li%COLORS.length]});
      }
    });
    for(let i=0;i<12;i++)spawnPulse();
  }
  function spawnPulse(){
    const from=nodes[Math.floor(Math.random()*nodes.length)];
    if(!from)return;
    const toLayer=nodes.filter(n=>n.layer===from.layer+1);
    if(!toLayer.length)return;
    const to=toLayer[Math.floor(Math.random()*toLayer.length)];
    pulses.push({x:from.x,y:from.y,tx:to.x,ty:to.y,t:0,
      speed:0.005+Math.random()*0.01,color:COLORS[Math.floor(Math.random()*COLORS.length)]});
  }
  function draw(ts){
    const e=(ts-t0)*0.001;
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle='rgba(0,80,160,0.04)';ctx.lineWidth=1;
    for(let x=0;x<W;x+=40){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
    for(let y=0;y<H;y+=40){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}
    for(let a=0;a<nodes.length;a++){
      for(let b=0;b<nodes.length;b++){
        if(nodes[b].layer!==nodes[a].layer+1)continue;
        ctx.strokeStyle=`rgba(0,191,255,${0.025+0.012*Math.sin(e*0.4+a*0.1)})`;
        ctx.lineWidth=0.5;ctx.beginPath();ctx.moveTo(nodes[a].x,nodes[a].y);ctx.lineTo(nodes[b].x,nodes[b].y);ctx.stroke();
      }
    }
    for(let i=pulses.length-1;i>=0;i--){
      const p=pulses[i];p.t+=p.speed;
      if(p.t>=1){pulses.splice(i,1);spawnPulse();continue;}
      const px=p.x+(p.tx-p.x)*p.t,py=p.y+(p.ty-p.y)*p.t;
      const g=ctx.createRadialGradient(px,py,0,px,py,6);
      g.addColorStop(0,p.color+'CC');g.addColorStop(1,p.color+'00');
      ctx.beginPath();ctx.arc(px,py,6,0,Math.PI*2);ctx.fillStyle=g;ctx.fill();
    }
    nodes.forEach(n=>{
      const pulse=0.5+0.5*Math.sin(e*n.speed*60+n.phase);
      const r=n.r*(1+0.25*pulse),alpha=0.3+0.6*pulse;
      const glow=ctx.createRadialGradient(n.x,n.y,0,n.x,n.y,r*3.5);
      glow.addColorStop(0,n.color+Math.round(alpha*200).toString(16).padStart(2,'0'));
      glow.addColorStop(1,n.color+'00');
      ctx.beginPath();ctx.arc(n.x,n.y,r*3.5,0,Math.PI*2);ctx.fillStyle=glow;ctx.fill();
      ctx.beginPath();ctx.arc(n.x,n.y,r,0,Math.PI*2);
      ctx.fillStyle=n.color+Math.round(alpha*255).toString(16).padStart(2,'0');ctx.fill();
    });
    requestAnimationFrame(draw);
  }
  window.addEventListener('resize',resize);resize();requestAnimationFrame(draw);
})();
</script>
"""


# ═══════════════════════════════════════════════════════════════════════════════
# RISE ORB
# ═══════════════════════════════════════════════════════════════════════════════
RISE_ORB_HTML = """
<div style="text-align:center;padding:16px 0 12px;position:relative;">
  <div style="position:relative;display:inline-block;margin-bottom:10px;">
    <div style="width:64px;height:64px;border-radius:50%;margin:0 auto;position:relative;
      background:radial-gradient(circle at 35% 35%,rgba(0,191,255,0.7),rgba(0,60,140,0.5),rgba(5,10,20,0.95));
      box-shadow:0 0 30px rgba(0,191,255,0.25),0 0 60px rgba(0,100,200,0.12),
        inset 0 1px 0 rgba(255,255,255,0.1),inset 0 -2px 0 rgba(0,0,0,0.4);
      animation:orb-breathe 3s ease-in-out infinite;">
      <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-52%);font-size:1.4rem;line-height:1;">⚡</div>
    </div>
    <div style="position:absolute;inset:-4px;border-radius:50%;
      border:1px solid rgba(0,191,255,0.2);animation:ring-spin 8s linear infinite;"></div>
    <div style="position:absolute;inset:-8px;border-radius:50%;
      border:1px dashed rgba(0,191,255,0.08);animation:ring-spin 14s linear infinite reverse;"></div>
  </div>
  <div style="font-family:'Orbitron',sans-serif;font-size:0.95rem;font-weight:900;
    background:linear-gradient(90deg,#00BFFF,#9664FF);-webkit-background-clip:text;
    -webkit-text-fill-color:transparent;letter-spacing:4px;margin-bottom:2px;">RISE</div>
  <div style="font-family:'Space Mono',monospace;font-size:0.52rem;
    color:rgba(136,153,170,0.4);letter-spacing:3px;text-transform:uppercase;">ModelOps Workspace</div>
</div>
<style>
@keyframes orb-breathe{0%,100%{box-shadow:0 0 24px rgba(0,191,255,0.2),0 0 50px rgba(0,100,200,0.1),inset 0 1px 0 rgba(255,255,255,0.1);}50%{box-shadow:0 0 36px rgba(0,191,255,0.35),0 0 70px rgba(0,100,200,0.18),inset 0 1px 0 rgba(255,255,255,0.1);}}
@keyframes ring-spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════════
# VOICE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
VOICE_ENGINE_HTML = """
<style>
#rise-vw{display:flex;align-items:center;gap:8px;padding:6px 2px;}
#rise-mb{width:36px;height:36px;border-radius:50%;border:1px solid rgba(0,191,255,0.3);
  cursor:pointer;background:linear-gradient(135deg,rgba(0,191,255,0.15),rgba(0,100,200,0.2));
  display:flex;align-items:center;justify-content:center;font-size:1rem;
  transition:all 0.2s;flex-shrink:0;color:white;}
#rise-mb:hover{transform:scale(1.08);box-shadow:0 0 14px rgba(0,191,255,0.3);}
#rise-mb.rise-active{
  background:linear-gradient(135deg,rgba(255,107,157,0.2),rgba(200,50,100,0.25))!important;
  border-color:rgba(255,107,157,0.5)!important;animation:rise-pb 1.2s ease-in-out infinite;}
@keyframes rise-pb{0%,100%{box-shadow:0 0 8px rgba(255,107,157,0.3)}50%{box-shadow:0 0 20px rgba(255,107,157,0.5)}}
#rise-ww{flex:1;height:28px;position:relative;overflow:hidden;border-radius:6px;
  background:rgba(5,10,20,0.6);border:1px solid rgba(0,191,255,0.1);}
#rise-wc{width:100%;height:100%;display:block;}
#rise-st{font-family:'Courier New',monospace;font-size:0.58rem;color:rgba(136,153,170,0.5);white-space:nowrap;}
</style>
<div id="rise-vw">
  <button id="rise-mb" onclick="riseToggleMic()" title="Click to use voice input">🎙️</button>
  <div id="rise-ww"><canvas id="rise-wc"></canvas></div>
  <span id="rise-st">Idle</span>
</div>
<script>
(function(){
  let rec=null, listening=false;
  const btn=document.getElementById('rise-mb');
  const canvas=document.getElementById('rise-wc');
  const ctx=canvas.getContext('2d');
  const st=document.getElementById('rise-st');
  let wd=Array(40).fill(0);

  function rc(){canvas.width=canvas.parentElement.offsetWidth||200;canvas.height=28;}
  rc();

  function aw(){
    rc();ctx.clearRect(0,0,canvas.width,canvas.height);
    const W=canvas.width,H=canvas.height,mid=H/2;
    wd.shift();wd.push(listening?(Math.random()*0.7+0.1):(Math.random()*0.08));
    ctx.beginPath();ctx.strokeStyle=listening?'rgba(255,107,157,0.8)':'rgba(0,191,255,0.3)';ctx.lineWidth=1.5;
    for(let i=0;i<wd.length;i++){const x=W*(i/wd.length);const y=mid+(wd[i]*mid*0.85)*Math.sin((i/wd.length)*Math.PI);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}
    ctx.stroke();
    ctx.beginPath();ctx.strokeStyle=listening?'rgba(255,107,157,0.3)':'rgba(0,191,255,0.1)';
    for(let i=0;i<wd.length;i++){const x=W*(i/wd.length);const y=mid-(wd[i]*mid*0.85)*Math.sin((i/wd.length)*Math.PI);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}
    ctx.stroke();
    requestAnimationFrame(aw);
  }
  aw();

  window.riseToggleMic = function(){
    if(!('webkitSpeechRecognition' in window||'SpeechRecognition' in window)){
      st.textContent='Not supported';return;
    }
    if(listening){stopL();return;}startL();
  };

  function startL(){
    const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
    rec=new SR();rec.continuous=false;rec.interimResults=true;rec.lang='en-US';rec.maxAlternatives=3;
    rec.onstart=()=>{
      listening=true;btn.classList.add('rise-active');btn.textContent='🔴';st.textContent='Listening…';
    };
    rec.onresult=(e)=>{
      let interim='',final='';
      for(let i=e.resultIndex;i<e.results.length;i++){
        if(e.results[i].isFinal)final+=e.results[i][0].transcript;
        else interim+=e.results[i][0].transcript;
      }
      st.textContent=interim||final||'…';
      if(final.trim()){
        // Inject into Streamlit text input directly (main page context — no iframe!)
        const inputs=document.querySelectorAll('input[type="text"]');
        for(const inp of inputs){
          const ph=(inp.placeholder||'').toLowerCase();
          if(ph.includes('mic')||ph.includes('type')||ph.includes('speak')||ph.includes('use mic')){
            const nativeSetter=Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;
            nativeSetter.call(inp,final.trim());
            inp.dispatchEvent(new Event('input',{bubbles:true}));
            inp.dispatchEvent(new Event('change',{bubbles:true}));
            break;
          }
        }
      }
    };
    rec.onerror=(e)=>{st.textContent='Err: '+e.error;stopL();};
    rec.onend=()=>{stopL();st.textContent='Done';setTimeout(()=>{st.textContent='Idle';},2000);};
    rec.start();
  }

  function stopL(){
    listening=false;btn.classList.remove('rise-active');btn.textContent='🎙️';
    if(rec){try{rec.stop();}catch(e){}rec=null;}
  }
})();
</script>
"""


def get_waveform_html(active=False):
    color = "#FF6B9D" if active else "#00BFFF"
    bars = "".join(
        f'<div style="width:2px;background:{color};opacity:0.7;border-radius:1px;height:{4+abs(((i*7)%9)-4)*3}px;animation:bar{i%4} 1.2s ease-in-out {i*0.06:.2f}s infinite;"></div>'
        for i in range(20)
    )
    return f"""<div style="display:flex;align-items:center;gap:4px;height:20px;">{bars}</div>
<style>@keyframes bar0{{0%,100%{{height:4px}}50%{{height:18px}}}}
@keyframes bar1{{0%,100%{{height:8px}}50%{{height:14px}}}}
@keyframes bar2{{0%,100%{{height:6px}}50%{{height:20px}}}}
@keyframes bar3{{0%,100%{{height:10px}}50%{{height:12px}}}}</style>"""


# ═══════════════════════════════════════════════════════════════════════════════
# ===============================================================================
# LOCK SCREEN - visual backdrop only (CSS in MAIN_CSS; mic JS in app.py via stc.html)
# ===============================================================================
LOCK_SCREEN_HTML = """
<div class="lock-wrap">
  <div id="lockOrb"></div>
  <div id="lockTitle">PHOENIX</div>
  <div id="lockSub">Neural Intelligence System v2.0</div>
  <div id="lockHint">&#x1F512; Type the code below, or click the mic</div>
</div>
"""

# Legacy aliases
NEURAL_NETWORK_3D_ANIMATION = HERO_3D_ANIMATION
PHOENIX_ORB_HTML = RISE_ORB_HTML
SIDEBAR_MODULE_CARD = ""

def phoenix_speak(text: str):
    """Speaks the text immediately using browser TTS and logs it to chat."""
    import streamlit as st
    import time
    import streamlit.components.v1 as components
    
    # Add to chat log so it shows up in the sidebar
    if "rise_messages" in st.session_state:
        st.session_state.rise_messages.append({"role": "rise", "text": text})
        # Update last_spoken_idx so the sidebar voice engine doesn't repeat it on next rerun
        st.session_state.last_spoken_idx = len(st.session_state.rise_messages)
        
    # Inject immediate TTS script using components.html for secure execution
    safe_text = text.replace('"', '\\"').replace("'", "\\'")
    components.html(f"""<script>
        const u = new SpeechSynthesisUtterance("{safe_text}");
        u.rate = 0.95; u.pitch = 1.05; u.volume = 1;
        const v = window.parent.speechSynthesis.getVoices();
        const pv = v.find(x => x.lang === 'en-US' && (x.name.includes('Google') || x.name.includes('Neural')));
        if(pv) u.voice = pv;
        window.parent.speechSynthesis.cancel();
        window.parent.speechSynthesis.speak(u);
    </script>""", height=0)
