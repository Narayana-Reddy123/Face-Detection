/**
 * Face & Gesture Studio — script.js
 *
 * Pipeline (per frame):
 *   Camera frame → [MediaPipe FaceDetection] → draw boxes, count, update HUD
 *                → [MediaPipe Hands]          → classify gesture (fist/open)
 *                                              → if fist + cooldown OK → capture
 *
 * Sections:
 *  1.  CONFIG
 *  2.  MEDIAPIPE POLYFILL   (fixes camera on LAN-IP / HTTP)
 *  3.  DOM REFS
 *  4.  APP STATE
 *  5.  AUDIO
 *  6.  MODEL INIT
 *  7.  FACE DETECTION CALLBACK
 *  8.  HAND DETECTION CALLBACK
 *  9.  FIST RECOGNITION
 * 10.  CAPTURE
 * 11.  GALLERY
 * 12.  COOLDOWN UI
 * 13.  UI HELPERS
 * 14.  DETECTION LOOP
 * 15.  BOOT
 */

'use strict';

/* ═══════════════════════════════════════════════════════════════
   1. CONFIG
   ═══════════════════════════════════════════════════════════════ */
const CFG = {
  /** Min face-detection confidence (0–1). Lower = more sensitive. */
  FACE_CONFIDENCE:    0.65,

  /** Min hand-detection / tracking confidence (0–1). */
  HAND_DETECTION:     0.75,
  HAND_TRACKING:      0.6,

  /**
   * How many consecutive frames the fist must be held before triggering.
   * 2 frames ≈ ~80 ms at 25 FPS — responds immediately.
   */
  FIST_CONFIRM_FRAMES: 2,

  /** Cooldown between captures in milliseconds. */
  CAPTURE_COOLDOWN_MS: 3000,

  /** How long the "Photo Captured!" banner stays visible (ms). */
  TOAST_DURATION_MS: 2500,

  /**
   * CURL RATIO: tipDist / mcpDist must be LESS than this for a finger
   * to count as curled. Open finger ratio ≈ 2–3; closed fist ratio ≈ 0.6–1.1.
   * 1.3 is a safe mid-point that handles all hand orientations.
   */
  CURL_RATIO: 1.3,

  /** Minimum average brightness (0–255) for reliable detection. ~40 is dark. */
  BRIGHTNESS_THRESHOLD: 45,

  /**
   * THUMB RATIO: dist3d(thumb_tip, index_MCP) / palm_span < this value
   * when the thumb is folded across the palm. Typically ~0.9.
   */
  THUMB_RATIO: 0.9,
};

/* ═══════════════════════════════════════════════════════════════
   2. MEDIAPIPE POLYFILL
   Fixes "Cannot read properties of undefined (reading 'getUserMedia')"
   when running over a plain-HTTP LAN IP (non-secure context).
   ═══════════════════════════════════════════════════════════════ */
(function patchMediaDevices() {
  if (!navigator.mediaDevices) {
    Object.defineProperty(navigator, 'mediaDevices', {
      value: {}, writable: true, configurable: true,
    });
  }
  if (!navigator.mediaDevices.getUserMedia) {
    const legacy =
      navigator.getUserMedia ||
      navigator.webkitGetUserMedia ||
      navigator.mozGetUserMedia;

    navigator.mediaDevices.getUserMedia = legacy
      ? (c) => new Promise((res, rej) => legacy.call(navigator, c, res, rej))
      : () => Promise.reject(new Error(
          'Camera unavailable. Use localhost or HTTPS.'
        ));
  }
})();

/* ═══════════════════════════════════════════════════════════════
   3. DOM REFS
   ═══════════════════════════════════════════════════════════════ */
const videoEl        = document.getElementById('video');
const canvasEl       = document.getElementById('canvas');
const scrCanvas      = document.getElementById('screenshot-canvas');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText    = document.getElementById('loading-text');
const stepFace       = document.getElementById('step-face');
const stepHand       = document.getElementById('step-hand');
const stepCam        = document.getElementById('step-cam');
const statusBadge    = document.getElementById('status-badge');
const statusTextEl   = document.getElementById('status-text');
const fpsBadge       = document.getElementById('fps-badge');
const faceChip       = document.getElementById('face-chip');
const faceCountLabel = document.getElementById('face-count-label');
const gestureChip    = document.getElementById('gesture-chip');
const noFaceBar      = document.getElementById('no-face-bar');
const videoWrapper   = document.getElementById('video-wrapper');
const cooldownRing   = document.getElementById('cooldown-ring');
const cdCircle       = document.getElementById('cd-circle');
const cdLabel        = document.getElementById('cd-label');
const flashEl        = document.getElementById('flash');
const captureToast   = document.getElementById('capture-toast');
const captureToastTx = document.getElementById('capture-toast-text');
const totalShotsEl   = document.getElementById('total-shots');
const peakFacesEl    = document.getElementById('peak-faces');
const currentFacesStat = document.getElementById('current-faces-stat');
const galleryGrid    = document.getElementById('gallery-grid');
const galleryCountEl = document.getElementById('gallery-count');
const galleryEmpty   = document.getElementById('gallery-empty');
const btnDlAll       = document.getElementById('btn-download-all');
const gestureToggle  = document.getElementById('gesture-toggle');
const autoDlToggle   = document.getElementById('auto-dl-toggle');
const handChip       = document.getElementById('hand-chip');
const darkChip       = document.getElementById('dark-chip');

/* ═══════════════════════════════════════════════════════════════
   4. APP STATE
   ═══════════════════════════════════════════════════════════════ */
let faceModel        = null;    // MediaPipe FaceDetection instance
let handsModel       = null;    // MediaPipe Hands instance
let activeStream     = null;    // live getUserMedia stream
let animFrameId      = null;    // rAF handle

let faceCount        = 0;       // current smoothed face count
let peakFaces        = 0;       // session maximum
let fistFrameCount   = 0;       // consecutive fist frames
let isCooldown       = false;   // capture locked?
let cooldownTimerId  = null;    // rAF handle for cooldown ring
let totalShots       = 0;       // total captures this session
let galleryCount     = 0;       // gallery item count
let galleryBlobs     = [];      // {blob, fileName} for download-all

/* Latest detection results — set by callbacks, read by draw loop */
let latestFaceResults = null;
let latestHandResults = null;

/* FPS */
let lastFpsTime = performance.now();
let fpsFrames   = 0;

/* ── Gesture Countdown State Machine ─────────────────────────── */
// Three states: 'IDLE' | 'COUNTDOWN' | 'LATCHED'
let gestureState       = 'IDLE';   // current state
let countdownStartMs   = 0;        // performance.now() when countdown began
let noHandSinceMs      = 0;        // timestamp when hand/fist was lost
const COUNTDOWN_SEC    = 3;        // countdown displayed starts at 3
const CAPTURE_AT_SEC   = 1.0;      // capture fires when countdown reaches 1
const GRACE_PERIOD_MS  = 600;      // ms to tolerate tracking flicker
let cdRafId            = null;     // requestAnimationFrame id for countdown ring

/* ═══════════════════════════════════════════════════════════════
   5. AUDIO — Camera shutter synthesised with Web Audio
   ═══════════════════════════════════════════════════════════════ */
let audioCtx = null;
function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}

function playShutter() {
  try {
    const ctx = getAudioCtx();
    // High-frequency click
    const osc1 = ctx.createOscillator(); const g1 = ctx.createGain();
    osc1.connect(g1); g1.connect(ctx.destination);
    osc1.type = 'square'; osc1.frequency.value = 1800;
    g1.gain.setValueAtTime(0.1, ctx.currentTime);
    g1.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.06);
    osc1.start(); osc1.stop(ctx.currentTime + 0.06);
    // Soft thud
    const osc2 = ctx.createOscillator(); const g2 = ctx.createGain();
    osc2.connect(g2); g2.connect(ctx.destination);
    osc2.type = 'sine'; osc2.frequency.value = 110;
    g2.gain.setValueAtTime(0.07, ctx.currentTime + 0.05);
    g2.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc2.start(ctx.currentTime + 0.05); osc2.stop(ctx.currentTime + 0.25);
  } catch (_) { /* audio may be blocked */ }
}

/* ═══════════════════════════════════════════════════════════════
   6. MODEL INIT
   ═══════════════════════════════════════════════════════════════ */

/** Marks a loading step as done or active */
function markStep(el, done = true) {
  el.classList.toggle('done', done);
  el.classList.toggle('active', !done);
  el.textContent = (done ? '✅' : '🔄') + ' ' + el.textContent.slice(3);
}

async function initModels() {
  // ── Face Detection ──
  setLoadText('Loading Face Detection…');
  stepFace.classList.add('active');
  faceModel = new FaceDetection({
    locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_detection/${f}`,
  });
  faceModel.setOptions({
    model:            'short',   // 'short' = fast near-range, 'full' = wide-angle
    minDetectionConfidence: CFG.FACE_CONFIDENCE,
  });
  faceModel.onResults(onFaceResults);
  await faceModel.initialize();
  markStep(stepFace);

  // ── Hands ──
  setLoadText('Loading Hand Tracking…');
  stepHand.classList.add('active');
  handsModel = new Hands({
    locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
  });
  handsModel.setOptions({
    maxNumHands:             1,
    modelComplexity:         1,
    minDetectionConfidence:  CFG.HAND_DETECTION,
    minTrackingConfidence:   CFG.HAND_TRACKING,
  });
  handsModel.onResults(onHandResults);
  await handsModel.initialize();
  markStep(stepHand);

  // ── Camera ──
  setLoadText('Opening camera…');
  stepCam.classList.add('active');
  await startCamera();
  markStep(stepCam);

  setLoadText('Ready!');
  hideOverlay();
  setStatus('active', 'Detecting…');
}

/* ═══════════════════════════════════════════════════════════════
   7. FACE DETECTION CALLBACK
   Called by MediaPipe every frame with detection results.
   Draws bounding boxes + confidence labels on the canvas.
   ═══════════════════════════════════════════════════════════════ */

/**
 * Face Detection uses normalised coordinates (0–1).
 * We must flip X because the video is mirrored (scaleX(-1)).
 */
function onFaceResults(results) {
  latestFaceResults = results;

  const w = canvasEl.width;
  const h = canvasEl.height;
  const ctx = canvasEl.getContext('2d');

  /* Only clear the face layer — hand drawing overlays on top */
  ctx.clearRect(0, 0, w, h);

  const dets = results.detections || [];
  faceCount = dets.length;

  /* Update peak */
  if (faceCount > peakFaces) {
    peakFaces = faceCount;
    peakFacesEl.textContent = peakFaces;
  }

  /* Update stat cards */
  currentFacesStat.textContent = faceCount;
  faceCountLabel.textContent = faceCount === 1 ? '1 Face' : `${faceCount} Faces`;

  /* Video wrapper pulse class */
  videoWrapper.classList.toggle('has-face', faceCount > 0);
  noFaceBar.classList.toggle('hidden', faceCount > 0);

  /* Update status badge */
  if (faceCount > 0) {
    setStatus('active', `${faceCount} face${faceCount > 1 ? 's' : ''} detected`);
  } else {
    setStatus('warn', 'No face detected');
  }

  /* Draw each detection */
  dets.forEach((det, i) => {
    const bb = det.boundingBox;       // {xCenter, yCenter, width, height} — normalised 0–1
    // Mirror X:  flippedX = 1 - (xCenter + width/2) → box left edge
    const bw = bb.width  * w;
    const bh = bb.height * h;
    const bx = (1 - bb.xCenter - bb.width / 2) * w;
    const by = (bb.yCenter - bb.height / 2) * h;

    /* Bounding box */
    ctx.shadowBlur   = 12;
    ctx.shadowColor  = 'rgba(34,197,94,.7)';
    ctx.strokeStyle  = `rgba(34,197,94,${0.55 + (det.score ?? 0.9) * 0.45})`;
    ctx.lineWidth    = 2;
    ctx.strokeRect(bx, by, bw, bh);
    drawCorners(ctx, bx, by, bw, bh, '#22c55e');
    ctx.shadowBlur   = 0;

    /* Label */
    const pct   = Math.round((det.score ?? 0.9) * 100);
    const label = `Face ${i + 1}  ${pct}%`;
    drawLabel(ctx, label, bx, by);

    /* Key-point dots (eyes, nose, mouth) */
    if (det.landmarks) {
      det.landmarks.forEach((pt) => {
        const px = (1 - pt.x) * w;
        const py = pt.y * h;
        ctx.beginPath();
        ctx.arc(px, py, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(34,197,94,.8)';
        ctx.fill();
      });
    }
  });

  /* Draw hand landmarks on top if available */
  if (latestHandResults) drawHandLandmarks(ctx);
}

/* ═══════════════════════════════════════════════════════════════
   8. HAND DETECTION CALLBACK
   ═══════════════════════════════════════════════════════════════ */
function onHandResults(results) {
  latestHandResults = results;

  /* Overlay hand landmarks on face-result canvas */
  const ctx = canvasEl.getContext('2d');
  drawHandLandmarks(ctx);

  const hasHand = results.multiHandLandmarks && results.multiHandLandmarks.length > 0;
  handChip.classList.toggle('hidden', !hasHand);

  const now = performance.now();

  if (!hasHand) {
    // No hand detected at all
    fistFrameCount = 0;
    gestureChip.classList.add('hidden');
    videoWrapper.classList.remove('has-fist');
    handleGestureState('NONE', now);
    return;
  }

  const lm   = results.multiHandLandmarks[0];
  const fist = isFist(lm);

  if (fist) {
    fistFrameCount++;
    gestureChip.classList.remove('hidden');
    videoWrapper.classList.add('has-fist');
    handleGestureState('FIST', now);
  } else {
    fistFrameCount = 0;
    gestureChip.classList.add('hidden');
    videoWrapper.classList.remove('has-fist');
    handleGestureState('OPEN', now);
  }
}

/* ─────────────────────────────────────────────────────────────────
   GESTURE STATE MACHINE
   Detects closed-palm (fist), runs 3-second countdown overlay,
   then triggers screenshot. Opening hand cancels countdown.
   Latches after capture until hand is reopened.
───────────────────────────────────────────────────────────────── */
function handleGestureState(detected, now) {
  switch (gestureState) {

    case 'IDLE':
      if (detected === 'FIST' && !isCooldown && gestureToggle.checked) {
        // Fist just detected → start 3-second countdown!
        gestureState     = 'COUNTDOWN';
        countdownStartMs = now;
        noHandSinceMs    = 0;
        showCountdownOverlay();
      }
      break;

    case 'COUNTDOWN':
      if (detected === 'OPEN') {
        // Hand explicitly opened → CANCEL immediately
        gestureState = 'IDLE';
        noHandSinceMs = 0;
        hideCountdownOverlay(true); // true = show cancel flash
      } else if (detected === 'FIST') {
        // Fist still held → continue countdown
        noHandSinceMs = 0;
        const elapsed   = (now - countdownStartMs) / 1000;
        const remaining = Math.max(0, COUNTDOWN_SEC - elapsed);
        updateCountdownOverlay(remaining);

        // Capture fires exactly when countdown display hits '1'
        if (remaining <= CAPTURE_AT_SEC) {
          gestureState = 'LATCHED';
          hideCountdownOverlay(false);
          triggerCapture();
        }
      } else {
        // Tracking blip — apply grace period before cancelling
        if (noHandSinceMs === 0) {
          noHandSinceMs = now;
        } else if (now - noHandSinceMs > GRACE_PERIOD_MS) {
          gestureState = 'IDLE';
          noHandSinceMs = 0;
          hideCountdownOverlay(true);
        }
      }
      break;

    case 'LATCHED':
      // Captured — wait for palm to open before allowing next capture
      if (detected === 'OPEN' || detected === 'NONE') {
        gestureState = 'IDLE';
      }
      break;
  }
}

/* Countdown Overlay Helpers */
function showCountdownOverlay() {
  // Create overlay if it doesn't exist yet
  let overlay = document.getElementById('gesture-countdown-overlay');
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'gesture-countdown-overlay';
    overlay.innerHTML = `
      <div class="gco-ring-wrap">
        <svg viewBox="0 0 100 100" class="gco-svg">
          <circle class="gco-track" cx="50" cy="50" r="44"/>
          <circle id="gco-prog" class="gco-prog" cx="50" cy="50" r="44"
            style="stroke-dasharray:276;stroke-dashoffset:0"/>
        </svg>
        <span id="gco-num" class="gco-num">3</span>
      </div>
      <p class="gco-label">Hold fist for <span id="gco-secs">3.0s</span></p>
      <p class="gco-hint">Open palm to cancel</p>`;
    document.getElementById('video-wrapper').appendChild(overlay);

    // Inject styles once
    if (!document.getElementById('gco-style')) {
      const s = document.createElement('style');
      s.id = 'gco-style';
      s.textContent = `
        #gesture-countdown-overlay {
          position:absolute; inset:0; z-index:20;
          display:flex; flex-direction:column;
          align-items:center; justify-content:center; gap:10px;
          background:rgba(9,10,15,.6); backdrop-filter:blur(8px);
          animation: gco-in .2s ease;
        }
        @keyframes gco-in { from{opacity:0;transform:scale(.95)} to{opacity:1;transform:scale(1)} }
        .gco-ring-wrap { position:relative; width:130px; height:130px;
          display:flex; align-items:center; justify-content:center; }
        .gco-svg { position:absolute; inset:0; width:100%; height:100%;
          transform:rotate(-90deg); }
        .gco-track { fill:none; stroke:rgba(255,255,255,.1); stroke-width:8; }
        .gco-prog  { fill:none; stroke:#f59e0b; stroke-width:8;
          stroke-linecap:round; transition:stroke-dashoffset .1s linear; }
        .gco-num   { font-size:3.4rem; font-weight:800; color:#fff;
          text-shadow:0 0 24px rgba(245,158,11,.9); z-index:2;
          animation:gco-pulse .7s infinite alternate ease-in-out; }
        @keyframes gco-pulse{from{transform:scale(1)} to{transform:scale(1.15)}}
        .gco-label { color:#fbbf24; font-weight:700; font-size:1rem; letter-spacing:.05em; }
        .gco-hint  { color:rgba(255,255,255,.6); font-size:.8rem; }
        #gesture-countdown-overlay.cancel-flash {
          background:rgba(239,68,68,.35);
          animation:gco-cancel .35s ease forwards;
        }
        @keyframes gco-cancel{
          0%{opacity:1} 70%{opacity:.6;transform:scale(.97)} 100%{opacity:0}
        }
      `;
      document.head.appendChild(s);
    }
  }
  overlay.classList.remove('cancel-flash');
  overlay.style.display = 'flex';
}

function updateCountdownOverlay(remaining) {
  const overlay = document.getElementById('gesture-countdown-overlay');
  if (!overlay) return;
  const prog = document.getElementById('gco-prog');
  const num  = document.getElementById('gco-num');
  const secs = document.getElementById('gco-secs');

  const ratio  = Math.max(0, remaining / COUNTDOWN_SEC);
  const offset = 276 * (1 - ratio);           // fill in as time passes
  if (prog) prog.style.strokeDashoffset = offset.toFixed(2);
  if (num)  num.textContent  = Math.ceil(remaining) || '0';
  if (secs) secs.textContent = `${remaining.toFixed(1)}s`;
}

function hideCountdownOverlay(cancelled = false) {
  const overlay = document.getElementById('gesture-countdown-overlay');
  if (!overlay) return;
  if (cancelled) {
    overlay.classList.add('cancel-flash');
    setTimeout(() => { overlay.style.display = 'none'; overlay.classList.remove('cancel-flash'); }, 380);
  } else {
    overlay.style.display = 'none';
  }
}

/** Draws mirrored hand skeleton + dots onto ctx */
function drawHandLandmarks(ctx) {
  if (!latestHandResults?.multiHandLandmarks?.length) return;
  const w = canvasEl.width, h = canvasEl.height;
  const lm = latestHandResults.multiHandLandmarks[0];

  /* Mirror landmarks for display */
  const mirrored = lm.map(p => ({ x: 1 - p.x, y: p.y, z: p.z }));

  ctx.save();
  drawConnectors(ctx, mirrored, HAND_CONNECTIONS, {
    color: 'rgba(124,58,237,.65)', lineWidth: 2,
  });
  drawLandmarks(ctx, mirrored, {
    color: '#c4b5fd', fillColor: 'rgba(124,58,237,.5)', lineWidth: 1, radius: 3.5,
  });
  ctx.restore();
}

/* ═══════════════════════════════════════════════════════════════
   9. FIST RECOGNITION  (v3 — orientation-invariant 3D distance)

   WHY THE OLD APPROACH FAILED:
   Comparing tip.y > pip.y only works when the hand points straight up.
   Raise or tilt the hand at ANY other angle and the Y-relationship reverses
   or becomes ambiguous, so fist is never detected.

   NEW APPROACH — 3D distance ratios, works in ALL orientations:
   • For each finger:  dist3d(tip, wrist) / dist3d(mcp, wrist)
     - Open hand: tips are far from wrist → ratio ≈ 2–3
     - Closed fist: tips wrap back → ratio ≈ 0.6–1.1
     - Threshold CFG.CURL_RATIO = 1.3 catches all closed positions.
   • For thumb:  dist3d(thumb_tip, index_mcp) / dist3d(wrist, middle_mcp)
     - Open:   ratio ≈ 1.2–2
     - Folded: ratio ≈ 0.4–0.8  (threshold CFG.THUMB_RATIO = 0.9)

   Using 3D (x,y,z) means orientation is irrelevant; only curl shape matters.
   ═══════════════════════════════════════════════════════════════ */

/** All 21 MediaPipe Hand landmark indices */
const LM = {
  WRIST:       0,
  THUMB_CMC:   1, THUMB_MCP:  2, THUMB_IP:   3, THUMB_TIP:  4,
  INDEX_MCP:   5, INDEX_PIP:  6, INDEX_DIP:  7, INDEX_TIP:  8,
  MIDDLE_MCP:  9, MIDDLE_PIP: 10, MIDDLE_DIP: 11, MIDDLE_TIP: 12,
  RING_MCP:   13, RING_PIP:  14, RING_DIP:   15, RING_TIP:  16,
  PINKY_MCP:  17, PINKY_PIP: 18, PINKY_DIP:  19, PINKY_TIP: 20,
};

/**
 * 3D Euclidean distance between two normalised landmarks.
 * MediaPipe Z is relative depth (negative = closer to camera).
 * @param {Object} a  {x, y, z}
 * @param {Object} b  {x, y, z}
 */
function dist3d(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * A finger is curled when its tip is close to the wrist RELATIVE to
 * where the MCP knuckle is. Works at any hand angle.
 *
 * @param {Array}  lm      - 21 normalised landmarks
 * @param {number} tipIdx  - tip landmark index
 * @param {number} mcpIdx  - MCP (knuckle) landmark index
 * @returns {boolean}
 */
function isFingerCurled(lm, tipIdx, mcpIdx) {
  const tipDist = dist3d(lm[tipIdx],   lm[LM.WRIST]);
  const mcpDist = dist3d(lm[mcpIdx],   lm[LM.WRIST]);
  if (mcpDist < 0.001) return false;     // degenerate
  return (tipDist / mcpDist) < CFG.CURL_RATIO;
}

/**
 * Thumb is folded when its tip is close to the base of the index finger,
 * measured as a fraction of palm size (wrist → middle-MCP distance).
 *
 * @param {Array} lm - 21 normalised landmarks
 * @returns {boolean}
 */
function isThumbFolded(lm) {
  const tipToIdx  = dist3d(lm[LM.THUMB_TIP],  lm[LM.INDEX_MCP]);
  const palmSpan  = dist3d(lm[LM.WRIST],       lm[LM.MIDDLE_MCP]);
  if (palmSpan < 0.001) return false;      // degenerate
  return (tipToIdx / palmSpan) < CFG.THUMB_RATIO;
}

/**
 * Returns true when ALL five digits form a closed fist.
 * Works regardless of hand orientation (raised, tilted, facing camera).
 *
 * @param {Array} lm - 21 normalised MediaPipe hand landmarks
 * @returns {boolean}
 */
function isFist(lm) {
  return (
    isThumbFolded(lm) &&
    isFingerCurled(lm, LM.INDEX_TIP,  LM.INDEX_MCP)  &&
    isFingerCurled(lm, LM.MIDDLE_TIP, LM.MIDDLE_MCP) &&
    isFingerCurled(lm, LM.RING_TIP,   LM.RING_MCP)   &&
    isFingerCurled(lm, LM.PINKY_TIP,  LM.PINKY_MCP)
  );
}

/* ═══════════════════════════════════════════════════════════════
   10. CAPTURE
   ═══════════════════════════════════════════════════════════════ */

/**
 * Triggered when a confirmed fist gesture is detected.
 * Snaps the current frame (video + overlays) into a PNG blob
 * and adds it to the gallery.
 */
function triggerCapture() {
  /* Lock immediately – reset frame counter */
  isCooldown     = true;
  fistFrameCount = 0;

  /* Feedback */
  flashScreen();
  playShutter();
  showCaptureToast(`📸 Photo Captured — ${faceCount} face${faceCount !== 1 ? 's' : ''}!`);
  totalShots++;
  totalShotsEl.textContent = totalShots;

  /* Compose final image on the hidden canvas */
  scrCanvas.width  = videoEl.videoWidth  || 640;
  scrCanvas.height = videoEl.videoHeight || 480;
  const c = scrCanvas.getContext('2d');

  /* Mirrored video frame */
  c.save();
  c.scale(-1, 1);
  c.translate(-scrCanvas.width, 0);
  c.drawImage(videoEl, 0, 0);
  c.restore();

  /* Overlay: bounding boxes + hand landmarks */
  c.drawImage(canvasEl, 0, 0);

  /* Watermark */
  c.font      = 'bold 13px Inter, sans-serif';
  c.fillStyle = 'rgba(255,255,255,.75)';
  c.fillText(
    `Face & Gesture Studio |  👤 ${faceCount} | ${new Date().toLocaleTimeString()}`,
    12, scrCanvas.height - 12
  );

  scrCanvas.toBlob((blob) => {
    if (blob) {
      addToGallery(blob, faceCount);
      if (autoDlToggle.checked) {
        triggerDownload(URL.createObjectURL(blob), `capture-${Date.now()}.png`);
      }
    }
  }, 'image/png');

  /* Start cooldown ring */
  startCooldown(CFG.CAPTURE_COOLDOWN_MS);
}

/** Full-screen white flash on capture */
function flashScreen() {
  flashEl.classList.remove('pop');
  void flashEl.offsetWidth;   // reflow
  flashEl.classList.add('pop');
}

/* ═══════════════════════════════════════════════════════════════
   11. GALLERY
   ═══════════════════════════════════════════════════════════════ */

/**
 * Adds a captured PNG blob as a card in the gallery grid.
 * Each card shows a thumbnail, face count badge, timestamp,
 * and a per-image download button.
 *
 * @param {Blob}   blob      — PNG blob from scrCanvas.toBlob()
 * @param {number} faces     — face count at time of capture
 */
function addToGallery(blob, faces) {
  if (galleryEmpty) galleryEmpty.style.display = 'none';

  galleryCount++;
  galleryCountEl.textContent = galleryCount;
  btnDlAll.disabled = false;

  const fileName = `face-gesture-shot-${Date.now()}.png`;
  const url      = URL.createObjectURL(blob);
  galleryBlobs.push({ url, fileName });

  const card = document.createElement('div');
  card.className = 'gallery-card';
  card.title     = 'Click to download';

  /* Face count badge */
  if (faces > 0) {
    const badge = document.createElement('div');
    badge.className = 'card-faces';
    badge.textContent = `👤 ${faces}`;
    card.appendChild(badge);
  }

  const img = document.createElement('img');
  img.src = url;
  img.alt = `Capture ${galleryCount}`;
  card.appendChild(img);

  /* Meta bar */
  const meta = document.createElement('div');
  meta.className = 'card-meta';
  meta.innerHTML = `<span>#${galleryCount}</span>`;

  const dlBtn = document.createElement('button');
  dlBtn.className   = 'card-dl';
  dlBtn.textContent = '⬇ Save';
  dlBtn.title       = 'Download this photo';
  dlBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    triggerDownload(url, fileName);
  });
  meta.appendChild(dlBtn);
  card.appendChild(meta);

  /* Click card → download */
  card.addEventListener('click', () => triggerDownload(url, fileName));

  galleryGrid.appendChild(card);
  galleryGrid.scrollTop = galleryGrid.scrollHeight;
}

function triggerDownload(url, fileName) {
  const a = document.createElement('a');
  a.href = url; a.download = fileName; a.click();
}

/**
 * Downloads all gallery images as a single ZIP file.
 * Uses JSZip (loaded via CDN in index.html).
 */
async function downloadAll() {
  if (galleryCount === 0) return;
  if (typeof JSZip === 'undefined') {
    alert('JSZip not loaded yet. Please wait a moment.'); return;
  }

  btnDlAll.textContent = '📦 Creating ZIP...';
  btnDlAll.disabled = true;

  try {
    const zip = new JSZip();
    const folder = zip.folder("face-gesture-studio-captures");

    // Add each blob to the ZIP
    // galleryBlobs stores {url, fileName}
    // We need to fetch the blob back from the URL or store the blob directly.
    // Fetch is cleaner.
    const promises = galleryBlobs.map(async (item, i) => {
      const resp = await fetch(item.url);
      const b = await resp.blob();
      folder.file(item.fileName, b);
    });

    await Promise.all(promises);
    const content = await zip.generateAsync({ type: "blob" });

    const zipUrl  = URL.createObjectURL(content);
    triggerDownload(zipUrl, `studio-gallery-${Date.now()}.zip`);
    URL.revokeObjectURL(zipUrl);

    showCaptureToast('📦 Gallery exported as ZIP!');
  } catch (err) {
    console.error('ZIP failed:', err);
    alert('Failed to create ZIP. Try downloading images individually.');
  } finally {
    btnDlAll.textContent = '⬇ Download All (ZIP)';
    btnDlAll.disabled = false;
  }
}

/** Removes all gallery items and resets counters */
function clearGallery() {
  galleryBlobs.forEach(({ url }) => URL.revokeObjectURL(url));
  galleryBlobs    = [];
  galleryCount    = 0;
  galleryCountEl.textContent = 0;
  btnDlAll.disabled = true;
  galleryGrid.innerHTML = '';
  galleryGrid.appendChild(galleryEmpty);
  galleryEmpty.style.display = '';
}

/* ═══════════════════════════════════════════════════════════════
   12. COOLDOWN UI
   SVG ring: circumference of r=18 → 2π×18 ≈ 113
   ═══════════════════════════════════════════════════════════════ */
const CIRC = 2 * Math.PI * 18;   // ≈ 113.1

function startCooldown(durationMs) {
  cooldownRing.classList.remove('hidden');
  const t0   = performance.now();
  const secs = durationMs / 1000;

  function tick(now) {
    const elapsed  = now - t0;
    const progress = Math.min(elapsed / durationMs, 1);
    cdCircle.style.strokeDashoffset = (CIRC * progress).toFixed(2);
    cdLabel.textContent = Math.ceil(Math.max(0, secs - elapsed / 1000));

    if (progress < 1) {
      cooldownTimerId = requestAnimationFrame(tick);
    } else {
      isCooldown = false;
      cooldownRing.classList.add('hidden');
      cdCircle.style.strokeDashoffset = 0;
    }
  }
  if (cooldownTimerId) cancelAnimationFrame(cooldownTimerId);
  cooldownTimerId = requestAnimationFrame(tick);
}

/* ═══════════════════════════════════════════════════════════════
   13. UI HELPERS
   ═══════════════════════════════════════════════════════════════ */
function setLoadText(msg) { if (loadingText) loadingText.textContent = msg; }

function hideOverlay() {
  loadingOverlay.classList.add('hidden');
  setTimeout(() => { loadingOverlay.style.display = 'none'; }, 400);
}

function setStatus(type, msg) {
  statusBadge.className  = `badge badge-${type}`;
  statusTextEl.textContent = msg;
}

let captureToastTimer = null;
function showCaptureToast(msg) {
  captureToastTx.textContent = msg;
  captureToast.classList.remove('hidden');
  clearTimeout(captureToastTimer);
  captureToastTimer = setTimeout(() => captureToast.classList.add('hidden'), CFG.TOAST_DURATION_MS);
}

/* Drawing helpers — used inside face-result callback */
function drawCorners(ctx, x, y, w, h, color) {
  const len = Math.min(w, h) * 0.18;
  ctx.strokeStyle = color; ctx.lineWidth = 3;
  [[x, y, len, 0, 0, len],[x+w, y,-len, 0, 0, len],[x, y+h, len, 0, 0,-len],[x+w, y+h,-len, 0, 0,-len]]
    .forEach(([sx,sy,hx,,, vy]) => {
      ctx.beginPath();
      ctx.moveTo(sx,sy); ctx.lineTo(sx+hx,sy);
      ctx.moveTo(sx,sy); ctx.lineTo(sx,sy+vy);
      ctx.stroke();
    });
}

/**
 * Draws a rounded-rectangle label above a bounding box.
 * Uses a manual bezier path instead of ctx.roundRect() for
 * broad browser compatibility (roundRect is Chrome 99+ only).
 */
function drawLabel(ctx, text, x, y) {
  ctx.font         = 'bold 11px Inter, sans-serif';
  ctx.textBaseline = 'bottom';
  const pad = 5;
  const bw  = ctx.measureText(text).width + pad * 2;
  const bh  = 19;
  const bx  = x;
  const by  = y - bh;
  const r   = 4;

  ctx.fillStyle = 'rgba(34,197,94,.85)';
  ctx.beginPath();
  ctx.moveTo(bx + r, by);
  ctx.lineTo(bx + bw - r, by);
  ctx.quadraticCurveTo(bx + bw, by, bx + bw, by + r);
  ctx.lineTo(bx + bw, by + bh - r);
  ctx.quadraticCurveTo(bx + bw, by + bh, bx + bw - r, by + bh);
  ctx.lineTo(bx + r, by + bh);
  ctx.quadraticCurveTo(bx, by + bh, bx, by + bh - r);
  ctx.lineTo(bx, by + r);
  ctx.quadraticCurveTo(bx, by, bx + r, by);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = '#021e0a';
  ctx.fillText(text, bx + pad, y);
}

/**
 * Calculates average brightness of the current video frame.
 * Used to warn user if environment is too dark for detection models.
 */
function getAverageBrightness(video) {
  const c = document.createElement('canvas');
  const w = 40, h = 30; // low res is fine
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(video, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) {
    sum += (data[i] + data[i+1] + data[i+2]) / 3;
  }
  return sum / (w * h);
}

/* ═══════════════════════════════════════════════════════════════
   14. DETECTION LOOP
   Both models are called sequentially each animation frame.
   Face detection runs first (clears canvas); hand/draw runs second.
   ═══════════════════════════════════════════════════════════════ */

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  activeStream = stream;
  videoEl.srcObject = stream;
  await new Promise((res) => { videoEl.onloadedmetadata = res; });
  await videoEl.play();
  startDetectionLoop();
}

function startDetectionLoop() {
  async function process() {
    if (!videoEl.srcObject) return;

    /* Sync canvas to video dimensions */
    const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
    if (vw && (canvasEl.width !== vw || canvasEl.height !== vh)) {
      canvasEl.width = vw; canvasEl.height = vh;
    }

    if (videoEl.readyState >= 2) {
      try { await faceModel.send({ image: videoEl }); } catch (_) {}
      try { await handsModel.send({ image: videoEl }); } catch (_) {}

      /* Pro: Brightness check every 15 frames (~2x per second) */
      if (fpsFrames % 15 === 0) {
        const bright = getAverageBrightness(videoEl);
        darkChip.classList.toggle('hidden', bright > CFG.BRIGHTNESS_THRESHOLD);
      }
    }

    /* FPS counter */
    fpsFrames++;
    const now = performance.now();
    if (now - lastFpsTime >= 1000) {
      fpsBadge.textContent = `${fpsFrames} FPS`;
      fpsFrames = 0; lastFpsTime = now;
    }

    animFrameId = requestAnimationFrame(process);
  }
  animFrameId = requestAnimationFrame(process);
}

/* ═══════════════════════════════════════════════════════════════
   15. BOOT
   Wait for all MediaPipe CDN scripts to initialise, then load models.
   Camera starts automatically inside initModels().
   ═══════════════════════════════════════════════════════════════ */
window.addEventListener('DOMContentLoaded', () => {
  function tryInit() {
    if (
      typeof FaceDetection !== 'undefined' &&
      typeof Hands         !== 'undefined' &&
      typeof drawConnectors !== 'undefined'
    ) {
      initModels().catch((err) => {
        console.error('Init failed:', err);
        setLoadText(`⚠️ Error: ${err.message}`);
      });
    } else {
      setTimeout(tryInit, 100);
    }
  }
  tryInit();
});
