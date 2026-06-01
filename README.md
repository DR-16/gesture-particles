# J.A.R.V.I.S. — Gesture Core

A browser-based holographic particle sphere controlled by hand gestures via webcam, styled after Iron Man's HUD.

Everything runs locally in the browser — no API keys, no uploads, no token cost.

## Stack

- **MediaPipe Tasks Vision** (`HandLandmarker`) — hand tracking, runs on GPU/WASM in-browser.
- **Three.js + custom GLSL shader** — 6,000-point particle core with displacement noise.
- **UnrealBloomPass** — additive bloom for the energy-core look.
- **Vanilla HTML/CSS** — no build step, ES Modules from CDN.

## Gestures

| Input | Effect |
|---|---|
| Open palm / fist | Particles expand outward / contract |
| Hand X position | Yaw (rotate around Y axis), camera-orbit convention |
| Hand Y position | Pitch (rotate around X axis) |
| Palm roll angle | Roll the sphere (Z axis) |
| Two hands, wrist distance | Scale the sphere (close = small, far = big) |
| Finger count (1–5) | Switch core mode: SPHERE → VORTEX → PULSE → STORM → NOVA |

Finger counting uses per-finger PIP+DIP angle hysteresis (raise threshold ≈ 129°,
drop threshold ≈ 100°) so the count doesn't flicker when joints hover near a
boundary. Thumb extension uses tip-to-pinky-MCP distance (more reliable than
joint angle for thumb opposition).

## Run

Because the page uses ES Modules and `getUserMedia`, it needs to be served over HTTP (not opened as `file://`). Any static server works:

```bash
cd gesture-particles
python3 -m http.server 5174
# or
npx serve .
```

Then open <http://localhost:5174/> in Chrome / Edge / Firefox.

Click **ENGAGE**, allow camera access. The MediaPipe WASM and hand-landmarker model are fetched from `cdn.jsdelivr.net` and `storage.googleapis.com` on first load (~10 MB), then cached.

## Files

- `index.html` — HUD markup (rings, panels, meters, camera window, start gate)
- `styles.css` — JARVIS aesthetic (cyan/orange palette, Orbitron font, clip-path frames, scanlines)
- `main.js` — Three.js scene, particle shader, MediaPipe pipeline, control mapping
