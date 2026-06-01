import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9";

// ========================================================================
// CONFIG
// ========================================================================
const PARTICLE_COUNT_SPHERE = 9000;
const PARTICLE_COUNT_SHELL = 6500;
const PARTICLE_COUNT = PARTICLE_COUNT_SPHERE + PARTICLE_COUNT_SHELL;
const SHELL_R = 1.30; // outer Dyson shell radius
const SHELL_THICKNESS = 0.025;
const MODE_NAMES = [
  { name: "DORMANT", desc: "no input" },
  { name: "SPHERE", desc: "stable core" },
  { name: "VORTEX", desc: "spiral flow" },
  { name: "PULSE", desc: "harmonic beat" },
  { name: "STORM", desc: "chaotic field" },
  { name: "NOVA", desc: "burst geometry" },
];

// ========================================================================
// DOM
// ========================================================================
const canvas = document.getElementById("scene");
const video = document.getElementById("video");
const overlay = document.getElementById("hand-overlay");
const overlayCtx = overlay.getContext("2d");
const startGate = document.getElementById("start-gate");
const startBtn = document.getElementById("start-btn");

const ui = {
  status: document.getElementById("status-text"),
  statusPill: document.getElementById("status-pill"),
  modeName: document.getElementById("mode-name"),
};

function setStatus(text, level = "online") {
  ui.status.textContent = text;
  ui.statusPill.classList.remove("online", "warning", "error");
  ui.statusPill.classList.add(level);
}

// ========================================================================
// THREE.JS SCENE
// ========================================================================
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x000000, 1); // 不透明——背景由场景内天空球负责
renderer.toneMapping = THREE.ACESFilmicToneMapping;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  55,
  window.innerWidth / window.innerHeight,
  0.1,
  100
);
// CSS 光圈中心比视口中心低 (70px top − 28px bottom) / 2 = 21px（来自 .hud-center 的 inset）
// 将摄像机上移等价世界单位，使粒子球投影到光圈中心而非视口中心。
const _hudOffsetPx = 21;
const _camZ = 5.5;
function _calcCamY() {
  const worldH = 2 * Math.tan((55 / 2) * Math.PI / 180) * _camZ;
  return _hudOffsetPx * worldH / window.innerHeight;
}
camera.position.set(0, _calcCamY(), _camZ);

// ========================================================================
// 背景层（全部在 Three.js 场景内，经过 bloom 管线，保证可见）
// ========================================================================

// ---- 天空球：大球内面渲染深空星云色 ----
// 直径 55，BackSide 朝内，ShaderMaterial 用方向点积画三片星云云雾。
// 缓慢自转让背景有生命感。
const skySphere = new THREE.Mesh(
  new THREE.SphereGeometry(55, 48, 48),
  new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      varying vec3 vDir;

      // --- 3D Simplex Noise (Ashima / Stefan Gustavson) ---
      vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}
      vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}
      vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}
      vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}
      float snoise(vec3 v){
        const vec2 C=vec2(1.0/6.0,1.0/3.0);
        const vec4 D=vec4(0.0,0.5,1.0,2.0);
        vec3 i=floor(v+dot(v,C.yyy));
        vec3 x0=v-i+dot(i,C.xxx);
        vec3 g=step(x0.yzx,x0.xyz);
        vec3 l=1.0-g;
        vec3 i1=min(g.xyz,l.zxy);
        vec3 i2=max(g.xyz,l.zxy);
        vec3 x1=x0-i1+C.xxx;
        vec3 x2=x0-i2+C.yyy;
        vec3 x3=x0-D.yyy;
        i=mod289(i);
        vec4 p=permute(permute(permute(
          i.z+vec4(0.0,i1.z,i2.z,1.0))
          +i.y+vec4(0.0,i1.y,i2.y,1.0))
          +i.x+vec4(0.0,i1.x,i2.x,1.0));
        float n_=0.142857142857;
        vec3 ns=n_*D.wyz-D.xzx;
        vec4 j=p-49.0*floor(p*ns.z*ns.z);
        vec4 x_=floor(j*ns.z);
        vec4 y_=floor(j-7.0*x_);
        vec4 x=x_*ns.x+ns.yyyy;
        vec4 y=y_*ns.x+ns.yyyy;
        vec4 h=1.0-abs(x)-abs(y);
        vec4 b0=vec4(x.xy,y.xy);
        vec4 b1=vec4(x.zw,y.zw);
        vec4 s0=floor(b0)*2.0+1.0;
        vec4 s1=floor(b1)*2.0+1.0;
        vec4 sh=-step(h,vec4(0.0));
        vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy;
        vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
        vec3 p0=vec3(a0.xy,h.x);
        vec3 p1=vec3(a0.zw,h.y);
        vec3 p2=vec3(a1.xy,h.z);
        vec3 p3=vec3(a1.zw,h.w);
        vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));
        p0*=norm.x;p1*=norm.y;p2*=norm.z;p3*=norm.w;
        vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0);
        m=m*m;
        return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
      }

      // 4-octave FBM — returns ~[0,1]
      float fbm(vec3 p){
        float v=0.0, a=0.5;
        for(int i=0;i<4;i++){
          v += a*(snoise(p)*0.5+0.5);
          p  = p*2.1 + vec3(17.3,31.1,5.7);
          a *= 0.48;
        }
        return v;
      }

      void main(){
        float t = uTime * 0.016;          // very slow internal drift
        float y01 = vDir.y * 0.5 + 0.5;

        // 基底：近黑深空，底部微蓝
        vec3 col = mix(vec3(0.005,0.014,0.044), vec3(0.001,0.003,0.010), y01);

        // FBM 采样基础方向（随时间缓慢漂移，与球体自转叠加）
        vec3 p = vDir + vec3(t*0.40, t*0.22, t*0.15);

        float n1 = fbm(p * 1.10);
        float n2 = fbm(p * 0.75 - vec3(0.0, t*0.18, t*0.12));
        float n3 = fbm(p * 1.55 + vec3(5.2, 1.3, 8.6));
        float n4 = fbm(p * 0.90 + vec3(100.0, 50.0, 30.0));

        // 星云 1：左下方，深蓝靛青主云
        float m1 = pow(max(0.0, dot(vDir, normalize(vec3(-0.50,-0.42,-0.62)))), 1.5);
        m1 *= smoothstep(0.10, 0.85, n1) * 1.5;
        col += vec3(0.002, 0.038, 0.160) * m1;

        // 星云 2：右上方，蓝绿色云团
        float m2 = pow(max(0.0, dot(vDir, normalize(vec3( 0.62, 0.30, 0.62)))), 1.7);
        m2 *= smoothstep(0.15, 0.90, n2) * 1.3;
        col += vec3(0.002, 0.095, 0.065) * m2;

        // 星云 3：侧前方，紫罗兰暗云
        float m3 = pow(max(0.0, dot(vDir, normalize(vec3(-0.25, 0.10, 0.90)))), 2.0);
        m3 *= smoothstep(0.25, 1.0, n3) * 1.2;
        col += vec3(0.060, 0.009, 0.090) * m3;

        // 星云 4：右侧低处，暖琥珀色点缀（与 HUD 橙色呼应）
        float m4 = pow(max(0.0, dot(vDir, normalize(vec3( 0.78,-0.20, 0.55)))), 3.2);
        m4 *= smoothstep(0.30, 1.0, n4) * 0.8;
        col += vec3(0.048, 0.018, 0.004) * m4;

        // 银河带：沿一条倾斜大圆的柔和亮条
        float mwD = abs(dot(vDir, normalize(vec3(0.18, 0.55, 0.82))));
        float mwBand  = exp(-mwD * mwD * 14.0);
        float mwNoise = fbm(vDir * 2.8 + vec3(t*0.30, 0.0, 0.0));
        col += vec3(0.007, 0.022, 0.055) * mwBand * mwNoise * 2.0;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
);
scene.add(skySphere);

// ---- 轨道弧线：三条不同倾角/半径/弧度的轨道，各自缓慢旋转 ----
// 视觉上像轨道力学追踪线，而不是 loading 圈。
// 参数: r=半径, arc=弧度覆盖比(0~1), rx/rz=初始倾角, speed=转速(rad/s)
const orbitalArcs = [
  { r: 4.6,  arc: 0.62, rx:  0.42, rz:  0.14, speed:  0.055, phase: 0.00, baseOp: 0.13 },
  { r: 7.0,  arc: 0.75, rx:  0.88, rz: -0.28, speed: -0.038, phase: 2.09, baseOp: 0.10 },
  { r: 9.8,  arc: 0.48, rx:  1.18, rz:  0.40, speed:  0.022, phase: 4.19, baseOp: 0.07 },
].map(({ r, arc, rx, rz, speed, phase, baseOp }) => {
  const geo = new THREE.RingGeometry(r, r + 0.016, 160, 1, 0, Math.PI * 2 * arc);
  const mat = new THREE.MeshBasicMaterial({
    color: 0x00d0ff,
    transparent: true,
    opacity: baseOp,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = rx;
  mesh.rotation.z = rz;
  scene.add(mesh);
  return { mesh, speed, phase, baseOp };
});

// ---- 背景星云精灵：中距离大范围模糊光斑，制造层次纵深感 ----
// 每个精灵用 canvas 径向渐变纹理，加法混合，位于天空球与粒子核心之间。
function _makeNebulaTex(r, g, b) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = 256;
  const ctx = cv.getContext('2d');
  const gr = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
  gr.addColorStop(0,    `rgba(${r},${g},${b},0.30)`);
  gr.addColorStop(0.35, `rgba(${r},${g},${b},0.14)`);
  gr.addColorStop(0.70, `rgba(${r},${g},${b},0.04)`);
  gr.addColorStop(1,    `rgba(${r},${g},${b},0.00)`);
  ctx.fillStyle = gr;
  ctx.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(cv);
}
[
  { x: -18, y: -5,  z: -34, s: 30, r:   0, g:  55, b: 200 }, // 深蓝
  { x:  17, y:  8,  z: -29, s: 24, r:   0, g: 155, b:  95 }, // 蓝绿
  { x:   4, y: -9,  z: -40, s: 38, r:  75, g:   0, b: 155 }, // 紫罗兰
  { x: -11, y: 13,  z: -31, s: 20, r:  20, g:  70, b: 210 }, // 靛蓝点缀
].forEach(({ x, y, z, s, r, g, b }) => {
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({
    map: _makeNebulaTex(r, g, b),
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  }));
  sp.position.set(x, y, z);
  sp.scale.setScalar(s);
  scene.add(sp);
});

// ---- HUD 网格平面：全息地板网格，球体正下方 ----
const hudGridMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide,
  blending: THREE.AdditiveBlending,
  uniforms: { uTime: { value: 0 } },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    varying vec2 vUv;
    uniform float uTime;
    void main() {
      // 主网格（较疏）
      vec2 c1 = fract(vUv * 32.0);
      float g1 = clamp(
        smoothstep(0.05, 0.01, c1.x) + smoothstep(0.95, 0.99, c1.x) +
        smoothstep(0.05, 0.01, c1.y) + smoothstep(0.95, 0.99, c1.y),
        0.0, 1.0);

      // 子网格（4× 密，亮度约 1/5）
      vec2 c2 = fract(vUv * 128.0);
      float g2 = clamp(
        smoothstep(0.04, 0.0, c2.x) + smoothstep(0.96, 1.0, c2.x) +
        smoothstep(0.04, 0.0, c2.y) + smoothstep(0.96, 1.0, c2.y),
        0.0, 1.0);

      float line = g1 + g2 * 0.22;

      // 径向衰减：中心可见，边缘消失
      float r = length(vUv - 0.5) * 2.0;
      float fade = 1.0 - smoothstep(0.42, 1.0, r);

      // 极缓慢的整体呼吸（不是明显波纹）
      float breath = 0.88 + 0.12 * sin(uTime * 0.28);

      gl_FragColor = vec4(0.0, 0.92, 1.0, line * fade * breath * 0.055);
    }
  `,
});
const hudGridMesh = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), hudGridMat);
hudGridMesh.rotation.x = -Math.PI / 2;
hudGridMesh.position.y = -2.2;
scene.add(hudGridMesh);

// ---- Particle sphere ----
const sphereGeo = new THREE.BufferGeometry();
const positions = new Float32Array(PARTICLE_COUNT * 3);
const randoms = new Float32Array(PARTICLE_COUNT * 3);
const sizes = new Float32Array(PARTICLE_COUNT);
const groups = new Float32Array(PARTICLE_COUNT); // 0 = sphere core, 1 = outer ring

// --- Sphere core (Fibonacci sphere, thin shell) ---
for (let i = 0; i < PARTICLE_COUNT_SPHERE; i++) {
  const phi = Math.acos(1 - (2 * (i + 0.5)) / PARTICLE_COUNT_SPHERE);
  const theta = Math.PI * (1 + Math.sqrt(5)) * (i + 0.5);
  const r = 0.68 + Math.random() * 0.13; // ~0.68..0.81 紧致薄壳，更规整
  positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
  positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
  positions[i * 3 + 2] = r * Math.cos(phi);
  // aRandom.x → color temperature (0=cool/cyan, 1=warm/orange)
  // aRandom.y → intensity multiplier
  // aRandom.z → general-purpose seed
  randoms[i * 3] = Math.random();
  randoms[i * 3 + 1] = 0.5 + Math.random() * 0.5;
  randoms[i * 3 + 2] = Math.random();
  sizes[i] = 0.35 + Math.pow(Math.random(), 2.5) * 0.85;
  groups[i] = 0;
}

// --- Outer Dyson shell (thin Fibonacci sphere fully wrapping the core) ---
for (let i = 0; i < PARTICLE_COUNT_SHELL; i++) {
  const j = PARTICLE_COUNT_SPHERE + i;
  const phi = Math.acos(1 - (2 * (i + 0.5)) / PARTICLE_COUNT_SHELL);
  const theta = Math.PI * (1 + Math.sqrt(5)) * (i + 0.5);
  const r = SHELL_R + (Math.random() - 0.5) * SHELL_THICKNESS;
  positions[j * 3] = r * Math.sin(phi) * Math.cos(theta);
  positions[j * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
  positions[j * 3 + 2] = r * Math.cos(phi);
  // Shell is cooler / more uniform — pull warmth down, intensity up
  randoms[j * 3] = Math.random() * 0.35;
  randoms[j * 3 + 1] = 0.7 + Math.random() * 0.3;
  randoms[j * 3 + 2] = Math.random();
  sizes[j] = 0.30 + Math.pow(Math.random(), 2.3) * 0.50;
  groups[j] = 1;
}

sphereGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
sphereGeo.setAttribute("aRandom", new THREE.BufferAttribute(randoms, 3));
sphereGeo.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
sphereGeo.setAttribute("aGroup", new THREE.BufferAttribute(groups, 1));

const sphereMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
  uniforms: {
    uTime: { value: 0 },
    uOpenness: { value: 0.0 },
    uScale: { value: 1.0 },
    uMode: { value: 1 },
    uModeVel: { value: 0.0 },
    uTurbulence: { value: 0.0 },
    uEnergy: { value: 0.0 },
    uPixelRatio: { value: renderer.getPixelRatio() },
    uColorInner: { value: new THREE.Color(0xffffff) },
    uColorMid: { value: new THREE.Color(0x00f0ff) },
    uColorOuter: { value: new THREE.Color(0xff8a1a) },
  },
  vertexShader: `
    uniform float uTime;
    uniform float uOpenness;
    uniform float uScale;
    uniform float uMode;
    uniform float uModeVel;
    uniform float uTurbulence;
    uniform float uEnergy;
    uniform float uPixelRatio;
    attribute vec3 aRandom;
    attribute float aSize;
    attribute float aGroup;
    varying float vDisplace;
    varying vec3 vPos;
    varying float vRandom;
    varying float vWarmth;
    varying float vIntensity;
    varying float vDepth;
    varying float vGroup;
    varying float vMode;

    // ── 3D Simplex Noise (Ashima) ──────────────────────────────────────────
    vec3 mod289(vec3 x){return x-floor(x*(1.0/289.0))*289.0;}
    vec4 mod289(vec4 x){return x-floor(x*(1.0/289.0))*289.0;}
    vec4 permute(vec4 x){return mod289(((x*34.0)+1.0)*x);}
    vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-0.85373472095314*r;}
    float snoise(vec3 v){
      const vec2 C=vec2(1.0/6.0,1.0/3.0);
      const vec4 D=vec4(0.0,0.5,1.0,2.0);
      vec3 i=floor(v+dot(v,C.yyy));
      vec3 x0=v-i+dot(i,C.xxx);
      vec3 g=step(x0.yzx,x0.xyz);
      vec3 l=1.0-g;
      vec3 i1=min(g.xyz,l.zxy);
      vec3 i2=max(g.xyz,l.zxy);
      vec3 x1=x0-i1+C.xxx;
      vec3 x2=x0-i2+C.yyy;
      vec3 x3=x0-D.yyy;
      i=mod289(i);
      vec4 p=permute(permute(permute(
        i.z+vec4(0.0,i1.z,i2.z,1.0))
        +i.y+vec4(0.0,i1.y,i2.y,1.0))
        +i.x+vec4(0.0,i1.x,i2.x,1.0));
      float n_=0.142857142857;
      vec3 ns=n_*D.wyz-D.xzx;
      vec4 j=p-49.0*floor(p*ns.z*ns.z);
      vec4 x_=floor(j*ns.z);
      vec4 y_=floor(j-7.0*x_);
      vec4 x=x_*ns.x+ns.yyyy;
      vec4 y=y_*ns.x+ns.yyyy;
      vec4 h=1.0-abs(x)-abs(y);
      vec4 b0=vec4(x.xy,y.xy);
      vec4 b1=vec4(x.zw,y.zw);
      vec4 s0=floor(b0)*2.0+1.0;
      vec4 s1=floor(b1)*2.0+1.0;
      vec4 sh=-step(h,vec4(0.0));
      vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy;
      vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
      vec3 p0=vec3(a0.xy,h.x);
      vec3 p1=vec3(a0.zw,h.y);
      vec3 p2=vec3(a1.xy,h.z);
      vec3 p3=vec3(a1.zw,h.w);
      vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));
      p0*=norm.x;p1*=norm.y;p2*=norm.z;p3*=norm.w;
      vec4 m=max(0.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.0);
      m=m*m;
      return 42.0*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));
    }

    // ── Mode geometry functions ────────────────────────────────────────────

    // M0 DORMANT: 向核心收缩的暗球
    vec3 geomDormant(vec3 base) {
      return normalize(base) * 0.48;
    }

    // M1 SPHERE: 噪声球壳，openness 控制展开幅度
    vec3 geomSphere(vec3 base, float n, float n2) {
      vec3 dir = normalize(base);
      float d = n * (0.05 + uOpenness * 0.70) + n2 * uTurbulence * 0.35;
      vec3 p = base + dir * d;
      // Soft-clamp — 仅 SPHERE 模式限制在 Dyson 外壳内
      float r = length(p);
      const float SS = 0.90; const float LIM = 1.22;
      if (r > SS) {
        float ov = r - SS; float hd = LIM - SS;
        p *= (SS + hd * (1.0 - exp(-ov / hd))) / r;
      }
      return p;
    }

    // M2 VORTEX: 压扁成银河盘面，差速旋转形成旋臂
    vec3 geomVortex(vec3 base, float rnd) {
      float xzLen   = length(base.xz);
      float angle   = atan(base.z, base.x);
      // 内圈转快，外圈转慢（差速）；随机偏移制造旋臂
      float spin    = uTime * 0.60 + xzLen * 2.6 + rnd * 1.8;
      float newXZ   = xzLen * 1.70;
      float flatY   = base.y * 0.10;  // 强力压扁到盘面
      return vec3(cos(angle + spin) * newXZ, flatY, sin(angle + spin) * newXZ);
    }

    // M3 PULSE: 纬线环系统，每环独立相位呼吸
    vec3 geomPulse(vec3 base) {
      float lat     = clamp(base.y, -0.999, 0.999);
      // 吸附到约 8 条纬线
      float ring    = floor(lat * 4.0 + 0.5) / 4.0;
      float rr      = sqrt(max(0.001, 1.0 - ring * ring));
      float phi     = atan(base.z, base.x);
      // 每环相位不同，制造波浪式脉冲
      float breathe = 0.72 + 0.42 * sin(ring * 7.0 + uTime * 2.8);
      float len     = length(base);
      return vec3(rr * cos(phi) * breathe * len,
                  ring * len,
                  rr * sin(phi) * breathe * len);
    }

    // M4 STORM: 噪声爆散云，无软夹限制
    vec3 geomStorm(vec3 base, float n, float n2, float n3) {
      vec3 noisy     = vec3(n, n2, n3) * 0.90;
      vec3 displaced = normalize(base + noisy);
      // 半径随噪声大幅变化，形成云状散布
      float nr = 0.25 + (n * 0.5 + 0.5) * 1.05;
      return displaced * nr;
    }

    // M5 NOVA: 沿二十面体顶点方向的辐射刺突
    vec3 geomNova(vec3 base, float n) {
      const float PH = 1.618034;
      vec3 d = normalize(base);
      // 12 个二十面体顶点方向
      float best = 0.0;
      best = max(best, abs(dot(d, normalize(vec3( 0.0, 1.0, PH)))));
      best = max(best, abs(dot(d, normalize(vec3( 0.0,-1.0, PH)))));
      best = max(best, abs(dot(d, normalize(vec3( 0.0, 1.0,-PH)))));
      best = max(best, abs(dot(d, normalize(vec3( 0.0,-1.0,-PH)))));
      best = max(best, abs(dot(d, normalize(vec3( 1.0, PH, 0.0)))));
      best = max(best, abs(dot(d, normalize(vec3(-1.0, PH, 0.0)))));
      best = max(best, abs(dot(d, normalize(vec3( 1.0,-PH, 0.0)))));
      best = max(best, abs(dot(d, normalize(vec3(-1.0,-PH, 0.0)))));
      best = max(best, abs(dot(d, normalize(vec3( PH, 0.0, 1.0)))));
      best = max(best, abs(dot(d, normalize(vec3( PH, 0.0,-1.0)))));
      best = max(best, abs(dot(d, normalize(vec3(-PH, 0.0, 1.0)))));
      best = max(best, abs(dot(d, normalize(vec3(-PH, 0.0,-1.0)))));
      float spike = pow(best, 6.0);
      float r = length(base) * (0.28 + spike * (1.0 + n * 0.5) * (0.45 + uOpenness * 1.0));
      return d * r;
    }

    void main() {
      vec3 base = position;
      vec3 pos;
      float displace = 0.0;
      float m = clamp(uMode, 0.0, 5.0); // 外层声明，else 块内 stagger 后会重新赋值
      bool isRing = aGroup > 0.5;

      if (isRing) {
        // 外壳：缓慢自转，随 openness 微微呼吸，不参与模式变形
        float orbit = uTime * 0.16;
        float co = cos(orbit), so = sin(orbit);
        pos = vec3(co * base.x - so * base.z, base.y, so * base.x + co * base.z);
        vec3 dir = normalize(pos);
        pos += dir * uOpenness * 0.05;
        pos += dir * sin(uTime * 1.2 + aRandom.z * 6.28) * 0.006;
      } else {
        // 共享噪声采样
        float n  = snoise(base * 1.6 + uTime * 0.25);
        float n2 = snoise(base * 4.0 - uTime * 0.40);
        float n3 = snoise(base * 2.2 + uTime * 0.18 + vec3(41.3, 17.8, 3.1));

        // 计算六种形态
        vec3 p0 = geomDormant(base);
        vec3 p1 = geomSphere(base, n, n2);
        vec3 p2 = geomVortex(base, aRandom.z);
        vec3 p3 = geomPulse(base);
        vec3 p4 = geomStorm(base, n, n2, n3);
        vec3 p5 = geomNova(base, n);

        // ── 链式混合：per-particle stagger 制造波浪式过渡 ─────────────────
        // 每粒子随 aRandom.z 在 mode 轴上偏移 ±0.15，速度越快波幅越大
        float modeVelAbs = clamp(abs(uModeVel), 0.0, 10.0);
        float stagger    = (aRandom.z - 0.5) * 0.30
                           * smoothstep(0.5, 4.0, modeVelAbs);
        m = clamp(uMode + stagger, -0.5, 5.5); // 更新外层 m（含 stagger）
        pos = p0;
        pos = mix(pos, p1, smoothstep(0.0, 1.0, clamp(m,       0.0, 1.0)));
        pos = mix(pos, p2, smoothstep(0.0, 1.0, clamp(m - 1.0, 0.0, 1.0)));
        pos = mix(pos, p3, smoothstep(0.0, 1.0, clamp(m - 2.0, 0.0, 1.0)));
        pos = mix(pos, p4, smoothstep(0.0, 1.0, clamp(m - 3.0, 0.0, 1.0)));
        pos = mix(pos, p5, smoothstep(0.0, 1.0, clamp(m - 4.0, 0.0, 1.0)));

        // 过渡期扰动：速度越大，粒子"搅动"幅度越大，让形态切换有揉合感
        float churnAmt = smoothstep(1.0, 5.0, modeVelAbs) * 0.18;
        float churnN   = snoise(base * 3.0 + uTime * 0.60
                                + vec3(13.7, 5.3, 9.1));
        pos += normalize(pos) * churnN * churnAmt;

        displace = length(pos) - length(base);
      }

      pos *= uScale;

      vDisplace = displace;
      vPos      = pos;
      vRandom   = aRandom.z;
      vWarmth   = aRandom.x;
      vIntensity = aRandom.y;
      vGroup    = aGroup;
      vMode     = m;   // 用含 stagger 的 m，颜色过渡也随粒子波浪推进

      vec4 mv = modelViewMatrix * vec4(pos, 1.0);
      gl_Position = projectionMatrix * mv;

      vDepth = clamp(1.0 - (-mv.z - 3.3) / 4.4, 0.0, 1.0);

      float size = isRing
        ? aSize * (0.42 + uEnergy * 0.10)
        : aSize * (0.55 + uOpenness * 0.25 + uEnergy * 0.18);
      gl_PointSize = size * uPixelRatio * (190.0 / -mv.z);
    }
  `,
  fragmentShader: `
    uniform vec3 uColorInner;
    uniform vec3 uColorMid;
    uniform vec3 uColorOuter;
    uniform float uOpenness;
    uniform float uEnergy;
    varying float vDisplace;
    varying vec3 vPos;
    varying float vRandom;
    varying float vWarmth;
    varying float vIntensity;
    varying float vDepth;
    varying float vGroup;
    varying float vMode;

    void main() {
      vec2 uv  = gl_PointCoord - 0.5;
      vec2 uv2 = uv * 2.0;
      float r  = length(uv2);
      if (r > 1.05) discard;

      // 三层叠加：光晕 + 硬核 + 十字衍射条纹
      float halo   = exp(-r * r * 5.0);
      float core   = pow(max(0.0, 1.0 - r), 8.0) * 1.5;
      float spikeH = pow(max(0.0, 1.0 - abs(uv2.y) * 16.0), 2.0)
                   * pow(max(0.0, 1.0 - abs(uv2.x)), 1.5);
      float spikeV = pow(max(0.0, 1.0 - abs(uv2.x) * 16.0), 2.0)
                   * pow(max(0.0, 1.0 - abs(uv2.y)), 1.5);
      float spike  = (spikeH + spikeV) * 0.22 * smoothstep(0.75, 1.0, vIntensity);
      float shape  = halo * 0.55 + core + spike;

      // ── 模式颜色：每种手势对应独特色调，过渡跟随 vMode 连续插值 ──────────
      // M0 深紫/暗  M1 青白  M2 青绿  M3 靛蓝  M4 橙红  M5 黄白
      float m = clamp(vMode, 0.0, 5.0);
      vec3 modeCol = vec3(0.25, 0.0,  0.45);   // M0 紫暗
      modeCol = mix(modeCol, vec3(0.00, 0.90, 1.00), smoothstep(0.0,1.0, clamp(m,       0.0,1.0)));
      modeCol = mix(modeCol, vec3(0.00, 0.80, 0.55), smoothstep(0.0,1.0, clamp(m - 1.0, 0.0,1.0)));
      modeCol = mix(modeCol, vec3(0.10, 0.28, 1.00), smoothstep(0.0,1.0, clamp(m - 2.0, 0.0,1.0)));
      modeCol = mix(modeCol, vec3(1.00, 0.42, 0.08), smoothstep(0.0,1.0, clamp(m - 3.0, 0.0,1.0)));
      modeCol = mix(modeCol, vec3(1.00, 0.96, 0.65), smoothstep(0.0,1.0, clamp(m - 4.0, 0.0,1.0)));

      // 能量 + 位移驱动色温偏移（外壳保持结构色，不过热）
      float energyMix = vGroup > 0.5 ? 0.05 : 0.30;
      float warmth = clamp(vWarmth + vDisplace * 0.5 + uEnergy * energyMix, 0.0, 1.0);

      // 模式色 + 暖色偏移，核心加白
      vec3 surf = mix(modeCol, uColorOuter, warmth * 0.35);
      vec3 col  = mix(surf, vec3(1.0), smoothstep(0.0, 1.2, core) * 0.55);

      // 深度暗化
      float depthFade = 0.42 + vDepth * 0.58;
      float shimmer   = 0.85 + 0.15 * sin(vRandom * 31.0);
      float perPart   = vIntensity * shimmer;

      float baseAlpha = vGroup > 0.5 ? 0.14 : 0.22;
      float openAlpha = vGroup > 0.5 ? -0.02 : -0.08;
      float alpha = shape * perPart * depthFade * (baseAlpha + uOpenness * openAlpha);

      gl_FragColor = vec4(col, alpha);
    }
  `,
});

const particles = new THREE.Points(sphereGeo, sphereMat);
scene.add(particles);

// ---- Ambient inner glow (subtle additive sphere) ----
const innerGlow = new THREE.Mesh(
  new THREE.SphereGeometry(0.55, 32, 32),
  new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uEnergy: { value: 0 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vView;
      void main(){
        vNormal = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vView = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uEnergy;
      varying vec3 vNormal;
      varying vec3 vView;
      void main(){
        float fres = pow(1.0 - max(dot(vNormal, vView), 0.0), 3.0);
        vec3 col = mix(vec3(0.0, 0.6, 1.0), vec3(1.0, 0.5, 0.1), uEnergy);
        gl_FragColor = vec4(col * fres, fres * (0.12 + uEnergy * 0.25));
      }
    `,
  })
);
scene.add(innerGlow);

// ---- Distant starfield ----
// 1 000 stars scattered on a large sphere (r = 36..50) well behind the
// particle core. Using a tiny custom shader so each star can have an
// individual size and brightness without the overhead of a full particle
// system. Stars rotate very slowly — independent of the gesture sphere.
const STAR_COUNT = 1200;
const starGeo = new THREE.BufferGeometry();
const starPos    = new Float32Array(STAR_COUNT * 3);
const starSizes  = new Float32Array(STAR_COUNT);
const starBright = new Float32Array(STAR_COUNT);
const starSeed   = new Float32Array(STAR_COUNT);
for (let i = 0; i < STAR_COUNT; i++) {
  const phi   = Math.acos(2 * Math.random() - 1);
  const theta = Math.random() * Math.PI * 2;
  const r     = 36 + Math.random() * 14; // 36–50 units away
  starPos[i * 3]     = r * Math.sin(phi) * Math.cos(theta);
  starPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
  starPos[i * 3 + 2] = r * Math.cos(phi);
  // Mostly small dim stars; a handful brighter / larger for depth cues.
  starSizes[i]  = 0.5 + Math.pow(Math.random(), 2.5) * 2.0;
  starBright[i] = 0.20 + Math.random() * 0.70;
  starSeed[i]   = Math.random(); // unique per-star twinkle seed
}
starGeo.setAttribute("position",    new THREE.BufferAttribute(starPos,    3));
starGeo.setAttribute("aSize",       new THREE.BufferAttribute(starSizes,  1));
starGeo.setAttribute("aBrightness", new THREE.BufferAttribute(starBright, 1));
starGeo.setAttribute("aSeed",       new THREE.BufferAttribute(starSeed,   1));

const starMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite:  false,
  blending:    THREE.AdditiveBlending,
  uniforms: {
    uPixelRatio: { value: renderer.getPixelRatio() },
    uTime:       { value: 0 },
  },
  vertexShader: `
    attribute float aSize;
    attribute float aBrightness;
    attribute float aSeed;
    uniform float uPixelRatio;
    varying float vBright;
    varying float vSeed;
    void main() {
      vBright = aBrightness;
      vSeed   = aSeed;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_Position  = projectionMatrix * mv;
      // Size shrinks with distance — feels like true stars receding in space.
      gl_PointSize = aSize * uPixelRatio * (55.0 / -mv.z);
    }
  `,
  fragmentShader: `
    uniform float uTime;
    varying float vBright;
    varying float vSeed;
    void main() {
      float d = length(gl_PointCoord - 0.5) * 2.0;
      if (d > 1.0) discard;
      float core = pow(max(0.0, 1.0 - d), 1.8);

      // Per-star twinkle at unique frequency (very subtle ±10%)
      float twinkle = 0.90 + 0.10 * sin(uTime * (1.8 + vSeed * 2.6) + vSeed * 47.3);

      // Cool blue-white for dim stars → warm yellow-white for bright ones
      vec3 coolCol = vec3(0.68, 0.82, 1.00);
      vec3 warmCol = vec3(1.00, 0.96, 0.82);
      vec3 col = mix(coolCol, warmCol, smoothstep(0.35, 0.82, vBright));

      gl_FragColor = vec4(col, core * vBright * twinkle * 0.60);
    }
  `,
});
const stars = new THREE.Points(starGeo, starMat);
scene.add(stars);

// ---- Post processing: MSAA + bloom + chromatic aberration ----
// LDR target with WebGL2 MSAA (samples:4) for clean edges. HDR was tried
// but additive blending accumulates without clipping there, which made
// the dense center blow out — LDR's per-pixel clamp keeps detail cleaner.
const isWebGL2 = renderer.capabilities.isWebGL2;
const mainTarget = new THREE.WebGLRenderTarget(
  window.innerWidth, window.innerHeight,
  { samples: isWebGL2 ? 4 : 0 }
);
const composer = new EffectComposer(renderer, mainTarget);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.32, // strength
  0.55, // radius
  0.55  // threshold — only the brightest pixels bloom; preserves center detail
);
composer.addPass(bloom);

// Subtle radial chromatic aberration for a holographic / scope feel.
const chromaShader = {
  uniforms: {
    tDiffuse: { value: null },
    uAmount: { value: 0.0035 },
  },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform float uAmount;
    varying vec2 vUv;
    void main() {
      vec2 off = (vUv - 0.5) * uAmount;
      float r = texture2D(tDiffuse, vUv + off * 1.2).r;
      float g = texture2D(tDiffuse, vUv).g;
      float b = texture2D(tDiffuse, vUv - off * 1.2).b;
      float a = texture2D(tDiffuse, vUv).a;
      gl_FragColor = vec4(r, g, b, a);
    }
  `,
};
composer.addPass(new ShaderPass(chromaShader));

composer.addPass(new OutputPass());

window.addEventListener("resize", () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h);
  composer.setSize(w, h);
  camera.aspect = w / h;
  camera.position.y = _calcCamY(); // 视口高度变化时重算光圈偏移
  camera.updateProjectionMatrix();
  sphereMat.uniforms.uPixelRatio.value = renderer.getPixelRatio();
  starMat.uniforms.uPixelRatio.value   = renderer.getPixelRatio();
});

// ========================================================================
// CONTROL STATE (smoothed)
// ========================================================================
const state = {
  openness: 0,    // 0..1
  scale: 1,       // 0.4..2.2
  yaw: 0,         // radians, around Y — absolute pose from hand X position
  pitch: 0,       // radians, around X — absolute pose from hand Y position
  roll: 0,        // radians, around Z — palm rotation
  spinVelY: 0,    // rad/s, swipe momentum around Y
  spinVelX: 0,    // rad/s, swipe momentum around X
  yawAccum: 0,    // accumulated yaw from spin momentum (persists past hand release)
  pitchAccum: 0,  // accumulated pitch from spin momentum
  fingers: 0,     // 0..5
  mode: 1,        // index into MODE_NAMES
  modeVel: 0,     // 弹簧阻尼速度分量（让模式过渡有弹性、轻微过冲）
  energy: 0,      // 0..1 (overall activity indicator)
  turbulence: 0,
  hands: 0,
  lDetected: false,
  rDetected: false,
};
const target = {
  openness: 0,
  scale: 1,
  yaw: 0,
  pitch: 0,
  roll: 0,
  fingers: 0,
  mode: 1,
  turbulence: 0,
};

// Baseline idle spin so the sphere never sits perfectly static
let idleSpin = 0;

// ========================================================================
// ONE-EURO FILTER (low-lag jitter smoothing for landmarks)
// ========================================================================
class OneEuro {
  constructor({ minCutoff = 1.4, beta = 0.05, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._x = null;
    this._dx = 0;
    this._t = 0;
  }
  reset() {
    this._x = null;
    this._dx = 0;
  }
  _alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(x, tMs) {
    if (this._x === null) {
      this._x = x; this._t = tMs; return x;
    }
    const dt = (tMs - this._t) / 1000;
    this._t = tMs;
    // big gap → snap (hand re-entered after being out of frame)
    if (dt <= 0 || dt > 0.4) {
      this._x = x; this._dx = 0; return x;
    }
    const dxRaw = (x - this._x) / dt;
    const aD = this._alpha(this.dCutoff, dt);
    this._dx = aD * dxRaw + (1 - aD) * this._dx;
    const cutoff = this.minCutoff + this.beta * Math.abs(this._dx);
    const a = this._alpha(cutoff, dt);
    this._x = a * x + (1 - a) * this._x;
    return this._x;
  }
}

function makeFilterBank() {
  // minCutoff sets stationary smoothing (higher = snappier baseline);
  // beta scales cutoff with speed (higher = fewer lag spikes on fast motion).
  return Array.from({ length: 21 }, () => ({
    x: new OneEuro({ minCutoff: 2.5, beta: 0.15 }),
    y: new OneEuro({ minCutoff: 2.5, beta: 0.15 }),
    z: new OneEuro({ minCutoff: 2.5, beta: 0.15 }),
  }));
}

// Per-handedness filter banks so Left/Right hand identity persists across frames.
// fingerStates carries per-finger extended/retracted hysteresis so the count
// doesn't flicker when angles hover near a threshold.
function makeHandSlot() {
  return {
    bank: makeFilterBank(),
    lastSeen: 0,
    fingerStates: [false, false, false, false, false], // [thumb, idx, mid, ring, pinky]
  };
}
const handFilters = {
  Left: makeHandSlot(),
  Right: makeHandSlot(),
};

function smoothLandmarks(lm, handedness, tMs) {
  const slot = handFilters[handedness];
  if (!slot) return lm;
  // reset filters and finger hysteresis if the hand has been missing for a while
  if (tMs - slot.lastSeen > 500) {
    slot.bank.forEach((p) => { p.x.reset(); p.y.reset(); p.z.reset(); });
    slot.fingerStates.fill(false);
  }
  slot.lastSeen = tMs;
  return lm.map((p, i) => ({
    x: slot.bank[i].x.filter(p.x, tMs),
    y: slot.bank[i].y.filter(p.y, tMs),
    z: slot.bank[i].z.filter(p.z ?? 0, tMs),
  }));
}

// ========================================================================
// HAND LANDMARK ANALYSIS (angle-based, perspective-robust)
// ========================================================================
function dist(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// Centroid of wrist + the four MCP knuckles — a stable "hand centre" that is
// far less jittery than the wrist alone, especially during fast gestures.
// Includes averaged z depth so it works correctly with the 3-D dist() helper.
function palmCenter(lm) {
  const ids = [0, 5, 9, 13, 17]; // wrist + index/middle/ring/pinky MCPs
  let x = 0, y = 0, z = 0;
  for (const id of ids) {
    x += lm[id].x;
    y += lm[id].y;
    z += (lm[id].z ?? 0);
  }
  const n = ids.length;
  return { x: x / n, y: y / n, z: z / n };
}

// angle at vertex b between segments b→a and b→c, in radians (0..π)
function angleAt(a, b, c) {
  const v1x = a.x - b.x, v1y = a.y - b.y, v1z = (a.z ?? 0) - (b.z ?? 0);
  const v2x = c.x - b.x, v2y = c.y - b.y, v2z = (c.z ?? 0) - (b.z ?? 0);
  const l1 = Math.hypot(v1x, v1y, v1z);
  const l2 = Math.hypot(v2x, v2y, v2z);
  if (l1 < 1e-6 || l2 < 1e-6) return Math.PI;
  const cos = (v1x * v2x + v1y * v2y + v1z * v2z) / (l1 * l2);
  return Math.acos(Math.max(-1, Math.min(1, cos)));
}

// Per-finger curl score — PIP + DIP angles only.
// Dropping the MCP angle (wrist-based) because it's the noisiest joint and
// contributes little extra information while adding perspective-view errors.
// PIP is the primary discriminator; DIP confirms.
// Straight finger ≈ 3.0–3.1 (near π each); fist ≈ 1.2–1.5.
function fingerCurlScores(lm) {
  // [MCP, PIP, DIP, TIP]
  const fingers = [
    [5,  6,  7,  8],   // index
    [9,  10, 11, 12],  // middle
    [13, 14, 15, 16],  // ring
    [17, 18, 19, 20],  // pinky
  ];
  return fingers.map(([mcp, pip, dip, tip]) => {
    const pipAngle = angleAt(lm[mcp], lm[pip], lm[dip]);
    const dipAngle = angleAt(lm[pip], lm[dip], lm[tip]);
    return pipAngle * 0.55 + dipAngle * 0.45;
  });
}

// Rotation-invariant finger extension check.
// Projects (fingertip − MCP) onto the palm's own "up" axis (wrist→middle-MCP).
// Result is normalised by palm length → scale-invariant.
//   extended finger  →  ~+0.8 to +1.5
//   curled finger    →  ~−0.5 to  0.0
function fingerExtendedProj(lm, mcpIdx, tipIdx) {
  // palm "up" = wrist(0) → middle-MCP(9), normalised
  const pdx = lm[9].x - lm[0].x;
  const pdy = lm[9].y - lm[0].y;
  const pdz = (lm[9].z ?? 0) - (lm[0].z ?? 0);
  const plen = Math.hypot(pdx, pdy, pdz) || 1e-4;
  // (tip − mcp) projected onto palm-up unit vector, then divided by plen
  const dx = lm[tipIdx].x - lm[mcpIdx].x;
  const dy = lm[tipIdx].y - lm[mcpIdx].y;
  const dz = (lm[tipIdx].z ?? 0) - (lm[mcpIdx].z ?? 0);
  return (dx * pdx + dy * pdy + dz * pdz) / (plen * plen);
}

// Thumb extended ratio: distance from thumb tip to pinky MCP, normalized by palm width.
// Tucked across palm → ~0.5; spread out → ~1.0+. Much more reliable than IP angle.
function thumbSpreadRatio(lm) {
  const palmWidth = dist(lm[5], lm[17]) || 1e-4;
  return dist(lm[4], lm[17]) / palmWidth;
}

// openness 0..1 — average normalized straightness of all 5 fingers.
// Normalization range updated for PIP+DIP-only scores (max ~3.1 instead of ~2.9).
function handOpenness(lm) {
  const curls = fingerCurlScores(lm);
  // 1.25 rad → 0 (fully curled),  3.10 rad → 1 (fully straight)
  const norm = (a) => THREE.MathUtils.clamp((a - 1.25) / (3.10 - 1.25), 0, 1);
  const fingerNorms = curls.map(norm);
  // Thumb: spread ratio 0.55 → 0 (tucked), 1.1 → 1 (extended)
  const thumbNorm = THREE.MathUtils.clamp((thumbSpreadRatio(lm) - 0.55) / (1.1 - 0.55), 0, 1);
  return (fingerNorms.reduce((a, b) => a + b, 0) + thumbNorm) / 5;
}

// Count extended fingers with per-finger hysteresis.
// DUAL-CHECK to extend: angle clearly straight AND palm-projection positive.
// SINGLE-CHECK to retract: angle curled OR projection drops — whichever comes first.
// This eliminates false positives (partially bent fingers mis-counted as extended)
// while staying responsive when fingers curl back.
function countFingers(lm, fingerStates) {
  const curls = fingerCurlScores(lm);

  // [mcp landmark index, tip landmark index] for each of the 4 fingers
  const MCP_TIPS = [[5, 8], [9, 12], [13, 16], [17, 20]];

  // Thresholds for PIP+DIP combined score (range ~1.2–3.1):
  const FINGER_ON  = 2.40;  // ~137° avg — needs to be clearly straight to turn ON
  const FINGER_OFF = 1.65;  // ~95°  avg — clearly curled to turn OFF
  // Projection thresholds (palm-length-normalised, see fingerExtendedProj):
  const PROJ_ON  = 0.30;    // tip must sit >30% of palm length above MCP to turn ON
  const PROJ_OFF = 0.02;    // tip falls to MCP level or below → turn OFF
  const THUMB_ON  = 0.90;
  const THUMB_OFF = 0.70;

  // thumb (index 0)
  const thumbRatio = thumbSpreadRatio(lm);
  if (fingerStates[0]) {
    if (thumbRatio < THUMB_OFF) fingerStates[0] = false;
  } else {
    if (thumbRatio > THUMB_ON) fingerStates[0] = true;
  }

  // 4 fingers (indices 1–4 in fingerStates)
  for (let i = 0; i < 4; i++) {
    const [mcpIdx, tipIdx] = MCP_TIPS[i];
    const proj = fingerExtendedProj(lm, mcpIdx, tipIdx);
    const curl = curls[i];
    const si   = i + 1;

    if (fingerStates[si]) {
      // Retract if EITHER condition is met (responsive)
      if (curl < FINGER_OFF || proj < PROJ_OFF) fingerStates[si] = false;
    } else {
      // Extend only when BOTH angle AND projection confirm it (strict)
      if (curl > FINGER_ON && proj > PROJ_ON) fingerStates[si] = true;
    }
  }

  return fingerStates.reduce((sum, b) => sum + (b ? 1 : 0), 0);
}

// Palm roll: estimated rotation of the palm plane in the image.
// Blends two axes for robustness when the hand is tilted toward/away from the camera:
//   • Longitudinal  — wrist(0) → middle MCP(9)  (70 %)
//   • Transverse    — index MCP(5) → pinky MCP(17), rotated 90° CW so it also
//                     points "up" for a vertical palm                (30 %)
// Result is compatible with the existing RESTING_ROLL = -π/2 constant.
function palmRoll(lm) {
  const dx1 = lm[9].x  - lm[0].x;
  const dy1 = lm[9].y  - lm[0].y;
  // Rotate transverse 90° clockwise: (tx,ty) → (ty, -tx)
  const tx  = lm[17].x - lm[5].x;
  const ty  = lm[17].y - lm[5].y;
  const dx2 = ty;
  const dy2 = -tx;
  return Math.atan2(dy1 * 0.7 + dy2 * 0.3, dx1 * 0.7 + dx2 * 0.3);
}

// ========================================================================
// MEDIAPIPE
// ========================================================================
let landmarker = null;
let lastVideoTime = -1;
let lastDetectMs = 0;

async function initLandmarker() {
  setStatus("LOADING VISION MODEL…");
  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm"
  );
  landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.65,
    minTrackingConfidence: 0.6,
  });
}

async function initCamera() {
  setStatus("REQUESTING CAMERA…");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 60 },
      facingMode: "user",
    },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((res) => {
    if (video.readyState >= 2) return res();
    video.onloadedmetadata = () => res();
  });
  await video.play();
  // size overlay to video aspect
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

// ========================================================================
// HAND OVERLAY (small preview)
// ========================================================================
const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],          // thumb
  [0, 5], [5, 6], [6, 7], [7, 8],          // index
  [5, 9], [9, 10], [10, 11], [11, 12],     // middle
  [9, 13], [13, 14], [14, 15], [15, 16],   // ring
  [13, 17], [17, 18], [18, 19], [19, 20],  // pinky
  [0, 17],                                  // palm base
];

const FINGER_TIPS = new Set([4, 8, 12, 16, 20]);

function drawHands(hands) {
  const w = overlay.width;
  const h = overlay.height;
  overlayCtx.clearRect(0, 0, w, h);
  if (!hands || hands.length === 0) return;

  for (const hand of hands) {
    const { lm, handedness } = hand;
    const color = handedness === "Right" ? "#00f0ff" : "#ff8a1a";

    overlayCtx.strokeStyle = color;
    overlayCtx.lineWidth = 2;
    overlayCtx.shadowColor = color;
    overlayCtx.shadowBlur = 6;

    overlayCtx.beginPath();
    for (const [a, b] of CONNECTIONS) {
      overlayCtx.moveTo(lm[a].x * w, lm[a].y * h);
      overlayCtx.lineTo(lm[b].x * w, lm[b].y * h);
    }
    overlayCtx.stroke();

    overlayCtx.fillStyle = color;
    for (let i = 0; i < lm.length; i++) {
      const p = lm[i];
      const r = FINGER_TIPS.has(i) ? 5 : 2.5;
      overlayCtx.beginPath();
      overlayCtx.arc(p.x * w, p.y * h, r, 0, Math.PI * 2);
      overlayCtx.fill();
    }
  }
  overlayCtx.shadowBlur = 0;
}

// ========================================================================
// MAIN LOOP
// ========================================================================
let lastFrame = performance.now();
let fpsSmoothed = 60;

// When palm is upright with fingers pointing up, atan2(middle_mcp - wrist) is
// near -π/2. Subtracting this gives a roll of ~0 in the resting pose.
const RESTING_ROLL = -Math.PI / 2;

// Tracking for the two new gestures (freeze-on-edge and reset-on-fists) plus
// the swipe-momentum sampler that drives single-hand spin.
const handTracking = {
  lastSeenAt: 0,
  lastWristPositions: [],    // 当前帧检测到的手的位置（每帧覆盖）
  lastKnownPositions: {},    // { 'Left':{x,y}, 'Right':{x,y} } — 各手最后已知位置（不随消失清零）
  frozen: false,
  fistHoldStart: null,
  fistTriggered: false,
  lastSample: null,          // { cx, cy, tMs } for swipe-velocity computation
  twoHandScaleValue: 1,      // 最后一次双手帧的 scale 值
  lastTwoHandMs: 0,          // 最后一次双手帧的时间戳
  speed: 0,                  // 平滑后的手部移动速度（image-units/s）
  accel: 0,                  // 平滑后的加速度（speed/s）
  gesture: 'NONE',           // 当前已确认的稳定手势
  gestureCandidate: 'NONE',  // 原始分类的候选手势（未防抖）
  gestureCandidateMs: 0,     // 候选手势首次出现的时间戳
  locked: false,             // 定格模式：冻结 mode/openness，允许调整 scale/方位
};

const SWIPE_VX_THRESHOLD = 0.55;
const SWIPE_VY_THRESHOLD = 0.45;
const SWIPE_GAIN_Y = 1.3;
const SWIPE_GAIN_X = 1.0;

// EDGE_MARGIN 扩大到 0.25：双手放大时手掌中心大约在 0.75~0.85，
// 之前 0.15 检测不到，现在 0.25 可以稳定触发定格。
const EDGE_MARGIN = 0.25;
const LOST_GRACE_MS = 250;
const FIST_HOLD_MS = 300;
const FIST_THRESHOLD = 0.18;
const FIST_REARM = 0.40;
// 单手过渡锁：双手→单手后维持双手 scale 值的时间窗口，
// 防止向边缘移动途中 scale 被单手公式覆盖。
const SCALE_HOLD_MS = 600;

function isAtEdge(p) {
  return (
    p.x < EDGE_MARGIN || p.x > 1 - EDGE_MARGIN ||
    p.y < EDGE_MARGIN || p.y > 1 - EDGE_MARGIN
  );
}

function resetToInitial() {
  target.openness = 0;
  target.scale = 1;
  target.yaw = 0;
  target.pitch = 0;
  target.roll = 0;
  target.fingers = 0;
  target.mode = 1;
  target.turbulence = 0;
  // Snap state too so the reset reads as instant
  state.openness = 0;
  state.scale = 1;
  state.yaw = 0;
  state.pitch = 0;
  state.roll = 0;
  state.fingers = 0;
  state.mode = 1;
  state.modeVel = 0;
  state.turbulence = 0;
  state.energy = 0;
  // Clear momentum spin
  state.spinVelY = 0;
  state.spinVelX = 0;
  state.yawAccum = 0;
  state.pitchAccum = 0;
  handTracking.frozen = false;
  handTracking.lastSample = null;
  handTracking.lastKnownPositions = {};
  handTracking.twoHandScaleValue = 1;
  handTracking.lastTwoHandMs = 0;
  handTracking.speed = 0;
  handTracking.accel = 0;
  handTracking.gesture = 'NONE';
  handTracking.gestureCandidate = 'NONE';
  handTracking.gestureCandidateMs = 0;
  handTracking.locked = false;
}

// ========================================================================
// GESTURE RECOGNITION  — 防抖状态机 + 效果映射
// ========================================================================

// 每种手势从出现到「生效」所需的最短持续毫秒
// 越快响应的手势值越小；需要刻意确认的值越大
const GESTURE_ENTER_MS = {
  NONE:        350,
  FIST:        220,
  OPEN:        100,
  POINT:       260,
  PEACE:       260,
  THREE:       260,
  FOUR:        180,
  TWO_OPEN:    130,
  TWO_FIST:    500,  // 长按才触发重置，避免误触
  TWO_MIXED:   180,
  TWO_NEUTRAL: 100,
};

// 每种稳定手势对应的粒子目标参数
// scale < 0 表示「由双手距离决定」
const GESTURE_FX = {
  NONE:        { mode: 0, openness: 0,    scale:  1.00, turbulence: 0,    label: 'DORMANT'  },
  FIST:        { mode: 1, openness: 0,    scale:  0.55, turbulence: 0,    label: 'COMPRESS' },
  OPEN:        { mode: 1, openness: 1.0,  scale:  1.35, turbulence: 0.10, label: 'BLOOM'    },
  POINT:       { mode: 2, openness: 0.45, scale:  1.00, turbulence: 0.35, label: 'VORTEX'   },
  PEACE:       { mode: 3, openness: 0.55, scale:  1.00, turbulence: 0.20, label: 'PULSE'    },
  THREE:       { mode: 4, openness: 0.70, scale:  1.10, turbulence: 0.80, label: 'STORM'    },
  FOUR:        { mode: 5, openness: 0.85, scale:  1.15, turbulence: 0.55, label: 'NOVA'     },
  TWO_OPEN:    { mode: 1, openness: 1.0,  scale: -1,    turbulence: 0.10, label: 'EXPAND'   },
  TWO_FIST:    { mode: 1, openness: 0,    scale:  1.00, turbulence: 0,    label: 'RESET'    },
  TWO_MIXED:   { mode: 4, openness: 0.50, scale:  1.20, turbulence: 1.0,  label: 'CLASH'    },
  TWO_NEUTRAL: { mode: 1, openness: 0.50, scale: -1,    turbulence: 0.10, label: 'SCALE'    },
};

// 从当前帧的手数据派生原始手势分类（无防抖）
function classifyRawGesture(hands) {
  if (hands.length === 0) return 'NONE';

  if (hands.length >= 2) {
    const [h0, h1] = hands;
    if (h0.openness < 0.25 && h1.openness < 0.25) return 'TWO_FIST';
    if (h0.openness > 0.60 && h1.openness > 0.60) return 'TWO_OPEN';
    const hasFist = h0.openness < 0.28 || h1.openness < 0.28;
    const hasOpen = h0.openness > 0.62 || h1.openness > 0.62;
    if (hasFist && hasOpen) return 'TWO_MIXED';
    return 'TWO_NEUTRAL';
  }

  const { openness, fingers, fingerStates } = hands[0];
  const [thumb, idx, mid, ring, pinky] = fingerStates;

  // 握拳：openness 明显低，或完全没有手指伸出，或只有拇指（大拇指外展但掌心握紧）
  if (fingers === 0) return 'FIST';
  if (openness < 0.22) return 'FIST';
  if (fingers === 1 && !idx && !mid) return 'FIST'; // 仅拇指不算伸出

  if (fingers === 1) {
    // 食指单独伸出 → POINT
    return idx ? 'POINT' : 'FIST';
  }

  if (fingers === 2) return 'PEACE'; // 任意双指 → PEACE

  if (fingers === 3) {
    // THREE 要求食指+中指必须同时在 —— 防止无名指/小指意外被计入凑成三根
    if (idx && mid) return 'THREE';
    return 'PEACE'; // 食指或中指缺失的三根 → 降级为 PEACE
  }

  if (fingers === 4) {
    // FOUR 同样要求食指+中指在场
    if (idx && mid) return 'FOUR';
    return 'THREE';
  }

  return 'OPEN';
}

function processHands(results, tMs) {
  if (!results || !results.landmarks || results.landmarks.length === 0) {
    state.hands = 0;
    state.lDetected = false;
    state.rDetected = false;

    if (handTracking.frozen) {
      // Already frozen — keep targets where they were
      return [];
    }

    // 定格模式：手消失时保持 mode/openness，仅清除速度数据
    if (handTracking.locked) {
      handTracking.lastSample = null;
      handTracking.speed = 0;
      handTracking.accel = 0;
      return [];
    }

    const timeSinceSeen = tMs - handTracking.lastSeenAt;
    if (timeSinceSeen < LOST_GRACE_MS) {
      // Tracker blip — don't touch targets yet
      return [];
    }

    // Hand has truly left frame: clear transient trackers.
    handTracking.lastSample = null;
    handTracking.speed = 0;
    handTracking.accel = 0;

    // 定格判断：检查 lastWristPositions（当前帧最后记录）
    // 以及 lastKnownPositions（各手独立记录，不因一只手先消失而丢失另一只手的位置）。
    // 双手放大后向边缘移动时，通常一只手先出框，此时 lastKnownPositions 仍记录着
    // 那只已消失的手在边缘附近的最后位置，确保能正确触发定格。
    const allKnown = Object.values(handTracking.lastKnownPositions);
    const wasAtEdge =
      (handTracking.lastWristPositions.length > 0 &&
        handTracking.lastWristPositions.some(isAtEdge)) ||
      allKnown.some(isAtEdge);
    if (wasAtEdge) {
      handTracking.frozen = true;
      return [];
    }

    // Otherwise relax to defaults
    target.openness = 0;
    target.turbulence = 0;
    target.fingers = 0;
    target.mode = 0;
    target.yaw = 0;
    target.pitch = 0;
    target.roll = 0;
    return [];
  }

  state.hands = results.landmarks.length;

  // Smooth landmarks via per-handedness OneEuro banks, then derive metrics
  const hands = results.landmarks.map((rawLm, i) => {
    const handedness = results.handednesses?.[i]?.[0]?.categoryName ?? "Right";
    const slot = handFilters[handedness] ?? handFilters.Right;
    const lm = smoothLandmarks(rawLm, handedness, tMs);
    const fingers = countFingers(lm, slot.fingerStates);
    return {
      lm,
      handedness,
      openness: handOpenness(lm),
      fingers,
      fingerStates: [...slot.fingerStates], // 手势分类用的各指伸展快照（迟滞更新后）
      roll: palmRoll(lm),
    };
  });

  state.lDetected = hands.some((h) => h.handedness === "Left");
  state.rDetected = hands.some((h) => h.handedness === "Right");

  // 更新位置记录并解除定格。
  // lastWristPositions：当前帧所有手（用于双手同时消失的情况）。
  // lastKnownPositions：按 handedness 分别记录，一只手出框后另一只手数据不丢失。
  handTracking.lastSeenAt = tMs;
  handTracking.lastWristPositions = hands.map((h) => palmCenter(h.lm));
  for (const h of hands) {
    handTracking.lastKnownPositions[h.handedness] = palmCenter(h.lm);
  }
  if (handTracking.frozen) {
    // 手重新进入 → 清空旧位置，避免旧边缘位置在下次消失时误触发定格
    handTracking.lastKnownPositions = {};
  }
  handTracking.frozen = false;

  // ── 防抖手势分类 ─────────────────────────────────────────────────────────
  const rawGesture = classifyRawGesture(hands);

  // 候选手势更换时重置计时器；高速运动时加惩罚延迟防误触
  if (rawGesture !== handTracking.gestureCandidate) {
    handTracking.gestureCandidate = rawGesture;
    handTracking.gestureCandidateMs = tMs + (handTracking.speed > 0.65 ? 180 : 0);
  }
  // 候选手势持续够久 → 升级为稳定手势
  if (rawGesture !== handTracking.gesture &&
      tMs - handTracking.gestureCandidateMs >= (GESTURE_ENTER_MS[rawGesture] ?? 200)) {
    handTracking.gesture = rawGesture;
    // TWO_FIST 确认即触发全局重置
    if (rawGesture === 'TWO_FIST' && !handTracking.fistTriggered) {
      resetToInitial();
      handTracking.fistTriggered = true;
      return hands;
    }
    // TWO_OPEN（十指全开）→ 切换定格模式，并在标签短暂显示 LOCK: ON / LOCK: OFF
    if (rawGesture === 'TWO_OPEN') {
      handTracking.locked = !handTracking.locked;
      lockFlash = {
        label: handTracking.locked ? 'LOCK: ON' : 'LOCK: OFF',
        until: performance.now() + 2000,
      };
    }
  }
  // 离开双拳状态后重新武装，允许下次再次触发重置
  if (rawGesture !== 'TWO_FIST') handTracking.fistTriggered = false;

  // ── 手势基础效果参数 ─────────────────────────────────────────────────────
  const fx = GESTURE_FX[handTracking.gesture] ?? GESTURE_FX.NONE;
  // 定格模式：跳过 mode 和 openness 的手势覆盖，保留当前形态
  if (!handTracking.locked) {
    target.mode     = fx.mode;
    target.openness = fx.openness;
  }
  target.fingers  = Math.max(...hands.map((h) => h.fingers));

  // Dominant hand drives roll and position; right hand if present
  const dom = hands.find((h) => h.handedness === "Right") ?? hands[0];

  // roll: normalize so palm-up = 0
  let rollNorm = dom.roll - RESTING_ROLL;
  while (rollNorm > Math.PI) rollNorm -= Math.PI * 2;
  while (rollNorm < -Math.PI) rollNorm += Math.PI * 2;
  target.roll = rollNorm;

  // Hand centre: average palm centroid across hands.  Using 5 landmarks
  // (wrist + 4 MCPs) instead of the wrist alone gives a noticeably more
  // stable tracking point — wrist position jumps when the wrist flexes.
  let cx = 0, cy = 0;
  for (const h of hands) {
    const pc = palmCenter(h.lm);
    cx += pc.x;
    cy += pc.y;
  }
  cx /= hands.length;
  cy /= hands.length;

  // Map to yaw / pitch ranges.  xDiv/yDiv define how far (in normalised image
  // coords) the palm centre must move from screen centre to reach full range.
  // Reduced from 0.30/0.25 → 0.16/0.13 (single) and 0.22/0.18 (two-hand)
  // so the user can sweep the full orbit with a half-width arm motion.
  const isSingleHand = hands.length === 1;
  const xRange = isSingleHand ? Math.PI * 0.85 : Math.PI * 0.55;
  const yRange = isSingleHand ? Math.PI * 0.50 : Math.PI * 0.35;
  const xDiv = isSingleHand ? 0.16 : 0.22;
  const yDiv = isSingleHand ? 0.13 : 0.18;
  const xNorm = THREE.MathUtils.clamp((cx - 0.5) / xDiv, -1, 1);
  const yNorm = THREE.MathUtils.clamp((cy - 0.5) / yDiv, -1, 1);
  // Camera-orbit convention: hand moves right → orbit right → sphere appears
  // to rotate left (positive Y). Same for vertical: hand up → orbit up → top tilts forward.
  target.yaw = -xNorm * xRange;
  target.pitch = -yNorm * yRange;

  // 速度 + 加速度采样：驱动甩动旋转，同时为粒子能量提供速度分量
  if (handTracking.lastSample) {
    const last = handTracking.lastSample;
    const sdt = (tMs - last.tMs) / 1000;
    if (sdt > 0.01 && sdt < 0.18) {
      const vx = (cx - last.cx) / sdt;
      const vy = (cy - last.cy) / sdt;
      const rawSpeed = Math.hypot(vx, vy);

      // 加速度 = 速度大小的变化率（快速起步/停止 → 粒子爆发）
      const rawAccel = Math.abs(rawSpeed - handTracking.speed) / sdt;
      handTracking.speed = handTracking.speed * 0.65 + rawSpeed * 0.35;
      handTracking.accel = handTracking.accel * 0.70 + rawAccel * 0.30;

      if (Math.abs(vx) > SWIPE_VX_THRESHOLD) {
        state.spinVelY = THREE.MathUtils.clamp(-vx * SWIPE_GAIN_Y, -7, 7);
      }
      if (Math.abs(vy) > SWIPE_VY_THRESHOLD) {
        state.spinVelX = THREE.MathUtils.clamp(-vy * SWIPE_GAIN_X, -5, 5);
      }
    }
  }
  handTracking.lastSample = { cx, cy, tMs };

  // ── 连续控制叠加：速度 + 加速度 → 叠在手势基础湍流上 ─────────────────────
  const velTurb   = THREE.MathUtils.clamp(handTracking.speed * 1.8, 0, 1);
  const accelTurb = THREE.MathUtils.clamp(handTracking.accel * 0.10, 0, 1);
  target.turbulence = THREE.MathUtils.clamp(
    handTracking.locked
      ? velTurb * 0.45 + accelTurb * 0.35                        // 定格：仅动态分量
      : fx.turbulence + velTurb * 0.40 + accelTurb * 0.35,       // 正常：手势基础值叠加
    0, 1);

  // ── Scale：双手距离 / 定格单手 openness / 手势固定值 ─────────────────────
  if (hands.length >= 2 && (fx.scale < 0 || handTracking.locked)) {
    // 双手时：任何情况下都用双手距离（定格模式同样有效）
    const d = dist(palmCenter(hands[0].lm), palmCenter(hands[1].lm));
    const s = THREE.MathUtils.clamp(0.4 + (d - 0.15) * 6.0, 0.4, 5.5);
    handTracking.twoHandScaleValue = s;
    handTracking.lastTwoHandMs = tMs;
    target.scale = s;
  } else if (tMs - handTracking.lastTwoHandMs < SCALE_HOLD_MS) {
    // 双手→单手过渡锁定期
    target.scale = handTracking.twoHandScaleValue;
  } else if (handTracking.locked) {
    // 定格单手：张合控制大小（开掌→大，握拳→小）
    const dom = hands.find((h) => h.handedness === 'Right') ?? hands[0];
    target.scale = THREE.MathUtils.clamp(0.5 + dom.openness * 2.0, 0.5, 2.5);
  } else if (fx.scale < 0) {
    target.scale = fx.openness > 0.5 ? 1.35 : 0.55;
  } else {
    target.scale = fx.scale;
  }

  return hands;
}

function tick() {
  const now = performance.now();
  const dt = Math.min((now - lastFrame) / 1000, 0.1);
  lastFrame = now;
  fpsSmoothed = fpsSmoothed * 0.9 + (1 / dt) * 0.1;

  // run detection if we have a fresh video frame
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const t0 = performance.now();
    const results = landmarker.detectForVideo(video, now);
    lastDetectMs = performance.now() - t0;
    const smoothedHands = processHands(results, now);
    drawHands(smoothedHands);
  }

  // smooth state toward target (landmarks already filtered; this is just visual easing)
  const lerp = (a, b, k) => a + (b - a) * Math.min(k * dt, 1);
  state.openness   = lerp(state.openness,   target.openness,   11);
  state.scale      = lerp(state.scale,      target.scale,       8);
  state.turbulence = lerp(state.turbulence, target.turbulence,  8);
  state.fingers    = lerp(state.fingers,    target.fingers,    18);
  // mode：弹簧阻尼 (K=55, D=14, ζ≈0.94) — 略微欠阻尼，有弹性过冲
  const modeErr = target.mode - state.mode;
  state.modeVel += (modeErr * 55.0 - state.modeVel * 14.0) * dt;
  state.mode = THREE.MathUtils.clamp(state.mode + state.modeVel * dt, -0.25, 5.25);
  state.yaw = lerp(state.yaw, target.yaw, 10);
  state.pitch = lerp(state.pitch, target.pitch, 10);

  // roll: take shortest angle delta to avoid 2π wraparound jumps
  let dRoll = target.roll - state.roll;
  while (dRoll > Math.PI) dRoll -= Math.PI * 2;
  while (dRoll < -Math.PI) dRoll += Math.PI * 2;
  state.roll += dRoll * Math.min(10 * dt, 1);

  // baseline drift so the sphere always feels alive
  idleSpin += dt * 0.08;

  // Decay swipe-momentum spin velocity (smooth slowdown ≈ 0.7s half-life),
  // then integrate into persistent rotation accumulators.
  const spinDecay = Math.exp(-dt * 1.0);
  state.spinVelY *= spinDecay;
  state.spinVelX *= spinDecay;
  if (Math.abs(state.spinVelY) < 0.02) state.spinVelY = 0;
  if (Math.abs(state.spinVelX) < 0.02) state.spinVelX = 0;
  state.yawAccum += state.spinVelY * dt;
  state.pitchAccum += state.spinVelX * dt;

  // Final rotation = pose target + accumulated spin + idle drift
  particles.rotation.y = state.yaw + state.yawAccum + idleSpin;
  particles.rotation.x = state.pitch + state.pitchAccum;
  particles.rotation.z = state.roll;
  innerGlow.rotation.copy(particles.rotation);

  // 星场：极缓慢漂移 + 逐帧闪烁计时
  stars.rotation.y += dt * 0.0025;
  stars.rotation.x += dt * 0.0008;
  starMat.uniforms.uTime.value += dt;

  // 天空球：自转 + shader 内部星云流动
  skySphere.rotation.y += dt * 0.014;
  skySphere.material.uniforms.uTime.value += dt;

  // 轨道弧线：自转 + 亮度随时间起伏（三条弧相位错开，避免同步感）
  const tSec = now / 1000;
  for (const arc of orbitalArcs) {
    arc.mesh.rotation.y += dt * arc.speed;
    arc.mesh.material.opacity = arc.baseOp * (0.60 + 0.40 * Math.sin(tSec * 0.35 + arc.phase));
  }

  // HUD 网格：时间驱动波纹 + 随整体 scale 稍微下移
  hudGridMat.uniforms.uTime.value += dt;
  hudGridMesh.position.y = -2.2 - (state.scale - 1) * 0.35;

  // 能量合成：轨道姿态 + 旋转动量 + 湍流 + 张合 + 手部速度 + 加速度爆发
  const orbitMag  = Math.hypot(state.yaw, state.pitch) / Math.PI;
  const spinMag   = Math.min(1, (Math.abs(state.spinVelY) + Math.abs(state.spinVelX)) / 6);
  const velEnergy = THREE.MathUtils.clamp(handTracking.speed * 2.2, 0, 1);
  // 加速度峰值（快速起/停）→ 短暂的粒子爆发感；提高系数让响应更明显
  const accelBurst = THREE.MathUtils.clamp(handTracking.accel * 0.12, 0, 1);
  state.energy = THREE.MathUtils.clamp(
    orbitMag   * 0.18 +
    spinMag    * 0.26 +
    state.turbulence * 0.20 +
    state.openness   * 0.14 +
    velEnergy  * 0.20 +
    accelBurst * 0.28,
    0, 1
  );

  // push uniforms
  sphereMat.uniforms.uTime.value += dt;
  sphereMat.uniforms.uOpenness.value = state.openness;
  sphereMat.uniforms.uScale.value = state.scale;
  sphereMat.uniforms.uMode.value = state.mode;
  sphereMat.uniforms.uModeVel.value = state.modeVel;
  // 过渡期叠加湍流：modeVel 越大粒子越活跃
  const transBoost = Math.min(Math.abs(state.modeVel) * 0.055, 0.35);
  sphereMat.uniforms.uTurbulence.value = Math.min(state.turbulence + transBoost, 1.0);
  sphereMat.uniforms.uEnergy.value = state.energy;
  innerGlow.material.uniforms.uTime.value += dt;
  innerGlow.material.uniforms.uEnergy.value = state.energy;
  innerGlow.scale.setScalar(state.scale * (0.9 + state.openness * 0.4));

  // bloom strength reacts to energy, kept moderate so high activity doesn't blow out
  bloom.strength = 0.32 + state.energy * 0.18;

  composer.render();
  updateUi();
  requestAnimationFrame(tick);
}

// ========================================================================
// UI
// ========================================================================
let uiTickCounter = 0;
let lastModeName = "";
let lockFlash = null; // { label: string, until: number } — 切换定格时短暂显示的提示

function updateUi() {
  uiTickCounter++;
  if (uiTickCounter % 6 !== 0) return; // 10Hz UI updates

  const now = performance.now();
  let label;
  if (lockFlash && now < lockFlash.until) {
    label = lockFlash.label;           // 短暂闪提示: LOCK: ON / LOCK: OFF
  } else if (handTracking.locked) {
    label = 'LOCK: ON';               // 定格中：持续显示
  } else {
    label = (GESTURE_FX[handTracking.gesture] ?? GESTURE_FX.NONE).label;
  }
  if (label !== lastModeName) {
    ui.modeName.textContent = label;
    lastModeName = label;
  }
  // 定格模式：标签切换为高亮青蓝样式
  ui.modeName.classList.toggle('locked', handTracking.locked);
}

// ========================================================================
// BOOT
// ========================================================================
async function boot() {
  startBtn.disabled = true;
  startBtn.textContent = "▶ LOADING…";
  try {
    await initCamera();
    await initLandmarker();
    setStatus("CORE ONLINE", "online");
    startGate.classList.add("hidden");
    requestAnimationFrame(tick);
  } catch (err) {
    console.error(err);
    setStatus(`ERROR: ${err.message || err}`, "error");
    startBtn.disabled = false;
    startBtn.textContent = "▶ RETRY";
  }
}

startBtn.addEventListener("click", boot);

// idle pre-animation: a passive low-energy particle render until tick() takes over
(function preview() {
  sphereMat.uniforms.uOpenness.value = 0.12;
  sphereMat.uniforms.uScale.value = 0.95;
  sphereMat.uniforms.uMode.value = 1;
  sphereMat.uniforms.uTurbulence.value = 0.06;
  let t = 0;
  function loop() {
    if (landmarker) return; // tick() has taken over
    t += 0.016;
    sphereMat.uniforms.uTime.value = t;
    particles.rotation.y = t * 0.2;
    innerGlow.rotation.y = t * 0.2;
    composer.render();
    requestAnimationFrame(loop);
  }
  loop();
})();
