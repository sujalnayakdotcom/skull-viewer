import * as THREE from './lib/three.module.min.js';
import { startTracking } from './tracking.js';

const $ = (id) => document.getElementById(id);
const V3 = THREE.Vector3, Q = THREE.Quaternion;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* ---------- Anatomy space ----------
   The volumes are 1 mm grids: x to the subject's left, y to the back, z up.
   Model space puts the head centre at 0 with x left, y up, z to the front. */
const DIM = [162, 212, 216], CENTRE = [81, 105, 112];
const EYES = new V3(-0.7, -14.8, 60);           // midpoint between the eyeballs, model mm
const LO = [-76, -108, -103], HI = [76, 98, 99]; // box around the skull, model mm
const AXES = [
  { name: 'Coronal', n: new V3(0, 0, 1), i: 2 },
  { name: 'Sagittal', n: new V3(1, 0, 0), i: 0 },
  { name: 'Axial', n: new V3(0, 1, 0), i: 1 },
];
const MODES = ['X-ray', 'Regions', 'MRI', 'Tissue'];
const NO_CUT = 400;

const state = {
  place: 'free',            // 'head' | 'held' | 'free'
  mode: 0, axis: 0,
  cut: 0,                   // slider, 0..1
  plane: 'box',             // 'box' (slider or pinched face) | 'palm'
  n: new V3(0, 0, 1), d: NO_CUT,
  frame: null, framing: null,
  pos: new V3(), quat: new Q(), scale: 0.0068,
  camera: false, face: null, hands: [],
  held: null, spin: true, lastPalm: 0, homeSince: 0, wasAway: false,
};
export { state };

/* ---------- Renderer ---------- */
const gl = $('gl'), hud = $('hud'), ctx = hud.getContext('2d'), video = $('video');
const renderer = new THREE.WebGLRenderer({ canvas: gl, alpha: true, antialias: false, premultipliedAlpha: true });
renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // shaders write display colours themselves
renderer.autoClear = false;
const FOV = 28, CAM_Z = 1 / Math.tan((FOV / 2) * Math.PI / 180); // z = 0 plane is 2 units tall
const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 30);
camera.position.z = CAM_Z;
const scene = new THREE.Scene(), model = new THREE.Group();
scene.add(model);

const planeUniform = { value: new THREE.Vector4(0, 0, 1, NO_CUT) };
const PREMULT = {
  transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide,
  blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
};

const skullMat = new THREE.ShaderMaterial({
  ...PREMULT,
  uniforms: { plane: planeUniform, ghost: { value: 0 }, gain: { value: 1 } },
  vertexShader: `
    attribute float kind; varying vec3 vN, vV, vP; varying float vK;
    void main(){ vP=position; vK=kind; vec4 m=modelViewMatrix*vec4(position,1.); vV=-m.xyz; vN=normalMatrix*normal; gl_Position=projectionMatrix*m; }`,
  fragmentShader: `
    uniform vec4 plane; uniform float ghost, gain; varying vec3 vN, vV, vP; varying float vK;
    void main(){
      float side=dot(vP,plane.xyz)-plane.w;
      if(ghost<.5 ? side>0. : side<=0.) discard;
      float f=1.-abs(dot(normalize(vN),normalize(vV)));
      if(ghost>.5){ float g=pow(f,5.)*.10; gl_FragColor=vec4(vec3(.55,.75,1.)*g,g*.3); return; }
      float tooth=step(1.5,vK);
      float rim=pow(f,2.4);
      vec3 c=mix(vec3(.74,.75,.94),vec3(.96,.96,1.),rim);
      float a=.055+.50*rim+tooth*(.10+.20*f);
      float glow=1.+tooth*.45; a*=gain;
      gl_FragColor=vec4(c*a*glow, a*.62);
    }`,
});
const ghostMat = skullMat.clone();
ghostMat.uniforms = { plane: planeUniform, ghost: { value: 1 }, gain: { value: 1 } };

const tex = { a: { value: null }, b: { value: null }, l: { value: null } };
const PALETTE = [];
const pal = (id, hex) => { const c = new THREE.Color(); c.setStyle(hex, THREE.LinearSRGBColorSpace); PALETTE[id] = new V3(c.r, c.g, c.b); };
for (let i = 0; i < 32; i++) pal(i, '#241c22');
Object.entries({ 2: '#ecdcb8', 3: '#ecdcb8', 4: '#ecdcb8', 5: '#ffffff', 6: '#dff3ff', 7: '#f6d04a', 9: '#1b2a4a',
  10: '#ff9d1e', 11: '#e85fd0', 12: '#ef2b2d', 13: '#3f7bff', 14: '#b9e33c', 15: '#ffe23d', 16: '#19b89a', 17: '#fff1cf',
  18: '#e9e4ff', 19: '#c9b6ff', 20: '#24d6e8', 21: '#7cf08a', 22: '#38c95a', 23: '#ff7ab8', 24: '#9a6bff', 25: '#123c8f', 26: '#ff5e3a',
}).forEach(([k, v]) => pal(+k, v));

const capMat = new THREE.ShaderMaterial({
  ...PREMULT, glslVersion: THREE.GLSL3,
  uniforms: { A: tex.a, B: tex.b, L: tex.l, mode: { value: 0 }, pal: { value: PALETTE }, fade: { value: 1 } },
  vertexShader: `
    out vec3 vP; uniform mat4 toModel;
    void main(){ vP=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
  fragmentShader: `
    precision highp float; precision highp sampler3D; precision highp usampler3D;
    in vec3 vP; out vec4 o;
    uniform sampler3D A,B; uniform usampler3D L; uniform int mode; uniform vec3 pal[32]; uniform float fade;
    const vec3 S=vec3(${DIM.map((v) => v + '.').join(',')});
    vec3 vox(vec3 p){ return vec3(p.x+${CENTRE[0]}., ${CENTRE[1]}.-p.z, p.y+${CENTRE[2]}.); }
    // Smooth region colours: weigh the eight nearest labels and blend only across a thin edge.
    vec3 region(vec3 v, out float eye){
      vec3 q=v-.5, f=fract(q); ivec3 b=ivec3(floor(q)); float w[32]; for(int i=0;i<32;i++) w[i]=0.;
      for(int i=0;i<8;i++){ ivec3 c=ivec3(i&1,(i>>1)&1,i>>2); vec3 k=mix(1.-f,f,vec3(c));
        uint l=texelFetch(L,clamp(b+c,ivec3(0),ivec3(S)-1),0).r; w[l&31u]+=k.x*k.y*k.z; }
      float t=0.; vec3 col=vec3(0.); for(int i=0;i<32;i++){ float k=w[i]*w[i]*w[i]*w[i]; col+=pal[i]*k; t+=k; }
      eye=w[6]; return col/max(t,1e-5);
    }
    void main(){
      vec3 v=vox(vP), u=v/S; if(any(lessThan(u,vec3(.004)))||any(greaterThan(u,vec3(.996)))) discard;
      vec4 a=(texture(A,u)-.502)*8.;            // signed distances in mm: bone, white matter, brain, skin
      vec4 t=texture(B,u);
      float px=max(fwidth(vP.x)+fwidth(vP.y)+fwidth(vP.z),.25)*.7;
      float bone=smoothstep(-px,px,a.r), wm=smoothstep(-px,px,a.g), brain=smoothstep(-px,px,a.b), skin=smoothstep(-px,px,a.a);
      float boneEdge=exp(-abs(a.r)*2.2), eye; vec3 reg=region(v,eye); eye=smoothstep(.4,.6,eye);
      float lum=dot(t.rgb,vec3(.4,.4,.2)); vec3 c=vec3(0.); float al=0.;
      if(mode==0){
        c=vec3(.10,.13,.19)*(.4+2.*lum); al=.42*skin*smoothstep(-6.,0.,a.r+3.)+.12*skin;
        vec3 br=vec3(.13,.14,.17)+vec3(.92,.94,1.)*(smoothstep(-1.6,1.2,a.g)*.95+.35*smoothstep(.35,.8,t.a));
        br*=mix(.35,1.,smoothstep(-.2,1.6,a.b)); c=mix(c,br,brain); al=mix(al,.97,brain);
        vec3 bo=vec3(.30,.24,.14)*(.5+lum)+vec3(1.,.86,.58)*boneEdge; c=mix(c,bo,bone); al=mix(al,.95,bone);
        float halo=(1.-bone)*exp(-max(-a.r,0.)*1.4)*.5; c+=vec3(1.,.8,.5)*halo; al=max(al,halo);
        c=mix(c,vec3(.93,.96,1.),eye); al=mix(al,.95,eye);
      } else if(mode==1){
        c=reg*(.80+.35*lum); al=.30*skin; float in_=max(max(brain,bone),eye); al=mix(al,1.,in_);
        c*=1.-.65*exp(-abs(a.r)*3.)*(1.-brain)*.8; c*=1.-.35*exp(-abs(a.g)*2.5)*brain;
      } else if(mode==2){
        float g=mix(.17+.16*t.a,.90+.16*(t.a-.6),smoothstep(-.7,.7,a.g)); g*=smoothstep(-.6,1.4,a.b); c=vec3(g); al=brain;
        c=mix(c,vec3(.93,.81,.62)*(.72+.45*lum),bone); al=max(al,bone); c=mix(c,vec3(.05),boneEdge*.75*(1.-smoothstep(.2,1.2,a.r)));
        al=max(al,.85*exp(-max(-a.r,0.)*2.)); c=mix(c,vec3(.78),eye); al=max(al,eye); al=max(al,.10*skin);
      } else {
        vec3 k=pow(t.rgb,vec3(.95))*vec3(1.08,.95,.88);
        vec3 fresh=mix(vec3(.72,.38,.31),vec3(.97,.78,.64),smoothstep(-1.2,1.4,a.g))*(.42+.75*lum);
        k=mix(k,fresh,brain*.6); k=mix(k,vec3(.93,.78,.64)*(.5+.65*lum),bone*.5); k*=1.-.35*boneEdge*(1.-brain);
        c=k; al=skin;
      }
      al*=fade; if(al<.004) discard; o=vec4(c*al,al);
    }`,
});
delete capMat.uniforms.toModel;
const cap = new THREE.Mesh(new THREE.PlaneGeometry(380, 380), capMat);
cap.matrixAutoUpdate = false;

/* The cap quad is rebuilt in model space for each plane, so its position is the sample point. */
const capPos = cap.geometry.attributes.position;
function placeCap() {
  const { n, d } = state, u = new V3(), w = new V3();
  u.set(Math.abs(n.y) > 0.9 ? 1 : 0, Math.abs(n.y) > 0.9 ? 0 : 1, 0).cross(n).normalize(); w.copy(n).cross(u);
  [[-1, 1], [1, 1], [-1, -1], [1, -1]].forEach(([a, b], i) => {
    const p = n.clone().multiplyScalar(d).addScaledVector(u, a * 190).addScaledVector(w, b * 190); capPos.setXYZ(i, p.x, p.y, p.z);
  });
  capPos.needsUpdate = true;
}
cap.frustumCulled = false;
cap.matrix.identity();
model.add(cap);

/* ---------- Glow: scene to texture, blur a small copy, add it back ---------- */
const rtOpts = { depthBuffer: false, type: THREE.UnsignedByteType };
const rt = [new THREE.WebGLRenderTarget(4, 4, { ...rtOpts, samples: 4 }), new THREE.WebGLRenderTarget(4, 4, rtOpts), new THREE.WebGLRenderTarget(4, 4, rtOpts)];
const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), quadScene = new THREE.Scene();
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); quad.frustumCulled = false; quadScene.add(quad);
const QV = 'varying vec2 u; void main(){ u=uv; gl_Position=vec4(position.xy,0.,1.); }';
const blurMat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, blending: THREE.NoBlending, uniforms: { t: { value: null }, s: { value: new THREE.Vector2() } }, vertexShader: QV,
  fragmentShader: `uniform sampler2D t; uniform vec2 s; varying vec2 u;
    void main(){ vec4 c=texture2D(t,u)*.204; c+=(texture2D(t,u+s*1.41)+texture2D(t,u-s*1.41))*.304; c+=(texture2D(t,u+s*3.3)+texture2D(t,u-s*3.3))*.094; gl_FragColor=c; }` });
const mixMat = new THREE.ShaderMaterial({ ...PREMULT, uniforms: { t: { value: null }, g: { value: null }, k: { value: 0.6 } }, vertexShader: QV,
  fragmentShader: `uniform sampler2D t,g; uniform float k; varying vec2 u;
    void main(){ vec4 c=texture2D(t,u); vec3 b=texture2D(g,u).rgb; b=b*b*k; gl_FragColor=vec4(c.rgb+b*vec3(.86,.9,1.), clamp(c.a+dot(b,vec3(.12)),0.,1.)); }` });
function pass(mat, target) { quad.material = mat; renderer.setRenderTarget(target); renderer.render(quadScene, quadCam); }

let W = 0, H = 0, quality = 1;
function resize() {
  W = innerWidth; H = innerHeight;
  const r = Math.min(devicePixelRatio || 1, 1.75) * quality;
  renderer.setPixelRatio(r); renderer.setSize(W, H, false);
  const h = Math.min(devicePixelRatio || 1, 2); hud.width = W * h; hud.height = H * h; ctx.setTransform(h, 0, 0, h, 0, 0);
  camera.aspect = W / H; camera.updateProjectionMatrix();
  rt[0].setSize(W * r | 0, H * r | 0); for (const t of [rt[1], rt[2]]) t.setSize(Math.max(8, W * r / 5 | 0), Math.max(8, H * r / 5 | 0));
}
addEventListener('resize', resize);

/* ---------- Loading ---------- */
let loaded = 0; const TOTAL = 10.3e6;
async function bytes(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; loaded += value.length;
    $('load').style.transform = `scaleX(${Math.min(1, loaded / TOTAL)})`; }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
}
async function atlas(url, type) {
  const bmp = await createImageBitmap(new Blob([await bytes(url)], { type }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(bmp, 0, 0);
  return x.getImageData(0, 0, c.width, c.height);
}
const COLS = 15;
function eachVoxel(img, fn) {
  const [X, Y, Z] = DIM, d = img.data, w = img.width; let o = 0;
  for (let z = 0; z < Z; z++) { const ox = (z % COLS) * X, oy = (z / COLS | 0) * Y;
    for (let y = 0; y < Y; y++) { let i = ((oy + y) * w + ox) * 4; for (let x = 0; x < X; x++, i += 4, o++) fn(o, d, i); } }
}
function tex3(data, format, filter, internal) {
  const t = new THREE.Data3DTexture(data, ...DIM); t.format = format; t.type = THREE.UnsignedByteType; if (internal) t.internalFormat = internal;
  t.minFilter = t.magFilter = filter; t.unpackAlignment = 1; t.needsUpdate = true; return t;
}
let points = [];
async function load() {
  const [mesh, shape, extra, tissue, pts] = await Promise.all([bytes('data/skull.json'), atlas('data/shape.png', 'image/png'), atlas('data/extra.png', 'image/png'), atlas('data/tissue.webp', 'image/webp'), bytes('data/labels.json')]);
  const n = DIM[0] * DIM[1] * DIM[2], a = new Uint8Array(n * 4), b = new Uint8Array(n * 4), l = new Uint8Array(n);
  eachVoxel(shape, (o, d, i) => { a[o * 4] = d[i]; a[o * 4 + 1] = d[i + 1]; a[o * 4 + 2] = d[i + 2]; });
  eachVoxel(extra, (o, d, i) => { l[o] = d[i]; b[o * 4 + 3] = d[i + 1]; a[o * 4 + 3] = d[i + 2]; });
  eachVoxel(tissue, (o, d, i) => { b[o * 4] = d[i]; b[o * 4 + 1] = d[i + 1]; b[o * 4 + 2] = d[i + 2]; });
  tex.a.value = tex3(a, THREE.RGBAFormat, THREE.LinearFilter); tex.b.value = tex3(b, THREE.RGBAFormat, THREE.LinearFilter);
  tex.l.value = tex3(l, THREE.RedIntegerFormat, THREE.NearestFilter, 'R8UI');

  const m = JSON.parse(new TextDecoder().decode(mesh)), q = m.positions, nv = q.length / 3, k = m.unit;
  const idx = new Uint32Array(m.indexSteps.length), kind = new Uint8Array(nv), p = new Float32Array(nv * 3);
  for (let i = 0, at = 0; i < idx.length; i++) idx[i] = at += m.indexSteps[i];
  for (let i = 0; i < m.toothRanges.length; i += 2) kind.fill(2, m.toothRanges[i], m.toothRanges[i + 1]);
  for (let i = 0; i < nv; i++) { p[i * 3] = q[i * 3] * k - CENTRE[0]; p[i * 3 + 1] = q[i * 3 + 2] * k - CENTRE[2]; p[i * 3 + 2] = CENTRE[1] - q[i * 3 + 1] * k; }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('kind', new THREE.BufferAttribute(new Float32Array(kind), 1));
  g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals();
  const skull = new THREE.Mesh(g, skullMat), ghost = new THREE.Mesh(g, ghostMat); skull.renderOrder = 1; ghost.renderOrder = 3; ghost.name = 'ghost';
  skull.frustumCulled = ghost.frustumCulled = false; model.add(skull, ghost);
  points = JSON.parse(new TextDecoder().decode(pts)).map((s) => ({ ...s, pts: s.pts.map(([x, y, z]) => new V3(x - CENTRE[0], z - CENTRE[2], CENTRE[1] - y)) }));
}

/* ---------- Controls shared by mouse, touch and hands ---------- */
const slider = $('slider'), knob = $('knob');
function setCut(v) { state.cut = clamp(v, 0, 1); state.plane = 'box'; slider.setAttribute('aria-valuenow', Math.round(state.cut * 100)); }
function sliderAt(y) { const r = $('track').getBoundingClientRect(); setCut(1 - (y - r.top) / r.height); }
function nextMode() { state.mode = (state.mode + 1) % MODES.length; syncUI(); }
function nextAxis() { state.axis = (state.axis + 1) % 3; state.plane = 'box'; syncUI(); }
function home() {
  setCut(0); state.frame = null; state.held = null; state.plane = 'box'; state.axis = 0; state.wasAway = false;
  state.place = state.camera ? 'head' : 'free'; if (!state.camera) { state.quat.identity(); state.pos.set(W < 700 ? -0.14 * W / H * 1.2 : 0, W < 700 ? 0.12 : 0, 0); state.scale = freeScale(); state.spin = true; }
  syncUI();
}
const freeScale = () => 0.0068 * Math.min(1, (W / H) * (W < 700 ? 1.02 : 1.25));
function syncUI() {
  document.body.dataset.mode = state.mode; $('modeName').textContent = MODES[state.mode]; $('axisName').textContent = AXES[state.axis].name;
  $('mode').setAttribute('aria-label', `Slice look: ${MODES[state.mode]}. Change`); $('axis').setAttribute('aria-label', `Cut direction: ${AXES[state.axis].name}. Change`);
}
$('mode').onclick = nextMode; $('axis').onclick = nextAxis; $('close').onclick = home;
slider.addEventListener('pointerdown', (e) => { slider.setPointerCapture(e.pointerId); state.spin = false; sliderAt(e.clientY); });
slider.addEventListener('pointermove', (e) => { if (slider.hasPointerCapture(e.pointerId)) sliderAt(e.clientY); });
slider.addEventListener('keydown', (e) => { const s = { ArrowUp: 0.02, ArrowRight: 0.02, ArrowDown: -0.02, ArrowLeft: -0.02, PageUp: 0.1, PageDown: -0.1 }[e.key]; if (s) { e.preventDefault(); setCut(state.cut + s); } });
const touches = new Map(); let spread = 0;
hud.addEventListener('pointerdown', (e) => { hud.setPointerCapture(e.pointerId); touches.set(e.pointerId, [e.clientX, e.clientY]); state.spin = false; spread = 0; });
hud.addEventListener('pointermove', (e) => {
  const t = touches.get(e.pointerId); if (!t) return; const dx = e.clientX - t[0], dy = e.clientY - t[1]; touches.set(e.pointerId, [e.clientX, e.clientY]);
  if (state.place === 'head') { if (Math.hypot(dx, dy) > 2) { state.place = 'free'; state.wasAway = false; } else return; }
  if (touches.size === 1) state.quat.premultiply(new Q().setFromEuler(new THREE.Euler(dy * 0.008, dx * 0.008, 0))).normalize();
  else { const [a, b] = [...touches.values()], s = Math.hypot(a[0] - b[0], a[1] - b[1]); if (spread) zoom(s / spread); spread = s; }
});
for (const ev of ['pointerup', 'pointercancel']) hud.addEventListener(ev, (e) => { touches.delete(e.pointerId); spread = 0; });
const zoom = (k) => { state.scale = clamp(state.scale * k, 0.002, 0.024); };
hud.addEventListener('wheel', (e) => { e.preventDefault(); state.spin = false; if (state.place !== 'head') zoom(Math.exp(-e.deltaY * 0.0012)); }, { passive: false });

/* ---------- Screen and video mapping ---------- */
function cover() { const w = state.srcW || 1280, h = state.srcH || 720, s = Math.max(W / w, H / h); return { s, w: w * s, h: h * s, x: (W - w * s) / 2, y: (H - h * s) / 2 }; }
const toScreen = (x, y) => { const c = cover(); return [c.x + (1 - x) * c.w, c.y + y * c.h]; };
const toWorld = (x, y, out = new V3()) => out.set((x / W * 2 - 1) * (W / H), 1 - y / H * 2, 0);
const project = (p) => { const v = p.clone().applyMatrix4(model.matrixWorld).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H]; };

/* ---------- Face: MediaPipe gives a head pose in cm for a 63 degree camera ---------- */
const MM_TO_CM = 0.119, TAN = Math.tan(31.5 * Math.PI / 180), EYE_CM = new V3(0, 2.6, 2.3);
let headPos = new V3(), headQuat = new Q(), headScale = 0.004, headSeen = 0;
export function onFace(matrix, now) {
  if (!matrix) return;
  const m = new THREE.Matrix4().fromArray(matrix), p = new V3(), q = new Q(), s = new V3(); m.decompose(p, q, s);
  const centre = EYES.clone().multiplyScalar(-MM_TO_CM).add(EYE_CM).applyQuaternion(q).add(p), z = Math.max(5, -centre.z), c = cover();
  const nx = 0.5 + centre.x / z / (2 * TAN * (c.w / c.h)), ny = 0.5 - centre.y / z / (2 * TAN);
  const tp = toWorld(...toScreen(nx, ny)), tq = new Q(q.x, -q.y, -q.z, q.w), ts = MM_TO_CM / z / (2 * TAN) * (c.h / H) * 2;
  if (now - headSeen > 600) { headPos.copy(tp); headQuat.copy(tq); headScale = ts; }
  const k = clamp(tp.distanceTo(headPos) * 14, 0.3, 0.9); headPos.lerp(tp, k); headScale += (ts - headScale) * k * 0.6;
  headQuat.slerp(tq, clamp(headQuat.angleTo(tq) * 5, 0.25, 0.9)); headSeen = now;
}

/* ---------- Hands ---------- */
const hands = []; let nextId = 1;
export function onHands(res, now) {
  const seen = res.landmarks.map((lm, i) => {
    const w = res.worldLandmarks[i], s = lm.map((p) => toScreen(p.x, p.y)), at = (j) => new V3(-w[j].x, -w[j].y, -w[j].z);
    const palm = [0, 5, 9, 13, 17].reduce((a, j) => [a[0] + s[j][0] / 5, a[1] + s[j][1] / 5], [0, 0]);
    const up = at(9).sub(at(0)).normalize(), side = at(5).sub(at(17)); side.addScaledVector(up, -side.dot(up)).normalize();
    const nrm = side.clone().cross(up), q = new Q().setFromRotationMatrix(new THREE.Matrix4().makeBasis(side, up, nrm));
    const len = at(0).distanceTo(at(9)) || 0.08, gap = at(4).distanceTo(at(8)) / len;
    const reach = (t, k) => at(t).distanceTo(at(0)) > at(k).distanceTo(at(0)) * 1.12;
    const c = cover(), px = (a, b) => Math.hypot(lm[a].x - lm[b].x, (lm[a].y - lm[b].y) * c.h / c.w) * c.w;
    return { s, palm, q, nrm, gap, open: [[8, 6], [12, 10], [16, 14], [20, 18]].filter(([t, k]) => reach(t, k)).length, size: Math.max(px(0, 9), px(5, 17) * 1.35, px(0, 5)) };
  });
  const free = new Set(seen);
  for (const h of hands) { // follow each hand from frame to frame by distance
    let best = null, bd = H * 0.35; for (const s of free) { const d = Math.hypot(s.palm[0] - h.palm[0], s.palm[1] - h.palm[1]); if (d < bd) { bd = d; best = s; } }
    if (best) { free.delete(best); merge(h, best, now); }
  }
  for (const s of free) { const h = { id: nextId++, born: now, pinch: false, ...s, q: s.q.clone(), smooth: s.size, tip: mid(s) }; h.seen = now; hands.push(h); }
  for (let i = hands.length - 1; i >= 0; i--) if (now - hands[i].seen > 700) { release(hands[i]); hands.splice(i, 1); }
}
const mid = (s) => [(s.s[4][0] + s.s[8][0]) / 2, (s.s[4][1] + s.s[8][1]) / 2];
function merge(h, s, now) {
  const m = Math.hypot(s.palm[0] - h.palm[0], s.palm[1] - h.palm[1]), k = clamp(m / 24, 0.35, 0.95), t = mid(s);
  h.palm = h.palm.map((v, i) => v + (s.palm[i] - v) * k); h.tip = h.tip.map((v, i) => v + (t[i] - v) * Math.max(k, 0.55));
  h.q.slerp(s.q, 0.45); h.nrm = new V3(0, 0, 1).applyQuaternion(h.q); h.smooth += (s.size - h.smooth) * 0.25; h.s = s.s; h.gap = s.gap; h.open = s.open; h.seen = now;
  const was = h.pinch; h.pinch = was ? s.gap < (h.drag ? 0.72 : 0.55) : s.gap < 0.34 && s.open < 4; // an open hand seen edge-on can look like a pinch
  if (h.pinch && !was) press(h, now); if (!h.pinch && was) release(h);
}
const over = (el, [x, y], pad) => { const r = el.getBoundingClientRect(); return r.width && x > r.left - pad && x < r.right + pad && y > r.top - pad && y < r.bottom + pad; };
function press(h, now) {
  h.drag = null; h.from = [...h.tip]; h.pressed = now;
  for (const b of [$('close'), $('mode'), $('axis')]) if (over(b, h.tip, 14)) { b.click(); b.classList.add('hit'); setTimeout(() => b.classList.remove('hit'), 220); h.drag = 'button'; return; }
  if (over(slider, h.tip, 26)) { h.drag = 'slider'; return; }
  const c = project(new V3()), r = 105 * state.scale * H / 2, near = Math.hypot(h.tip[0] - c[0], h.tip[1] - c[1]) / r;
  if (state.held && state.held.id !== h.id) { // second hand takes hold of the nearest face of the box
    if (near < 2.1) { h.drag = 'face'; h.face = pickFace(h.tip); state.axis = h.face.axis; h.start = h.face.value; state.plane = 'box'; syncUI(); }
    return;
  }
  if (state.held) return;
  if (state.place === 'free' && near > 1.0 && near < 2.1) { h.drag = 'face'; h.face = pickFace(h.tip); state.axis = h.face.axis; h.start = h.face.value; state.plane = 'box'; syncUI(); return; }
  if (near < (state.place === 'head' ? 1.9 : 1.35) && (state.place !== 'head' || now - headSeen < 900)) h.drag = 'grab'; else h.drag = 'frame';
}
function release(h) {
  if (h.drag === 'frame' && state.framing) { const f = state.framing; if (Math.abs(f[2] - f[0]) > 70 && Math.abs(f[3] - f[1]) > 70) { state.frame = f; if (!state.cut) setCut(0.001); } state.framing = null; }
  h.drag = null;
}
function pickFace(tip) {
  let best = null; const a = state.d < NO_CUT ? state.d : null;
  AXES.forEach((ax, axis) => { const v = axis === state.axis && a !== null ? a : HI[ax.i], p = project(ax.n.clone().multiplyScalar(v)), d = Math.hypot(p[0] - tip[0], p[1] - tip[1]) * (axis === state.axis ? 0.8 : 1);
    if (!best || d < best.dist) best = { axis, dist: d, value: v }; });
  return best;
}
function cutForDepth(axis, v) { const i = AXES[axis].i; return (HI[i] + 2 - v) / (HI[i] - LO[i] + 4); }

function take(h, now, away) { // from here the skull stays in this hand, pinched or open
  state.held = { id: h.id, q0: h.q.clone().invert(), s0: state.quat.clone(), scale: state.scale, size: h.smooth, off: state.pos.clone().sub(toWorld(...h.palm)), away, last: now, grow: 1, settle: now + 600, shape: h.pinch };
}
const nearness = (h) => { const c = project(new V3()); return Math.hypot(h.palm[0] - c[0], h.palm[1] - c[1]) / (105 * state.scale * H / 2); };

/* ---------- One step of behaviour ---------- */
const palmN = new V3(); let palmD = NO_CUT, shown = NO_CUT;
export function update(now, dt) {
  const inHead = state.place === 'head';
  // two pinches away from the skull drag out the frame
  const f = hands.filter((h) => h.pinch && (h.drag === 'frame' || h.drag === 'grab'));
  if (inHead && f.length === 2) { const [a, b] = f; a.drag = b.drag = 'frame'; state.framing = [Math.min(a.tip[0], b.tip[0]), Math.min(a.tip[1], b.tip[1]), Math.max(a.tip[0], b.tip[0]), Math.max(a.tip[1], b.tip[1])]; }
  for (const h of hands) {
    if (h.drag === 'slider') sliderAt(h.tip[1]);
    if (h.drag === 'grab' && !state.held && !(f.length > 1)) {
      if (Math.hypot(h.tip[0] - h.from[0], h.tip[1] - h.from[1]) > H * 0.02 || now - h.pressed > 450) {
        take(h, now, false);
        state.place = 'held'; state.frame = null; setCut(0);
      }
    }
    if (h.drag === 'face') {
      const n = AXES[h.face.axis].n, o = project(new V3()), e = project(n.clone().multiplyScalar(100)); let dx = e[0] - o[0], dy = e[1] - o[1]; const min = 40 * state.scale * H / 2;
      let l = Math.hypot(dx, dy); if (l < min) { dx = dx < 0 ? -min : min; dy *= 0.3; l = Math.hypot(dx, dy); } // face points at the viewer: drag sideways
      const mm = ((h.tip[0] - h.from[0]) * dx + (h.tip[1] - h.from[1]) * dy) / (l * l) * 100; setCut(cutForDepth(h.face.axis, h.start + mm));
    }
  }
  const held = state.held, H1 = held && hands.find((h) => h.id === held.id);
  if (held && H1) {
    held.last = now;
    // opening the fingers swings the measured palm, so start the turn again from the settled hand
    if (H1.pinch !== held.shape) { held.shape = H1.pinch; held.settle = now + 600; }
    if (now < held.settle) { held.q0.copy(H1.q).invert(); held.s0.copy(state.quat); if (!held.away) held.size = H1.smooth; }
    if (held.away) held.grow += (1.5 - held.grow) * 0.04;
    const s = held.scale * held.grow * clamp((H1.smooth / held.size) ** 1.25, 0.5, 3.2), k = s / held.scale;
    const off = held.off.clone(), max = 95 * held.scale; if (off.length() > max) off.setLength(max); held.off.lerp(off, 0.06);
    const p = toWorld(...H1.palm).addScaledVector(held.off, k); state.pos.lerp(p, 0.5); state.scale += (s - state.scale) * 0.2;
    state.quat.slerp(H1.q.clone().multiply(held.q0).multiply(held.s0), 0.3);
    const dist = state.pos.distanceTo(headPos) / (100 * headScale);
    if (dist > 0.95) held.away = true;
    if (held.away && dist < 0.6 && now - headSeen < 900) { state.homeSince ||= now; if (now - state.homeSince > 350) { home(); H1.drag = null; } } else state.homeSince = 0;
  } else if (held && now - held.last > 900) { state.held = null; state.place = 'free'; state.spin = false; state.dropped = now; }
  // tracking can lose a hand behind the skull for a moment: give the skull back when it reappears
  if (state.place === 'free' && !state.held && now - (state.dropped || -1e9) < 3000) { const h = hands.find((h) => !h.pinch && h.open >= 3 && nearness(h) < 0.9); if (h) { take(h, now, true); state.held.scale /= 1.5; state.held.grow = 1.5; state.place = 'held'; } }
  if (inHead && now - headSeen < 900) { state.pos.copy(headPos); state.quat.copy(headQuat); state.scale = headScale; }
  if (state.place === 'free' && state.spin) state.quat.premultiply(new Q().setFromAxisAngle(new V3(0, 1, 0), dt * spinRate(now))).normalize();
  model.position.copy(state.pos); model.quaternion.copy(state.quat); model.scale.setScalar(state.scale); model.visible = !inHead || now - headSeen < 900; model.updateMatrixWorld(true);

  // the other hand, held open, is the cutting plane
  const afloat = !held && state.place === 'free' && state.camera;
  const blade = (held || afloat) && hands.find((h) => (held ? h.id !== held.id : nearness(h) > 1.1) && !h.pinch && !h.drag && h.open >= 3 && now - h.born > 200);
  const inv = state.quat.clone().invert();
  if (blade) {
    const n = blade.nrm.clone(); // a flat hand has two sides: keep the one facing the viewer, without flipping when edge-on
    if (state.plane === 'palm' && Math.abs(n.z) < 0.25 ? n.dot(palmN) < 0 : n.z < 0) n.negate(); n.z = Math.max(n.z, 0.45); n.normalize();
    if (state.plane !== 'palm') { palmN.copy(n); state.plane = 'palm'; state.cut = 0; shown = 115; }
    palmN.lerp(n, 0.25).normalize(); palmD = 100 * Math.tanh(palmN.dot(toWorld(...blade.palm).sub(state.pos)) / state.scale / 140); // soft limit keeps the cut within the head
    state.lastPalm = now; state.palmAt = blade.palm;
  } else if (state.plane === 'palm' && now - state.lastPalm > 600) state.plane = 'box';
  if (state.plane === 'palm') { state.n.copy(palmN).applyQuaternion(inv); shown += (palmD - shown) * 0.22; state.d = shown; }
  else { const ax = AXES[state.axis]; state.n.copy(ax.n); state.d = state.cut > 0.004 ? HI[ax.i] + 2 - state.cut * (HI[ax.i] - LO[ax.i] + 4) : NO_CUT; }
  planeUniform.value.set(state.n.x, state.n.y, state.n.z, state.d);
  const cutting = state.d < NO_CUT; cap.visible = cutting && !!tex.a.value; const g = model.getObjectByName('ghost'); if (g) g.visible = cutting;
  if (cutting) { placeCap(); const eye = new V3(0, 0, CAM_Z).sub(state.pos).applyQuaternion(inv).divideScalar(state.scale); cap.renderOrder = eye.dot(state.n) > state.d ? 2 : 0; }
  capMat.uniforms.mode.value = state.mode; mixMat.uniforms.k.value = cutting ? [0.6, 0.16, 0.3, 0.08][state.mode] : 0.6; skullMat.uniforms.gain.value = clamp(0.35 + state.scale * 95, 0.55, 1); knob.style.bottom = $('fill').style.height = state.cut * 100 + '%';
  document.body.classList.toggle('noslider', state.plane === 'palm');
}

/* ---------- Overlay drawing ---------- */
const FONT = '"IBM Plex Mono", ui-monospace, monospace';
function line(pts, a, w = 1, close) { ctx.strokeStyle = `rgba(255,255,255,${a})`; ctx.lineWidth = w; ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); if (close) ctx.closePath(); ctx.stroke(); }
const labelMemo = new Map();
function drawHud(now) {
  ctx.clearRect(0, 0, W, H); if (!model.visible) { labelMemo.clear(); drawHands(); return; }
  const f = state.framing || state.frame;
  if (f) {
    const [a, b, c, d] = f; line([[0, b], [W, b]], 0.13); line([[0, d], [W, d]], 0.13); line([[a, 0], [a, H]], 0.13); line([[c, 0], [c, H]], 0.13); line([[a, b], [c, b], [c, d], [a, d]], 0.5, 1, true);
    for (const [x, y] of [[a, b], [c, b], [c, d], [a, d]]) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.4; ctx.strokeRect(x - 5, y - 5, 10, 10); }
    ctx.fillStyle = 'rgba(255,255,255,.8)'; ctx.font = `11px ${FONT}`; ctx.textAlign = 'left'; ctx.fillText(`${Math.round(c - a)} × ${Math.round(d - b)}`, a + 10, d + 18);
  }
  const boxed = state.held || (state.place === 'free' && started);
  if (boxed && state.plane === 'box') {
    const P = (x, y, z) => project(new V3(x, y, z)), [x0, y0, z0] = LO, [x1, y1, z1] = HI, c = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
    line(c.map(([x, z]) => P(x, y0, z)), 0.34, 1, true); line(c.map(([x, z]) => P(x, y1, z)), 0.22, 1, true); for (const [x, z] of c) line([P(x, y0, z), P(x, y1, z)], 0.24);
    for (let i = 1; i < 10; i++) { const x = x0 + (x1 - x0) * i / 10, z = z0 + (z1 - z0) * i / 10; line([P(x, y0, z0), P(x, y0, z1)], 0.09); line([P(x0, y0, z), P(x1, y0, z)], 0.09); }
    if (state.d < NO_CUT) { const v = state.d, r = state.axis === 0 ? [[x0, y0, v], [x1, y0, v], [x1, y1, v], [x0, y1, v]] : state.axis === 1 ? [[v, y0, z0], [v, y0, z1], [v, y1, z1], [v, y1, z0]] : [[x0, v, z0], [x1, v, z0], [x1, v, z1], [x0, v, z1]];
      const hot = hands.some((h) => h.drag === 'face' || h.drag === 'slider'); line(r.map((p) => P(...p)), hot ? 0.95 : 0.5, hot ? 2.2 : 1.2, true); }
  }
  if (state.plane === 'palm' && state.palmAt) {
    const n = palmN, u = new V3(0, 1, 0).cross(n).normalize(), w = n.clone().cross(u), o = toWorld(...state.palmAt).add(state.pos).multiplyScalar(0.5); o.addScaledVector(n, (state.pos.clone().addScaledVector(n, state.d * state.scale).sub(o)).dot(n));
    const half = Math.max(130 * state.scale, toWorld(...state.palmAt).distanceTo(state.pos) * 0.75), S = (a, b) => { const v = o.clone().addScaledVector(u, a * half).addScaledVector(w, b * half).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H]; };
    for (let i = -8; i <= 8; i++) { const e = Math.abs(i) === 8 ? 0.4 : 0.11; line([S(i / 8, -1), S(i / 8, 1)], e); line([S(-1, i / 8), S(1, i / 8)], e); }
  }
  drawLabels(now); drawHands();
}
const rightLimitOf = () => !started ? W - 40 : $('panel').getBoundingClientRect().left - 8;
function drawLabels() {
  if (state.d >= NO_CUT || (!started && !(wideLanding() && W >= 1200))) { labelMemo.clear(); return; }
  const inv = state.quat.clone().invert(), eye = new V3(0, 0, CAM_Z).sub(state.pos).applyQuaternion(inv).divideScalar(state.scale); if (eye.dot(state.n) < state.d) { labelMemo.clear(); return; }
  const found = [];
  for (const s of points) {
    if (s.modes && !s.modes.includes(state.mode)) continue;
    const near = s.pts.filter((p) => Math.abs(p.dot(state.n) - state.d) < 3), k = near.length; if (k < 2) continue;
    // most parts come in pairs: point at one of them, not at the gap between
    const old = labelMemo.get(s.id), left = near.filter((p) => p.x > 0), right = near.filter((p) => p.x <= 0), side = old ? (old.x > 0 ? left : right) : left.length > right.length ? left : right, set = side.length ? side : near;
    const sum = new V3(); for (const p of set) sum.add(p); sum.divideScalar(set.length); let best = null, bd = 1e9;
    for (const p of set) { const d = p.distanceTo(old && old.distanceTo(sum) < 25 ? old : sum); if (d < bd) { bd = d; best = p; } }
    found.push({ s, p: best, w: k / s.pts.length + (old ? 0.12 : 0) + (s.boost || 0) });
  }
  found.sort((a, b) => b.w - a.w); const max = W < 700 ? 4 : 6, pick = found.slice(0, max); labelMemo.clear();
  const c = project(new V3()), r = 100 * state.scale * H / 2, items = pick.map((f) => { labelMemo.set(f.s.id, f.p); return { ...f, at: project(f.p) }; });
  items.sort((a, b) => a.at[0] - b.at[0]); const half = Math.ceil(items.length / 2);
  if (W < 700) { // phone: list the names under the skull, clear of the controls
    const y0 = Math.min(c[1] + r * 1.55, H - 150), cw = (rightLimitOf() - 12) / 2;
    items.forEach((it, i) => {
      const x = 12 + (i % 2) * cw, y = y0 + (i >> 1) * 36; line([it.at, [x + 3, y - 11]], 0.4); ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(...it.at, 2.2, 0, 7); ctx.fill();
      ctx.textAlign = 'left'; ctx.shadowColor = '#000'; ctx.shadowBlur = 5; ctx.font = `600 11px ${FONT}`; ctx.fillText(it.s.name, x, y); ctx.font = `11px ${FONT}`; ctx.fillStyle = 'rgba(255,255,255,.78)'; ctx.fillText(it.s.note, x, y + 13); ctx.shadowBlur = 0;
    });
    return;
  }
  const wide = 128, rightLimit = rightLimitOf();
  [items.slice(0, half), items.slice(half)].forEach((col, side) => {
    col.sort((a, b) => a.at[1] - b.at[1]); let y = -1e9; const x = side ? Math.min(c[0] + r * 1.12, rightLimit - wide) : Math.max(c[0] - r * 1.12, wide + 8);
    for (const it of col) {
      y = Math.max(it.at[1], y + 32); const dir = side ? 1 : -1; line([it.at, [x - dir * 14, y], [x, y]], 0.65); ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(...it.at, 2.2, 0, 7); ctx.fill();
      ctx.textAlign = side ? 'left' : 'right'; ctx.shadowColor = 'rgba(0,0,0,.9)'; ctx.shadowBlur = 5; ctx.font = `600 12px ${FONT}`; ctx.fillText(it.s.name, x + dir * 5, y + 3); ctx.font = `11px ${FONT}`; ctx.fillStyle = 'rgba(255,255,255,.78)'; ctx.fillText(it.s.note, x + dir * 5, y + 16); ctx.shadowBlur = 0;
    }
  });
}
function drawHands() {
  for (const h of hands) { const a = h.s[4], b = h.s[8]; if (!h.pinch) line([a, b], 0.25); for (const p of h.pinch ? [h.tip] : [a, b]) { ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.fillStyle = h.pinch ? '#fff' : 'rgba(255,255,255,.12)'; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(...p, h.pinch ? 6 : 4, 0, 7); ctx.fill(); ctx.stroke(); } }
}
let hintText = '';
function hint(now) {
  let t = '';
  if (started && !state.camera) t = 'Drag to turn, scroll or pinch to zoom, use the slider to cut';
  else if (started) {
    if (state.place === 'head') t = now - headSeen > 1500 ? 'Look at the camera so your face is in view' : state.frame || state.cut > 0.01 ? 'Pinch the slider and move it, or pinch by your temple and pull the skull off' : 'Pinch with both hands and pull apart to frame your head';
    else if (state.plane === 'palm') t = 'Tilt and move your open hand to steer the cut';
    else if (state.place === 'held') t = 'Open your other hand to cut, or pinch a side of the box. Bring the skull back to your head to put it on';
    else t = 'Pinch the skull to pick it up again, or reset to put it back on';
  }
  if (t !== hintText) { hintText = t; $('hint').textContent = t; }
}

export function render(now, dt) {
  update(now, dt);
  renderer.setRenderTarget(rt[0]); renderer.setClearColor(0, 0); renderer.clear(); renderer.render(scene, camera);
  const w = rt[1].width, h = rt[1].height; blurMat.uniforms.t.value = rt[0].texture; blurMat.uniforms.s.value.set(1.6 / w, 0); pass(blurMat, rt[1]); blurMat.uniforms.t.value = rt[1].texture; blurMat.uniforms.s.value.set(0, 1.6 / h); pass(blurMat, rt[2]);
  blurMat.uniforms.t.value = rt[2].texture; blurMat.uniforms.s.value.set(3.2 / w, 0); pass(blurMat, rt[1]); blurMat.uniforms.t.value = rt[1].texture; blurMat.uniforms.s.value.set(0, 3.2 / h); pass(blurMat, rt[2]);
  mixMat.uniforms.t.value = rt[0].texture; mixMat.uniforms.g.value = rt[2].texture; renderer.setRenderTarget(null); renderer.clear(); pass(mixMat, null);
  drawHud(now); hint(now);
}

/* ---------- Start ---------- */
let started = false, last = 0, slow = 0, tracker = null; export const app = { manual: false, project, get hands() { return hands; }, head: () => ({ headPos, headQuat, headScale, headSeen }) };
function loop(t) {
  if (!app.manual) { const dt = Math.min(100, t - last); last = t; if (started && dt > 45) slow++; else slow = Math.max(0, slow - 0.5); if (slow > 60 && quality > 0.5) { quality -= 0.17; slow = 0; resize(); } tracker?.tick(t); if (!started) preview(dt); render(t, dt); }
  requestAnimationFrame(loop);
}
/* Landing page: the look buttons cut the skull open before the viewer starts */
const calm = matchMedia('(prefers-reduced-motion: reduce)'), looks = [...document.querySelectorAll('#looks button')];
const wideLanding = () => W > 760 && W / H > 1.15;
let cutTo = 0;
// whole skull: a full slow turn. Cut open: sway, so the cut face stays in view
const spinRate = (now) => started ? 0.00035 : calm.matches ? 0 : state.cut > 0.004 ? Math.cos(now * 0.0005) * 0.00009 : 0.00035;
function preview(dt) { if (state.cut !== cutTo) setCut(calm.matches || Math.abs(cutTo - state.cut) < 0.002 ? cutTo : state.cut + (cutTo - state.cut) * (1 - Math.exp(-dt * 0.005))); }
function pickLook(i) {
  if (i) { state.mode = i; if (!cutTo) state.quat.setFromEuler(new THREE.Euler(0.1, -0.5, 0)); }
  else state.mode = 0;
  cutTo = i ? 0.46 : 0; state.axis = 0; state.spin = true; looks.forEach((b, k) => b.setAttribute('aria-pressed', k === i)); syncUI();
}
looks.forEach((b, i) => { b.onclick = () => pickLook(i); });
function begin() { started = true; $('status').textContent = ''; document.body.classList.add('on'); home(); }
app.begin = begin; app.useSource = (w, h) => { state.srcW = w; state.srcH = h; state.camera = true; };
$('explore').onclick = () => { begin(); setCut(0.42); state.quat.setFromEuler(new THREE.Euler(0.12, 0.62, 0)); state.spin = false; };
$('camera').onclick = async () => {
  const b = $('camera'), say = (t) => { $('status').textContent = t; }; b.disabled = true;
  try {
    say('Waiting for the camera. Allow it if your browser asks.');
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error('none'), { name: 'NotAllowedError' });
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
    video.srcObject = stream; await video.play(); state.srcW = video.videoWidth; state.srcH = video.videoHeight;
    video.onresize = () => { state.srcW = video.videoWidth; state.srcH = video.videoHeight; };
    say('Loading hand and face tracking, about 25 MB the first time.');
    tracker = await startTracking(video, onFace, onHands); state.camera = true; document.body.classList.add('live'); say(''); begin();
  } catch (e) {
    console.error(e); video.srcObject?.getTracks().forEach((t) => t.stop()); video.srcObject = null; b.disabled = false;
    say(e.name === 'NotAllowedError' ? 'Camera access is blocked. Allow it in your browser’s site settings, or open this page in Chrome or Edge, then try again.' : e.name === 'NotFoundError' ? 'No camera was found on this device.' : 'Tracking did not start: ' + (e.message || e) + '. Try again, or explore without the camera.');
  }
};
$('stop').onclick = () => { video.srcObject?.getTracks().forEach((t) => t.stop()); video.srcObject = null; tracker?.close(); tracker = null; hands.length = 0; state.camera = false; document.body.classList.remove('live', 'on'); started = false; $('camera').disabled = false; home(); pickLook(0); pose(); state.quat.setFromEuler(new THREE.Euler(0.08, 0.5, 0)); };
addEventListener('keydown', (e) => { if (!started || e.target === slider) return; if (e.key === 'm') nextMode(); if (e.key === 'a') nextAxis(); if (e.key === 'Escape') home(); });
const pose = () => {
  if (started) return; const r = W / H;
  if (wideLanding()) { state.scale = Math.min(0.0062, r * 0.0047); state.pos.set(r * 0.42, 0.13, 0); }
  else { state.scale = Math.min(0.0046, r * 0.0078); state.pos.set(0, 0.5, 0); }
};
addEventListener('resize', pose); resize(); syncUI(); pose(); state.quat.setFromEuler(new THREE.Euler(0.08, 0.5, 0)); requestAnimationFrame(loop);
app.ready = load().then(() => { document.body.classList.add('ready'); $('camera').disabled = $('explore').disabled = false; looks.forEach((b) => { b.disabled = false; }); $('status').textContent = ''; }, (e) => { console.error(e); $('status').textContent = 'The anatomy data did not load. Reload the page to try again.'; throw e; });
window.__skull = { app, state, onFace, onHands, render, setCut, THREE };
