/* Hand and face tracking with MediaPipe. Everything runs in this page: no camera frame leaves the device.
   The two models ship as loose files and are put back into the bundle MediaPipe reads (a zip with no compression). */
const MODELS = {
  hand: ['hand_detector.tflite', 'hand_landmarks_detector.tflite'],
  face: ['face_detector.tflite', 'face_landmarks_detector.tflite', 'geometry_pipeline_metadata_landmarks.binarypb', 'face_blendshapes.tflite'],
};
const CRC = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
function crc32(b) { let c = ~0; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return ~c >>> 0; }
export function bundle(files) {
  const parts = [], dir = []; let at = 0; const enc = new TextEncoder();
  for (const { name, data } of files) {
    const n = enc.encode(name), c = crc32(data), head = (sig, extra) => { const v = new DataView(new ArrayBuffer(sig === 0x04034b50 ? 30 : 46)); v.setUint32(0, sig, true); let o = 4; if (extra) { v.setUint16(o, 20, true); o += 2; } v.setUint16(o, 20, true); v.setUint32(o + 10, c, true); v.setUint32(o + 14, data.length, true); v.setUint32(o + 18, data.length, true); v.setUint16(o + 22, n.length, true); if (extra) v.setUint32(42, at, true); return new Uint8Array(v.buffer); };
    dir.push(head(0x02014b50, true), n); const h = head(0x04034b50, false); parts.push(h, n, data); at += h.length + n.length + data.length;
  }
  const size = dir.reduce((s, d) => s + d.length, 0), e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, size, true); e.setUint32(16, at, true);
  const all = [...parts, ...dir, new Uint8Array(e.buffer)], out = new Uint8Array(all.reduce((s, p) => s + p.length, 0)); let o = 0; for (const p of all) { out.set(p, o); o += p.length; } return out;
}
async function model(kind) {
  return bundle(await Promise.all(MODELS[kind].map(async (name) => { const r = await fetch(`models/${name}.bin`); if (!r.ok) throw new Error('A tracking file did not load'); return { name, data: new Uint8Array(await r.arrayBuffer()) }; })));
}
export async function createTrackers(delegate = 'GPU') {
  const base = new URL('./', import.meta.url).href;
  const [{ FaceLandmarker, HandLandmarker, FilesetResolver }, hand, face] = await Promise.all([import('./lib/vision_bundle.mjs'), model('hand'), model('face')]);
  const files = await FilesetResolver.forVisionTasks(base + 'lib/wasm');
  const make = async (d) => [
    await HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetBuffer: hand.slice(), delegate: d }, runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5 }),
    await FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetBuffer: face.slice(), delegate: d }, runningMode: 'VIDEO', numFaces: 1, outputFacialTransformationMatrixes: true }),
  ];
  try { return await make(delegate); } catch (e) { if (delegate === 'CPU') throw e; console.warn('GPU tracking unavailable, using CPU', e); return make('CPU'); }
}
export async function startTracking(video, onFace, onHands) {
  const [hands, faces] = await createTrackers(); let lastTime = -1, n = 0, off = false;
  return {
    tick(now) {
      if (off || video.readyState < 2 || video.currentTime === lastTime) return; lastTime = video.currentTime; n++;
      onHands(hands.detectForVideo(video, now), now);
      if (n % 2) onFace(faces.detectForVideo(video, now).facialTransformationMatrixes?.[0]?.data, now);
    },
    close() { off = true; hands.close(); faces.close(); },
  };
}
