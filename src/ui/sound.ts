// Tiny synthesized sound effects (no audio files → works offline, no licensing).
let ctx: AudioContext | null = null;
let enabled = true;
export function setSoundEnabled(v: boolean) { enabled = v; }

function ac(): AudioContext | null {
  if (!enabled) return null;
  try {
    ctx ??= new AudioContext();
    if (ctx.state === 'suspended') void ctx.resume();
    return ctx;
  } catch { return null; }
}

function tone(freq: number, dur: number, type: OscillatorType = 'sine', gain = 0.08, when = 0) {
  const c = ac(); if (!c) return;
  const t = c.currentTime + when;
  const o = c.createOscillator(); const g = c.createGain();
  o.type = type; o.frequency.setValueAtTime(freq, t);
  g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g).connect(c.destination); o.start(t); o.stop(t + dur);
}

function noise(dur: number, gain = 0.12, when = 0, hp = 1500) {
  const c = ac(); if (!c) return;
  const t = c.currentTime + when;
  const buf = c.createBuffer(1, Math.floor(c.sampleRate * dur), c.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length);
  const src = c.createBufferSource(); src.buffer = buf;
  const f = c.createBiquadFilter(); f.type = 'highpass'; f.frequency.value = hp;
  const g = c.createGain(); g.gain.value = gain;
  src.connect(f).connect(g).connect(c.destination); src.start(t);
}

export const sfx = {
  dice() { for (let i = 0; i < 6; i++) noise(0.05, 0.1, i * 0.09 + Math.random() * 0.03, 1200 + i * 200); tone(180, 0.08, 'triangle', 0.05, 0.6); },
  good() { tone(523, 0.12, 'triangle'); tone(784, 0.18, 'triangle', 0.07, 0.1); },
  bad() { tone(220, 0.25, 'sawtooth', 0.04); tone(165, 0.3, 'sawtooth', 0.04, 0.12); },
  card() { noise(0.12, 0.06, 0, 3000); },
  click() { tone(880, 0.04, 'square', 0.02); },
  win() { [523, 659, 784, 1047].forEach((f, i) => tone(f, 0.35, 'triangle', 0.08, i * 0.14)); },
};
