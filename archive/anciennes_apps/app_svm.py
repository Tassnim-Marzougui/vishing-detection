"""Demo locale : on enregistre sa voix (ou on depose un audio) et le modele dit arnaque ou normal.

Lancer :  python app.py      puis ouvrir http://127.0.0.1:5000
"""
import base64
import html
import json
import math
import os
import tempfile
import webbrowser
from pathlib import Path
from threading import Timer

import joblib
from scipy.special import expit
from extract_extended_features import extract
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from flask import Flask, request

from vishing_detection.pipeline.features import acoustic_features, load_segment

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

MODEL_PATH = Path("models/svm_extended/model.joblib")
META_PATH = Path("models/svm_extended/meta.json")
MANIFEST_PATH = Path("data/metadata/manifests/DS07_manifest.csv")
MIC_NAME = "enregistrement_micro.wav"
HISTORY = []  # derniers tests (en memoire)


def read_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def params():
    p = Path("params.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def class_traits():
    """Moyenne de quelques traits simples dans les donnees d'entrainement, par classe."""
    try:
        seg = pd.read_csv("data/processed/segments.csv")
        seg = seg[seg["split"] == "train"][["segment_id", "label"]]
        ft = pd.read_csv("data/features/handcrafted.csv")
        d = seg.merge(ft, on="segment_id")
        return d.groupby("label")[["silence_ratio", "rms_mean", "zcr_mean"]].mean().to_dict("index")
    except Exception:  # noqa: BLE001
        return {}


MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
META = read_json(META_PATH)
METRICS = {}
BASE = read_json("reports/baselines.json")
SEG = params().get("segmentation", {})
WIN, HOP = SEG.get("window_sec", 10), SEG.get("hop_sec", 5)
MANIFEST = pd.read_csv(MANIFEST_PATH) if MANIFEST_PATH.exists() else None
TRAITS = class_traits()


def feature_stats():
    """Moyenne et ecart-type de chaque mesure sur les segments d'entrainement."""
    try:
        seg = pd.read_csv("data/processed/segments.csv")
        seg = seg[seg["split"] == "train"][["segment_id"]]
        ft = pd.read_csv("data/features/extended_features.csv").merge(seg, on="segment_id")
        cols = META["features"]
        return ft[cols].mean(), ft[cols].std().clip(lower=1e-6)
    except Exception:  # noqa: BLE001
        return None


FSTATS = feature_stats()


def ood_check(rows):
    """Compare la voix aux voix d'entrainement : combien de mesures sortent de la zone connue (|z| > 3)."""
    if FSTATS is None:
        return None
    mean, std = FSTATS
    cur = pd.DataFrame([r["f"] for r in rows])[META["features"]].mean()
    z = ((cur - mean) / std)
    out = z[z.abs() > 3].abs().sort_values(ascending=False)
    return {"n_out": int(len(out)), "n": int(len(z)), "top": [(k, float(v)) for k, v in out.head(5).items()],
            "median_z": float(z.abs().median())}


def windows(dur):
    if dur <= WIN:
        return [(0.0, dur)]
    out = [(float(s), float(s + WIN)) for s in np.arange(0, dur - WIN + 1e-9, HOP)]
    if out[-1][1] < dur - 0.5:
        out.append((dur - WIN, dur))
    return out


def threshold(how):
    return float(META["threshold"])


def analyse(path):
    dur = sf.info(path).duration
    rows, probs = [], []
    for a, b in windows(dur):
        y = load_segment(path, a, b)
        f = {**acoustic_features(y), **extract(y)}
        p = float(expit(MODEL.decision_function(pd.DataFrame([f])[META["features"]])[0]))
        probs.append(p)
        rows.append({"start": a, "end": b, "p": p, "silence": f["silence_ratio"],
                     "rms": f["rms_mean"], "zcr": f["zcr_mean"], "f": f})
    y_all = load_segment(path, 0, dur)
    probs = np.array(probs)
    agg = {"mean": float(probs.mean()), "max": float(probs.max()),
           "topk": float(np.sort(probs)[-3:].mean())}
    return dur, rows, agg, y_all


def esc(x):
    return html.escape(str(x))


# ---------------------------------------------------------------- dessin
def gauge_svg(p, thr, color):
    def pt(v, r):
        a = math.pi * (1 - v)
        return 110 + r * math.cos(a), 110 - r * math.sin(a)

    x0, y0 = pt(0, 90)
    x1, y1 = pt(1, 90)
    xv, yv = pt(max(p, 0.001), 90)
    ta, tb = pt(thr, 74), pt(thr, 106)
    return (f'<svg viewBox="0 0 220 130" class="gauge" role="img" aria-label="Risque {p * 100:.0f} pour cent">'
            f'<path d="M{x0:.1f} {y0:.1f} A90 90 0 0 1 {x1:.1f} {y1:.1f}" class="g-bg" pathLength="100"/>'
            f'<path d="M{x0:.1f} {y0:.1f} A90 90 0 0 1 {xv:.1f} {yv:.1f}" class="g-fg" pathLength="100" '
            f'style="stroke:{color};--len:{p * 100:.1f}"/>'
            f'<line x1="{ta[0]:.1f}" y1="{ta[1]:.1f}" x2="{tb[0]:.1f}" y2="{tb[1]:.1f}" class="g-tick"/>'
            f'<text x="110" y="104" class="g-num" fill="{color}">{p * 100:.0f}%</text>'
            f'<text x="110" y="124" class="g-lab">score de suspicion</text></svg>')


def bars_html(y, dur, rows, thr):
    n = 120
    chunks = np.array_split(np.abs(y), n)
    peak = np.array([c.max() if len(c) else 0 for c in chunks])
    peak = peak / (peak.max() + 1e-9)
    out = ""
    for i, h in enumerate(peak):
        t = (i + 0.5) / n * dur
        cov = [r["p"] for r in rows if r["start"] <= t <= r["end"]] or [rows[-1]["p"]]
        risk = float(np.mean(cov))
        col = "var(--bad)" if risk >= thr else "var(--ok)"
        out += f'<i style="height:{max(h, 0.04) * 100:.0f}%;background:{col}"></i>'
    return (f'<div class="bars">{out}</div><div class="axis"><span>0 s</span><span>{dur / 2:.0f} s</span>'
            f'<span>{dur:.0f} s</span></div>')


def bar(p, thr):
    return (f'<span class="track"><b style="width:{p * 100:.0f}%"></b><i style="left:{thr * 100:.0f}%"></i></span>'
            f'<span class="pc">{p * 100:.0f}%</span>')


# ---------------------------------------------------------------- CSS / JS
CSS = """
:root{--bg:#f3f5fb;--bg2:#e6ebfa;--card:rgba(255,255,255,.85);--fg:#141a2e;--mut:#5a6480;--line:#d9dff0;--acc:#5b4bff;--acc2:#00a7d1;--ok:#12805a;--warn:#b86e00;--bad:#c8283f;--track:#e3e8f6;--shadow:0 10px 30px rgba(40,50,110,.10);color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0a0e1f;--bg2:#141a3a;--card:rgba(24,30,58,.72);--fg:#eef1ff;--mut:#9aa5c8;--line:#2a3361;--acc:#8b7bff;--acc2:#35d0f5;--ok:#3ddc97;--warn:#ffb454;--bad:#ff6b81;--track:#222a52;--shadow:0 10px 40px rgba(0,0,0,.45);color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;color:var(--fg);font:16px/1.55 "Segoe UI",system-ui,sans-serif;min-height:100vh;padding:28px max(16px,4vw) 60px;
background:radial-gradient(900px 500px at 15% -10%,var(--bg2),transparent 60%),radial-gradient(800px 500px at 100% 0,rgba(91,75,255,.18),transparent 60%),var(--bg)}
main{max-width:1020px;margin:0 auto;display:grid;gap:18px}
h1{font-size:clamp(1.8rem,4.5vw,2.8rem);line-height:1.1;margin:10px 0 8px;letter-spacing:-.02em}
h2{font-size:1.1rem;margin:0 0 8px}
a{color:var(--acc)}
.badge{display:inline-block;padding:3px 12px;border-radius:999px;background:linear-gradient(90deg,var(--acc),var(--acc2));color:#fff;font-size:.8rem;font-weight:600}
.mut{color:var(--mut)}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.card{background:var(--card);backdrop-filter:blur(10px);border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:var(--shadow);min-width:0}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}
.big{display:inline-flex;align-items:center;gap:8px;font:inherit;font-weight:600;color:#fff;background:linear-gradient(90deg,var(--acc),var(--acc2));border:0;border-radius:14px;padding:12px 22px;cursor:pointer;box-shadow:0 6px 18px rgba(91,75,255,.35)}
.big.rec{background:linear-gradient(90deg,#ff4d6d,#ff8a5c)}
.big.recording{animation:pulse 1.2s infinite}
.ghost{font:inherit;color:var(--fg);background:transparent;border:1px solid var(--line);border-radius:14px;padding:11px 18px;cursor:pointer}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(255,77,109,.6)}100%{box-shadow:0 0 0 18px rgba(255,77,109,0)}}
#viz{width:100%;height:90px;display:block;border-radius:12px;background:var(--track);margin:10px 0}
.sel{width:100%;font:inherit;color:var(--fg);background:var(--track);border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin:4px 0 6px}
.meter{height:8px;border-radius:4px;background:var(--track);overflow:hidden;margin-bottom:6px}
.meter i{display:block;height:100%;width:0;background:linear-gradient(90deg,#3ddc97,#ffb454,#ff4d6d);transition:width .08s}
.mstatus{min-height:1.5em;font-weight:600;margin-bottom:4px}.mstatus.ok{color:var(--ok)}.mstatus.bad{color:var(--bad)}.mstatus.rec{color:var(--warn)}
.timer{font-variant-numeric:tabular-nums;font-size:1.4rem;font-weight:700;margin-bottom:10px}
.drop{display:grid;place-items:center;text-align:center;min-height:230px;border:2px dashed var(--line);border-radius:16px;cursor:pointer;padding:20px;transition:.2s}
.drop:hover,.drop.over{border-color:var(--acc);background:rgba(91,75,255,.08)}
.drop input{display:none}.drop small{color:var(--mut)}
.busy{position:fixed;inset:0;background:rgba(5,8,20,.75);display:grid;place-content:center;justify-items:center;gap:14px;color:#fff;z-index:9;font-weight:600}
.busy[hidden]{display:none}
.spin{width:54px;height:54px;border-radius:50%;border:5px solid rgba(255,255,255,.2);border-top-color:#fff;animation:sp 1s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
.verdict{display:grid;grid-template-columns:minmax(220px,320px) 1fr;gap:20px;align-items:center;border-left:8px solid var(--c)}
@media (max-width:700px){.verdict{grid-template-columns:1fr}}
.v{font-size:clamp(1.6rem,4vw,2.4rem);font-weight:800;color:var(--c);line-height:1.1}
.gauge{width:100%;max-width:320px}
.g-bg{fill:none;stroke:var(--track);stroke-width:16;stroke-linecap:round}
.g-fg{fill:none;stroke-width:16;stroke-linecap:round;stroke-dasharray:var(--len) 100;animation:grow 1.2s ease-out}
@keyframes grow{from{stroke-dasharray:0 100}}
.g-tick{stroke:var(--warn);stroke-width:3}
.g-num{font-size:34px;font-weight:800;text-anchor:middle}.g-lab{font-size:11px;text-anchor:middle;fill:var(--mut)}
.chip{display:inline-block;padding:3px 12px;border-radius:999px;border:1px solid currentColor;font-weight:600;font-size:.85rem}
.checks{display:grid;gap:8px;margin:10px 0 0;padding:0;list-style:none}
.checks li{display:grid;grid-template-columns:26px 1fr;gap:8px;align-items:start}
.dot{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;color:#fff;font-size:.75rem;font-weight:800;margin-top:2px}
.dot.ok{background:var(--ok)}.dot.warn{background:var(--warn)}.dot.bad{background:var(--bad)}
.bars{display:flex;align-items:center;gap:2px;height:110px}
.bars i{flex:1;border-radius:3px;opacity:.85;min-width:2px}
.axis{display:flex;justify-content:space-between;color:var(--mut);font-size:.8rem;margin-top:4px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:middle}th{color:var(--mut);font-size:.82rem;white-space:nowrap}
.track{display:inline-block;width:130px;height:10px;background:var(--track);border-radius:5px;vertical-align:middle;position:relative;margin-right:8px}
.track b{display:block;height:100%;border-radius:5px;background:linear-gradient(90deg,var(--acc),var(--acc2))}
.track i{position:absolute;top:-4px;bottom:-4px;width:3px;border-radius:2px;background:var(--warn)}
.pc{font-weight:600}
.pill{display:inline-block;padding:1px 10px;border-radius:999px;font-size:.8rem;border:1px solid currentColor;white-space:nowrap}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:12px}
.stat{background:var(--track);border-radius:12px;padding:10px 14px}.stat small{color:var(--mut)}.stat b{display:block;font-size:1.15rem}
audio{width:100%;margin:8px 0}
details summary{cursor:pointer;font-weight:600}
ul{margin:6px 0;padding-left:20px}li{margin:4px 0}
"""

JS = """
const input = document.getElementById('audio'), form = document.getElementById('f'), busy = document.getElementById('busy');
function send(){ busy.hidden = false; form.submit(); }
input.addEventListener('change', () => { if (input.files.length) send(); });
const drop = document.getElementById('drop');
['dragover','dragenter'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add('over'); }));
['dragleave','drop'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', ev => { if (ev.dataTransfer.files.length) { input.files = ev.dataTransfer.files; send(); } });

const recBtn = document.getElementById('recBtn'), done = document.getElementById('recDone'), err = document.getElementById('micErr'),
      timer = document.getElementById('timer'), viz = document.getElementById('viz'), preview = document.getElementById('preview'),
      sel = document.getElementById('micSel'), status = document.getElementById('micStatus'), live = document.getElementById('live');
let rec, chunks = [], stream, ac, analyser, raf, t0, tick, levels = [], wavBlob = null, lastLoud = 0;

function fmt(s){ return Math.floor(s/60) + ':' + String(Math.floor(s%60)).padStart(2,'0'); }

async function listMics(){
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput');
    const keep = sel.value; sel.innerHTML = '';
    devs.forEach((d, i) => { const o = document.createElement('option'); o.value = d.deviceId; o.textContent = d.label || ('Micro ' + (i + 1)); sel.appendChild(o); });
    if (keep) sel.value = keep;
  } catch (e) {}
}
listMics();

function setStatus(text, cls){ status.textContent = text; status.className = 'mstatus ' + (cls || ''); }

function draw(){
  const data = new Float32Array(analyser.fftSize); analyser.getFloatTimeDomainData(data);
  let sum = 0; for (const v of data) sum += v * v; const rms = Math.sqrt(sum / data.length);
  const level = Math.min(1, Math.sqrt(rms) * 2.2);          // amplifie pour que la voix soit bien visible
  levels.push(level);
  const now = Date.now();
  if (rms > 0.01) lastLoud = now;
  if (now - t0 < 1500) setStatus('Enregistrement en cours... parle maintenant', 'rec');
  else if (now - lastLoud < 800) setStatus('Je t\\'entends bien', 'ok');
  else setStatus('Je n\\'entends rien. Parle plus fort, rapproche-toi, ou choisis un autre micro dans la liste.', 'bad');
  live.style.width = (level * 100) + '%';
  const c = viz.getContext('2d'), w = viz.width = viz.clientWidth * 2, h = viz.height = viz.clientHeight * 2;
  c.clearRect(0, 0, w, h);
  c.fillStyle = 'rgba(255,77,109,.35)'; c.fillRect(0, h / 2 - 1, w, 2);
  const n = Math.floor(w / 8), last = levels.slice(-n);
  c.fillStyle = '#ff4d6d';
  last.forEach((l, i) => { const bh = Math.max(6, l * h * 0.95); c.fillRect(w - (last.length - i) * 8, (h - bh) / 2, 5, bh); });
  raf = requestAnimationFrame(draw);
}
function encodeWAV(samples, sr){
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const s = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  s(0,'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); s(8,'WAVE'); s(12,'fmt ');
  v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,1,true); v.setUint32(24,sr,true);
  v.setUint32(28,sr*2,true); v.setUint16(32,2,true); v.setUint16(34,16,true); s(36,'data'); v.setUint32(40,samples.length*2,true);
  for (let i = 0; i < samples.length; i++){ const x = Math.max(-1, Math.min(1, samples[i])); v.setInt16(44 + i*2, x < 0 ? x*0x8000 : x*0x7FFF, true); }
  return new Blob([v], {type:'audio/wav'});
}
function stopRec(){
  if (!rec || rec.state === 'inactive') return;
  rec.stop(); clearInterval(tick); cancelAnimationFrame(raf);
  stream.getTracks().forEach(t => t.stop()); if (ac) ac.close();
  recBtn.classList.remove('recording'); recBtn.textContent = 'Démarrer l\\'enregistrement';
  live.style.width = '0%';
}
recBtn.addEventListener('click', async () => {
  err.textContent = '';
  if (rec && rec.state === 'recording') { stopRec(); return; }
  try {
    const audio = { echoCancellation: false, noiseSuppression: false, autoGainControl: true };
    if (sel.value) audio.deviceId = { exact: sel.value };
    stream = await navigator.mediaDevices.getUserMedia({ audio });
  } catch (e) {
    err.textContent = 'Micro inaccessible (' + (e.name || 'erreur') + '). Clique sur le cadenas à gauche de l\\'adresse et autorise le micro, puis réessaie.';
    return;
  }
  await listMics();
  const cur = stream.getAudioTracks()[0].getSettings().deviceId; if (cur) sel.value = cur;
  chunks = []; levels = []; done.hidden = true; wavBlob = null;
  rec = new MediaRecorder(stream);
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = async () => {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const audio = await ctx.decodeAudioData(await new Blob(chunks).arrayBuffer());
      const ch = audio.getChannelData(0); let peak = 0; for (let i = 0; i < ch.length; i += 50) peak = Math.max(peak, Math.abs(ch[i]));
      wavBlob = encodeWAV(ch, audio.sampleRate);
      preview.src = URL.createObjectURL(wavBlob); done.hidden = false;
      if (peak < 0.02) { setStatus('Enregistrement presque vide : le micro choisi n\\'a rien capté. Change de micro dans la liste et recommence.', 'bad'); }
      else { setStatus('Enregistrement capté (' + audio.duration.toFixed(1) + ' s). Écoute-le puis clique Analyser.', 'ok'); }
      ctx.close();
    } catch (e) { err.textContent = 'Enregistrement illisible, recommence.'; }
  };
  ac = new (window.AudioContext || window.webkitAudioContext)();
  await ac.resume();
  analyser = ac.createAnalyser(); analyser.fftSize = 2048; ac.createMediaStreamSource(stream).connect(analyser);
  rec.start(250); t0 = Date.now(); lastLoud = t0; draw();
  recBtn.classList.add('recording'); recBtn.textContent = 'Arrêter l\\'enregistrement';
  tick = setInterval(() => { const s = (Date.now() - t0) / 1000; timer.textContent = fmt(s); if (s >= 60) stopRec(); }, 200);
});
document.getElementById('sendRec').addEventListener('click', () => {
  const dt = new DataTransfer(); dt.items.add(new File([wavBlob], 'enregistrement_micro.wav', {type:'audio/wav'}));
  input.files = dt.files; send();
});
document.getElementById('again').addEventListener('click', () => { done.hidden = true; timer.textContent = '0:00'; setStatus('', ''); });
"""


def page(body, script=""):
    return (f'<!doctype html><html lang="fr"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>Détection du vishing</title>'
            f'<style>{CSS}</style></head><body><main>{body}</main>'
            f'<script>{script}</script></body></html>')


def history_html():
    if not HISTORY:
        return ""
    rows = "".join(
        f'<tr><td>{esc(h["time"])}</td><td>{esc(h["name"])}</td><td><span class="pill {h["cls"]}">{esc(h["verdict"])}</span></td>'
        f'<td>{h["p"]:.0f}%</td><td>{esc(h["fiab"])}</td></tr>' for h in reversed(HISTORY))
    return (f'<section class="card"><h2>Mes derniers tests</h2><div class="scroll"><table><thead><tr><th>Heure</th><th>Audio</th>'
            f'<th>Verdict</th><th>Risque</th><th>Fiabilité</th></tr></thead><tbody>{rows}</tbody></table></div></section>')


def home(msg=""):
    warn = "" if MODEL else '<p class="bad">Modèle introuvable (models/latest). Lance d\'abord : dvc repro</p>'
    return page(f"""<header><span class="badge">Projet vishing · DS07</span>
<h1>Cet appel est-il une arnaque ?</h1>
<p class="mut">Enregistre ta voix ou dépose un fichier audio. Le modèle l'écoute, te donne son avis et t'explique pourquoi.</p>{warn}{msg}</header>
<form id="f" method="post" action="/" enctype="multipart/form-data">
<section class="two">
<div class="card"><h2>1. Enregistre ta voix</h2>
<p class="mut">Parle 15 à 30 secondes. Les appels du dataset durent entre 12 et 56 secondes.</p>
<label class="mut" for="micSel">Micro utilisé</label>
<select id="micSel" class="sel"></select>
<canvas id="viz"></canvas>
<div class="meter"><i id="live"></i></div>
<div id="micStatus" class="mstatus"></div>
<div class="timer" id="timer">0:00</div>
<button type="button" id="recBtn" class="big rec">Démarrer l'enregistrement</button>
<div id="recDone" hidden><p class="mut">Écoute ton enregistrement, puis lance l'analyse.</p><audio id="preview" controls></audio>
<button type="button" id="sendRec" class="big">Analyser mon enregistrement</button> <button type="button" id="again" class="ghost">Recommencer</button></div>
<p id="micErr" class="bad"></p></div>
<div class="card"><h2>2. Ou dépose un fichier</h2>
<label class="drop" id="drop"><input type="file" name="audio" id="audio" accept="audio/*,.wav,.mp3,.flac,.ogg">
<span><b>Glisse ton audio ici</b><br><small>ou clique pour le choisir (.wav conseillé)</small></span></label></div>
</section></form>
<div class="busy" id="busy" hidden><div class="spin"></div><div>Analyse en cours...</div></div>
{history_html()}
    <section class="card">
    <h2>Modele SVM Linear</h2>
    <p>148 caracteristiques extraites,
    70 selectionnees automatiquement.</p>
    <p>Decision principale : Top3.
    Seuil : 54 %.</p>
    <p>Le score SVM n'est pas une
    probabilite calibree.</p>
    <p>Les seuils Mean et Max sont indicatifs.</p>
    </section>
<section class="card"><h2>À savoir avant de tester</h2><ul>
<li>Le modèle a appris sur des <b>voix de synthèse</b> (une seule voix, en arabe). Une vraie voix, ou une autre langue, le trompe facilement.</li>
<li>Il écoute <b>seulement le son</b> (la voix, les pauses, le volume). Il ne comprend pas les mots.</li>
<li>Sur les appels de test, il a raison environ <b>8 fois sur 10</b> (79,69 %). C'est une démonstration, pas un détecteur fiable.</li></ul></section>""", JS)


# ---------------------------------------------------------------- resultat
def reliability(name, dur, rows, agg, margin, info_row, ood=None):
    checks = []
    if info_row is not None:
        if str(info_row["split"]) == "train":
            checks.append(("bad", "Fichier déjà vu", "Ce fichier a servi à entraîner le modèle : il le connaît par cœur, le résultat ne prouve rien."))
        else:
            checks.append(("ok", "Fichier du dataset, jamais vu", "Ce fichier vient de DS07 mais n'a pas servi à entraîner le modèle. C'est un vrai test."))
    elif ood is not None and ood["n_out"] >= 10:
        checks.append(("bad", "Voix très différente de l'entraînement", f"{ood['n_out']} mesures sur {ood['n']} sortent de la zone que le modèle connaît. Il est perdu : son avis ne vaut presque rien."))
    elif ood is not None and ood["n_out"] >= 3:
        checks.append(("warn", "Voix un peu différente", f"{ood['n_out']} mesures sur {ood['n']} sortent de la zone connue du modèle."))
    elif ood is not None:
        checks.append(("ok", "Voix proche de l'entraînement", "Le son ressemble aux voix sur lesquelles le modèle a appris."))
    else:
        checks.append(("bad", "Voix jamais vue", "Le modèle n'a appris que sur une seule voix de synthèse. Pour une autre voix, son avis est peu fiable."))
    if dur < 8:
        checks.append(("warn", "Audio très court", f"{dur:.0f} s seulement. Les appels d'entraînement durent 12 à 56 s."))
    elif dur > 70:
        checks.append(("warn", "Audio long", f"{dur:.0f} s : plus long que les appels d'entraînement (12 à 56 s)."))
    else:
        checks.append(("ok", "Durée normale", f"{dur:.0f} s, comme les appels d'entraînement."))
    vol = float(np.mean([r["rms"] for r in rows]))
    sil = float(np.mean([r["silence"] for r in rows]))
    if vol < 0.004:
        checks.append(("bad", "Voix trop faible", "Le volume est presque nul. Rapproche-toi du micro."))
    elif sil > 0.6:
        checks.append(("warn", "Beaucoup de silence", f"{sil * 100:.0f} % de pauses : peu de voix à analyser."))
    else:
        checks.append(("ok", "Son correct", "Volume et pauses normaux."))
    if margin < 0.08:
        checks.append(("warn", "Décision serrée", "Le risque est très proche de la ligne rouge. Un petit changement peut renverser l'avis."))
    else:
        checks.append(("ok", "Décision claire", "Le risque est nettement d'un côté de la ligne rouge."))
    votes = {agg[h] >= threshold(h) for h in ("mean", "max", "topk")}
    if len(votes) == 1:
        checks.append(("ok", "Les 3 méthodes sont d'accord", "Moyenne, maximum et top-3 donnent le même avis."))
    else:
        checks.append(("warn", "Les méthodes se contredisent", "Les 3 façons de décider ne donnent pas le même avis."))
    levels = [c[0] for c in checks]
    if "bad" in levels:
        return "Faible", "bad", checks
    if "warn" in levels:
        return "Moyenne", "warn", checks
    return "Bonne", "ok", checks


def traits_html(rows):
    if not TRAITS or 0 not in TRAITS or 1 not in TRAITS:
        return ""
    cur = {"silence_ratio": float(np.mean([r["silence"] for r in rows])),
           "rms_mean": float(np.mean([r["rms"] for r in rows])),
           "zcr_mean": float(np.mean([r["zcr"] for r in rows]))}
    names = {"silence_ratio": ("Pauses", lambda v: f"{v * 100:.0f} %"),
             "rms_mean": ("Volume de la voix", lambda v: f"{v:.3f}"),
             "zcr_mean": ("Voix sifflante (souffle)", lambda v: f"{v:.3f}")}
    cells = ""
    for k, (label, f) in names.items():
        a, b = TRAITS[0][k], TRAITS[1][k]
        if abs(a - b) / (abs(a) + abs(b) + 1e-9) < 0.05:
            close = '<span class="mut">pareil pour les deux types d\'appels</span>'
        else:
            near_scam = abs(cur[k] - b) < abs(cur[k] - a)
            close = (f'<span class="{"bad" if near_scam else "ok"}">ressemble plutôt à une '
                     f'{"arnaque" if near_scam else "appel normal"}</span>')
        cells += (f'<div class="stat"><small>{label}</small><b>{f(cur[k])}</b>'
                  f'<small>appels normaux : {f(a)} · arnaques : {f(b)}</small><br>{close}</div>')
    return (f'<section class="card"><h2>Ce que le modèle regarde</h2><p class="mut">Voici 3 traits simples de ta voix, '
            f'comparés aux appels sur lesquels il a appris. Il sélectionne 70 caractéristiques parmi 148 (des mesures plus fines de la voix).</p>'
            f'<div class="grid">{cells}</div></section>')


def result(name, dur, rows, agg, y, audio_b64):
    thr = threshold("topk")
    p = agg["topk"]
    scam = p >= thr
    margin = abs(p - thr)
    if margin < 0.08:
        verdict, color = ("ARNAQUE POSSIBLE" if scam else "PLUTÔT NORMAL"), "var(--warn)"
        phrase = "Le modèle hésite : le risque est tout près de la ligne rouge."
        cls = "warn"
    elif scam:
        verdict, color = "ARNAQUE PROBABLE", "var(--bad)"
        phrase = "Le modèle pense que cet appel ressemble à une arnaque."
        cls = "bad"
    else:
        verdict, color = "APPEL NORMAL", "var(--ok)"
        phrase = "Le modèle pense que cet appel est normal."
        cls = "ok"

    info_row = None
    info = ""
    if MANIFEST is not None:
        m = MANIFEST[MANIFEST["audio_path"].astype(str).str.replace("\\", "/").str.split("/").str[-1] == name]
        if len(m):
            info_row = m.iloc[0]
            truth = "arnaque" if int(info_row["label"]) == 1 else "appel normal"
            right = (truth == "arnaque") == scam
            info = (f'<section class="card"><h2>Ce fichier vient du dataset DS07</h2><div class="grid">'
                    f'<div class="stat"><small>Vraie réponse</small><b>{truth}</b></div>'
                    f'<div class="stat"><small>Dialecte</small><b>{esc(info_row["language"])}</b></div>'
                    f'<div class="stat"><small>Groupe</small><b>{esc(info_row["split"])}</b></div>'
                    f'<div class="stat"><small>Le modèle a</small><b class="{"ok" if right else "bad"}">'
                    f'{"raison" if right else "tort"}</b></div></div></section>')

    ood = ood_check(rows)
    level, lcls, checks = reliability(name, dur, rows, agg, margin, info_row, ood)
    nsus = sum(1 for r in rows if r["p"] >= thr)
    worst = max(rows, key=lambda r: r["p"])
    show_name = "Ton enregistrement micro" if name == MIC_NAME else name

    reasons = {"Faible": "Retiens surtout l'avis avec prudence.", "Moyenne": "L'avis est à prendre avec prudence.",
               "Bonne": "L'avis est aussi solide que le modèle le permet."}[level]
    problems = [c[1].lower() for c in checks if c[0] != "ok"]
    resume = (f"{phrase} Score de suspicion : {p * 100:.0f} % (ligne rouge à {thr * 100:.0f} %). "
              f"Fiabilité {level.lower()}" + (f", car : {' ; '.join(problems)}." if problems else ".") + f" {reasons}")

    check_li = "".join(
        f'<li><span class="dot {s}">{"✓" if s == "ok" else "!"}</span><div><b>{t}</b><br><span class="mut">{d}</span></div></li>'
        for s, t, d in checks)

    aggs = ""
    for how, label in (("mean", "Moyenne (indicative)"), ("max", "Le morceau le plus suspect"),
                       ("topk", "Top3 (décision principale)")):
        t = threshold(how)
        d = agg[how] >= t
        aggs += (f'<tr><td>{label}</td><td>{bar(agg[how], t)}</td><td>{t * 100:.0f}%</td>'
                 f'<td><span class="pill {"bad" if d else "ok"}">{"arnaque" if d else "normal"}</span></td></tr>')

    seg = ""
    for i, r in enumerate(rows, 1):
        d = r["p"] >= thr
        seg += (f'<tr><td>{i}</td><td>{r["start"]:.0f} s à {r["end"]:.0f} s</td><td>{bar(r["p"], thr)}</td>'
                f'<td><span class="pill {"bad" if d else "ok"}">{"suspect" if d else "normal"}</span></td></tr>')

    d_rule = g(BASE, "appels", "duration_sec", default={})
    rule = ""
    if d_rule.get("threshold") is not None:
        says = (dur - d_rule["threshold"]) * d_rule.get("sign", 1) > 0
        rule = (f'<li>Test très simple (juste la durée) : au-dessus de {d_rule["threshold"]:.0f} s il dit « arnaque ». '
                f'Ici {dur:.0f} s, donc il dirait <b>{"arnaque" if says else "normal"}</b> '
                f'({"comme" if says == scam else "contrairement à"} le modèle).</li>')


    ood_card = ""
    if ood is not None:
        lst = "".join(f"<li><b>{esc(k)}</b> : {v:.0f} fois plus loin que d'habitude</li>" for k, v in ood["top"])
        verdict_ood = ("très différente" if ood["n_out"] >= 10 else "un peu différente" if ood["n_out"] >= 3
                       else "proche")
        ood_card = (f'<section class="card"><h2>Ta voix ressemble-t-elle aux voix du dataset ?</h2>'
                    f'<p>Réponse : <b>{verdict_ood}</b>. {ood["n_out"]} mesures sur {ood["n"]} sont en dehors de ce que le modèle a vu à l\'entraînement.</p>'
                    f'<p class="mut">Quand la voix est trop différente, le modèle ne sait plus quoi faire : il donne presque le même risque '
                    f'pour toutes les voix. C\'est pour ça que tu vois toujours un résultat très proche.</p>'
                    + (f'<p class="mut">Les mesures les plus éloignées :</p><ul>{lst}</ul>' if lst else "") + '</section>')
    player = (f'<audio controls src="data:audio/wav;base64,{audio_b64}"></audio>' if audio_b64 else "")
    HISTORY.append({"time": __import__("datetime").datetime.now().strftime("%H:%M"), "name": show_name,
                    "verdict": verdict.lower(), "cls": cls, "p": p * 100, "fiab": level})
    del HISTORY[:-8]

    return page(f"""<header><p><a href="/">← Tester un autre audio</a></p><span class="badge">Résultat</span>
<h1 style="font-size:1.7rem">{esc(show_name)}</h1></header>
<section class="card verdict" style="--c:{color}"><div>{gauge_svg(p, thr, color)}</div>
<div><div class="v">{verdict}</div><p>{phrase}</p>
<p class="mut">La barre orange sur le cadran est la <b>ligne rouge</b> ({thr * 100:.0f} %). Au-dessus, on dit « arnaque ».</p>
<span class="chip {lcls}">Fiabilité : {level}</span></div></section>
<section class="card"><h2>En résumé</h2><p>{resume}</p>
<h2 style="margin-top:14px">Peut-on lui faire confiance ?</h2><ul class="checks">{check_li}</ul></section>
{info}
<section class="card"><h2>Où est le risque ?</h2>
<p class="mut">Rouge = passage suspect, vert = passage normal. {nsus} morceau(x) suspect(s) sur {len(rows)}.
Le passage le plus suspect est entre {worst["start"]:.0f} s et {worst["end"]:.0f} s ({worst["p"] * 100:.0f} %).</p>
{player}{bars_html(y, dur, rows, thr)}</section>
{ood_card}
{traits_html(rows)}
<section class="card"><h2>Détail par morceau de {WIN} secondes</h2><div class="scroll"><table>
<thead><tr><th>#</th><th>Passage</th><th>Risque (trait orange = ligne rouge)</th><th>Avis</th></tr></thead><tbody>{seg}</tbody></table></div></section>
<section class="card"><h2>3 façons de décider</h2><p class="mut">On peut résumer les morceaux de 3 manières. La première est celle qui compte.</p>
<div class="scroll"><table><thead><tr><th>Méthode</th><th>Risque</th><th>Ligne rouge</th><th>Avis</th></tr></thead><tbody>{aggs}</tbody></table></div>
<ul>{rule}<li>Modèle : {esc(META.get('head', '?'))}{' avec augmentation' if META.get('augmentation') else ''}, {len(META.get('features', []))} mesures du son par morceau.</li></ul></section>
<details class="card"><summary>Les mots simples</summary><ul>
<li><b>Risque</b> : note de 0 à 100 % donnée par le modèle. Plus c'est haut, plus ça ressemble à une arnaque.</li>
<li><b>Ligne rouge (seuil)</b> : au-dessus, on dit « arnaque ». Elle est choisie sur des données de validation, jamais sur le test.</li>
<li><b>Morceau</b> : tranche de {WIN} secondes de l'audio. Le modèle en analyse une toutes les {HOP} secondes.</li>
<li><b>Fiabilité</b> : à quel point on peut croire cet avis, selon la voix, la durée et le son.</li>
<li><b>Voix de synthèse</b> : voix générée par ordinateur. Tout le dataset DS07 est fait comme ça.</li></ul></details>""")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return home()
    f = request.files.get("audio")
    if MODEL is None or f is None or not f.filename:
        return home('<p class="bad">Aucun fichier reçu, ou modèle manquant.</p>')
    fd, tmp = tempfile.mkstemp(suffix=Path(f.filename).suffix or ".wav")
    os.close(fd)
    try:
        f.save(tmp)
        raw = Path(tmp).read_bytes()
        dur, rows, agg, y = analyse(tmp)
    except Exception as e:  # noqa: BLE001
        return home(f'<p class="bad">Lecture impossible ({esc(e)}). Essaie un fichier .wav.</p>')
    finally:
        Path(tmp).unlink(missing_ok=True)
    b64 = base64.b64encode(raw).decode() if len(raw) < 12 * 1024 * 1024 and Path(f.filename).suffix.lower() == ".wav" else ""
    return page_result(f, dur, rows, agg, y, b64)


def page_result(f, dur, rows, agg, y, b64):
    return result(Path(f.filename).name, dur, rows, agg, y, b64)


if __name__ == "__main__":
    Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)