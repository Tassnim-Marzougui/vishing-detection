from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from vishing_detection.pipeline.features import load_segment
from vishing_detection.pipeline.train import load_data

SR = 16000

def stats(out, name, values):
    v = np.asarray(values).ravel()
    v = v[np.isfinite(v)]
    out[name + '_mean'] = float(v.mean()) if v.size else 0.0
    out[name + '_std'] = float(v.std()) if v.size else 0.0

def extract(y):
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 2048:
        y = np.pad(y, (0, 2048-len(y)))
    out = {}
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    for order, prefix in [(1, 'delta'), (2, 'delta2')]:
        delta = librosa.feature.delta(mfcc, order=order, mode='nearest')
        for i in range(20):
            stats(out, f'{prefix}_mfcc_{i+1}', delta[i])
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=SR)
    rms = librosa.feature.rms(y=y)[0]
    n = min(len(f0), len(rms))
    f0 = f0[:n][np.isfinite(f0[:n]) & (rms[:n] > 0.01)]
    stats(out, 'pitch', f0)
    out['pitch_min'] = float(f0.min()) if f0.size else 0.0
    out['pitch_max'] = float(f0.max()) if f0.size else 0.0
    stats(out, 'centroid', librosa.feature.spectral_centroid(y=y, sr=SR))
    stats(out, 'bandwidth', librosa.feature.spectral_bandwidth(y=y, sr=SR))
    stats(out, 'rolloff', librosa.feature.spectral_rolloff(y=y, sr=SR))
    stats(out, 'flatness', librosa.feature.spectral_flatness(y=y))
    chroma = librosa.feature.chroma_stft(y=y, sr=SR)
    for i in range(12):
        out[f'chroma_{i+1}_mean'] = float(chroma[i].mean())
    assert len(out) == 104
    return out

def main():
    print('=== DEBUT EXTRACTION ===', flush=True)
    segments = pd.read_csv('data/processed/segments.csv')
    print('Colonnes :', segments.columns.tolist(), flush=True)
    assert list(segments.columns[:3]) == ['segment_id', 'sample_id', 'audio_path']
    segments = segments[segments['split'].isin(['train', 'validation'])].copy()
    d, features = load_data()
    assert len(features) == 44
    base = d[d['split'].isin(['train', 'validation'])][['segment_id'] + list(features)]
    rows = []
    total = len(segments)
    print('Nombre de segments :', total, flush=True)
    for i, (_, row) in enumerate(segments.iterrows(), 1):
        start, end = float(row.iloc[3]), float(row.iloc[4])
        assert 0 <= start < end
        y = load_segment(row['audio_path'], start, end)
        values = extract(y)
        values['segment_id'] = row['segment_id']
        rows.append(values)
        if i == 1 or i % 50 == 0 or i == total:
            print(f'Extraction : {i}/{total} ({100*i/total:.1f} %)', flush=True)
    out = base.merge(pd.DataFrame(rows), on='segment_id', validate='one_to_one')
    assert len(out) == len(base) == total
    assert len(out.columns) == 149
    assert np.isfinite(out.drop(columns='segment_id').to_numpy()).all()
    path = Path('data/features/extended_features.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print('\n=== EXTRACTION TERMINEE ===')
    print('Segments :', len(out))
    print('Nombre de features :', len(out.columns)-1)
    print('Fichier :', path)
    print('Le modele principal reste intact. Test exclu.')

if __name__ == '__main__':
    main()
