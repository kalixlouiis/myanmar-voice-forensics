import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
import torch
from scipy import linalg
from scipy.signal import butter, filtfilt
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_SR = 16000
PROSODY_COLS = ["f0_mean_hz", "f0_std_hz", "jitter_pct", "shimmer_pct", "hnr_mean_db", "hnr_std_db"]


def load_normalized_audio(path, sr=TARGET_SR, max_sec=None):
    y, _ = librosa.load(path, sr=sr, mono=True, duration=max_sec)
    peak = np.max(np.abs(y)) + 1e-8
    return (y / peak * 0.95).astype(np.float32)


def extract_prosody(y, sr=TARGET_SR, fmin=65.0, fmax=320.0):
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]

    pp = call(snd, "To PointProcess (periodic, cc)", fmin, fmax)
    try:
        jitter = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100.0)
    except Exception:
        jitter = np.nan
    try:
        shimmer = float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100.0)
    except Exception:
        shimmer = np.nan

    harm = call(snd, "To Harmonicity (cc)", 0.01, fmin, 0.1, 1.0)
    # Praat uses -200 dB as a sentinel for unvoiced frames
    hnr = harm.values[harm.values > -199.0]

    feats = {
        "f0_mean_hz": float(np.mean(voiced)) if len(voiced) > 2 else np.nan,
        "f0_median_hz": float(np.median(voiced)) if len(voiced) > 2 else np.nan,
        "f0_std_hz": float(np.std(voiced)) if len(voiced) > 2 else np.nan,
        "jitter_pct": jitter,
        "shimmer_pct": shimmer,
        "hnr_mean_db": float(np.mean(hnr)) if len(hnr) > 2 else np.nan,
        "hnr_std_db": float(np.std(hnr)) if len(hnr) > 2 else np.nan,
    }
    return feats, pitch


def estimate_snr(y):
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    if len(rms) < 4:
        return np.nan
    return float(20.0 * np.log10((np.percentile(rms, 90) + 1e-8) / (np.percentile(rms, 10) + 1e-8)))


def extract_sv_embeddings(wavs, extractor, model, device, sr=TARGET_SR):
    embs = []
    with torch.no_grad():
        for y in wavs:
            inp = extractor(y, sampling_rate=sr, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            e = model(**inp).embeddings.squeeze(0).cpu().numpy()
            embs.append(e / (np.linalg.norm(e) + 1e-12))
    return np.vstack(embs)


def extract_ssl_layers(wavs, extractor, model, device, layers=None, sr=TARGET_SR):
    keep = list(range(13)) if layers is None else list(layers)
    out = {l: [] for l in keep}
    with torch.no_grad():
        for y in wavs:
            inp = extractor(y, sampling_rate=sr, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            hs = model(**inp, output_hidden_states=True).hidden_states
            for l in keep:
                out[l].append(hs[l].squeeze(0).mean(dim=0).cpu().numpy())
    return {l: np.vstack(v) for l, v in out.items()}


def compute_act(embs):
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    return float(np.mean(embs @ centroid))


def compute_fsd(real_embs, gen_embs, eps=1e-4):
    # Reduce dimension with PCA so covariance stays well-conditioned for small N
    n_comp = min(15, len(real_embs) - 1, real_embs.shape[1])
    proj = PCA(n_components=n_comp, random_state=42).fit_transform(np.vstack([real_embs, gen_embs]))
    r, g = proj[: len(real_embs)], proj[len(real_embs) :]

    mu1, mu2 = r.mean(axis=0), g.mean(axis=0)
    s1 = np.cov(r, rowvar=False) + eps * np.eye(n_comp)
    s2 = np.cov(g, rowvar=False) + eps * np.eye(n_comp)
    covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2.0 * covmean))


def compute_smmd(real_embs, gen_embs):
    pooled = np.vstack([real_embs, gen_embs])
    sq = cdist(pooled, pooled, "sqeuclidean")
    sigma2 = float(np.median(sq[sq > 0])) + 1e-8

    k_rr = np.exp(-cdist(real_embs, real_embs, "sqeuclidean") / (2.0 * sigma2))
    k_gg = np.exp(-cdist(gen_embs, gen_embs, "sqeuclidean") / (2.0 * sigma2))
    k_rg = np.exp(-cdist(real_embs, gen_embs, "sqeuclidean") / (2.0 * sigma2))

    m, n = len(real_embs), len(gen_embs)
    rr = (np.sum(k_rr) - np.trace(k_rr)) / (m * (m - 1))
    gg = (np.sum(k_gg) - np.trace(k_gg)) / (n * (n - 1))
    return float(max(0.0, rr + gg - 2.0 * np.mean(k_rg)))


def compute_eer(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
    fnr = 1.0 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float(100.0 * (fpr[i] + fnr[i]) / 2.0)


def cv_linear_auc(X, y, splits=5):
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def add_white_noise(y, snr_db, rng):
    sig_pow = np.mean(y ** 2) + 1e-12
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=len(y))
    return np.clip(y + noise, -1.0, 1.0).astype(np.float32)


def apply_phone_channel(y, rng, sr=TARGET_SR, snr_db=15.0):
    b, a = butter(4, [300.0 / (sr / 2.0), 3400.0 / (sr / 2.0)], btype="band")
    y_bp = filtfilt(b, a, y)
    y_bp = y_bp / (np.max(np.abs(y_bp)) + 1e-8) * 0.95
    return add_white_noise(y_bp, snr_db, rng)