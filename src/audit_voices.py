import argparse
import os
import warnings
import librosa
import librosa.display
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image as PILImage
import soundfile as sf
import torch
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import gaussian_kde, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, WavLMForXVector, WavLMModel

from metrics import (
    PROSODY_COLS,
    TARGET_SR,
    add_white_noise,
    apply_phone_channel,
    compute_act,
    compute_eer,
    compute_fsd,
    compute_smmd,
    cv_linear_auc,
    estimate_snr,
    extract_prosody,
    extract_ssl_layers,
    extract_sv_embeddings,
    load_normalized_audio,
)

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "original":      "#0072B2",
    "ref_clip_0016": "#009E73",
    "ref_clip_0020": "#56B4E9",
    "std_run1":      "#E69F00",
    "std_run2":      "#D55E00",
}

LABELS = {
    "original":      "Real Human",
    "ref_clip_0016": "AI Clone (4.3s Ref)",
    "ref_clip_0020": "AI Clone (6.4s Ref)",
    "std_run1":      "Standard TTS (Run 1)",
    "std_run2":      "Standard TTS (Run 2)",
}

SHORT_LABELS = ["Real\nHuman", "Clone\n(4.3s)", "Clone\n(6.4s)", "Std TTS\n(Run 1)", "Std TTS\n(Run 2)"]
VARIANTS = ["original", "ref_clip_0016", "ref_clip_0020", "std_run1", "std_run2"]


def save_fig(fig, fig_dir, stem):
    fig.savefig(os.path.join(fig_dir, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(os.path.join(fig_dir, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def fig_to_pil(fig):
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return PILImage.fromarray(rgba[:, :, :3].copy())


def save_gif(frames, path, frame_ms=1600, end_pause_ms=3000):
    durations = [frame_ms] * len(frames)
    durations[-1] = end_pause_ms
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


def run_audit(data_dir, meta_file, out_dir, demo_clip="clip_0017.wav", pitch_floor=65.0, pitch_ceiling=320.0):
    fig_dir = os.path.join(out_dir, "figures")
    gif_dir = os.path.join(out_dir, "gifs")
    tbl_dir = os.path.join(out_dir, "tables")
    for d in (fig_dir, gif_dir, tbl_dir):
        os.makedirs(d, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)

    df = pd.read_csv(os.path.join(data_dir, meta_file))
    df["abs_path"] = df["file_path"].apply(lambda p: os.path.join(data_dir, p))
    print(f"Loaded {len(df)} clips ({device})")

    # Acoustic & prosody profiling
    waveforms, pitch_objs, acoustic_rows = [], {}, []
    for _, row in df.iterrows():
        info = sf.info(row["abs_path"])
        y = load_normalized_audio(row["abs_path"])
        waveforms.append(y)

        feats, pitch_obj = extract_prosody(y, fmin=pitch_floor, fmax=pitch_ceiling)
        pitch_objs[row["sample_id"]] = pitch_obj
        feats["native_sr_hz"] = info.samplerate
        feats["measured_dur_sec"] = round(info.duration, 3)
        feats["snr_est_db"] = estimate_snr(y)
        acoustic_rows.append(feats)

    df = pd.concat([df, pd.DataFrame(acoustic_rows)], axis=1)
    for col in PROSODY_COLS:
        df[col] = df.groupby("variant")[col].transform(lambda s: s.fillna(s.median()))

    tbl1 = df.groupby("variant").agg(
        n_clips=("sample_id", "count"),
        native_sr_hz=("native_sr_hz", lambda x: int(x.mode().iloc[0])),
        total_dur_sec=("measured_dur_sec", "sum"),
        mean_dur_sec=("measured_dur_sec", "mean"),
        f0_mean_hz=("f0_mean_hz", "mean"),
        f0_std_hz=("f0_std_hz", "mean"),
        jitter_pct=("jitter_pct", "mean"),
        shimmer_pct=("shimmer_pct", "mean"),
        hnr_mean_db=("hnr_mean_db", "mean"),
    ).reindex(VARIANTS).reset_index()
    tbl1.to_csv(os.path.join(tbl_dir, "table1_acoustic_prosody_profile.csv"), index=False)

    # Embeddings
    sv_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
    sv_embs = extract_sv_embeddings(waveforms, sv_fe, sv_model, device)

    ssl_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    ssl_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()
    layer_embs = extract_ssl_layers(waveforms, ssl_fe, ssl_model, device)

    idx_human = np.where(df["variant"] == "original")[0]
    idx_cloned = np.where(df["group_type"] == "voxcpm2_cloned")[0]
    idx_std = np.where(df["group_type"] == "voxcpm2_standard")[0]

    human_centroid = sv_embs[idx_human].mean(axis=0)
    human_centroid /= np.linalg.norm(human_centroid) + 1e-12

    sims = []
    for i, row in df.iterrows():
        if row["variant"] == "original":
            others = [j for j in idx_human if j != i]
            c_loo = sv_embs[others].mean(axis=0)
            c_loo /= np.linalg.norm(c_loo) + 1e-12
            sims.append(float(np.dot(sv_embs[i], c_loo)))
        else:
            sims.append(float(np.dot(sv_embs[i], human_centroid)))
    df["sim_to_human"] = sims

    # Table 2: Identity & distribution metrics
    ssl_mean_all = np.mean([layer_embs[l] for l in range(1, 13)], axis=0)
    human_scores = df.loc[idx_human, "sim_to_human"].values

    t2_rows = []
    for v in VARIANTS:
        m = (df["variant"] == v).values
        sub_scores = df.loc[m, "sim_to_human"].values
        if v == "original":
            fsd, smmd, eer, auc = 0.0, 0.0, np.nan, np.nan
        else:
            fsd = compute_fsd(ssl_mean_all[idx_human], ssl_mean_all[m])
            smmd = compute_smmd(ssl_mean_all[idx_human], ssl_mean_all[m])
            y_asv = np.concatenate([np.ones(len(human_scores)), np.zeros(len(sub_scores))])
            s_asv = np.concatenate([human_scores, sub_scores])
            eer = compute_eer(y_asv, s_asv)
            auc = float(roc_auc_score(y_asv, s_asv))

        t2_rows.append({
            "variant": v,
            "label": LABELS[v],
            "SIM_mean": float(sub_scores.mean()),
            "SIM_std": float(sub_scores.std()),
            "ACT": compute_act(sv_embs[m]),
            "FSD_WavLM": fsd,
            "SMMD_WavLM": smmd,
            "ASV_EER_pct": eer,
            "ASV_AUC": auc,
        })
    tbl2 = pd.DataFrame(t2_rows)
    tbl2.to_csv(os.path.join(tbl_dir, "table2_identity_and_distribution_metrics.csv"), index=False)

    # Table 3: Layer-wise separability
    t3_rows = []
    for l in range(13):
        Xl = layer_embs[l]
        auc_hc, sd_hc = cv_linear_auc(
            Xl[np.concatenate([idx_human, idx_cloned])],
            np.concatenate([np.zeros(len(idx_human)), np.ones(len(idx_cloned))]),
        )
        auc_hs, sd_hs = cv_linear_auc(
            Xl[np.concatenate([idx_human, idx_std])],
            np.concatenate([np.zeros(len(idx_human)), np.ones(len(idx_std))]),
        )
        auc_cs, sd_cs = cv_linear_auc(
            Xl[np.concatenate([idx_cloned, idx_std])],
            np.concatenate([np.zeros(len(idx_cloned)), np.ones(len(idx_std))]),
        )
        t3_rows.append({
            "layer": l, "auc_human_vs_cloned": auc_hc, "std_hc": sd_hc,
            "auc_human_vs_std": auc_hs, "std_hs": sd_hs,
            "auc_cloned_vs_std": auc_cs, "std_cs": sd_cs,
        })
    tbl3 = pd.DataFrame(t3_rows)
    tbl3.to_csv(os.path.join(tbl_dir, "table3_ssl_layerwise_auc.csv"), index=False)

    # Table 4: Channel & noise stress test
    conditions = [
        ("Clean\n(16 kHz)",          lambda y: y),
        ("Light Noise\n(25 dB)",     lambda y: add_white_noise(y, 25.0, rng)),
        ("Noisy Room\n(15 dB)",      lambda y: add_white_noise(y, 15.0, rng)),
        ("Phone Call\n(300–3400Hz)", lambda y: apply_phone_channel(y, rng, TARGET_SR, 15.0)),
    ]
    sel_hc = np.concatenate([idx_human, idx_cloned])
    y_hc = np.concatenate([np.zeros(len(idx_human)), np.ones(len(idx_cloned))])

    t4_rows = []
    for cname, fn in conditions:
        deg = [fn(w) for w in waveforms]
        low_d = extract_ssl_layers(deg, ssl_fe, ssl_model, device, layers=[1, 2, 3, 4])
        X_low = np.mean([low_d[l] for l in (1, 2, 3, 4)], axis=0)
        auc_ssl, std_ssl = cv_linear_auc(X_low[sel_hc], y_hc)

        X_pros = pd.DataFrame([[extract_prosody(w, fmin=pitch_floor, fmax=pitch_ceiling)[0][c]
                                for c in PROSODY_COLS] for w in deg], columns=PROSODY_COLS)
        X_pros = X_pros.fillna(X_pros.median()).values
        auc_pros, std_pros = cv_linear_auc(X_pros[sel_hc], y_hc)

        sv_deg = extract_sv_embeddings(deg, sv_fe, sv_model, device)
        c_h = sv_deg[idx_human].mean(axis=0)
        c_h /= np.linalg.norm(c_h) + 1e-12
        h_sc = []
        for i in idx_human:
            c_loo = sv_deg[[j for j in idx_human if j != i]].mean(axis=0)
            c_loo /= np.linalg.norm(c_loo) + 1e-12
            h_sc.append(float(np.dot(sv_deg[i], c_loo)))
        c_sc = [float(np.dot(sv_deg[i], c_h)) for i in idx_cloned]
        eer_sv = compute_eer(
            np.concatenate([np.ones(len(h_sc)), np.zeros(len(c_sc))]),
            np.concatenate([h_sc, c_sc]),
        )

        t4_rows.append({
            "condition": cname.replace("\n", " "),
            "short_label": cname,
            "ssl_low_auc": auc_ssl, "ssl_low_std": std_ssl,
            "prosody_auc": auc_pros, "prosody_std": std_pros,
            "asv_spoof_eer_pct": eer_sv,
        })
    tbl4 = pd.DataFrame(t4_rows)
    tbl4.to_csv(os.path.join(tbl_dir, "table4_channel_noise_stress_test.csv"), index=False)

    del sv_model, ssl_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Figure 1: Duration & pitch
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    dur_groups = [df[df["variant"] == v]["measured_dur_sec"].values for v in VARIANTS]
    bp = axes[0].boxplot(dur_groups, patch_artist=True, widths=0.52,
                         medianprops=dict(color="black", linewidth=1.6),
                         flierprops=dict(marker="o", markersize=4, alpha=0.6))
    for box, v in zip(bp["boxes"], VARIANTS):
        box.set_facecolor(PALETTE[v])
        box.set_alpha(0.82)
        box.set_edgecolor("black")
    axes[0].set_title("(a) Speaking Duration Across Matched Sentences", pad=10)
    axes[0].set_ylabel("Clip Duration (seconds)")
    axes[0].set_xticks(range(1, 6))
    axes[0].set_xticklabels(SHORT_LABELS)
    axes[0].grid(True, axis="y", linestyle=":")

    x_f0 = np.linspace(75, 250, 260)
    for v, ls in zip(VARIANTS, ["-", "--", "-.", ":", ":"]):
        kde = gaussian_kde(df[df["variant"] == v]["f0_median_hz"].values, bw_method=0.45)
        axes[1].plot(x_f0, kde(x_f0), linestyle=ls, linewidth=2.4 if v == "original" else 1.7,
                     color=PALETTE[v], label=LABELS[v])
        if v == "original":
            axes[1].fill_between(x_f0, kde(x_f0), alpha=0.14, color=PALETTE[v])
    axes[1].set_title("(b) Pitch ($F_0$) Distribution", pad=10)
    axes[1].set_xlabel("Median Pitch $F_0$ (Hz)")
    axes[1].set_ylabel("Probability Density")
    axes[1].grid(True, linestyle=":")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=5, frameon=False)
    fig.suptitle("Myanmar Speech Dataset Profile: Duration & Pitch Alignment", fontsize=12.5, fontweight="bold", y=1.12)
    plt.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig1_acoustic_pitch_profile")

    # Figure 2: Praat prosody forensics
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3))
    specs = [
        ("jitter_pct",  "Vocal Micro-Tremor (Jitter %)", "Jitter (%)"),
        ("shimmer_pct", "Amplitude Variation (Shimmer %)", "Shimmer (%)"),
        ("hnr_mean_db", "Voice Clarity (HNR dB)", "HNR (dB)"),
    ]
    buckets = ["human_original", "voxcpm2_cloned", "voxcpm2_standard"]
    b_labels = ["Real\nHuman", "AI Cloned\nTTS", "Standard\nTTS"]
    b_colors = ["#0072B2", "#009E73", "#D55E00"]

    for ax, (col, title, ylabel) in zip(axes, specs):
        vals_list = [df[df["group_type"] == b][col].values for b in buckets]
        bp = ax.boxplot(vals_list, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=1.6), showfliers=False)
        for box, c in zip(bp["boxes"], b_colors):
            box.set_facecolor(c)
            box.set_alpha(0.75)
            box.set_edgecolor("black")
        for pos, (vals, c) in enumerate(zip(vals_list, b_colors), start=1):
            ax.scatter(pos + rng.uniform(-0.14, 0.14, size=len(vals)), vals,
                       color=c, edgecolor="white", linewidth=0.4, s=22, alpha=0.85, zorder=4)

        _, p_hc = mannwhitneyu(vals_list[0], vals_list[1], alternative="two-sided")
        sig = "***" if p_hc < 0.001 else "**" if p_hc < 0.01 else "*" if p_hc < 0.05 else "n.s."
        ymax, ymin = max(np.max(v) for v in vals_list), min(np.min(v) for v in vals_list)
        span = ymax - ymin + 1e-6
        ax.plot([1, 1, 2, 2], [ymax + 0.05 * span, ymax + 0.09 * span, ymax + 0.09 * span, ymax + 0.05 * span],
                color="black", lw=0.9)
        ax.text(1.5, ymax + 0.11 * span, f"Human vs Clone: {sig} (p={p_hc:.3f})", ha="center", va="bottom", fontsize=8.2)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.24 * span)
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(b_labels)
        ax.grid(True, axis="y", linestyle=":")

    fig.suptitle("Biological Voice Forensics (Praat): Human vs. Cloned vs. Standard TTS",
                 fontsize=12.5, fontweight="bold", y=1.04)
    plt.tight_layout(w_pad=2.2)
    save_fig(fig, fig_dir, "fig2_prosodic_forensics_praat")

    # Figure 3: Spectrogram + pitch contour
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.8))
    spec_rows = [
        ("original",      "Real Human Voice"),
        ("ref_clip_0020", "AI Cloned Voice (6.4s Ref)"),
        ("std_run1",      "Standard AI Voice (No Ref)"),
    ]
    for ax, (v, title) in zip(axes, spec_rows):
        r_idx = df[(df["source_clip_id"] == demo_clip) & (df["variant"] == v)].index[0]
        S = librosa.feature.melspectrogram(y=waveforms[r_idx], sr=TARGET_SR, n_fft=1024, hop_length=256, n_mels=80, fmax=8000)
        img = librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=TARGET_SR, hop_length=256,
                                       x_axis="time", y_axis="mel", fmax=8000, cmap="magma", ax=ax)
        p_obj = pitch_objs[df.loc[r_idx, "sample_id"]]
        p_vals = p_obj.selected_array["frequency"].copy()
        p_vals[p_vals == 0] = np.nan
        ax.plot(p_obj.xs(), p_vals, color="#56B4E9", linewidth=2.0)
        ax.set_title(f"{title}  |  SIM: {df.loc[r_idx, 'sim_to_human']:.3f}  |  Dur: {df.loc[r_idx, 'measured_dur_sec']:.2f}s",
                     loc="left", pad=6)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("Time (seconds)" if ax is axes[-1] else "")
    cbar = fig.colorbar(img, ax=axes, orientation="vertical", fraction=0.022, pad=0.02, format="%+2.0f dB")
    cbar.set_label("Acoustic Energy (dB)")
    fig.suptitle(f"Matched-Sentence Spectrogram & Pitch Contour ({demo_clip})", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0, 0.94, 0.98], h_pad=1.3)
    save_fig(fig, fig_dir, "fig3_spectrogram_pitch_comparison")

    # Figure 4: Speaker similarity + UPGMA dendrogram
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sim_groups = [df[df["variant"] == v]["sim_to_human"].values for v in VARIANTS]
    parts = axes[0].violinplot(sim_groups, showmeans=True, showmedians=False, widths=0.62)
    for body, v in zip(parts["bodies"], VARIANTS):
        body.set_facecolor(PALETTE[v])
        body.set_edgecolor("black")
        body.set_alpha(0.75)
    parts["cmeans"].set_color("black")
    parts["cmeans"].set_linewidth(1.8)
    axes[0].axhline(np.mean(sim_groups[0]), color="#0072B2", linestyle="--", linewidth=1.1, alpha=0.75)
    for pos, vals in enumerate(sim_groups, start=1):
        axes[0].text(pos, np.max(vals) + 0.018, f"{np.mean(vals):.3f}", ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold")
    axes[0].set_title("(a) Speaker Identity Similarity (WavLM-SV)", pad=10)
    axes[0].set_ylabel("Cosine Similarity to Real Human (↑)")
    axes[0].set_xticks(range(1, 6))
    axes[0].set_xticklabels(SHORT_LABELS)
    axes[0].set_ylim(0.60, 1.05)
    axes[0].grid(True, axis="y", linestyle=":")

    v_embs = [sv_embs[(df["variant"] == v).values] for v in VARIANTS]
    dmat = np.zeros((len(VARIANTS), len(VARIANTS)))
    for i in range(len(VARIANTS)):
        for j in range(len(VARIANTS)):
            if i != j:
                d_ij = np.mean(np.min(1.0 - (v_embs[i] @ v_embs[j].T), axis=1))
                d_ji = np.mean(np.min(1.0 - (v_embs[j] @ v_embs[i].T), axis=1))
                dmat[i, j] = 0.5 * (d_ij + d_ji)
    dendrogram(linkage(squareform(dmat), method="average"), labels=SHORT_LABELS, ax=axes[1],
               color_threshold=0.0, above_threshold_color="#0072B2", leaf_font_size=9.0)
    axes[1].set_title("(b) UPGMA Clustering (ASVspoof Eq. 1)", pad=10)
    axes[1].set_ylabel("Embedding Distance (↓ Closer)")
    axes[1].grid(True, axis="y", linestyle=":")
    fig.suptitle("Tier 1 Audit: Speaker Identity & Embedding Geometry", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig4_speaker_similarity_and_clustering")

    # Figure 5: SSL layer probing & FSD/SMMD
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    L = tbl3["layer"].values
    axes[0].axvspan(0, 5, color="#E69F00", alpha=0.12, label="Lower Layers (0–5)")
    axes[0].plot(L, tbl3["auc_human_vs_cloned"], marker="o", color="#009E73", label="Real Human vs. AI Clone")
    axes[0].plot(L, tbl3["auc_human_vs_std"], marker="s", linestyle="--", color="#D55E00", label="Real Human vs. Standard TTS")
    axes[0].set_title("(a) Separability Across WavLM Layers", pad=10)
    axes[0].set_xlabel("WavLM-Base+ Layer Index")
    axes[0].set_ylabel("5-Fold ROC-AUC (↑)")
    axes[0].set_xticks(range(0, 13, 2))
    axes[0].set_ylim(0.85, 1.02)
    axes[0].grid(True, linestyle=":")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)

    sub_t2 = tbl2[tbl2["variant"] != "original"].copy()
    x = np.arange(len(sub_t2))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, sub_t2["FSD_WavLM"], width=w, color="#0072B2", edgecolor="black", lw=0.6, label="FSD (↓)")
    b2 = axes[1].bar(x + w / 2, sub_t2["SMMD_WavLM"] * 5.0, width=w, color="#009E73", edgecolor="black", lw=0.6, label="SMMD × 5 (↓)")
    for rect in b1:
        axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02, f"{rect.get_height():.2f}",
                     ha="center", va="bottom", fontsize=8.0)
    for rect, raw_s in zip(b2, sub_t2["SMMD_WavLM"]):
        axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02, f"{raw_s:.2f}",
                     ha="center", va="bottom", fontsize=8.0)
    axes[1].set_title("(b) Acoustic Distance to Real Human", pad=10)
    axes[1].set_ylabel("Distance Score (↓ Closer)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Clone\n(4.3s)", "Clone\n(6.4s)", "Std TTS\n(Run 1)", "Std TTS\n(Run 2)"])
    axes[1].set_ylim(0, max(sub_t2["FSD_WavLM"].max(), (sub_t2["SMMD_WavLM"] * 5).max()) * 1.25)
    axes[1].grid(True, axis="y", linestyle=":")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("Tier 2 Audit: Lower SSL Layers & Distribution Distance", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig5_ssl_layerwise_and_smmd")

    # Figure 6: Channel & noise stress test
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    xc = np.arange(len(tbl4))
    axes[0].plot(xc, tbl4["ssl_low_auc"], marker="o", lw=2.2, color="#0072B2", label="WavLM Lower Layers (L1–4)")
    axes[0].fill_between(xc, np.clip(tbl4["ssl_low_auc"] - tbl4["ssl_low_std"], 0, 1),
                         np.clip(tbl4["ssl_low_auc"] + tbl4["ssl_low_std"], 0, 1), color="#0072B2", alpha=0.14)
    axes[0].plot(xc, tbl4["prosody_auc"], marker="s", linestyle="--", lw=2.2, color="#D55E00", label="Praat Prosody (6 Features)")
    axes[0].fill_between(xc, np.clip(tbl4["prosody_auc"] - tbl4["prosody_std"], 0, 1),
                         np.clip(tbl4["prosody_auc"] + tbl4["prosody_std"], 0, 1), color="#D55E00", alpha=0.14)
    for i, (a1, a2) in enumerate(zip(tbl4["ssl_low_auc"], tbl4["prosody_auc"])):
        axes[0].text(i, a1 + 0.02, f"{a1:.2f}", ha="center", va="bottom", fontsize=8.4, color="#0072B2", fontweight="bold")
        axes[0].text(i, a2 - 0.055, f"{a2:.2f}", ha="center", va="top", fontsize=8.4, color="#D55E00", fontweight="bold")
    axes[0].set_title("(a) Detection Under Channel Degradation", pad=10)
    axes[0].set_ylabel("Human vs. Clone ROC-AUC (↑)")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(tbl4["short_label"])
    axes[0].set_ylim(0.45, 1.09)
    axes[0].grid(True, linestyle=":")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)

    bars_eer = axes[1].bar(xc, tbl4["asv_spoof_eer_pct"], width=0.52, color="#E69F00", edgecolor="black", lw=0.7)
    axes[1].axhline(50.0, color="black", linestyle=":", lw=1.0, alpha=0.7, label="50% = Random")
    for rect in bars_eer:
        axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.4, f"{rect.get_height():.1f}%",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    axes[1].set_title("(b) Speaker Verification EER Under Degradation", pad=10)
    axes[1].set_ylabel("ASV EER % (↑ Easier to Fool)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(tbl4["short_label"])
    axes[1].set_ylim(0, 62)
    axes[1].grid(True, axis="y", linestyle=":")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("Channel-Matched Stress Audit: Noise & Phone Bandwidth", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(w_pad=2.4)
    save_fig(fig, fig_dir, "fig6_channel_noise_stress_test")

    # GIF 1: Layer-by-layer PCA evolution
    markers = {"original": "o", "ref_clip_0016": "s", "ref_clip_0020": "^", "std_run1": "D", "std_run2": "X"}
    gif1_frames = []
    for l in range(13):
        proj = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(layer_embs[l]))
        fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=130)
        for v in VARIANTS:
            m = (df["variant"] == v).values
            ax.scatter(proj[m, 0], proj[m, 1], color=PALETTE[v], marker=markers[v],
                       s=58 if v == "original" else 42, edgecolor="black", lw=0.5, alpha=0.88, label=LABELS[v])
        tag = "CNN Acoustic Input" if l == 0 else f"Transformer Layer {l}/12"
        ax.set_title(f"WavLM Embedding Space — {tag}\nHuman vs. AI Clone AUC: {tbl3.loc[l, 'auc_human_vs_cloned']:.3f}", pad=12)
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.grid(True, linestyle=":")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.6)
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        gif1_frames.append(fig_to_pil(fig))
        plt.close(fig)
    save_gif(gif1_frames, os.path.join(gif_dir, "gif1_ssl_layer_evolution.gif"), frame_ms=1600, end_pause_ms=3200)

    # GIF 2: Multi-clip spectrogram tour
    available_ids = sorted(df["source_clip_id"].unique())
    tour_clips = available_ids[:: max(1, len(available_ids) // 6)][:6]
    gif2_frames = []
    for cid in tour_clips:
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), dpi=130, sharey=True)
        for ax, (v, lbl) in zip(axes, [("original", "Real Human"), ("ref_clip_0020", "AI Clone (6.4s Ref)"), ("std_run1", "Standard AI")]):
            r_idx = df[(df["source_clip_id"] == cid) & (df["variant"] == v)].index[0]
            S = librosa.feature.melspectrogram(y=waveforms[r_idx], sr=TARGET_SR, n_fft=1024, hop_length=256, n_mels=80, fmax=8000)
            librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=TARGET_SR, hop_length=256,
                                     x_axis="time", y_axis="mel", fmax=8000, cmap="magma", ax=ax)
            p_obj = pitch_objs[df.loc[r_idx, "sample_id"]]
            p_vals = p_obj.selected_array["frequency"].copy()
            p_vals[p_vals == 0] = np.nan
            ax.plot(p_obj.xs(), p_vals, color="#56B4E9", linewidth=1.8)
            ax.set_title(f"{lbl}\nSIM: {df.loc[r_idx, 'sim_to_human']:.3f} | {df.loc[r_idx, 'measured_dur_sec']:.2f}s",
                         fontsize=9.8, pad=8)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)" if ax is axes[0] else "")
        fig.suptitle(f"Matched-Clip Acoustic Tour — {cid}", fontsize=11.5, fontweight="bold", y=1.01)
        plt.tight_layout(rect=[0, 0, 1, 0.96], w_pad=1.2)
        gif2_frames.append(fig_to_pil(fig))
        plt.close(fig)
    save_gif(gif2_frames, os.path.join(gif_dir, "gif2_spectrogram_clip_tour.gif"), frame_ms=2800, end_pause_ms=3500)

    print(f"Done. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-tier forensic audit for human vs. synthetic speech.")
    parser.add_argument("--data-dir", required=True, help="Directory containing audio folders and metadata CSV.")
    parser.add_argument("--meta-file", default="metadata.csv", help="Metadata CSV filename inside --data-dir.")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write tables, figures, and GIFs.")
    parser.add_argument("--demo-clip", default="clip_0017.wav", help="Clip ID used for Figure 3 spectrogram comparison.")
    args = parser.parse_args()

    run_audit(args.data_dir, args.meta_file, args.out_dir, demo_clip=args.demo_clip)