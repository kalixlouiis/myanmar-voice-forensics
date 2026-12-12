import argparse
import os
import warnings
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Audio, load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from metrics import TARGET_SR, compute_eer, load_normalized_audio

warnings.filterwarnings("ignore")

DETECTOR_MODELS = [
    ("Wav2Vec2-DF-V2", "MelodyMachine/Deepfake-audio-detection-V2"),
    ("Wav2Vec2-DF-Mo", "mo-thecreator/Deepfake-audio-detection"),
]

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.35,
    "figure.facecolor": "white",
})


def resolve_fake_index(id2label):
    for idx, lbl in id2label.items():
        if any(k in str(lbl).lower() for k in ("fake", "spoof", "synth", "ai", "generated")):
            return int(idx)
    for idx, lbl in id2label.items():
        if any(k in str(lbl).lower() for k in ("real", "bona", "human")):
            return 1 - int(idx)
    return 1


def stream_datarrx_samples(per_gender=100, max_sec=6.0):
    ds = load_dataset("DatarrX/burmese-synthetic-speech-corpus", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))

    samples = []
    counts = {"male": 0, "female": 0}
    for item in ds:
        g = str(item.get("gender", "")).strip().lower()
        if g not in counts or counts[g] >= per_gender:
            if all(v >= per_gender for v in counts.values()):
                break
            continue
        y = np.asarray(item["audio"]["array"], dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=-1)
        y = y[: int(max_sec * TARGET_SR)]
        if len(y) < int(0.5 * TARGET_SR):
            continue
        y = y / (np.max(np.abs(y)) + 1e-8) * 0.95
        samples.append({"source": "datarrx_corpus", "bucket": f"datarrx_{g}", "is_fake": 1, "waveform": y})
        counts[g] += 1
    return samples


def run_benchmark(out_dir, data_dir=None, meta_file="metadata.csv", hf_per_gender=100, max_sec=6.0):
    fig_dir = os.path.join(out_dir, "figures")
    tbl_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tbl_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = []

    if data_dir:
        df_local = pd.read_csv(os.path.join(data_dir, meta_file))
        for _, row in df_local.iterrows():
            y = load_normalized_audio(os.path.join(data_dir, row["file_path"]), max_sec=max_sec)
            samples.append({
                "source": "local",
                "bucket": row["group_type"],
                "is_fake": 0 if row["group_type"] == "human_original" else 1,
                "waveform": y,
            })

    if hf_per_gender > 0:
        print(f"Streaming {hf_per_gender * 2} clips from DatarrX/burmese-synthetic-speech-corpus...")
        samples.extend(stream_datarrx_samples(per_gender=hf_per_gender, max_sec=max_sec))

    df_eval = pd.DataFrame([{k: v for k, v in s.items() if k != "waveform"} for s in samples])
    waveforms = [s["waveform"] for s in samples]
    print(f"Running zero-shot audit on {len(df_eval)} clips ({device})")

    summary_rows, bucket_rows = [], []
    m_human = (df_eval["bucket"] == "human_original").values

    for name, hf_id in DETECTOR_MODELS:
        fe = AutoFeatureExtractor.from_pretrained(hf_id)
        model = AutoModelForAudioClassification.from_pretrained(hf_id).to(device).eval()
        fake_idx = resolve_fake_index(model.config.id2label)

        probs = []
        with torch.no_grad():
            for y in waveforms:
                inp = fe(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
                inp = {k: v.to(device) for k, v in inp.items()}
                p = torch.softmax(model(**inp).logits, dim=-1).squeeze(0).cpu().numpy()
                probs.append(float(p[fake_idx]))

        probs = np.asarray(probs)
        preds = (probs >= 0.5).astype(int)

        if np.any(m_human):
            benchmarks = [
                ("Human vs. Cloned (Local)",        (df_eval["bucket"] == "voxcpm2_cloned").values),
                ("Human vs. Standard (Local)",      (df_eval["bucket"] == "voxcpm2_standard").values),
                ("Human vs. DatarrX (200 VoxCPM2)", (df_eval["source"] == "datarrx_corpus").values),
            ]
            for bname, m_fake in benchmarks:
                if not np.any(m_fake):
                    continue
                sel = m_human | m_fake
                y_true = df_eval.loc[sel, "is_fake"].values
                y_score = probs[sel]
                summary_rows.append({
                    "detector": name,
                    "benchmark": bname,
                    "ROC_AUC": float(roc_auc_score(y_true, y_score)),
                    "EER_pct": compute_eer(y_true, y_score),
                    "Fake_Catch_Rate_pct": float(100.0 * np.mean(preds[m_fake])),
                    "Human_False_Alarm_pct": float(100.0 * np.mean(preds[m_human])),
                })

        bucket_map = [
            ("human_original",   "Real Human\n(False Alarm ↓)"),
            ("voxcpm2_cloned",   "Local Cloned\n(Catch ↑)"),
            ("voxcpm2_standard", "Local Standard\n(Catch ↑)"),
            ("datarrx_male",     "DatarrX Male\n(Catch ↑)"),
            ("datarrx_female",   "DatarrX Female\n(Catch ↑)"),
        ]
        for bkey, blbl in bucket_map:
            mb = (df_eval["bucket"] == bkey).values
            if np.any(mb):
                bucket_rows.append({
                    "detector": name,
                    "bucket_label": blbl,
                    "flagged_fake_pct": float(100.0 * np.mean(preds[mb])),
                    "mean_fake_prob": float(np.mean(probs[mb])),
                })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_summary = pd.DataFrame(summary_rows)
    df_buckets = pd.DataFrame(bucket_rows)

    if not df_summary.empty:
        df_summary.to_csv(os.path.join(tbl_dir, "table5_zeroshot_deepfake_detectors.csv"), index=False)
        print("\n" + df_summary.round(3).to_string(index=False))
    else:
        df_buckets.to_csv(os.path.join(tbl_dir, "table5_datarrx_catch_rates.csv"), index=False)
        print("\n" + df_buckets.round(3).to_string(index=False))

    # Plot Figure 7
    detectors = df_buckets["detector"].unique().tolist()
    colors = ["#0072B2", "#D55E00", "#009E73"]
    w = 0.34

    if not df_summary.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        benches = df_summary["benchmark"].unique().tolist()
        x_b = np.arange(len(benches))
        for i, det in enumerate(detectors):
            sub = df_summary[df_summary["detector"] == det].set_index("benchmark").reindex(benches)
            offset = (i - (len(detectors) - 1) / 2) * w
            bars = axes[0].bar(x_b + offset, sub["ROC_AUC"], width=w, color=colors[i % len(colors)],
                               edgecolor="black", lw=0.6, label=det)
            for rect in bars:
                axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                             f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        axes[0].axhline(0.5, color="black", linestyle=":", lw=1.0, alpha=0.7, label="0.50 = Random")
        axes[0].set_title("(a) Zero-Shot Discrimination (ROC-AUC)", pad=10)
        axes[0].set_ylabel("ROC-AUC (↑)")
        axes[0].set_xticks(x_b)
        axes[0].set_xticklabels([b.replace(" (", "\n(") for b in benches], fontsize=8.5)
        axes[0].set_ylim(0.0, 1.12)
        axes[0].grid(True, axis="y", linestyle=":")
        axes[0].legend(frameon=False, loc="upper right", fontsize=8.2)
        ax_catch = axes[1]
    else:
        fig, ax_catch = plt.subplots(figsize=(7.2, 4.5))

    b_labels = df_buckets["bucket_label"].unique().tolist()
    x_k = np.arange(len(b_labels))
    for i, det in enumerate(detectors):
        sub = df_buckets[df_buckets["detector"] == det].set_index("bucket_label").reindex(b_labels)
        offset = (i - (len(detectors) - 1) / 2) * w
        bars = ax_catch.bar(x_k + offset, sub["flagged_fake_pct"], width=w, color=colors[i % len(colors)],
                            edgecolor="black", lw=0.6, label=det)
        for rect in bars:
            ax_catch.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                          f"{rect.get_height():.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_catch.set_title("Clips Flagged as 'FAKE' (Threshold = 0.50)", pad=10)
    ax_catch.set_ylabel("Flagged as Fake (%)")
    ax_catch.set_xticks(x_k)
    ax_catch.set_xticklabels(b_labels, fontsize=8.3)
    ax_catch.set_ylim(0, 114)
    ax_catch.grid(True, axis="y", linestyle=":")
    if df_summary.empty:
        ax_catch.legend(frameon=False, loc="upper right")

    fig.suptitle("Zero-Shot Deepfake Detector Audit on Myanmar Speech", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(fig_dir, "fig7_zeroshot_deepfake_detectors.png"), dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(os.path.join(fig_dir, "fig7_zeroshot_deepfake_detectors.pdf"), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Done. Figure saved to: {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot pretrained audio deepfake detector benchmark.")
    parser.add_argument("--data-dir", default=None, help="Optional local dataset directory.")
    parser.add_argument("--meta-file", default="metadata.csv", help="Metadata CSV filename inside --data-dir.")
    parser.add_argument("--out-dir", default="outputs", help="Output directory for tables and figures.")
    parser.add_argument("--hf-per-gender", type=int, default=100, help="Clips per gender streamed from DatarrX HF corpus.")
    args = parser.parse_args()

    run_benchmark(args.out_dir, data_dir=args.data_dir, meta_file=args.meta_file, hf_per_gender=args.hf_per_gender)