# Myanmar Voice Forensics

A small, controlled experiment asking a simple question: **if you clone a Myanmar (Burmese) speaker using 4–6 seconds of audio, can current voice security systems tell the difference?**

I compared 20 real conversational Myanmar clips against 40 voice-cloned clips (VoxCPM2 using a 4.3s and a 6.4s reference) and 40 standard reference-free TTS clips from the same model. To check how off-the-shelf deepfake detectors hold up in the wild, I also streamed 200 synthetic Burmese clips (100 male, 100 female) from [`DatarrX/burmese-synthetic-speech-corpus`](https://huggingface.co/datasets/DatarrX/burmese-synthetic-speech-corpus).

![Zero-shot deepfake detector results on Myanmar speech](assets/figures/fig7_zeroshot_deepfake_detectors.png)

## What I Found

1. **Speaker verification breaks down completely.**
   On `WavLM-Base-Plus-SV`, cloned clips scored **0.9623** cosine similarity to the real speaker—virtually identical to the **0.9625** real-human baseline. That pushed Equal Error Rate (EER) to **45–50%**, and **52.5%** over a simulated phone call (300–3400 Hz + 15 dB noise). Standard TTS without a reference stayed easy to spot (10–15% EER).

2. **Cloned speech copies vocal-cord micro-features, not just timbre.**
   Using Praat, standard TTS looked noticeably smoother and flatter than human speech (Jitter 2.12–2.29%, Shimmer 9.41–10.18%). VoxCPM2 clones, however, matched the real speaker's natural micro-tremor and breathiness (Jitter **2.70–2.87%** vs. Human **2.84%**; Shimmer **10.92–11.22%** vs. Human **10.95%**).

3. **Off-the-shelf deepfake detectors mostly miss Myanmar clones.**
   * `mo-thecreator/Deepfake-audio-detection` caught **90.0%** of standard VoxCPM2 clips (5.0% EER), but dropped to **25.0%** (23.75% EER) on cloned clips from the exact same model.
   * `MelodyMachine/Deepfake-audio-detection-V2` caught only **2.5%** of cloned clips (0.416 ROC-AUC).

4. **The synthetic trace is still there—just lower down.**
   To rule out 16 kHz vs. 48 kHz bandwidth shortcuts, I ran all clips through a 300–3400 Hz phone bandpass filter with 15 dB noise. Even then, linear probing on WavLM's lower layers (L1–4) still separated real from cloned speech at **0.981 ROC-AUC**.

![WavLM layer evolution](assets/gifs/gif1_ssl_layer_evolution.gif)

## Summary Numbers

| Group | WavLM-SV SIM (↑) | Jitter % | Shimmer % | FSD (↓) | SMMD (↓) | ASV EER % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real Human (n=20) | 0.9625 | 2.84 | 10.95 | 0.00 | 0.000 | — |
| AI Clone, 4.3s ref (n=20) | 0.9572 | 2.87 | 11.22 | 0.18 | 0.035 | 50.0% |
| AI Clone, 6.4s ref (n=20) | 0.9623 | 2.70 | 10.92 | 0.18 | 0.042 | 45.0% |
| Standard TTS, Run 1 (n=20) | 0.8759 | 2.12 | 9.41 | 0.40 | 0.088 | 10.0% |
| Standard TTS, Run 2 (n=20) | 0.8830 | 2.29 | 10.18 | 0.39 | 0.080 | 15.0% |

Full CSV tables (`table1`–`table5`) and plots (`fig1`–`fig7`, `gif1`–`gif2`) are in `results/tables/` and `assets/`.

## Quick Start

```bash
pip install -r requirements.txt

# Run zero-shot detectors on the public Burmese synthetic corpus (no local audio needed)
python src/benchmark_zeroshot.py --out-dir outputs --hf-per-gender 100

# Run the full audit on your own local dataset
python src/audit_voices.py --data-dir path/to/data --meta-file metadata.csv --out-dir outputs
```

## Data Privacy & Ethics

> Due to privacy concerns and to prevent potential misuse of voice cloning, the raw audio dataset used in this study is not publicly released. Informed consent was obtained from the speaker prior to data collection and voice cloning experiments.

