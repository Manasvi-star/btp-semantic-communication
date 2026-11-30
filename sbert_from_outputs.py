"""
Compute SBERT semantic similarity from saved model outputs, without retraining.

ut_experiment.py saves every decoded sentence in <model>_<channel>_examples.csv
(reference + received text at every SNR). This script scores each pair with
Sentence-BERT, then:

    * fills the "sbert" column of every <model>_<channel>_results_latest.csv
      (so compare_ut_results.py includes SBERT in its plots),
    * writes sbert_summary.csv  (mean SBERT per model / channel / SNR),
    * plots sbert_phase1_vs_phase2.png (SBERT and BLEU-4 vs SNR,
      Phase 1 DeepSC vs Phase 2 UT models).

Usage (needs internet the first time, to download the SBERT model):
    pip install sentence-transformers
    python sbert_from_outputs.py                       # files in the repo folder
    python sbert_from_outputs.py --dir phase2_results  # files in phase2_results/
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from semantic_metrics import DEFAULT_SBERT_MODEL, SBERTScorer

ROOT = Path(__file__).resolve().parent
LABELS = {
    "deepsc": "Phase 1: DeepSC (fixed depth)",
    "ut": "Phase 2: UT + ACT",
    "ut_snr": "Phase 2: UT + SNR-aware ACT",
}
STYLE = {"deepsc": ("tab:gray", "o", "--"), "ut": ("tab:blue", "s", "-"), "ut_snr": ("tab:orange", "^", "-")}
CHANNELS = ["awgn", "rayleigh"]


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(ROOT), help="Folder holding *_examples.csv and *_results_latest.csv")
    ROOT = Path(parser.parse_args().dir).resolve()
    scorer = SBERTScorer(DEFAULT_SBERT_MODEL)
    if not scorer.available:
        raise SystemExit("SBERT model could not be loaded. Install sentence-transformers and check internet access.")

    rows = []
    for model in LABELS:
        for channel in CHANNELS:
            ex_path = ROOT / f"{model}_{channel}_examples.csv"
            if not ex_path.exists():
                continue
            ex = pd.read_csv(ex_path, keep_default_na=False)
            print(f"Scoring {ex_path.name} ({len(ex)} sentence pairs)...")
            ex["sbert"] = scorer.pairwise(ex["reference"].astype(str).tolist(), ex["received"].astype(str).tolist())
            ex.to_csv(ex_path, index=False)

            per_snr = ex.groupby("snr_db")["sbert"].mean()
            res_path = ROOT / f"{model}_{channel}_results_latest.csv"
            if res_path.exists():
                res = pd.read_csv(res_path)
                res["sbert"] = res["snr_db"].map(per_snr)
                res.to_csv(res_path, index=False)
                bleu4 = res.set_index("snr_db")["bleu4"]
            else:
                bleu4 = pd.Series(dtype=float)
            for snr, value in per_snr.items():
                rows.append({"model": model, "channel": channel, "snr_db": snr, "sbert": value,
                             "bleu4": bleu4.get(snr, float("nan"))})

    if not rows:
        raise SystemExit("No *_examples.csv files found. Run ut_experiment.py first.")

    summary = pd.DataFrame(rows).sort_values(["channel", "snr_db", "model"])
    summary.to_csv(ROOT / "sbert_summary.csv", index=False)
    print("\nMean SBERT by SNR:\n", summary.pivot_table(index=["channel", "snr_db"], columns="model", values="sbert").round(4))

    channels = [c for c in CHANNELS if c in set(summary["channel"])]
    fig, axes = plt.subplots(2, len(channels), figsize=(6.5 * len(channels), 9), squeeze=False)
    for col, channel in enumerate(channels):
        for row, metric in enumerate(["sbert", "bleu4"]):
            ax = axes[row][col]
            for model, label in LABELS.items():
                d = summary[(summary["model"] == model) & (summary["channel"] == channel)]
                if d.empty:
                    continue
                color, marker, ls = STYLE[model]
                ax.plot(d["snr_db"], d[metric], marker=marker, linestyle=ls, color=color, label=label)
            ax.set_title(f"{'SBERT similarity' if metric == 'sbert' else 'BLEU-4'} - {channel.upper()}")
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1.02)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle("Phase 1 (DeepSC) vs Phase 2 (Adaptive Universal Transformer) on Europarl", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "sbert_phase1_vs_phase2.png", dpi=150)
    print("Saved sbert_summary.csv and sbert_phase1_vs_phase2.png")


if __name__ == "__main__":
    main()
