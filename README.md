# Adaptive Semantic Communication: From DeepSC to an SNR-Aware Universal Transformer

B.Tech Project, Department of Electronics and Communication Engineering, The LNM Institute of Information Technology, Jaipur.

**Team:** Kunal Sharma (23UEC563), Manasvi Methi (23UEC568), Yash Kulkarni (23UCC617)
**Supervisor:** Dr. Akash Gupta

Deep learning based semantic communication sends the **meaning** of a sentence instead of protecting every bit.
This repository contains the complete project in two phases:

| | Phase 1 (previous semester) | Phase 2 (this semester) |
|---|---|---|
| Question | Does semantic communication beat traditional communication? Can SBERT supervision preserve more meaning? | Can the system decide **how much computation each word needs**, and adapt it to the channel? |
| Models | Traditional autoencoder, DeepSC, Semantic V4 (SBERT cosine loss), Semantic V5 (InfoNCE + scheduled sampling) | DeepSC baseline, **Universal Transformer + ACT** (Zhou et al., arXiv:2108.09119), **UT + SNR-aware ACT (our extension)** |
| Channels | AWGN | AWGN and **Rayleigh block fading** |
| Metrics | BLEU-1..4, SBERT similarity | BLEU-1..4, **METEOR**, layer passes, decode time, paired bootstrap significance |

---

## Phase 2 at a glance

![Phase 1 vs Phase 2 architecture](docs/figures/architecture_phase1_vs_phase2.png)

- **Universal Transformer with Adaptive Computation Time (ACT).** DeepSC's fixed 4-layer encoder and decoder are replaced by
  one shared Transformer layer applied up to 5 times. A halting unit decides, for every word, when to stop
  (threshold 0.9), and a ponder cost in the loss discourages unnecessary steps.
- **SNR-aware halting (our contribution).** In the original paper the halting unit only sees the hidden state, so it cannot
  react to the channel directly. We feed the channel SNR into it: `p = σ(w·[h ; SNR/20] + b)`, one extra parameter per unit.
- **Rayleigh block fading.** 16 channel symbols per word are paired into 8 complex I/Q symbols, one gain `h ~ CN(0,1)` per
  sentence, zero-forcing equalisation at the receiver.
- **Meaning-aware evaluation.** METEOR credits word stems and WordNet synonyms. NLTK's implementation looks up synonyms of
  the *stemmed* word, so its synonym stage never matches; `meteor_metric.py` fixes this.

### Key results

Controlled comparison: all models trained with identical settings on the NLTK Europarl sample
(11,465 training / 1,274 test sentences), 15 epochs, training SNR 0–15 dB, evaluated at 0–18 dB.

| Average over SNR | DeepSC | UT + ACT | UT + SNR-aware ACT (ours) |
|---|---|---|---|
| BLEU-1, AWGN | **0.422** | 0.371 | 0.377 |
| BLEU-1, Rayleigh | **0.367** | 0.328 | 0.322 |
| METEOR, AWGN | **0.320** | 0.280 | 0.284 |
| METEOR, Rayleigh | **0.266** | 0.247 | 0.250 |
| Layer passes per word, AWGN | 8.00 | 4.87 (−39%) | **4.48 (−44%)** |
| Parameters | 4.64 M | **3.26 M** | **3.26 M** |

1. **Adaptive depth is much cheaper:** 39–46% fewer layer passes and 30% fewer parameters than DeepSC. The encoder halts after
   about 1.15 steps per word.
2. **It costs accuracy at this training budget:** DeepSC leads by about 0.05 BLEU-1. All models were still improving at
   epoch 15, and the shared-weight UT converges more slowly.
3. **Only the SNR-aware model adapts its depth to the channel.** Its decoder uses 3.23 steps at 0 dB and 3.44 at 18 dB, while
   the original UT stays flat at about 3.7. On AWGN it is **significantly better** than the original UT on both BLEU-1
   (+0.0058) and METEOR (+0.0046), with 8% fewer layer passes (paired bootstrap, 95% CI excludes zero).
4. **Under fading, the meaning gap is smaller than the word gap:** UT trails DeepSC by 10.7% in BLEU-1 but only 7.3% in METEOR.

| BLEU-1 vs SNR | Computation |
|---|---|
| ![BLEU-1 vs SNR](docs/figures/bleu1_vs_snr.png) | ![Computation](docs/figures/computation.png) |

| ACT steps vs SNR | METEOR |
|---|---|
| ![ACT steps vs SNR](docs/figures/act_steps_vs_snr.png) | ![METEOR](docs/figures/meteor.png) |

Full tables, discussion and limitations: [`phase2_results/RESULTS.md`](phase2_results/RESULTS.md).

**Limitations.** 15 epochs on CPU, a dataset about one tenth of the Phase 1 corpus, and one training run per configuration.
Absolute Phase 2 scores are therefore not comparable with Phase 1; the comparison between Phase 2 models is fair because they
share every setting.

---

## Phase 1 at a glance

Trained on Europarl (106k training sentences, 20k-word vocabulary) over AWGN.

- DeepSC reached a mean **BLEU-1 of 0.84 and BLEU-4 of 0.69 at 6 dB**, and 2.5–4.4× the BLEU-4 of the traditional model
  across all SNRs.
- Semantic V5 (SBERT-guided, InfoNCE + scheduled sampling) achieved the **highest SBERT semantic similarity**.

| BLEU vs SNR | SBERT similarity vs SNR |
|---|---|
| ![Phase 1 BLEU](docs/figures/phase1_bleu_vs_snr.png) | ![Phase 1 SBERT](docs/figures/phase1_sbert_vs_snr.png) |

---

## Repository layout

```
.
├── README.md
├── requirements.txt
│
│   Phase 1
├── data_prep.py                     Shared cleaning, vocabulary, encoding, dataloaders
├── traditional_model.ipynb          Traditional dense autoencoder
├── semantic_model.ipynb             Semantic models (V4 / V5, SBERT-guided)
├── deepsc_replication.py            DeepSC training and evaluation
├── deepsc_preprocess.py             Europarl preprocessing (repo style)
├── deepsc_eval_and_reconstruct.py   DeepSC reconstruction and evaluation helper
├── deepsc_reconstruction.ipynb      Reconstruction examples
├── deepsc_reconstruction_eval.ipynb Reconstruction evaluation
├── compare_results.ipynb            Phase 1 cross-model comparison
│
│   Phase 2
├── ut_model.py                      ACT halting, Universal Transformer system, AWGN/Rayleigh channels,
│                                    DeepSC wrapper with the same interface
├── ut_experiment.py                 Train + evaluate one model on one channel
├── compare_ut_results.py            Combine runs into comparison plots and tables
├── meteor_metric.py                 METEOR with exact, stem and (fixed) WordNet-synonym matching
├── semantic_metrics.py              SBERT cosine similarity
├── sbert_from_outputs.py            SBERT scores from saved outputs, no retraining
├── phase2_results/                  Results of the six Phase 2 runs (see below)
└── docs/figures/                    Figures used in this README
```

`phase2_results/` contains, for each `<model>_<channel>` (`deepsc`, `ut`, `ut_snr` × `awgn`, `rayleigh`):
`*_results_latest.csv/json` (all metrics per SNR), `*_train_history.csv` (loss per epoch) and `*_examples.csv`
(every decoded test sentence at every SNR with BLEU and METEOR), plus `ut_compare_summary.csv`, `ut_compare_compute.csv`,
`meteor_summary.csv`, `significance_paired_bootstrap.csv`, plots and `RESULTS.md`.

Model checkpoints (`*.pt`) and the dataset are not committed (see `.gitignore`).

---

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"   # for METEOR
```

**Data.** Put the Europarl English text files (`*.txt`, one sentence per line) in `europarl/text/`. The first run builds
`europarl/train_data.pkl`, `europarl/test_data.pkl` and `europarl/vocab.json`. The Phase 2 results above used the
NLTK Europarl sample (`nltk.download('europarl_raw')`, files from `europarl_raw/english/` copied as `.txt`).

---

## Running Phase 2

Train and evaluate the three models on both channels:

```bash
python ut_experiment.py --model deepsc --channel awgn
python ut_experiment.py --model ut     --channel awgn
python ut_experiment.py --model ut_snr --channel awgn
python ut_experiment.py --model deepsc --channel rayleigh
python ut_experiment.py --model ut     --channel rayleigh
python ut_experiment.py --model ut_snr --channel rayleigh

python compare_ut_results.py          # comparison plots and tables
```

The reported results used:

```bash
python ut_experiment.py --model <deepsc|ut|ut_snr> --channel <awgn|rayleigh> --epochs 15 --lr 5e-4 \
  --train_snr_min 0 --train_snr_max 15 --eval_snrs 0 3 6 9 12 15 18 --max_eval_sentences 0 \
  --example_snrs 0 3 6 9 12 15 18 --num_examples 5000 --no_sbert
```

Useful options: `--epochs`, `--max_train_sentences` (quick runs), `--num_layers 3` (the paper's baseline depth),
`--max_steps`, `--act_threshold`, `--ponder_weight` (1.0 reproduces the paper), `--skip_train` (evaluate an existing
checkpoint), `--ood_text file.txt` (evaluate on unseen-domain text).

Semantic scores from saved outputs, without retraining:

```bash
python sbert_from_outputs.py --dir phase2_results              # SBERT (downloads the model once)
python phase2_results/significance_bootstrap.py                # paired bootstrap tests (run from the repo root)
```

### Implementation notes

- **Ponder cost weight.** The paper uses `L = L_CE + ρ`. With up to 5 steps, an unweighted ρ can exceed the cross-entropy and
  push the model to halt too early, so we use `L = L_CE + 0.01·ρ` by default.
- **Learning rate.** The paper trains with 1e-4 (1e-6 only for its mutual-information fine-tuning step); our runs used 5e-4
  to converge within a 15-epoch budget.
- **Baseline depth.** The paper's Transformer baseline has 3 layers; our DeepSC has 4 (`--num_layers 3` to match).
- **Fair comparison.** DeepSC is wrapped (`DeepSCWrapper`) to share the data loader, channels, optimiser, batched greedy
  decoding and metrics with the UT models.

## Running Phase 1

```bash
python deepsc_replication.py          # DeepSC training and BLEU-vs-SNR evaluation
```

The traditional and semantic (V4/V5) models are in `traditional_model.ipynb` and `semantic_model.ipynb`; run their cells in
order. `compare_results.ipynb` combines the Phase 1 results.

---

## References

1. H. Xie, Z. Qin, G. Y. Li and B.-H. Juang, "Deep learning enabled semantic communication systems," *IEEE Trans. Signal Process.*, 2021.
2. Q. Zhou, R. Li, Z. Zhao, C. Peng and H. Zhang, "Semantic communication with adaptive universal transformer," arXiv:2108.09119, 2021.
3. J.-H. Lee, D.-H. Lee, E. Sheen, T. Choi and J. Pujara, "Seq2Seq-SC: End-to-end semantic communication systems with pre-trained language model," arXiv:2210.15237, 2022.
4. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit and Ł. Kaiser, "Universal Transformers," ICLR 2019.
5. A. Graves, "Adaptive computation time for recurrent neural networks," arXiv:1603.08983, 2016.
6. N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP 2019.
7. S. Banerjee and A. Lavie, "METEOR: An automatic metric for MT evaluation with improved correlation with human judgments," 2005.
