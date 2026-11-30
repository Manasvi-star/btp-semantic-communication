# Phase 2 results: Phase 1 DeepSC vs Adaptive Universal Transformer on Europarl

## Setup (identical for every model)

| | |
|---|---|
| Data | NLTK Europarl English sample, repo preprocessing (`deepsc_preprocess.py`): 4–30 words, 90/10 split by file order |
| Sentences | 11,465 train / 1,274 test, vocabulary 10,183 |
| Model size | `d_model` 128, 8 heads, FFN 512, channel 16 symbols per word |
| Training | 15 epochs, Adam lr 5e-4, batch 128, training SNR drawn uniformly from 0–15 dB per batch |
| Evaluation | all 1,274 test sentences, greedy decoding, SNR 0–18 dB, sentence-level BLEU |
| Hardware | 2 CPU cores (no GPU) |

Models:
- **Phase 1: DeepSC**: last semester's architecture, 4 encoder + 4 decoder layers (4.64 M parameters). Retrained here with the
  same settings as the new models, so the comparison is fair.
- **Phase 2: UT + ACT**: Zhou et al., arXiv:2108.09119. One shared encoder layer and one shared decoder layer, each looped up to
  5 times, with ACT halting at threshold 0.9 (3.26 M parameters).
- **Phase 2: UT + SNR-aware ACT (ours)**: as above, but the halting unit also receives the channel SNR.

## Results

### BLEU-1 vs SNR

| SNR (dB) | DeepSC AWGN | UT AWGN | UT-SNR AWGN | DeepSC Rayleigh | UT Rayleigh | UT-SNR Rayleigh |
|---|---|---|---|---|---|---|
| 0 | 0.404 | 0.353 | 0.360 | 0.335 | 0.301 | 0.296 |
| 3 | 0.418 | 0.365 | 0.369 | 0.351 | 0.321 | 0.310 |
| 6 | 0.425 | 0.371 | 0.378 | 0.367 | 0.326 | 0.321 |
| 9 | 0.424 | 0.375 | 0.381 | 0.373 | 0.334 | 0.327 |
| 12 | 0.426 | 0.378 | 0.382 | 0.379 | 0.336 | 0.331 |
| 15 | 0.427 | 0.377 | 0.383 | 0.381 | 0.338 | 0.333 |
| 18 | 0.428 | 0.378 | 0.384 | 0.383 | 0.339 | 0.334 |

BLEU-4 is between 0.012 and 0.031 for every model, which is too low at this training budget to separate the models reliably.
The full numbers are in `ut_compare_summary.csv`.

### Computation (averaged over all SNRs)

| | Layer passes per token (enc + dec) | vs DeepSC | Parameters | Decode time (ms / sentence, CPU) |
|---|---|---|---|---|
| DeepSC, AWGN | 8.00 | – | 4.64 M | 10.5 |
| UT + ACT, AWGN | 4.87 (1.15 + 3.72) | −39% | 3.26 M | 23.5 |
| UT + SNR-aware ACT, AWGN | 4.48 (1.15 + 3.32) | −44% | 3.26 M | 23.3 |
| DeepSC, Rayleigh | 8.00 | – | 4.64 M | 11.4 |
| UT + ACT, Rayleigh | 4.38 | −45% | 3.26 M | 24.6 |
| UT + SNR-aware ACT, Rayleigh | 4.30 | −46% | 3.26 M | 24.7 |

### Final training loss (AWGN)

| | train CE | validation CE @ 6 dB |
|---|---|---|
| DeepSC | 2.48 | 2.74 |
| UT + ACT | 2.62 | 2.92 |
| UT + SNR-aware ACT | 2.63 | 2.92 |

## What the results show

1. **Accuracy.** At an equal budget of 15 epochs, Phase 1 DeepSC reconstructs sentences better than both UT models
   (BLEU-1 about 0.05 higher on AWGN and 0.04 higher on Rayleigh). This does **not** reproduce the paper's claim that UT beats
   the Transformer. The UT models were still converging more slowly (higher validation loss), and the paper trained much longer
   on the full Europarl corpus, so a longer run is needed before drawing a final conclusion.
2. **Computation.** The UT models use **39–46% fewer layer passes** and **30% fewer parameters** than DeepSC. The encoder
   mostly halts after about one step, and the decoder uses 3.1–3.7 steps.
3. **Wall-clock time.** Despite fewer layer passes, our UT implementation decodes about 2.2× slower on CPU, because the ACT
   loop adds per-step overhead (halting unit, weighted state update, step-by-step control). The saving in layer passes would
   only become a saving in time with an optimised implementation.
4. **Our extension (SNR-aware halting).** On AWGN it is slightly better than the paper's UT at every SNR (+0.006 BLEU-1 on
   average) while using 8% fewer layer passes. On Rayleigh it is slightly worse (−0.006 BLEU-1). The decoder steps increase a
   little with SNR (3.23 → 3.44 on AWGN), so the model does use the SNR, but the effect is small at this training budget.
5. **Channel.** Rayleigh fading lowers average BLEU-1 by about 0.04–0.06 for every model compared with AWGN, as expected.

## Limitations

- **Under-trained.** 15 epochs on CPU; validation loss was still falling for all models. Decoded sentences are fluent
  parliament-style text but often do not match the reference, which is why absolute BLEU is far below the papers' values.
- **Small dataset.** The NLTK sample (about 12.7 k sentences) is much smaller than full Europarl v7 (about 2 M sentences). The test set is the
  last session file, so it contains topics and words not seen in training.
- **Single seed.** Differences of about 0.01 BLEU-1 between the two UT variants may be within run-to-run noise.

## Next steps

1. Run `python sbert_from_outputs.py --dir phase2_results` (needs internet once) to add SBERT meaning-similarity scores and
   the plot `sbert_phase1_vs_phase2.png`.
2. Retrain all six models for more epochs (e.g. 80) on a GPU with the same command, ideally with 2–3 seeds.
3. Try the paper's exact settings (`--ponder_weight 1.0`, DeepSC `--num_layers 3`) as an ablation.

## Reproduce

```
python ut_experiment.py --model <deepsc|ut|ut_snr> --channel <awgn|rayleigh> --epochs 15 --lr 5e-4 \
  --train_snr_min 0 --train_snr_max 15 --eval_snrs 0 3 6 9 12 15 18 --max_eval_sentences 0 \
  --example_snrs 0 3 6 9 12 15 18 --num_examples 5000 --no_sbert
python compare_ut_results.py
```

## Files

- `phase1_vs_phase2_bleu_compute.png`: main comparison figure
- `ut_compare_bleu_all.png`, `ut_compare_steps.png`: BLEU-1..4 and compute/time vs SNR
- `ut_compare_summary.csv`, `ut_compare_compute.csv`: all metrics
- `<model>_<channel>_results_latest.csv/json`: per-run metrics; `<model>_<channel>_train_history.csv`: loss per epoch
- `<model>_<channel>_examples.csv`: every decoded test sentence at every SNR (input for the SBERT script)

## Meaning-aware evaluation (METEOR) and significance

METEOR credits word stems and WordNet synonyms in addition to exact words (`meteor_metric.py`; NLTK's version
looks up synonyms of stemmed words, so its synonym stage never matches, and ours fixes this). Averages over all SNRs:

| | DeepSC | UT + ACT | UT + SNR-aware ACT |
|---|---|---|---|
| METEOR, AWGN | **0.320** | 0.280 | 0.284 |
| METEOR, Rayleigh | **0.266** | 0.247 | 0.250 |

Paired bootstrap over the 1,274 test sentences (`significance_paired_bootstrap.csv`):
- AWGN: SNR-aware UT beats UT on BLEU-1 (+0.0058) and METEOR (+0.0046); both significant.
- Rayleigh: SNR-aware UT is lower on BLEU-1 (−0.0062, significant) and higher on METEOR (+0.0028, not significant).
- DeepSC beats both UT models on both metrics and channels (significant).
- On Rayleigh, UT's gap to DeepSC is 10.7% in BLEU-1 but only 7.3% in METEOR.

Per-sentence METEOR is in every `*_examples.csv` (`meteor` column) and per-SNR averages in `meteor_summary.csv`.
