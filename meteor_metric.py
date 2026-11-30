"""
METEOR score (Banerjee & Lavie, 2005) with exact, stem and WordNet-synonym matching.

Unlike BLEU, METEOR gives credit when the receiver produces a different form of a
word ("vote" / "voting") or a synonym ("big" / "large"), so it is closer to meaning
preservation than BLEU while needing no neural model.

NLTK's meteor_score replaces unmatched words with their stems before the synonym
stage, so WordNet is queried with stems ("larg") and synonyms are never found. This
module keeps the original surface forms for the synonym stage and otherwise uses
NLTK's formula and default parameters (alpha=0.9, beta=3, gamma=0.5).

Requires the NLTK "wordnet" corpus (nltk.download("wordnet")).
"""

from nltk.corpus import wordnet
from nltk.stem.porter import PorterStemmer
from nltk.translate.meteor_score import _count_chunks, _enum_wordnetsyn_match, _match_enums

_STEMMER = PorterStemmer()


def _stem_match(hyp, ref):
    """Match remaining (index, word) pairs whose Porter stems are equal; keep surface forms."""
    matches, used_h, used_r = [], set(), set()
    ref_stems = [(j, _STEMMER.stem(w)) for j, (_, w) in enumerate(ref)]
    for i in range(len(hyp) - 1, -1, -1):
        hs = _STEMMER.stem(hyp[i][1])
        for j, rs in reversed(ref_stems):
            if j not in used_r and rs == hs:
                matches.append((hyp[i][0], ref[j][0]))
                used_h.add(i)
                used_r.add(j)
                break
    hyp = [p for i, p in enumerate(hyp) if i not in used_h]
    ref = [p for j, p in enumerate(ref) if j not in used_r]
    return matches, hyp, ref


def meteor(reference: list[str], hypothesis: list[str], alpha=0.9, beta=3.0, gamma=0.5) -> float:
    """METEOR for one tokenised hypothesis against one tokenised reference."""
    hyp = [(i, w.lower()) for i, w in enumerate(hypothesis)]
    ref = [(i, w.lower()) for i, w in enumerate(reference)]
    if not hyp or not ref:
        return 0.0
    exact, hyp, ref = _match_enums(hyp, ref)
    stem, hyp, ref = _stem_match(hyp, ref)
    syn, hyp, ref = _enum_wordnetsyn_match(hyp, ref, wordnet=wordnet)
    matches = sorted(exact + stem + syn, key=lambda m: m[0])
    n = len(matches)
    if n == 0:
        return 0.0
    precision = n / len(hypothesis)
    recall = n / len(reference)
    fmean = precision * recall / (alpha * precision + (1 - alpha) * recall)
    penalty = gamma * (_count_chunks(matches) / n) ** beta
    return (1 - penalty) * fmean
