# Draft Notes for Maintainer (`#285`)

> **Rewrite in your own words before posting (`uaanchorage/GSoC/Acceptable-and-Ethical-AI-Use-Policy.md`).**

## 1. Plain-Language Draft Note (No Unsolicited Stats Wall)

On branch `research/proximity-validation` in my fork (`https://github.com/madhavzanwar/DREAMS/tree/research/proximity-validation`), I mapped the existing `core/extra` proximity helpers and built a small leave-place-out evaluation harness (`generate.py`, `distances.py`, `evaluate.py`, `real_data_check.py`).

Two practical takeaways shaped how I'm thinking about Idea #2:
- On synthetic data with all four dimensions enabled (`geo`, `category_tree`, `ling`, `cult`) and non-leaky venue names, leave-place-out Ridge/NNLS reliably rank active dimensions above uninformative ones, though learned magnitudes depend on each feature's functional form rather than matching planted strengths proportionally.
- Checking a public tourism-review dataset (`Zenodo 10073091`, `CC-BY-4.0`, 76 places) as a rough proxy gave small, mixed signals: geography slightly beat category for star-rating similarity while category beat geography on an affect keyword profile, and `93.6%` of rating variance was within-place review variation (with place-within-type accounting for `4.8%` vs. `1.6%` for type). Since tourist reviews are a weak proxy for recovery CHIME profiles, real validation will require recovery-specific data under IRB guidance.

## 2. Three One-Line Questions for Mentors

1. Is focusing the GSoC proposal on learning per-dimension weights plus separating `place_id` from `place_type` signatures (using partial pooling when visit counts are small) the right framing for Idea #2?
2. Besides synthetic traces, is there any de-identified or sample place+emotion schema the lab expects us to target before IRB-approved data is available?
3. Should the GSoC deliverable focus on offline validation and model design first, or also wire place-instance signatures into `PlaceVisit` and analytics routes?
