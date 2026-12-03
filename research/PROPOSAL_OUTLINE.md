# GSoC 2027 Proposal Outline — DREAMS Idea #6

> **Private working draft (`uaanchorage/GSoC` 12-section template). Rewrite all prose in your own words before sharing with mentors; never copy external proposals verbatim (`Acceptable-and-Ethical-AI-Use-Policy.md`).**

---

## 1) Project Title
Formalizing Multi-Dimensional Place–Emotion Proximity and Temporal Dynamics in DREAMS (GSoC 2027 Idea #6)

## 2) Abstract / Project Summary
*[Rewrite in 3–4 plain sentences in your own words]:*
- DREAMS models how digitized memories and places support recovery, yet its prototype proximity modules (`proximity_calculator.py`, `place_emotion_signature.py`, `proximity_trajectory.py`, `place_narrative_bridge.py`) are largely unwired, still pool emotions by `place_type` (`"any church"`) instead of specific `place_id` (`"this church"`), lack near-duplicate photo matching and language/culture extraction, and use hand-set weights (`0.30 / 0.40 / 0.15 / 0.15`).
- Recent upstream work landed full 5-dimension CHIME storage (`#287`), participant access control (`#367`), and a `place_type` trends dashboard view (`#370`), leaving the multi-dimensional proximity formalism, instance-vs-type separation, image near-duplicate clustering, and time-ordered evaluation open.
- This 350-hour project delivers: **(A)** a formal, unified multi-dimensional proximity specification (geo, hierarchical category, semantic/image near-duplicate, linguistic/cultural, and elapsed-time ordering); **(B)** an empirical offline validation and calibration harness (`LPO`/`LBPO`, partial pooling, chronological testing); and **(C)** incremental, `#367`-protected DREAMS integration (image dedup, `PlaceVisit(place_id, place_type)` adapter, and read-only analytics endpoint).

## 3) Contributor Name
Madhav Zanwar *(fill legal/preferred name)*

## 4) Contributor Email and GitHub ID
- Email: `madhavzanwar13@gmail.com`
- GitHub: `@madhavzanwar` (fork: `https://github.com/madhavzanwar/DREAMS`)

## 5) Potential Mentor(s)
- **Mohamed Abdullah F** (`abdullahfakrudeen2020 -at- gmail.com`)
- **David P. Moxley** (`dpmoxley -at- alaska.edu`)
- *(Note from `#285`: Pradeeban Kathiravelu also asked to be CC'd once a complete proposal draft is ready; avoid cold-emailing rough drafts.)*

## 6) Personal Background (Brief CV)
*(Write concisely in your own words: degree/year, Python/ML/testing background, merged `KathiraveluLab/DREAMS` PRs including `#287` storing `chime_analysis.scores`, `#347`/`#349`/`#351`, and your `research/proximity-validation` prototype.)*

## 7) Project Goals / Major Contributions (Reordered to Match Idea #6)

### Grounded Research Basis (Literature)
- **Place identity vs. place category:** Scannell & Gifford (2010, *J. Env. Psych.*, `10.1016/j.jenvp.2009.09.006`) separate Person, Psychological Process, and Place in place attachment; Duff (2012, *Health & Place*, `10.1016/j.healthplace.2012.07.003`) shows *"enabling places"* in mental-health recovery depend on specific social, affective, and material resources of a particular venue rather than just its generic category; Kaplan (1995, *J. Env. Psych.*, `10.1016/0272-4944(95)90001-2`) models restorative environment dimensions.
- **Time, ordering, and spatial emotion dynamics:** MacKerron & Mourato (2013, *Global Env. Change*, `10.1016/j.gloenvcha.2013.03.010`) and Heller et al. (2020, *Nature Neuroscience*, `10.1038/s41593-020-0636-4`) show with GPS + EMA that momentary affect tracks both location environment and visit ordering/experiential diversity.
- **Near-duplicate photo spots:** Papadopoulos et al. (2011, *IEEE MultiMedia*, `10.1109/MMUL.2010.68`) combine spatial-proximity graphs with visual clustering for geotagged memories; Jakhar & Borah (2025, *Info. Proc. & Management*, `10.1016/j.ipm.2025.104086`) fuse perceptual hashing with deep image embeddings for near-duplicate detection.

### Current Codebase State (Checked Against `main`, `#287`, `#367`, `#370`)
- **`#287` (merged):** `dreams_app/core/sentiment.py` now persists full 5D `chime_analysis.scores` alongside top `label` (legacy posts lack `scores`).
- **`#367` & `#370` (merged):** `authz.py` enforces participant/provider/admin access; `location_analysis.py` renders an HTML `place_type` trend summary at `/user/<target>/location_analysis`, skipping `place_id`, legacy fallback, `volatility`, `detect_recovery_anchors()`, `chime_proximity()`, and all of `proximity_calculator.py`.
- **`proximity_calculator.py` & `vector_store.py` gaps:** `CATEGORY_RELATIONSHIPS` has only 3 pairs (`clinic/hospital`, `church/temple`, `cafe/restaurant`); `linguistic_similarity` is binary (`1.0`/`0.0`); `location_extractor.py` hardcodes `"accept-language": "en"` and drops `language`/`cultural_tags`; CLIP `image_embeddings` are stored in `vector_store.py` (`vector_store.store_vector("image_embeddings", ...)`), never queried; no `pHash`/`dHash` exists; `proximity_trajectory.py` fits OLS slope over visit index `0..n-1` ignoring elapsed time.

### Deliverable A — Formal Multi-Dimensional & Visual Proximity Model
1. **Near-duplicate spot & visual proximity (`digital image processing`):** Fuse GPS radius + `dHash`/`pHash` + existing CLIP `image_embeddings` query in `vector_store.py` to distinguish repeat photos of the same spot (`duplicate_location_id` in `data-model.md`) from distinct venues sharing city/cell coordinates. *(Prototype check: on 9 CC-licensed Wikimedia geotagged JPEGs, `dHash` alone scores `0.391` across 2011/2022 Elizabeth Tower photos at `15 m` while two Seattle photos at `0.000 km` score `0.547`, motivating GPS + `dHash` + CLIP fusion.)*
2. **Hierarchical taxonomy + missing venue classes (`data mining`):** Expand `CATEGORY_RELATIONSHIPS` and Wu-Palmer tree similarity (`category_tree_similarity`), bridging OSM Nominatim raw types (`location_extractor.py`) and `places365_classifier.py` (including missing classes like `police_station`, `mosque`, `synagogue`).
3. **Linguistic & cultural representation:** Replace binary linguistic match with language-family/script partial similarity; extract locale/language signals safely instead of hardcoding `en` only.
4. **Instance (`place_id`) vs. class (`place_type`) with partial pooling:** Separate `place_id` from `place_type` in `PlaceVisit` and shrink sparse venues toward their `place_type` prior: $\hat{\mu}_p = \frac{n_p \bar{y}_p + m \hat{\mu}_t}{n_p + m}$.
5. **Continuous-time & ordering formalism:** Track elapsed-time (`days`) slopes, burst cadence, and visit transition ordering (`A -> B`) alongside `TemporalNarrativeGraph` / `place_narrative_bridge.py`.

### Deliverable B — Empirical Offline Evaluation & Calibration
- **Design:** Leave-One-Place-Out (`LPO`), Leave-Both-Places-Out (`LBPO`, without per-fold `y_mean` intercept), permutation `p`-values, bootstrap 95% CIs, one-dimension-removed ablations, and chronological past→future splits comparing against geo-only (`M0`), type-only (`M1`), and fixed composite (`M3`).
- **Verified baseline prototype numbers (to carry forward & test on real/coordinate data later):**
  - *Partial pooling (Zenodo 10073091, `76` places):* Unpooled `place_only` loses to `type_only` when sparse (`n_obs=1..10`), while `pooled_m10` wins at `half` on both random splits (`0.1117` vs `0.1776` ratings, `ΔJSD = +0.0660 [+0.0467, +0.0865]`, `77.6%` win rate; `0.1387` vs `0.2048` affect, `ΔJSD = +0.0661 [+0.0480, +0.0878]`) and chronological splits (`+0.0559` ratings, `+0.0581` affect, `75.0%` win rate). Naive 180-day recency decay hurt (`0.1753` vs `0.1511` affect), proving decay must be empirically justified.
  - *Cross-place proximity (`LPO` / `LBPO`):* `LPO` signals on the non-coordinate tourism proxy were small (`0.05–0.12`), and corrected `LBPO` CIs for `M4`/`M5` crossed zero (`[-0.022, 0.192]`, `[-0.025, 0.198]`). Next step: benchmark on a coordinate-enabled public proxy (e.g., `LBSLab` CC BY 4.0 check-ins `10.6084/m9.figshare.15000384` or `OSM + Tweets` `10.6084/m9.figshare.21408204.v1`) without claiming recovery validity.

### Deliverable C — Incremental App Integration (Standalone PRs on `KathiraveluLab/DREAMS`)
1. **Step C1:** Pure `PlaceVisit(place_id, place_type, latitude, longitude, timestamp, chime)` adapter with `#287` legacy top-label fallback + partial pooling (zero Flask/Mongo imports).
2. **Step C2:** Wire GPS + `dHash` + `vector_store` CLIP similarity query to tag near-duplicate spots (`duplicate_location_id`) and connect elapsed-time trajectories + `place_narrative_bridge.py`.
3. **Step C3:** Read-only JSON endpoint `GET /api/analytics/place-emotion/<user_id>` protected by `#367`'s `@participant_access_required`, returning privacy-safe `place_id` anchors (high-visit/redacted names per policy), calibrated proximity pairs, and trajectories (complementing, not duplicating, `#370`).

## 8) Expected AI Use
**Declared Level:** **`Moderate`** *(matches Idea #6's Suggested AI Use: `"Moderate"`)*.
- **How AI will be used:** Drafting boilerplate tests, troubleshooting environment/dependency issues, and reviewing edge cases during implementation.
- **Verification & Integrity:** All core algorithms, statistical checks, and prose are written, understood, and explainable by me (`Acceptable-and-Ethical-AI-Use-Policy.md`); every PR is locally tested (`pytest`, `flake8`) and kept small and single-purpose. Research reports and mentor discussions are written in my own words.

## 9) Project Schedule (350 Hours, <= 7-Day Windows)

### 9.1) Community Bonding Period (Pre-Coding Weeks 1–3, <= 7-Day Windows)
- **Bonding Days 1–7:** Review `#367`, `#370`, `proximity_calculator.py`, `vector_store.py`, and `location_extractor.py` with mentors Mohamed Abdullah F and David P. Moxley; finalize canonical `place_id` / `duplicate_location_id` schema and privacy rules.
- **Bonding Days 8–14:** Run literature synthesis & establish data/proxy protocol (confirm whether any de-identified cohort exists; otherwise lock open CC-BY-4.0 coordinate proxies + self-collected EXIF test folder).
- **Bonding Days 15–21:** Agree on taxonomy bridge (`OSM` ↔ `Places365` ↔ `CATEGORY_RELATIONSHIPS`), `M0–M5` evaluation metrics, and `GET /api/analytics/place-emotion/<user_id>` JSON contract.

### 9.2) Development Phase (12 Weeks = 350 Hours, <= 7-Day Windows)
- **Week 1 (Days 1–7, ~29h):** Implement GPS + `dHash` + `vector_store.py` CLIP query helper for near-duplicate photo spot detection (`duplicate_location_id`) + offline JPEG EXIF tests.
- **Week 2 (Days 8–14, ~29h):** Validate spot-dedup precision/recall on geotagged photo test set (resolving false merges from same-city coordinates vs viewpoint variation).
- **Week 3 (Days 15–21, ~29h):** Build unified hierarchical place taxonomy (`category_tree_similarity`, including `police_station` & civic/cultural classes) bridging `location_extractor.py` and `places365_classifier.py`.
- **Week 4 (Days 22–28, ~29h):** Replace binary `linguistic_similarity` with language-family/script table; extract locale/cultural metadata safely in `location_extractor.py`.
- **Week 5 (Days 29–35, ~29h):** Implement pure `posts -> PlaceVisit(place_id, place_type, ...)` adapter with legacy top-label fallback (`#287`) and unit tests (zero DB calls).
- **Week 6 (Days 36–42, ~30h):** Implement hierarchical partial-pooling signature builder (`place_id` shrunk toward `place_type`) and update `detect_recovery_anchors()` / `chime_proximity()` (`place_emotion_signature.py`).
- **Week 7 (Days 43–49, ~29h):** Midterm milestone: upgrade `proximity_trajectory.py` to compute elapsed-time (`days`) slopes alongside visit cadence/gap stats + update tests.
- **Week 8 (Days 50–56, ~29h):** Extend `place_narrative_bridge.py` to support instance-level/pooled signatures and time-ordered transition patterns (`A -> B` episode transitions).
- **Week 9 (Days 57–63, ~30h):** Port & streamline offline validation CLI (`LPO`/`LBPO`, partial pooling, chronological split, geo-only vs calibrated composite) in repo; benchmark on CC-BY-4.0 coordinate proxy (`LBSLab` / `OSM+Tweets`).
- **Week 10 (Days 64–70, ~29h):** Wire `GET /api/analytics/place-emotion/<user_id>` with `#367` `@participant_access_required`, rate/privacy redaction checks, and API tests.
- **Week 11 (Days 71–77, ~29h):** Integration testing across full ingestion → EXIF/CLIP dedup → `PlaceVisit` → trajectory/bridge → API response, plus regression suite pass.

### 9.3) Project Completion, Testing, and Documentation (Week 12, Days 78–84, ~29h)
- **Week 12 (Days 78–84, ~29h):** Finalize `dreams_app/docs/` schema & API reference, research evaluation write-up (honest limits + proxy vs recovery caveat), clean PRs, and final handover report.

## 10) Planned GSoC Work Hours
- **Project size:** **350 hours** (full-time, ~29 hours/week across 12 weeks; aligns with Idea #6).
- **Daily working window (Alaska Time):** *(Fill your exact daily hours converted to **AKDT (UTC-8)** / **AKST (UTC-9)** — e.g., e.g. if working 17:00–22:00 IST (UTC+5:30), note exact overlap in Alaska Time so mentors know when synchronous check-ins work! Remember `Rubrics.md` flags awkward 10pm–6am Alaska hours.)*
- **Cadence & meetings:** Small daily commits/PRs; available for weekly Zoom/Google Meet syncs with mentors.

## 11) Planned Absence / Vacation Days and Other Commitments
*(List any university exams, classes, holidays, or travel between May–August 2027 honestly, or state "None planned; 35 hours/week available throughout the 12-week coding period.")*

## 12) Skill Set & Code Challenge Evidence
- **Skills:** Python, Pytest, Scikit-learn/SciPy/NumPy, Pillow/EXIF digital image processing (`dHash` + CLIP embeddings), data mining/spatial statistics, Flask + MongoDB.
- **Merged PRs in `KathiraveluLab/DREAMS`:** `#287` (full `chime_analysis.scores` persistence), `#347`, `#349`, `#351` *(verify exact numbers & add links)*.
- **Code Challenge / Prototype Evidence:** Fork branch `https://github.com/madhavzanwar/DREAMS/tree/research/proximity-validation`:
  - Digital image processing + GPS check: `research/proximity_validation/exif_place_visit_demo.py` (EXIF GPS extraction + `dHash` near-duplicate check on 9 CC-licensed Wikimedia JPEGs).
  - Data mining & proximity validation: `evaluate.py` (`LPO`/`LBPO`, permutations, bootstrap CIs), `partial_pooling.py`, `temporal_order.py`, `real_data_check.py` (Zenodo `10073091`, 16,156 reviews, `46` unit tests passing).

---

## Open Questions for Mentors (`KathiraveluLab/DREAMS/discussions` — Ask Mohamed Abdullah F, David P. Moxley & Pradeeban)
1. Between **Deliverables A/B (formal multi-dimensional + temporal proximity & offline calibration)** and **Deliverable C (app wiring after `#370`)**, what split best fits the 350-hour summer target?
2. For near-duplicate spot detection (`duplicate_location_id`), would you prefer combining GPS radius + `dHash` + DREAMS's existing `vector_store` CLIP `image_embeddings`?
3. When revealing place-specific (`place_id`) recovery anchors in `GET /api/analytics/place-emotion/<user_id>`, what level of label abstraction preserves `#370`'s privacy standard (e.g., anonymous spot ID + place type + relative score without venue name/coordinates)?
4. Once `uaanchorage` GSoC 2027 dates open, do you prefer the offline evaluation module to test on open coordinate-bearing CC-BY-4.0 proxies (e.g., `LBSLab` check-ins) until any de-identified cohort is ready?
