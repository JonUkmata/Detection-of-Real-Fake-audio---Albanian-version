
# Project State — Albanian Real/Fake Audio Detection

Last Updated: 2026-12-14

<a id="verified-documentation-status"></a>
## Verified status and restart point

The experiment phase closed on 2026-12-10 with the final v1 evaluation and
the exploratory source audits recorded below. Earlier entries preserve the
provisional baseline and pilot history.

| Area | Verified state | Main limit or next step |
| --- | --- | --- |
| Provisional dataset | 500 baseline sentences split 350/75/75, each with Common Voice, MMS-TTS and CosyVoice3 audio. The 1,500 audio paths exist. Normalized text and Common Voice speaker IDs do not overlap between the provisional splits. | Speaker independence is measured by metadata IDs. |
| v1 dataset | 5,000 Common Voice sentences split 4,000/500/500. Each of MMS-TTS, CosyVoice3 and Llafazani has 1,200 assigned train and 150 assigned validation IDs and verified WAVs. | Full-batch listening for train and validation is pending. |
| Final v1 test | Both frozen seed-44 checkpoints scored the same 348 clips. Balanced accuracy was 77.87% for the primary model and 79.89% for the paired model. | Author listening review is pending. See the [final results](#final-v1-test-inference). |
| v1 CNN | 7,200 train and 900 validation clips. Across seeds 42–44, masked pooling improved validation balanced accuracy by 12.04 percentage points on average (sample SD 7.35). | The two seed-44 checkpoints and thresholds were selected in validation before [final scoring](#final-v1-test-inference). |
| Exploratory AASIST | Same 900 v1 validation clips as the frozen primary CNN. Balanced accuracy 45.44% for AASIST and 82.44% for CNN. | Validation was used for threshold selection and reporting. See the [comparison](#aasist-v1-validation). |
| Exploratory WavLM + Nes2Net-X | Same 900 v1 validation clips. Balanced accuracy 62.33%, ROC-AUC 0.667210 and 65/450 false alarms. | Validation threshold selection and reporting. See the [comparison](#nes2net-v1-validation). |
| CNN with masked spectral-band statistics | On the same 900 validation clips, the new CNN needed 5/450 false alarms for 395/450 synthetic detections, compared with 65/450 for the MMS-weighted CNN. At 65/450 the new CNN achieved 92.56% balanced accuracy. | Single-seed exploratory validation result. See the [retraining](#v1-band-stats-cnn). |
| Band-statistics CNN on the 173-pair v1 test subset | The candidate produced 18 or 8 false alarms out of 173, with 168 or 159 synthetic detections. The former application checkpoint produced 48 false alarms and 144 detections. | The local app uses the higher threshold. Measure it on a new independent cohort. See the [paired comparison](#v1-band-stats-test173). |
| Historical baseline CNN | Notebook 12 fixes six provisional checkpoints for seeds 42–44. Mean paired balanced accuracy gains from duration weighting were +5.33 pp in validation and +2.00 pp in the older test. | The provisional test overlaps the v1 test pool. See the v1 exposure audit below. |
| Gemini | The author listened to all 80 pilot WAVs from 25 voices and reported no errors. For the train batch, the author approved all 30 voices. | See the [train batch](#gemini-train-batch--2026-12-09) for generation and audit status. |
| Train-only edge quiet | Seed-42 with-Gemini comparison completed on 900 original validation clips. Balanced accuracy 82.22% → 82.33%. | See the [validation results](#masked-cnn-gemini-edge-quiet-seed42). |
| Exploratory pilots | OpenAI Realtime reached 6/6 and 49/50 AI detections in two distinct pilots. MMS-TTS reached 29/50 for 12–14 words. The Common Voice pilot produced 21/26 false alarms. | Listening is pending for the 50-clip Realtime extension, the 50-clip MMS-TTS pilot and the 26 Common Voice recordings. |
| Omnilingual ASR | Metadata audit verified 597 `aln_Latn` clips from two speaker IDs. | The shortest clip exceeds the v1 input width. See the [audit and proposal](#omnilingual-aln-audit). |
| Possible new sources | Local TikTok material is available for exploratory review. Zani and Azure remain candidate sources. | Confirm provenance, permitted use, labels and a protocol before using external material in an evaluation. |

See the [v1 workflow](README.md#v1-train-and-validation-workflow) for code,
local inputs and validation evidence.

## Project Overview

Bachelor's thesis project focused on detecting AI-generated
versus real human speech in the Albanian language using
Deep Learning.

The intended application is a second look at the origin of a clear Albanian
voice message with one speaker, little background noise, and no music.
A suspicious or threatening message is an example of a case for human review.
The model scores voice origin. Content and risk are assessed by the reviewer.
Social-media audio experiments are closed as exploratory work. The next
evaluation of the intended use case would require labeled voice messages
with documented provenance. The existing v1 results describe the v1 clips.

## Current Phase

The v1 dataset construction and CNN train/validation phase is closed.
Final v1 classifier inference is complete for both frozen seed-44 models.
The metrics were independently recomputed from the saved predictions.
The [full-stack application phase](#phase-07-full-stack) has a working local
implementation in the separate Albanian-Voice-Detection-App repository.
Zëri runs frozen `run_mmgkus9y`, epoch 8, at threshold `0.6450249700538023`.
Port 8001 uses local SQLite and private disk storage with Supabase Auth.
Port 8002 uses the same Auth service, isolated PostgreSQL and private
Storage. A user's consent in Profile controls administrator access to that
user's recordings and reports. The latest interface shows upload progress,
confirmation upon file selection and the overall AI percentage. Clearing the
analysis screen leaves the stored history intact.

The last full application audit passed 13 Django tests, the migration check
and browser flows in Chrome. The real-checkpoint integration reproduced
seven archived labels with maximum absolute score difference
`5.44669182e-08`. The research restart point is an independent evaluation on
labeled Albanian voice messages. The application restart point is a short
private demonstration with test audio, plus verification of actual email
delivery if testers will create accounts. Deployment through an external
tunnel remains a proposal. [Consultation report](reports/zeri_thesis_consultation_2026-12-14.md)

### Historical Phase 1 status

Status: MMS-TTS pilot implementation, technical verification and the author's
manual listening review are complete: 50 reviewed, 47 ratings of 2 and 3 of 1.
Phase 1 remains in progress. The three pilot commits are verified locally and
in fetched origin/main as of 2026-11-12. The approved read-only technical audit
of the 51 linked real recordings is complete. The author's existing export now
documents completed manual audio/text review: 51 reviewed, 51 matches, no differs,
uncertain, pending or recorded playback errors. Notebook 05 was executed from a
clean .venv313 kernel on 2026-11-18, reading a pinned export without audio access.
The exact listening date/order and current browser storage are not independently
verified. Human origin remains unverified. The first baseline CNN is trained
and its validation and held-out baseline test results are documented below.
The final-model v1 split is documented below. Do not start checks or experiments automatically.

Historical handoff (2026-11-18): “03 – Azure TTS Pilot”, considering Azure Speech as a
second generator. Voice availability, access, cost/quota and output terms remain
to be checked before implementation; no Azure generation or spending is authorized
by this documentation handoff.

The local CosyVoice3 Albanian pilot is complete with 50 verified WAVs and
50/50 author ratings of 2/2. The provisional baseline CNN experiments are
closed. Phase 1 remains open for the final dataset design and broader evaluation.
This earlier status predates the v1 train/validation closure.

## Completed

- Created and cloned the GitHub repository.
- Established AGENTS.md and the documentation workflow.
- Created a separate personal thesis development journal.
- Configured Python 3.13.7 using .venv313.
- Configured .gitignore and requirements.txt.
- Installed and verified Librosa 1.0.0.
- Installed and verified PyTorch 2.14.1+cpu.
- Verified dependencies using pip check.
- Completed and pushed the initial setup commits.
- Implemented the read-only, standard-library metadata audit in
  `scripts/audit_common_voice.py`, with 10 synthetic-fixture unit tests in
  `tests/test_audit_common_voice.py`.
- Saved the reference audit in `reports/common_voice_27_sq_metadata_audit.json`.
  It records input TSV SHA-256 hashes, Python version, parser settings,
  counts, speaker concentration and split overlaps.
- Created `notebooks/01_dataset_exploration.ipynb`, reusing the audit module
  and reference JSON, with explanations, aggregate tables and four Matplotlib
  plots: supplied split sizes, validated top-10 speaker contributions,
  training speaker contributions and validated duration distribution.
- Initially executed all 9 notebook code cells using the actual `.venv313` interpreter
  (Python 3.13.7, Matplotlib 3.10.7). The saved runtime output identifies it.
- Added selected plotting/notebook dependency pins to the existing
  `requirements.txt`; no dependencies were installed during this milestone
  finalization. Installed IPykernel: 7.4.0; IPython: 9.18.1; nbformat: 5.11.1;
  jupyter-client: 8.10.0. Notebook execution used jupyter-client; nbclient is
  not installed and was not needed.
- Extended the notebook with normalized unique-text length analysis: 6,355
  nonempty unique texts, no empty texts; min/mean/median/max 1/8.456/9/14
  (mean rounded), P25/P75 6/11. Length is whitespace-unit count; quartiles use
  inclusive linear interpolation. The notebook now has five scientific plots.



## Technology Stack (Planned)

- Python 3.13
- PyTorch
- Librosa / Torchaudio
- Pandas / NumPy
- Scikit-learn
- FastAPI
- React
- Git / GitHub

## Key Decisions

- Python 3.13.7 selected as the primary development environment.
- Python 3.11 retained as a fallback.
- PyTorch 2.14.1+cpu verified for basic CPU operations.
- Local NVIDIA GPU support has not been validated.
- Google Colab GPU is the proposed training environment
  for computationally expensive experiments.
- Maintain shared model and preprocessing code between
  local development and Google Colab.
- Save trained model checkpoints for local inference.
- Use Python modules for reusable audit/parsing logic and notebooks for
  educational exploration and presentation. Retain necessary scientific checks.
- Preserve raw data and the reference audit. Fifty pilot texts are now approved;
  50 synthetic recordings have been generated in a separate pilot batch.
  The later provisional splits and CNN experiments are documented below.

## MMS-TTS Pilot Text Approval — 2026-11-05

- Recorded the user's explicit text-review decisions in the ignored local
  `data/interim/mms_tts_pilot_candidates/candidates.csv`: short ranks 1-15,
  medium ranks 1-20, and long ranks 1-15 are approved. The remaining 30 are
  pending, not rejected and not individually reviewed. Exclusion reasons remain blank.
- Saved the exact original CSV as
  `candidates.before_text_approval.2026-11-05.csv` before updating it.
- Created local `selected_texts.csv` with only the 50 approved rows, preserving
  source columns and order. Local `review_decisions.md` records review scope,
  limitations and file hashes. All these local files remain outside Git.
- Approved quotas: 15 short (2-6 whitespace units), 20 medium (7-11), and
  15 long (12-14). The existing seed-42 candidate ranking was followed;
  no reserve replacement or new random selection was needed.
- This is text approval for the synthesis pilot, not verification of real audio.
  Understandable sentences, titles, phrases and names are accepted.
- Texts remain uncorrected, including grammatical inaccuracies, missing
  diacritics and unmatched quotation marks. This limits interpretation and
  attribution of later TTS errors.
- Pilot texts are planned to be excluded from the thesis final test; no new
  split has been created and final-test isolation has not yet been established.
- Original texts, normalized texts, IDs, order and provenance links are preserved.
  The original generation config and provenance JSON remain unchanged.
- Verification under `.venv313` confirmed exactly 50 approved and 30 pending,
  quotas 15/20/15, 50 unique normalized selected texts, and exact agreement
  between selected rows and approved source rows. The selected groups link to
  51 original recordings. Backup bytes, provenance links, input hashes and
  ignored/untracked status of the local review files were checked.

## MMS-TTS CPU Pilot Batch — 2026-11-05

This section records the generation-time state; the completed listening review
is recorded separately below.

- Implemented `scripts/run_mms_tts_pilot_batch.py`, reusing WAV checks and
  observed-text-edit diagnostics from `scripts/run_mms_tts_cpu_smoke.py`.
  Added synthetic-fixture tests in `tests/test_run_mms_tts_pilot_batch.py`.
- Validated all 50 approved source rows, unique IDs and normalized texts,
  quotas 15/20/15, length bounds and the SHA-256 of `selected_texts.csv`.
  Original texts and CSV order were preserved.
- Executed once with `.venv313`, Python 3.13.7, PyTorch 2.14.1+cpu and
  Transformers 4.57.6. Loaded `facebook/mms-tts-sqi` and its tokenizer once
  from the local cache, both at revision
  `1ff16df5f391884d5ea36627298acb2e68b45be2`.
- Used CPU/float32, safetensors, `trust_remote_code=False`, `model.eval()`
  and `torch.inference_mode()`. Checkpoint parameters remained unchanged:
  speaking rate 1.0, noise scale 0.667, duration noise scale 0.8.
- Seeds are `1234 + zero-based selected CSV row index` (1234-1283), fixed
  immediately before each inference and recorded by candidate ID in the local
  config. This is separate from seed 42 used for candidate selection.
- Results: **50 successful generations, 0 failures**. Total model-forward
  inference time: **118.186 seconds**, excluding loading, tokenization and I/O.
- Outputs are under ignored local `data/interim/mms_tts_pilot_batch_001/`:
  per-candidate WAV, metadata and tokenizer diagnostics; shared `config.json`,
  `results.csv`, `summary.json`, `verification.json`, `listening_review.csv`
  and `LISTENING_GUIDE.md`. The previous smoke outputs remain separate.
- All 50 WAVs were reread and verified as mono float32 at 16,000 Hz, with
  expected sample counts, finite nonempty/nonzero signals and matching hashes.
  No trimming, resampling, loudness normalization or other signal processing
  was applied. Maximum peak amplitude: 0.280033. The sum of `samples_abs_ge_1`
  in the existing `results.csv` is **0**, meaning zero samples with `abs(x) >= 1`.
- Audio durations: total 218.384 seconds; minimum 1.184, mean 4.36768,
  median 4.784, maximum 7.728 seconds. These are technical observations,
  not evidence of intelligibility or naturalness.
- At generation time all 50 listening rows were `pending` in source order,
  with manual ratings and notes blank. Listening was initially deferred.
  Scale: 2 = clear without relying
  on the text; 1 = partly clear, some words require the text; 0 = unintelligible
  or speech absent. Pronunciation, missing/repeated words and naturalness are
  documented separately from intelligibility.
- Separately, the user's assessment of the earlier smoke test was:
  “shumë mirë dëgjohet dhe kuptohet”. This is a user-reported smoke assessment;
  it is not transferred to any batch recording or entered as a batch rating.
- All 29 tests passed, including input validation, seed mapping/order,
  overwrite protection, and preserving successful/partial outputs on failure.
  Independent checks confirmed 50 terminal generation statuses and 50 pending
  listening rows. Input CSVs, provenance, raw TSV hashes, requirements and both
  smoke runs were unchanged. Outputs and checkpoint cache remain outside Git.
- The batch was not rerun for testing. No split creation, classifier training,
  requirements change, commit or push was performed.

## Pilot Milestone Closure — 2026-11-05

Historical implementation/technical closure, before the manual batch review.

- Reviewed the notebook, candidate preparation, smoke/batch scripts, tests and
  existing verification artifacts without regenerating speech or editing data.
  Summary: `reports/mms_tts_pilot_milestone.md`.
- Added seven already-installed MMS-TTS pins to the existing requirements:
  Transformers 4.57.6, huggingface_hub 0.36.0, tokenizers 0.22.2,
  safetensors 0.7.0, PyYAML 6.0.3, regex 2025.11.3 and tqdm 4.67.1.
  Existing pins were preserved; no package was installed or upgraded.
- Historical inventories show 75 -> 82 packages with no existing package
  changed or removed. Current `pip check` passes. All 29 tests pass under
  `.venv313`, and notebook schema validation passes. A clean rebuild remains untested.
- Raw environment inventories and resolver reports contain absolute machine
  paths and are now excluded by `reports/environment/` in `.gitignore`.
  The milestone report contains only aggregate evidence and relative paths.
  The notebook's saved interpreter-path line was made project-relative; no
  scientific code/results were changed and no notebook cells were rerun.
- At that closure, the 50 selected text groups linked to 51 original recording rows, without
  verification of those real recordings. Text inaccuracies remain unchanged.
  This is one model/one declared synthetic voice, with no listening assessment
  of the batch, no classifier experiment and no final dataset split.
- Closure SHA-256 tree comparisons confirmed all 6,564 raw files and all files
  in the candidate, both smoke, batch and checkpoint-cache folders unchanged.
  `git diff --check` passed. The proposed commit files contain no absolute
  machine paths, individual pilot texts or actual speaker identifiers.
- Personal-note entries are supplied in the review response only; no repository
  copies of development-journal.md, technical-decisions.md, experiments.md or
  references.md were created. No Git staging, commit or push was performed.

## Completed Manual Listening Review — verified 2026-11-11

- Read the current local `listening_review.csv`: 50 unique candidate IDs,
  all 50 `reviewed`; 47 ratings of 2 (94%), 3 ratings of 1 (6%), no 0 or blank
  ratings. All three note fields are populated for every recording.
- The evaluator is the project author. The 94% is the proportion assigned
  intelligibility 2 in this pilot, not model/classifier accuracy. Some recordings
  rated 2 still have local pronunciation issues. This is neither MOS nor a
  multi-listener assessment; actual listening/text-reveal order is not proven
  by the CSV. These are subjective listening observations, not objective error rates.
- Confirmed the author's corrections: short-009 has no missing word;
  long-002 records unusual stress; short-008 records an overly short vowel as
  a pronunciation problem, without a missing word. Individual source texts and
  detailed notes remain local and are not reproduced here.
- Verified the eight columns, unique IDs and source order against
  `selected_texts.csv`, and audio paths/generation statuses against `results.csv`.
  Selected original texts agree with per-recording metadata. The reviewed CSV
  SHA-256 is `e83164665011db994ba9ed5caa87c85158e201c26191f66b28fe649c6fbf2516`.
- No audio was regenerated to improve the listening results. Generation-time
  `summary.json`, `verification.json`, metadata and listening guide retain their historical pending
  state; the current review CSV is the source for completed listening results.
  The local HTML page also embeds the initial pending state; browser progress
  and CSV exports are separate from the source CSV, not synchronized to it.
- Current checks: all 29 unit tests pass under `.venv313`; `pip check` and
  nbformat schema validation pass. No notebook cells or model inference were
  rerun. Clean-environment rebuilding and additional independent listening
  remain untested. The next scientific step remains for discussion.

## Authorized Local Commit Preparation — 2026-11-11

Historical authorization and local preparation; the later remote verification
is recorded separately below and does not establish a push date for this entry.

- Verified the existing `albanian-voice-venv313` kernel.json and launched its
  interpreter: both point to the project's `.venv313`, Python 3.13.7. Restored
  only the notebook kernelspec name/display name; no absolute interpreter path
  was embedded. Before/after comparison confirmed identical cells and outputs.
- nbformat validation and `git diff --check` pass. The prior 29/29 unit tests
  and passing `pip check` were not repeated for metadata/documentation changes.
- Known batch I/O limitation remains unfixed: directory creation and metadata
  writing are outside the per-recording error handler, so filesystem errors
  there can interrupt the batch. Review before its next use; no refactor was made.
- The user authorized three explicit local commit groups: notebook; pilot
  scripts/tests, pins and ignore rule; project documentation. No push or new
  scientific experiment is authorized. Data and local review artifacts remain
  excluded from these commits.

## Git Synchronization — verified 2026-11-12

- The user confirmed that the three pilot commits were pushed. Independently,
  a successful `git fetch origin` followed by `git merge-base --is-ancestor`
  confirmed each commit in both local HEAD and the fetched `origin/main`:
  - `784c8e647537869683fcc8302280af3c1b6b4ccb` — text-length analysis.
  - `4835a01eddb4d5654f4516032d87ab5a838a8c11` — MMS-TTS CPU pipeline.
  - `97755d33165b1ec4d9f86e4617e4f8deb519cf59` — pilot/listening documentation.
- The fetched `origin/main` tip was
  `97755d33165b1ec4d9f86e4617e4f8deb519cf59`. This verifies remote reachability
  of the commits at the check, not the exact time or actor of the earlier push.
  No merge, pull, staging, commit or push was performed during this sync.
- README already contained local uncommitted documentation work; it was
  preserved and updated. Historical no-push/pending statements elsewhere refer
  to their dated milestones. Pilot results and the unresolved batch I/O limitation
  remain unchanged. This update performs no real-audio checks.

## Real Pilot Audio: Read-only Technical Audit — 2026-11-12

- Implemented `scripts/audit_real_pilot_audio.py` with synthetic-fixture tests
  in `tests/test_audit_real_pilot_audio.py`. Existing MMS-TTS scripts, requirements,
  notebook and reference audit were not changed. Pre-existing README/report
  documentation edits were preserved.
- The user explicitly approved technical decoding in this step, superseding the
  earlier planning-only boundary for these checks. No listening or transcript
  validation was authorized. Original pilot and Git-sync entries remain historical.
- Verified 50 approved unique normalized-text groups and 51 unique provenance
  clip paths. Each link was checked against validated sentence/speaker metadata,
  complete normalized-text group membership and the representative original text.
  Paths come from existing provenance, not guessed filenames. Texts and speaker
  identifiers are not included in the technical output or public summaries.
- Executed the audit once with `.venv313` (Python 3.13.7), soundfile 0.14.0,
  libsndfile 1.2.2 and NumPy 2.5.4. Decoded in memory as float64 with separate
  channels, without resampling, downmix, trimming, normalization or audio writing.
- Result: 51/51 decoding successes; no missing/empty files, no zero-frame signals,
  no nonfinite samples and no entirely zero channels. All 51 are reported by the
  decoder as MP3 / MPEG_LAYER_III, mono, 32,000 Hz; 7,906,176 decoded frames total.
  These are decoder observations, not guesses from the file extension.
- Decoded duration: total 247.068 seconds; min 2.736, mean 4.844471 (rounded),
  median 4.680, max 8.748. `clip_durations.tsv` explicitly declares `duration[ms]`;
  converted to seconds by dividing by 1000. Decoded-minus-metadata duration is
  exactly zero for all 51 in the stored float comparisons; no tolerance was applied.
- Across the 51 mono channels, absolute peak ranges from 0.068490 to 1.024661
  and RMS from 0.010434 to 0.181871 (rounded). The maximum peak is a measurement,
  not a clipping label. No silence ratio, silence/clipping labels, exclusion
  thresholds, conversions or automatic exclusions were computed or applied.
- Saved the detailed standard-JSON report only under ignored local
  `data/interim/real_pilot_audio_audit_001/audit.json`; SHA-256:
  `3ed94c83d89cdc3490bb331f1707879c42a7d73eae6efda183c841d73518398f`.
  It records all measurements, configuration, decoder versions and before/after
  hashes for 51 audio files and six manifests: selection, provenance, candidate
  config, reference audit, validated TSV and duration TSV. All hashes match.
- JSON uses null plus a reason for undefined channel measurements (no frames
  or nonfinite samples). Empty files, zero frames and all-zero signals have
  distinct statuses. Decoder errors are recorded per file and do not by
  themselves establish corruption; unsupported encodings may also fail decoding.
- Verification: 10 new tests passed; the full existing/new suite passed 39/39.
  Tests cover linkage/count mismatches, channel-wise measurements, known RMS/peak,
  empty/zero/nonfinite cases, continued processing after decoder failure and
  output overwrite protection. Strict JSON validation passed. No real-audio
  second decoding pass, notebook execution or TTS inference was performed.
- Compared with the historical synthetic batch (mono float32 WAV, 16 kHz),
  this real subset has a different decoder-reported format and sample rate.
  These differences may matter to later evaluation design; no classifier or
  source-confound effect has been measured and no conversion policy is approved.
- Technical decoding success does not establish perceptual quality, transcript
  correctness, absence of silence/clipping, or human origin. No audio was played,
  transcribed, excluded or split. The next listening/interpretation protocol
  remains for discussion. The MMS-TTS batch I/O limitation remains unresolved.

## Retrospective Pilot Text Selection Notebook — 2026-11-12

- Created `notebooks/02_pilot_text_selection.ipynb` to connect metadata exploration
  with the existing pilot selection. Its creation date is not the original
  selection date; the local text-approval record is dated 2026-11-05.
- Executed all eight code cells top to bottom in clean `albanian-voice-venv313`
  kernels from both repository root and `notebooks/`, using jupyter-client,
  Python 3.13.7 and Matplotlib 3.10.7. No candidate-generation function was called.
- Assertions verified 80 candidates (25/30/25), 50 approved (15/20/15), 30 pending
  reserves, exact selected/approved field and order equality, unchanged original
  fields against the pre-approval backup, configured seed 42 and category bounds.
  The 50 unique selected normalized texts link to 51 unique recordings
  (16 short, 20 medium, 15 long). No individual texts or identifiers are displayed.
- Checked ten input/evidence hashes before/after; all match. Historical hashes
  are checked against their respective pre-/post-approval files, not against each
  other. The notebook does not rerun random sampling or independently authenticate
  human approval. All inputs must remain available locally.
- nbformat schema and saved-output checks pass: aggregate tables, one Matplotlib
  plot, no cell errors, audio, recording filenames, speaker IDs or personal paths.
  Existing notebook 01, scripts/tests, requirements and experiment artifacts
  were preserved. No notebook 03-05, new tests, model inference or audio audit
  was created/run; README only received the stale real-audio status correction.

## Retrospective MMS-TTS Pilot Notebook — 2026-11-12

- Created `notebooks/03_mms_tts_pilot.ipynb` after the original generation and
  listening work. It connects notebook 02 to model/configuration, smoke/tokenizer
  diagnostics, batch generation, recorded technical verification and author ratings.
- Executed all nine code cells in clean `albanian-voice-venv313` kernels from
  both repository root and `notebooks/`, using jupyter-client, Python 3.13.7
  and Matplotlib 3.10.7. No synthesis pipeline was imported or executed; no WAV
  was read, decoded or rehashed and no real-audio audit was rerun.
- Verified 50 selected IDs/order against results/review, the seed mapping
  1234-1283, per-recording metadata/diagnostics, samples/rates/durations and
  agreement with summary/verification. CSV aggregates reproduce the recorded
  50 successes, 0 failures, 218.384 audio seconds, 118.186245 model-forward
  seconds (rounded) and zero recorded samples with abs(x) >= 1.
- Current review CSV confirms 50 reviewed, ratings 47/3/0 for scores 2/1/0.
  Its recalculated hash matches the historical report reference. Generation-time
  pending fields remain historical; the notebook reports any later review-hash
  difference without replacing the reference. The 94% is not accuracy/MOS/WER.
- Smoke artifacts confirm unchanged recorded input IDs and corrected tokenizer
  text decoding. The equal WAV hashes are compared as stored values only;
  tokenizer decoding is not an audio/transcript check. Original script hash is
  checked against its preserved snapshot rather than the corrected script.
- All 117 manifest/metadata/code hashes match before/after reading. nbformat,
  output/privacy checks and `git diff --check` pass. Saved outputs contain
  aggregate tables and two Matplotlib plots, without individual texts, listening
  notes, speaker IDs, audio filenames, personal paths or embedded audio.
- Existing notebooks 01/02, scripts/tests, requirements and experiment artifacts
  remain unchanged. No notebooks 04/05 or personal-note copies were created.
  One model/voice, one evaluator, uncorrected text, untested clean rebuilding,
  no classifier/final splits and the unresolved batch I/O limitation remain.

## Retrospective Real-audio Technical Review Notebook — 2026-11-12

- Created `notebooks/04_real_audio_technical_review.ipynb`, reading the existing
  real-audio audit and selection/provenance plus synthetic batch metadata/results.
  This is retrospective documentation, not another decoding or audio-hash pass.
- Executed all eight code cells in clean `albanian-voice-venv313` kernels from
  repository root and `notebooks/`, using jupyter-client, Python 3.13.7 and
  Matplotlib 3.10.7. The notebook does not import the audio audit or TTS pipeline.
- Assertions recalculate group/path/status counts and check 50 selected groups,
  51 unique provenance-linked recordings, 51 historical decoding successes,
  MP3/MPEG_LAYER_III, mono/32 kHz, 7,906,176 frames and 247.068 seconds.
  All 51 recorded decoded-minus-metadata differences are exactly zero; there
  are no recorded empty/zero-frame/all-zero/nonfinite signals. Peak range is
  0.068490028-1.024661183 and RMS range 0.010433821-0.181871475 (rounded).
  Peak above 1 is reported without a clipping label or inferred cause.
- Summary status/count fields match individual rows; duration/peak/RMS aggregate
  fields do not exist in the original summary and are calculated from rows now.
  Float consistency uses rel_tol=1e-9/abs_tol=1e-6 for rounding, not quality thresholds.
- Synthetic metadata/results reproduce 50 mono WAV/FLOAT recordings at 16 kHz,
  218.384 seconds, covering the same 50 text groups. These are not 51 paired
  observations; duration totals and shared-bin histograms are unpaired summaries.
  Source/codec/channel/sample-rate differences are potential shortcuts, with no
  measured classifier effect. Common-format conversion would not guarantee
  removal of source traces; no conversion or exclusion policy is introduced.
- Checked all 63 non-audio input hashes before/after, including the audit report,
  six historical manifests and 50 synthetic metadata files; all are unchanged.
  Historical before/after audio snapshots match within the saved report only.
  No audio was opened, decoded, rehashed, transformed, played or generated.
- nbformat, relative links, saved-output/privacy checks and git diff --check pass.
  Outputs contain aggregate tables and two figures; the peak/RMS figure has two
  panels. An initial histogram endpoint rounding failure was corrected by using
  the exact minimum/maximum edges, then both full clean executions passed.
- Real-audio listening, audio/transcript alignment and human-origin verification
  remain unperformed. No thresholds, automatic labels/exclusions, preprocessing,
  classifier, final splits or notebook 05 were created. The batch I/O limitation
  remains unresolved. Existing local changes are preserved; personal notes are
  not updated and no staging, commit or push is performed.

## Existing Real-audio Listening Preparation — verified 2026-11-18

- Inspected the existing `scripts/prepare_real_audio_listening_review.py`,
  `scripts/real_audio_listening_review.html`, their Python/JavaScript tests,
  `notebooks/05_real_audio_listening_review.ipynb`, and the ignored local
  `data/interim/real_audio_listening_review_001/manifest.json` and `index.html`.
  Nothing was recreated and the manifest was not regenerated.
- At this preparation check, notebook 05, the preparation script, HTML template
  and both test files were untracked. The other new work (notebooks 02–04 and the
  real-audio audit code/tests) was also untracked; documentation edits were
  unstaged. The later local commits are recorded below. The successful return-check fetch on
  2026-11-18 found HEAD and origin/main at `97755d33165b1ec4d9f86e4617e4f8deb519cf59`,
  ahead/behind 0/0.
- The existing manifest validates: 51 unique recording IDs/paths and 50 text
  groups, in selected/provenance order. Every original audio path exists; each
  transcript matches its recording's `validated.tsv` sentence and each stable
  ID matches candidate ID plus clip path. This checks metadata linkage and file
  existence, not audible transcript alignment or audio-content integrity.
- Recalculated non-audio source hashes match the stored manifest references.
  The existing index equals the current template populated with that same
  manifest and digest. No audio was opened, decoded, rehashed or played.
- Code inspection confirms separate per-recording answers (`matches`, `differs`,
  `uncertain`), required notes for differences/uncertainty, navigation/progress,
  correction, localStorage persistence and JSON export/import. Import validates
  manifest hash, IDs/order and response fields before asking for confirmation
  to replace browser progress. No community votes are present in manifest rows;
  fresh rows have blank answers. Navigation/playback do not set a rating, and
  playback errors are recorded separately without creating an audio assessment.
- The existing JavaScript test passed with Node v22.15.0 using artificial DOM,
  manifests and isolated in-memory storage: navigation, note validation,
  correction, reload, playback-error separation, unique export, import roundtrip,
  cancellation/mismatch rejection and manifest-hash blocking. All seven focused
  Python fixture tests passed under `.venv313`. These are automated tests, not
  a real browser or playback check; the author's browser/storage was not accessed.
- No `real-audio-review-*.json` export was found in
  `data/interim/real_audio_listening_review_001/`. This does not establish that
  listening has not occurred: browser progress, downloads elsewhere and the
  author's listening remain unverified. Notebook 05 has no saved cell outputs
  and was inspected without execution.
- No blocking problem was found in static/artifact checks or fixture tests.
  Actual browser rendering, original-audio playback, real localStorage behavior
  and download/import dialogs remain for the author to check. Use the same
  browser/profile and `http://127.0.0.1:8765` to recover any existing progress;
  export it before any import. Keep timestamped exports in the ignored review
  folder without overwriting older files. Only this project-state document was
  edited during this verification; no staging, commit or push was performed.

## Final Review and Local Commits — 2026-11-18

- Reviewed the complete new source/tests/notebooks and documentation diffs before
  staging explicit paths. The audit and listening-tool code match the versions
  already verified in this session: 46/46 Python tests at the return check,
  followed by the passing JavaScript fixture test and seven focused Python tests.
  No code changed and no tests were repeated merely for committing.
- nbformat validation passed for notebooks 02–05 without execution. Saved text
  outputs and all five saved plots were reviewed: aggregate data only, without
  individual source texts, actual speaker IDs, listening notes or embedded audio.
  Notebook 05 has no saved outputs and its execution remains unverified.
- Source/output privacy checks found no credentials, personal absolute paths or
  private thesis-note contents in the commit scope. The HTML source is the generic
  template with placeholders; the generated page and manifest remain ignored.
  New-file and tracked diff whitespace checks passed before staging; staged
  whitespace checks also passed for each source/notebook commit.
- Created local commits, in dependency order:
  - `9d14968` — read-only real pilot audio audit and fixture tests.
  - `e409a47` — retrospective notebooks 02–04.
  - `442df5b` — listening preparation script, generic HTML template, Python/JS
    fixture tests and notebook 05.
  This status and the README/milestone workflow updates accompany them in the
  documentation commit. No push is authorized or performed.
- Data, audio, generated review HTML, individual manifests/exports and model
  cache remain outside Git; local commits do not back up these artifacts.
  No TTS, audio audit, decoding, notebook execution or manifest regeneration was
  performed. Browser/playback and real export/import dialogs remain untested;
  the author's listening/progress remain unverified, with no export found in
  the checked review folder at the preparation check.

## Completed Real-audio Manual Review — documented 2026-11-18

- The author supplied the existing JSON export after reporting completion in
  this conversation. Only one export was found in the review folder. Its content
  was validated with the existing `validate_export` mechanism against the local
  manifest; selection did not rely on the filename or timestamp alone.
- Relative export path:
  `data/interim/real_audio_listening_review_001/real-audio-review-2026-11-18T10-26-27-468Z-534dc0e8-2b85-49dc-a17a-2e4efd87a968.json`.
  Recalculated SHA-256:
  `308aa6dff578ae6186ae2826c4e21ae61b781550a51d9a168d17fffed455defd`.
  Manifest file: `data/interim/real_audio_listening_review_001/manifest.json`,
  SHA-256 `0973e42c652994aa96e2c854c4c0eb696846f5a292800c28fb4dc24cda7189cf`.
  File hashes differ conceptually from the canonical payload hash validated inside
  the manifest/export. Individual artifacts remain ignored and untracked.
- Verified from export rows: 51 unique recording IDs, all 51 reviewed and matches;
  0 differs, 0 uncertain, 0 pending and 0 recorded playback errors. IDs/order and
  manifest linkage match all 51 recordings in 50 text groups. No answers were
  created or changed by this documentation work.
- The author assessed audio/text correspondence with the transcript available
  in the page. This is a subjective, single-evaluator review, not classifier
  accuracy, MOS, WER, proof of human origin or an independent transcription.
  `matches` does not establish absence of noise, clipping or other audio problems.
  Zero recorded playback errors does not prove complete interface testing,
  real export/import-dialog coverage or current browser-storage state.
- Documentation/verification date: 2026-11-18. The exact date and order of listening
  are not proven by the export; its filename timestamp is not a listening log.
  The earlier pending/no-export entries above describe the earlier checks.
- Notebook 05 now pins the reviewed relative path and expected SHA-256 and uses
  the existing validator and computed aggregate counts. It will not silently
  select a future export. If the pinned local export is absent, it explains that
  the documented completion cannot be reverified locally, without substituting
  another file or inventing results.
- All four code cells executed successfully in one clean registered .venv313
  kernel (Python 3.13.7), with temporary IPython profile, history disabled and
  an audio-open guard. No notebooks 01–04, audio audit, TTS, browser or playback
  were run. Non-audio input hashes match before/after; saved outputs are only
  aggregate tables plus relative export provenance/hashes. nbformat passes.
- The four existing private note files under the known external `thesis-notes/`
  folder were read and receive append-only follow-ups for technical audit,
  retrospective notebooks and this export-based manual review. Earlier entries
  remain historical. No new bibliography or classifier result is asserted.
- Phase 1 remains in progress. Final dataset design, speaker/text grouping,
  source/channel confounds, additional generators/voices and evaluation protocol
  require discussion. Pilot-text isolation and final splits are not implemented.
  This documentation update is uncommitted; no staging, commit or push is performed.

## Handoff: 03 – Azure TTS Pilot — 2026-11-18

### Completed baseline carried forward

This handoff summarizes the existing documented evidence; it does not rerun or
independently reverify experiments, audio or human assessments.

- MMS-TTS: 50/50 technical generations succeeded.
- Synthetic listening: one evaluator (the author), 47 ratings of 2, 3 ratings of
  1 and none of 0. These are subjective pilot ratings, not accuracy, MOS or WER.
- Real-audio technical audit: 51/51 successful decodings according to the stored
  historical report, not a new decoding pass.
- Real-audio manual review: 51 reviewed/matches according to the pinned author
  export recorded in the preceding section. It assesses subjective audio/text
  correspondence with text available; it does not prove human origin or absence
  of noise, clipping or other problems. Listening date/order and current browser
  storage are not independently established; zero recorded playback errors does
  not prove full interface testing.
- Notebooks 01–05 and the existing README/milestone documentation provide the
  chronological record. Notebooks 02–04 are retrospective; notebook 05 reads the
  pinned export. Their recorded executions are not repeated in this handoff.
- The four personal thesis notes remain outside the repository. Their organization
  and separate document backups were reported completed in the preceding task.
  They were not read or verified in this step. This is not a claim of backup for
  dataset, audio or cache.

The preceding return point was:
“Piloti sintetik dhe shqyrtimi teknik/manual i 51 regjistrimeve reale janë dokumentuar.
Hapi tjetër është diskutimi i strategjisë së zgjerimit të të dhënave dhe i protokollit
të splits pa leakage, përpara gjenerimit të ri ose trajnimit.”
The author now selects Azure Speech as the next generator to investigate within
that discussion; the expansion/split principles remain in force.

### Approved next step — planning, not completed verification

In the new conversation “03 – Azure TTS Pilot”, investigate Azure Speech as the
second generator, with candidate voices `sq-AL-AnilaNeural` and
`sq-AL-IlirNeural`. These are candidates to verify, not a claim of current service,
region or endpoint availability.

Before implementation:

1. Verify current Albanian voice support and availability for the intended
   region/endpoint.
2. Review access/account requirements, pricing/quota and terms for using the
   generated outputs.
3. Discuss a small pilot, its configuration and reproducibility/provenance record
   before deciding implementation or execution.

No service search, package installation, Azure generation, experiment or spending
authorization is part of this handoff. Do not infer permission to incur costs.

### Social-media videos — author collection and required follow-up

The author plans to collect, during free time:

- the original link and profile;
- observation date and views/likes as observed at that time;
- the reason for suspecting AI-generated audio;
- any declared generator and the evidence supporting that attribution.

Labels remain unconfirmed where evidence is missing. Voice resemblance or
AI-generated visuals do not identify the audio generator. These are planned
observations, not an already verified dataset or generator inventory.

**Mandatory return point:** after the Azure pilot is completed and reviewed,
ask the author about the videos and information collected before choosing the
next generator. Do not skip this question or assume that no videos were collected.

### Continuing principles

- Phase 1 remains in progress; no final dataset/splits or trained classifier exist.
- Pilot texts are planned outside the final test, but isolation is not implemented.
- Discuss normalized-text grouping and speaker independence before mass generation.
- Source/channel bias remains open; matching text does not remove it. The MMS
  batch I/O limitation (directory creation/metadata writing outside the individual
  error handler) also remains unresolved.
- Follow Learn → Plan → Implement → Verify → Document → Commit in small steps;
  discuss scientific decisions before implementing or scaling them.

### Local Git checkpoint for this handoff

- Verified local HEAD: `5e8aa33828c0af309c1a3e9ae4d330c2e0d6a515` —
  `docs: record completed real pilot audio manual review`.
  This later commit supersedes the preceding review-documentation entry's
  historical “uncommitted” status; it does not change the recorded results.
- Branch/upstream: `main` / `origin/main`. The working tree and index were clean
  before this handoff edit; only `PROJECT_STATE.md` is changed by this task.
- The stored local `origin/main` is
  `97755d33165b1ec4d9f86e4617e4f8deb519cf59`; local main is ahead 5 / behind 0
  relative to that ref. No fetch or fresh remote check was performed in this
  step; current server state and a push are not inferred.
- This handoff edit remains unstaged/uncommitted. No staging, commit or push is
  performed in this task.

## Verified Metadata Findings

These observations apply to the current local Common Voice 27.0 Albanian
snapshot (`cv-corpus-27.0-2026-09-11`), discovered beneath
`data/raw/common_voice_27_sq/`.

- `validated.tsv`: 6,374 rows, 6,374 unique paths, 147 nonempty speaker IDs,
  and 6,364 exact unique texts.
- Supplied train/dev/test sizes: 2,658 / 1,795 / 1,911 recordings, with
  2 / 7 / 138 speaker IDs. The largest training speaker contributes
  2,009 recordings (75.6%); the other contributes 649.
- Pairwise exact path, speaker-ID and text overlaps are zero. After Unicode
  NFC, case folding and whitespace collapsing, shared unique text counts are
  4 (train/dev), 2 (train/test), and 1 (dev/test). Punctuation and diacritics
  remain significant. These checks do not establish comprehensive leakage safety.
- Ten validated recordings are outside the supplied split union.
- Duration metadata covers 6,553 recordings (9.263 hours); the validated
  subset totals 8.988 hours. These are metadata durations, not decoded audio.
- The 6,374 versus 6,344 discrepancy is reproduced on the current bytes:
  default quote-aware CSV parsing merges physical lines 4,205-4,235 into one
  record, losing 30 rows from the count. Clip manifests require literal quotes
  (`csv.QUOTE_NONE`); sentence-corpus/report tables use `csv.QUOTE_MINIMAL`.
  An earlier file hash is unavailable, so historical byte identity is unproven.

## Verification and Limitations

- At the original audit milestone, all 10 audit tests passed under `.venv313` using:
  `.venv313/Scripts/python.exe -B -m unittest discover -s tests -v`.
- All notebook code cells executed successfully using the registered
  `albanian-voice-venv313` kernel. Audit comparisons, input-hash guards,
  duration coverage and histogram checks passed.
- Notebook schema validation with nbformat passed. Current saved outputs contain five
  compact plots and no cell errors, audio or speaker identifiers.
- Before/after SHA-256 checks confirmed all 6,564 raw files (including audio)
  unchanged, along with the existing audit script, tests and reference JSON.
- `git diff --check` passed; no commit or push was made.
- `pip check` reported no broken requirements. Dependency pins describe
  the relevant installed packages; a clean environment rebuild has not been tested.
- Metadata analysis does not verify audio quality, decoding, sample rate,
  waveform duplication or human origin. Speaker IDs are not verified identities.
- Demographic metadata is incomplete/self-declared. Speaker and source/domain
  imbalance limit representativeness; the notebook does not recompute the earlier
  source join. No classifier performance or generalization has been measured.
- Personal thesis notes remain outside the repository; documentation handoff
  is supplied for review rather than creating repository copies.



## Historical CosyVoice3 planning snapshot

This section records the plan before the local pilot was run.

### Current Task

Plan the CosyVoice3 Albanian pilot. Azure Speech is paused because of access
constraints, and the Azure pilot did not take place. The author's preliminary
listening indicated good intelligibility, with observations about the rhythm of
“Ai” and the intonation of “guri”.

The plan reuses the 50 existing MMS-TTS pilot texts, with 25 assigned to Female
and 25 to Male. Assignment by `text_id` is the next planning step. Preserve
existing pilot evidence and personal notes. No exclusion thresholds, conversions,
automatic exclusions or final dataset have been approved. Do not play audio,
run ASR, validate transcripts, transform files or start inference automatically.

### Return Point

Vazhdo me planifikimin e pilotit CosyVoice3 Albanian duke caktuar zërin Female
ose Male për secilin `text_id` të 50 teksteve ekzistuese të pilotit MMS-TTS,
me nga 25 për secilin zë.

Autori konfirmoi se ende nuk ka mbledhur video. Nëse piloti Azure rifillon,
pyete autorin për videot dhe të dhënat e mbledhura pas përfundimit dhe
shqyrtimit të atij piloti, përpara zgjedhjes së gjeneratorit pasues.

### Next Steps

1. Assign Female or Male by `text_id` for the 50 existing MMS-TTS pilot texts.
   Verify that each text is assigned once and that the allocation is 25/25.
2. Agree on the CosyVoice3 pilot configuration, provenance record and review
   protocol before execution. Carry the preliminary observations about “Ai”
   and “guri” into the listening review.
3. If Azure Speech access is resolved and the pilot resumes, revisit the
   prerequisites in the Azure handoff. After that pilot is completed and
   reviewed, ask the author about the videos and any evidence collected.
4. Discuss speaker/text grouping, pilot-text isolation and source/channel bias
   before mass generation or training. No final splits or classifier exist.

## CosyVoice3 Albanian pilot closure — 2026-11-26

### Method and provenance

- Reused the same 50 approved MMS-TTS texts so the two listening summaries
  can be compared by ID without changing the text set. Original wording and
  punctuation were preserved. The manifest assigns 25 samples to the built-in
  Female voice and 25 to Male.
- The earlier Hugging Face Space trial yielded 11 verified WAVs. Its
  `batch_log.jsonl` contains 15 submission events, 11 verification events
  and four error events, including ZeroGPU quota/rate-limit errors. The 11
  WAV hashes match the log. This preliminary evidence stays separate from
  the local batch. Azure Speech remained paused because of access constraints
  and produced no pilot outputs.
- Local Windows inference used the isolated `local_cpu_smoke/.venv` with
  Python 3.13.7, PyTorch 2.8.0+cpu, Transformers 4.57.6 and four PyTorch
  threads. It reused the Space's inference code and built-in voices, with
  Gradio and ZeroGPU omitted. The Albanian LLM checkpoint was expanded
  losslessly from BF16 to a cached float32 checkpoint for local loading.
- Pinned revisions:
  - Space `nardi/cosyvoice3-albanian-tts` — `8b9d1cd45f27758329209ad7fdc2593dd5ac7f44`
  - LLM `nardi/cosyvoice3-albanian-llm` — `e1c39acf75f86696c4ce936ec939dc360819dcc3`
  - Acoustics `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` — `29e01c4e8d000f4bcd70751be16fa94bf3d85a18`
- CPU float32, speed 1.0, temperature 0.8, top-p 0.8, top-k 25 and
  seed 1986 per sample. The local batch runner verified existing results
  before reuse and saved per-sample status, timing and SHA-256 in manifest
  order. The three reused WAVs are `mms-short-012`, `mms-medium-001` and
  `mms-long-001` from the two local trials.

### Verified results and interpretation

- `data/interim/cosyvoice3_albanian_pilot/local_cpu_batch_001/` contains
  50 WAVs for 50 unique IDs, split 25 Female / 25 Male, with 47 new
  generations and three byte-identical local reuses. The closure matched
  report, manifest, source texts and both listening CSVs by ID and order.
  All 50 WAVs decoded as mono float32 at 24 kHz, with finite nonzero signal
  and matching duration and SHA-256. Total batch wall time was 53 min 20.52 s,
  including 53 min 00.49 s spent on the 47 new generations and one model load
  of 7.09 s. The recorded timings are from the batch run.
- The author rated 50/50 CosyVoice3 samples 2/2. The MMS-TTS listening CSV
  records 47/50 rated 2/2 and three rated 1/2. Both reviews used the 0–2
  intelligibility rubric and the same 50 source texts. CosyVoice3 displayed
  text, while the MMS-TTS interface initially hid it. The exact listening
  sequence and text use are unverified. Treat the results as one listener's
  descriptive pilot ratings. Detector performance remains unmeasured.
- The CosyVoice3 CSV and page record agree, including both original notes:
  - `mms-medium-011`: “me duket qe ne pergjethsi keta gjenratoret nuk rrespektoj fort shenjat e pikesimit”
  - `mms-long-010`: “pleqt e tha si 'plekt'”
  The punctuation comment is a qualitative impression, without a count of
  punctuation errors. The pronunciation note records one perceived instance.
- The two TTS pilots also differ in their voice setups and sample rates
  (MMS-TTS 16 kHz, CosyVoice3 24 kHz). Source/channel bias, output and
  redistribution rights, speaker/text grouping, and final-test isolation
  remain open. No final dataset, splits or trained detector exist.
- The localhost review tool verifies the input identities and WAV hashes,
  records ratings and notes in a separate JSON file and exports the local
  review CSV. The batch, its reports, the review files, model assets, isolated
  environment and preliminary HF artifacts are under ignored `data/interim/`.
  See [README](README.md#local-cosyvoice3-albanian-listening-review) for the
  review command.

For the thesis, use the text matching, sampling and review protocol in
Methodology, the pinned CPU pipeline and validation in Implementation, the
descriptive counts in Results, and the review and dataset constraints in
Discussion and Limitations.

## Provisional dataset split verification — 2026-11-27

- Manifest: `data/interim/provisional_split_1500_001/manifest.jsonl`.
  SHA-256: `d1f6a7d08056fc0ea76a0bfc34c528b280b518e588eaed5ad58ed618581925f8`.
  The split report is `raporti_i_kontrollit.md` in the same directory.
- The source `validated.tsv` has 6,375 physical lines including its header
  and 6,374 distinct clip paths under literal-quote TSV parsing
  (`csv.QUOTE_NONE`). Default quote-aware parsing merges physical lines
  4,205–4,235 into one record and yields 6,344 on the current source bytes.
  The manifest uses the 6,374-record validated pool. Eligibility requires
  nonempty text and sentence/speaker IDs, a local clip and positive metadata
  duration. There are 6,355 normalized texts after NFC, casefold and whitespace
  collapse. The representative clip minimizes downvotes, then maximizes
  upvotes, with the filename as the final tie-breaker.
- Full split counts are 1,050/225/225 and nested baseline counts are 350/75/75.
  Both pass all pairwise normalized-text and Common Voice `client_id` overlap
  checks. The 75 baseline test rows are the shared test. All 50 pilot texts are
  in full train, 20 are in baseline train, and held-out splits contain none.
- For those 20, both local pilot batches match the exact source text, recorded
  model settings and WAV hashes. Read-back checks passed for all 40 WAVs.
  MMS-TTS uses its pinned CPU float32 configuration at 16 kHz. CosyVoice3
  uses its pinned CPU float32 configuration at 24 kHz with the recorded voice
  assignments. The 20 MMS-TTS samples each received 2/2 in the pilot review.
- A separate baseline synthesis configuration has yet to be established.
  With one synthetic clip per baseline text per model and the verified pilot
  settings carried forward, 20 clips per model are available for reuse and
  480 new clips per model are needed (330 train, 75 validation, 75 test).
  Reassess reuse against any changed settings. The manifest hash records the
  verified provisional split. Generation and training are pending review.

## Baseline CNN smoke test — 2026-11-27

- [Notebook 06](notebooks/06_baseline_cnn_smoke_test.ipynb) verified the training
  pipeline in a restarted `albanian-voice-venv313` kernel with Python 3.13.7
  and PyTorch 2.14.1+cpu. It used the pinned manifest above and the 20 existing
  baseline-train pilot texts. All 60 clips decoded (20 Common Voice, 20 MMS-TTS,
  20 CosyVoice3). Mono 16 kHz preprocessing yielded a finite log-Mel tensor
  of shape `(60, 1, 64, 875)`, with time padding and no truncation.
- The binary CNN (20 real and 40 synthetic inputs) completed one pass in five
  batches of 12, with seed 42, Adam learning rate 0.001 and BCEWithLogitsLoss.
  The step losses were 0.63470721, 0.63263482, 0.70324183, 0.67967564 and
  0.62887216. All six parameter tensors changed, with a maximum absolute
  change of 0.00467081 over 1,265 scalar parameters.
- The CLI reproduced the notebook results with
  `.\.venv313\Scripts\python.exe -B -m scripts.baseline_cnn`. All 52 Python
  tests passed at this checkpoint. A Jupyter progress-widget warning did not
  interrupt the run. The trial used only train and measured training mechanics.
  Classifier performance remains unmeasured.

## Baseline TTS probe listening approval — 2026-11-27

Jon reported that he listened to and approved all six WAVs from
`data/interim/baseline_tts_batch_001`. The three baseline-train texts have
5, 9 and 13 words, with one WAV per text from MMS-TTS and CosyVoice3.
The local `verification.json` records six successful decodes and six skips
with unchanged hashes on the repeated probe command.

## MMS-TTS baseline batch — 2026-11-27

- Completed `data/interim/baseline_tts_batch_001` for MMS-TTS using the fixed
  manifest. Reused 20 verified pilot WAVs and 3 verified probe WAVs, all from
  train. Generated and verified 477 new WAVs (327 train, 75 validation and
  75 test). The final audit found one verified WAV per baseline text
  (350/75/75), with zero missing or failed IDs.
- Used the pinned `facebook/mms-tts-sqi` revision
  `1ff16df5f391884d5ea36627298acb2e68b45be2`, CPU float32, speaking rate
  1.0, noise scale 0.667 and duration noise scale 0.8. WAVs are mono float32 at
  16 kHz. Per-text seeds 1237–1713 follow the three probe seeds in fixed
  manifest order. Each new WAV has adjacent JSON with text ID, settings,
  timing and SHA-256.
- Command `.\.venv313\Scripts\python.exe -B -m scripts.run_baseline_mms_tts`.
  The run took 20 min 15 s. A separate final audit re-decoded and re-hashed
  all 500 files and confirmed the unchanged manifest and probe WAVs.
  The batch report `mms_tts_baseline_report.json` indexes all 500 paths
  and has SHA-256
  `db9aea2f95939a9c748074f724e6e3ca9d0561e5c2fe87b739f83790ee41a826`.
  The per-item log is `mms_tts_progress.jsonl` in the same directory.

## CosyVoice3 baseline batch

- Completed the local CosyVoice3 baseline with the pinned manifest and verified
  probe settings. Reused 20 pilot WAVs and 3 probe WAVs from train. Generated and
  verified 477 WAVs (327 train, 75 validation, 75 test). The final baseline has one
  verified WAV per text (350/75/75) with zero missing or failed IDs.
- Used the pinned pilot revisions, CPU float32, seed 1986, speed 1.0,
  temperature 0.8, top-p 0.8 and top-k 25. WAVs are mono float32 at 24 kHz.
  Female/Male counts were 175/175 in train, 38/37 in validation and 37/38 in test.
- The batch took 5 h 23 min 20 s with 0 per-ID retries and 0 worker
  restarts. A separate audit decoded and re-hashed all 500 WAVs. The manifest
  and probe bytes stayed unchanged.
- The local report is `data/interim/baseline_tts_batch_001/cosyvoice3_baseline_report.json`.
  SHA-256 `398a09dfa7f47451ec2a345e88521bc8811a6ebdf1141fc748403ab77d3bdf82`. The adjacent `cosyvoice3_progress.jsonl` records
  starts, attempts, timestamps and terminal status. The independent audit is
  `cosyvoice3_final_audit.json`.

## Baseline audio manifest audit — 2026-11-27

- The 500 baseline texts now have 1,500 audited audio rows, with exactly one
  Common Voice MP3 labeled `njeri`, one MMS-TTS WAV and one CosyVoice3 WAV
  both labeled `AI` per text. All three share the existing sentence split.
  Each source has 350 train, 75 validation and 75 test clips. The overall
  split has 1,050/225/225 clips, including 225 clips for the 75 shared-test texts.
- All 1,500 distinct paths exist and decoded as finite, nonempty, nonzero
  signals. All 1,000 synthetic SHA-256 hashes, decoded frame counts and
  durations matched their respective synthesis reports. The 500 decoded
  Common Voice durations matched the sentence manifest at millisecond
  precision. The pre-read MP3 frame estimate exceeded the returned frame count
  by 240–778 frames. The audit uses decoded frames divided by sample rate.
- Durations in seconds, with median, middle 50% and range:
  Common Voice 5.184 (4.167–6.228, 2.160–12.096), MMS-TTS 3.920
  (2.876–5.184, 0.320–8.464) and CosyVoice3 3.080 (2.080–4.080, 0.440–7.480).
- The separate audio manifest is
  `data/interim/baseline_audio_1500_001/audio_manifest.jsonl` with SHA-256
  `10314d8645bf15420923678dd20d61a3a8cd9477358779f202fc9a1ecd1618dd`.
  Its adjacent `audio_audit.json` records the input digests, counts and
  duration distributions. The sentence manifest and synthesis reports retained
  their prior hashes. The build command was
  `.\.venv313\Scripts\python.exe -B -m scripts.build_baseline_audio_manifest`.
  This stage ends at dataset verification.

## Shortest baseline audio listening observations — 2026-11-28

Jon reported three observations among the five shortest WAVs per generator.
In MMS-TTS sample 2 (0.352 s), the letters in “Gj” sounded separate.
In MMS-TTS sample 4 (1.040 s), “Kruma” sounded like “Kowa” to Jon.
CosyVoice3 sample 6 (0.440 s) was incomplete. Jon heard an unclear fragment
that sounded like “persiaj”. The technical cause remains unconfirmed.
The other seven samples have no reported assessment. The sentence IDs,
WAV paths and splits were verified against the baseline audio manifest.
See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-shortest-audio-listening).

## First baseline CNN training — 2026-11-28

- [07_baseline_cnn_training.ipynb](notebooks/07_baseline_cnn_training.ipynb) ran end to end in a fresh
  Python 3.13.7 kernel using PyTorch 2.14.1+cpu on CPU.
  The run used 1,050 train and 225 validation clips. The 225 test audio files
  are reserved for final evaluation. Only their manifest metadata was read.
- Reused SmallCNN and the 16 kHz, 64-band log-Mel pipeline from Notebook 06.
  Used 8 epochs, seed 42, batch size 24, 4 CPU threads, Adam with
  learning rate 0.001 and BCEWithLogitsLoss. All inputs used 1,301 time
  frames with padding and no truncation.
- Checkpoint and threshold were selected by validation balanced accuracy.
  Checkpoint ties favored lower validation BCE and then the earlier epoch.
  Epoch 8 was selected at threshold 0.66357284 with balanced accuracy
  63.33%, accuracy 62.67%, human recall 65.33% and AI recall 61.33%.
  The confusion matrix was [[49, 26], [58, 92]] with rows as actual labels
  and columns as predicted labels, both ordered human then AI. False human
  predictions were 33/75 MMS-TTS and 25/75 CosyVoice3. These metrics describe
  the validation data used for selection.
- Checkpoint `runs/baseline_cnn/run_p36qsvdo/checkpoint.pt`.
  History and run metadata `runs/baseline_cnn/run_p36qsvdo/training_history.json`.
  Both store the threshold, seed and manifest SHA-256
  `10314d8645bf15420923678dd20d61a3a8cd9477358779f202fc9a1ecd1618dd`.
  All 63 Python tests passed. Reloading the saved weights reproduced the
  validation confusion matrix and both generator error counts.
  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-cnn-training).

## Baseline CNN held-out test evaluation — 2026-11-28

- Evaluated 225 held-out test clips (75 per source, 75 shared sentences) on
  CPU with the epoch-8 checkpoint. Used the saved threshold 0.6635728352484573
  (0.66357284 rounded) and the same log-Mel preprocessing as training.
  Verified the manifest SHA-256 against the training history and verified all
  225 audio hashes. The selected model and threshold were fixed before this run.
- Test balanced accuracy was 63.33% and accuracy was 59.56%.
  The confusion matrix was [[56, 19], [72, 78]] with actual labels as
  rows, predicted labels as columns and label order njeri, AI. Correct by source:
  Common Voice 56/75, MMS-TTS 31/75 and CosyVoice3 47/75.
- Metrics and per-audio predictions are in `runs/baseline_cnn/run_p36qsvdo/test_predictions.json`.
  The predictions use the unique relative manifest path as the audio ID and
  also store the sentence and text IDs. Report SHA-256
  `c3858665aef4217f83a25478525208f3da61d33477bc821732e9ac489c9743b4`.
  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-cnn-test).

## Duration-only logistic regression diagnostic — 2026-11-28

- Fit an unweighted, L2-regularized logistic regression (lbfgs, C=1.0)
  on the 1,050 train clips, with decoded duration in seconds as the sole
  feature. Used the audited per-clip `audio_seconds` and binary labels
  from the audio manifest. Verified its SHA-256 against the audit and CNN
  training history and checked frames divided by sample rate for all
  1,275 train and validation clips.
- On 225 validation clips at the fixed AI probability threshold of 0.5,
  balanced accuracy was 67.33%, 4.00 percentage points above the CNN's 63.33%
  on the same validation data. The confusion matrix was [[33, 42], [14, 136]],
  with actual labels as rows, predicted labels as columns and label order
  njeri, AI. Human recall was 44.00% and AI recall was 90.67%.
- Duration alone has predictive value in this split. How much the CNN
  relies on duration remains open. The test split was held out from
  this diagnostic. See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-duration-logistic).
- [08_duration_diagnostic.ipynb](notebooks/08_duration_diagnostic.ipynb) reproduced the result end to end
  in a fresh Python 3.13.7 kernel. It records input hashes and library versions,
  per-source duration statistics for train and validation, and a train histogram.
  The median paired differences (synthetic minus Common Voice) were -1.128 s
  for MMS-TTS and -2.022 s for CosyVoice3 in train, and -1.468 s and -2.188 s
  in validation. Pairing used the same sentence ID within each split.
  The notebook verified the documented confusion matrix and balanced accuracy.
  The regression used a fixed threshold of 0.5 and the CNN used 0.66357284,
  rounded, selected on validation.

## Duration-matched validation diagnostic — 2026-11-28

- Fixed the maximum absolute decoded-duration difference at 0.5 s before
  inference. Matched Common Voice audio to each generator separately by
  sentence ID within validation. The filter yielded 9/75 MMS-TTS pairs and
  2/75 CosyVoice3 pairs. Saved IDs and signed differences in
  `runs/baseline_cnn/run_p36qsvdo/validation_duration_pairs_0p5s.json` (SHA-256
  `68848195a6905b97a9d3953a24a7ee863148a1c3bf54502e48786f05a9c34866`).
- Both models used identical clips within each group. Used the existing
  logistic coefficients with threshold 0.5 and the epoch-8 CNN checkpoint
  with threshold 0.6635728352484573. No model was fitted during this comparison.
  In MMS-TTS, the logistic model got 3/9 human and 5/9 synthetic clips correct,
  and the CNN got 6/9 and 2/9. Both reached 44.44% balanced accuracy.
  In CosyVoice3, the logistic model got 1/2 human and 1/2 synthetic clips
  correct, and the CNN got 2/2 and 0/2. Both reached 50.00%.
- Results are exploratory given the small number of pairs. Test was outside
  this diagnostic. See [Notebook 08](notebooks/08_duration_diagnostic.ipynb) and
  [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-validation-duration-pairs).

## MP3 robustness diagnostic — 2026-11-28

- [Notebook 09](notebooks/09_mp3_robustness.ipynb) ran end to end in a fresh kernel.
  Compared 150 validation synthetic clips (75 per generator) before and
  after MP3 encoding of the same 16 kHz mono signal. Used LAME 3.100 via
  SoundFile 0.14.0 and libsndfile 1.2.2 at fixed 80 kbps CBR. The notebook
  records the encoder call and verifies bitrate in every MPEG frame.
  All 150 decoded sample lengths matched.
- Used identical log-Mel settings and the epoch-8 CNN with the saved
  threshold 0.6635728352484573. No audio flipped in either direction.
  AI recall stayed at 42/75 (56.00%) for MMS-TTS and 50/75 (66.67%)
  for CosyVoice3. The AI score changed numerically for 150/150 clips.
  This result covers the validation synthetic clips and one codec setting.
  Test was outside the diagnostic.
- Per-audio predictions, score changes and paths to the separate MP3
  copies are in `runs/baseline_cnn/run_p36qsvdo/mp3_robustness_80kbps/predictions.json`.
  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-cnn-mp3-robustness).

## Training duration weighting proposal — 2026-11-29

- Counted all 1,050 train clips in one-second intervals using the decoded
  durations verified in Notebook 08. Proposed a symmetric target over the
  intervals with both classes by averaging the two within-overlap class
  distributions and weighting each class/bin by target share divided by its
  observed share. Clips in single-class intervals keep unit weight.
- Overlap covers [2, 9) s and contains 344 human and 592 AI clips.
  The two reweighted distributions agree within overlap. Overall histogram
  total variation drops from 0.3743 to 0.1543. Total weight remains 350 for
  human and 700 for AI. The single-class intervals contain 108 AI clips
  below 2 s and six human clips at 9 s or above.
- MMS-TTS receives 387.03 of the 700 AI weight units (55.29%) and CosyVoice3
  312.97 (44.71%). The largest weight is 3.0814 for four MMS-TTS clips in
  [8, 9) s. This is a train-only proposal. The tables and formula are in
  [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-duration-weighting-proposal).

## Duration-weighted CNN training — 2026-11-29

- [Notebook 10](notebooks/10_duration_weighted_cnn.ipynb) ran in a fresh kernel. Matched the original
  CNN configuration and runtime, with 1,050 train and 225 validation clips,
  seed 42 and eight epochs. The verified bin table retained unit weight in
  single-class bins and reproduced maximum weight 3.0814.
- Applied the sample-weighted BCE mean within each train minibatch.
  Validation used the original unweighted loss, threshold search and
  checkpoint selection. Reloading both checkpoints reproduced the saved
  validation metrics. Test audio was outside this experiment.
- Validation balanced accuracy was 63.33% for the baseline
  and 71.33% with weighting (+8.00 percentage points).
  The chosen weighted checkpoint was epoch 8 at threshold
  0.6666804025040813. The weighted confusion matrix was
  [[44, 31], [24, 126]] (actual rows, predicted columns, njeri then AI).
  Correct by source: Common Voice 44/75,
  MMS-TTS 51/75 and CosyVoice3 75/75.
- The full weighting rule also changed generator contributions to 55.29%
  MMS-TTS and 44.71% CosyVoice3 of the AI weight. The validation result
  combines both effects. Artifacts are under `runs/baseline_cnn_duration_weighted/run_f3gc1_zw`.
  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-duration-weighted-cnn).

## Duration-weighted CNN seed comparison — 2026-12-01

- [Notebook 11](notebooks/11_duration_weighting_seed_comparison.ipynb) ran end to end from a fresh Python 3.13.7 kernel.
  It reloaded both seed-42 checkpoints and reproduced the saved validation
  metrics and classes for all 225 clips. The largest baseline score difference
  was approximately 1.35 × 10⁻⁸. The weighted scores matched exactly.
- Both variants trained for eight epochs each at seeds 43 and 44 using the
  same pinned manifest, preprocessing and configuration as Notebook 10.
  Within each new pair, checkpoint metadata confirms identical initial
  model state and training order in all eight epochs by SHA-256. The train BCE
  weighting was the sole experimental change. Checkpoint and threshold
  selection reused the original validation procedure. Zero test audio was decoded.

The source columns show correct clips from baseline to weighted.

| Seed | Baseline | Weighted | Δ (pp) | Common Voice | MMS-TTS | CosyVoice3 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 63.33% | 71.33% | +8.00 | 49/75 → 44/75 | 42/75 → 51/75 | 50/75 → 75/75 |
| 43 | 63.33% | 68.00% | +4.67 | 49/75 → 47/75 | 42/75 → 41/75 | 50/75 → 69/75 |
| 44 | 62.67% | 66.00% | +3.33 | 49/75 → 49/75 | 40/75 → 38/75 | 50/75 → 62/75 |

The mean paired change in validation balanced accuracy was +5.33 percentage
points, with a sample standard deviation of 2.40 percentage points across the
three seeds. Common Voice lost five correct classifications at seed 42 and
two at seed 43, with the same count at seed 44. CosyVoice3 gained correct
classifications at all three seeds. The pairs shared one validation split.
Weighting changes relative generator contributions as well as the duration
distribution in train.

The [summary](runs/duration_weighting_seed_comparison/comparison_36qubg_o/summary.json) indexes the validation predictions
and metrics, and the comparisons link to all checkpoints and their
training histories. See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-duration-weighting-seeds).


## Duration-weighted CNN test evaluation — 2026-12-01

[Notebook 12](notebooks/12_duration_weighting_test_evaluation.ipynb) ran end to
end in a fresh Python 3.13.7 kernel. Before inference it verified the pinned
manifest and the SHA-256 of each of the 225 test files, and saved the checkpoint
paths, hashes and full-precision validation thresholds for all six models.
Every model used the same 225 files in manifest order, with the training
log-Mel pipeline. All weights and thresholds stayed fixed.

The seed-42 baseline had already been evaluated on this test on 2026-11-28.
The rerun matched the archived checkpoint, threshold, manifest, metrics and
all 225 predicted labels. The largest absolute probability difference was
approximately 1.36 × 10⁻⁸.

Confusion matrices use true labels as rows and predictions as columns, both
ordered human then AI. Source columns count correct predictions out of 75.

| Seed | Variant | Balanced accuracy | Confusion matrix | Common Voice | MMS-TTS | CosyVoice3 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 42 | Baseline | 63.33% | [[56, 19], [72, 78]] | 56 | 31 | 47 |
| 42 | Weighted | 63.67% | [[35, 40], [29, 121]] | 35 | 46 | 75 |
| 43 | Baseline | 63.33% | [[56, 19], [72, 78]] | 56 | 31 | 47 |
| 43 | Weighted | 66.33% | [[50, 25], [51, 99]] | 50 | 31 | 68 |
| 44 | Baseline | 63.00% | [[56, 19], [73, 77]] | 56 | 30 | 47 |
| 44 | Weighted | 65.67% | [[54, 21], [61, 89]] | 54 | 28 | 61 |

Weighted minus baseline balanced accuracy was +0.33, +3.00 and +2.67
percentage points for seeds 42, 43 and 44, respectively. The mean paired
change was **+2.00 percentage points**. Correct Common Voice predictions fell
by 21, 6 and 2 clips, while correct CosyVoice3 predictions rose in all
three pairs. All pairs used the same provisional test split.

The [fixed configuration](runs/duration_weighting_test_evaluation/evaluation_nub90s4n/fixed_config.json),
[metrics](runs/duration_weighting_test_evaluation/evaluation_nub90s4n/metrics.json)
and [per-audio predictions](runs/duration_weighting_test_evaluation/evaluation_nub90s4n/predictions.json)
are saved locally. A separate check verified the six checkpoint hashes and
recomputed metrics from the 1,350 saved decisions.
See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#baseline-duration-weighting-test).

## Gemini TTS six-sentence pilot — 2026-12-01

- Prepared a local pilot under `data/interim/gemini_tts_pilot_001/` using
  the six requested original texts from the approved MMS-TTS selection.
  The configuration uses the direct Gemini Developer API, model
  `gemini-3.8-flash-lite-tts`, built-in voice `Kore` for every sample
  and the supplied Albanian delivery instruction.
- The authenticated API run generated five WAVs before `mms-long-002`
  returned HTTP 429. A subsequent request for that sample alone succeeded
  with the saved settings. The pilot now contains all six WAVs. Both outcomes
  for `mms-long-002` are recorded in `status.json`.
- All six saved files decoded as mono PCM16 WAV at 24 kHz and contained a
  nonconstant signal. An independent SoundFile read checked sample counts,
  durations and SHA-256 hashes against the per-sample metadata. Jon listened
  to the five available samples and reported a very positive overall
  impression of the initial five. Jon then submitted individual ratings for
  all six samples. He marked 6/6 complete and 6/6 intelligible, with all
  notes fields blank. The ratings are saved in `listening_review.json` with
  the verified WAV hashes.
  The local `status.json` records the generation outcomes and WAV filenames.
  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#gemini-tts-six-sentence-pilot).

## Gemini on the existing baseline test sentences — 2026-12-01

- Jon marked all six pilot clips complete and intelligible. The user then
  authorized a 75-sentence batch with the same Gemini model, Kore voice
  and Albanian delivery instruction. The batch uses the original baseline
  test text and IDs from the pinned sentence manifest. Each ID links to the
  corresponding Common Voice clip in the pinned baseline audio manifest.
- This evaluates a generator omitted from CNN training on the existing
  provisional test texts and human recordings. The protocol requires 75
  verified Gemini WAVs before running the six fixed Notebook 12 models.
  The comparison uses archived MMS-TTS and CosyVoice3 predictions for
  the same sentence IDs and the same thresholds.
- Local batch configuration, per-sample WAVs and metadata, resumable
  progress, and HTTP events are stored under
  `data/interim/gemini_baseline_test_001/`.
- The batch is paused at 7/75 verified WAVs. The first HTTP 429 at 4/75
  gave `Retry-After: 55` and the next request succeeded after the delay.
  The second HTTP 429 at 7/75 gave `Retry-After: 79581`. The persisted
  earliest resume time is about 09:00 Europe/Budapest on 2026-12-02.
  All seven saved WAVs were reverified against their metadata after pausing.
  The full evaluation with all six CNNs awaits 75/75 WAVs.
- A separate preliminary pass applied all six Notebook 12 models to the
  seven available Gemini clips. The numbers detected out of seven for
  baseline and weighted variants were 3 and 7 at seed 42, 3 and 4 at seed
  43, and 3 and 3 at seed 44. The weighted seed-42 result is preliminary
  recall on seven AI clips. The subset contains only Gemini audio.
  Per-clip results and frozen inference settings are in
  `data/interim/gemini_baseline_test_001/preliminary_7_predictions.json`.
- The local progress file is
  `data/interim/gemini_baseline_test_001/progress.json`. From the project
  root, after the saved retry deadline and with Gemini credentials in the
  environment, resume the existing run. The runner verifies and skips saved
  WAVs. After 75/75, the second command runs the fixed evaluation.

  ```powershell
  ./.venv313/Scripts/python.exe -B data/interim/gemini_baseline_test_001/generate.py
  ./.venv313/Scripts/python.exe -B data/interim/gemini_baseline_test_001/evaluate.py
  ```

  See [Experiments](../thesis-notes/experiments%286%29%20%281%29.md#gemini-baseline-test).

<a id="gemini-quality-review-2026-12-07"></a>
## Local Gemini TTS quality review — 2026-12-07

- Reverified 13 unique WAVs, six from the Gemini pilot and seven from the
  historical batch. The saved configuration is `gemini-3.8-flash-lite-tts`,
  voice `Kore`, the pinned Albanian delivery instruction and mono PCM16
  at 24 kHz. Checked the IDs, exact text, configuration and stored SHA-256,
  including available status, listening-review and generation-event records.
  Both Python's WAV reader and SoundFile decoded all 13 clips.
- The historical batch remains at 7/75. Its last HTTP 429 had
  `Retry-After: 79581` and the saved deadline elapsed on December 2 at about
  09:00 Europe/Budapest. A redacted Google AI Studio screenshot supplied by
  the user identifies the key's project as Tier 1 with a linked billing
  account. No Free Tier credential was available. This session made zero
  Gemini generation requests, zero billing changes and zero new WAVs.
- The existing runner accepts `--target-verified 44` for this review,
  so six pilot clips plus 44 historical-list WAVs reach the target of 50.
  An offline fixture verified resume, the stop limit and the saved
  retry deadline after a simulated HTTP 429.
- The [offline page](data/interim/gemini_listening_review_001/Degjo-Gemini.html)
  shows the source and text alongside each WAV. It collects intelligibility
  (0–2), text match and an optional note. Ratings and the active clip are
  stored in the browser profile for the same local file path, and the page
  exports a CSV. Chrome played a WAV from the page and downloaded a CSV
  with all 13 entries. An automated test checked every WAV path, keyboard
  ratings, progress after reload and CSV escaping.
- These Gemini WAVs are for listening quality control, outside train,
  validation and final test v1. The v1 manifest and generator assignments
  contain no references to them. Progress and the 68 missing historical
  IDs are in the [review report](data/interim/gemini_listening_review_001/progress.json).

## Baseline CNN experiment closure — 2026-12-01

- The paired duration-weighting effect was **+5.33 percentage points** in
  validation (sample SD 2.40) and **+2.00 percentage points** in the existing
  test. The test human false-positive counts out of 75 rose from 19 to 40
  at seed 42, from 19 to 25 at seed 43, and from 19 to 21 at seed 44.
  The three seeds reuse one split, and the weighting also changes the
  relative synthetic-source contribution during training.
- Notebooks 06–12 and the reusable preprocessing, baseline data build,
  synthesis and model code document the completed comparison. The original
  notebook bytes and hashes are archived locally under
  `runs/notebook_execution_originals_2026-12-01/`. The versioned copies replace
  machine-specific paths in saved warnings with relative paths. Scientific
  code, outputs and frozen run artifacts retain their recorded values.
- The closure checks passed for 64 Python unit tests, the Node listening
  fixture, `pip check`, and notebook schema and code validation. Local
  checkpoints, manifests, audio, caches, predictions, Gemini tools and
  personal notes are required separately where the workflow uses them.
- Thesis placement: dataset and pairing in Methodology, log-Mel and training
  in Implementation, paired metrics and false alarms in Results, and
  shared-split, source and generalization limitations in Discussion.

> Update pointer. Earlier entries that reserve the provisional test describe
> the state before its first evaluation. Notebook 12 documents the completed
> use of that test, and the [verified status above](#verified-documentation-status)
> distinguishes it from a future final thesis test.

## Final-model split v1 — 2026-12-02

The local sentence manifest `data/manifests/final_split_5000_v1.jsonl`
uses one Common Voice clip per normalized text. SHA-256
`97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896`.
Each JSONL row stores the Common Voice sentence ID, original and normalized
text, speaker ID, repository-relative real-audio path, split, historical-test
flag and available WAV candidates. Each candidate records its source,
repository-relative path and SHA-256.

| Split | Sentences and real clips | Speaker IDs | Sentences with WAV candidates |
| --- | ---: | ---: | ---: |
| Train | 4,000 | 41 | 252 |
| Validation | 500 | 53 | 180 |
| Test | 500 | 53 | 98 |
| Total | 5,000 | 147 | 530 |

The saved manifest has zero pairwise overlap by normalized text or Common
Voice speaker ID. The largest train speaker contributes 649 of 4,000 clips
(16.225%). All 1,500 provisional real clips are retained. The 75 historical
test sentences retain the exact real paths and bytes from the baseline, and
their 46 speaker IDs remain in test. The remaining test contains 402 texts
unused anywhere in the baseline and 23 used elsewhere in the baseline.
The pilot speakers and all 50 pilot texts remain in train.

The [builder](scripts/build_final_split_5000.py) uses the pinned provisional
and baseline manifests, the audited Common Voice TSVs and existing local audio.
It uses the technically audited pool of 6,355 normalized texts, checking the
TSV hashes, clip presence and positive duration metadata without rerunning
waveform analysis. It carries forward all provisional representatives. For
new texts it ranks recordings by fewest downvotes, then most upvotes, then
filename. A new text gets an alternative recording when available if the
first choice comes from the largest speaker in the pool. The integer
optimization assigns each metadata speaker to one split, fixes historical
test speakers in test and pilot speakers in train, minimizes the maximum
train contribution, then maximizes baseline-unseen test text at that
contribution. Within a speaker, provisional clips are included first and the
remaining clips follow the vote and filename order.

Both generators have a verified WAV candidate for each of the same 530
texts, comprising 500 baseline texts and 30 additional pilot texts. The
20 pilot texts already in the baseline are counted once and their WAV
hashes agree. Under the one-WAV-per-sentence design, the candidates fill
530 potential slots. Generator assignment and final audio-quality review are
separate decisions.

Use the project Python 3.13.7 environment with NumPy 2.5.4 and SciPy 1.18.1.
The Common Voice assets, provisional and baseline manifests, and pilot/baseline
WAVs and reports are local dependencies. From the repository root, verify the
saved file or rebuild into a new path and compare the reported SHA-256.

```powershell
.\.venv313\Scripts\python.exe -B -m scripts.build_final_split_5000 --verify
.\.venv313\Scripts\python.exe -B -m scripts.build_final_split_5000 --output data/interim/final_split_5000_v1.rebuilt.jsonl
```

## Llafazani pilot listening page — 2026-12-07

- Integrated the original `index.html` from
  `Llafazani-website-vleresimi.zip` as
  [scripts/llafazani_listening_review.html](scripts/llafazani_listening_review.html).
  Open that file directly from disk in Chrome using the same path and browser
  profile when resuming. See [opening instructions](README.md#dëgjimi-i-pilotit-llafazani).
- The original WAVs are under `data/interim/llafazani_listening_review/wav/`.
  All 50 matched the ZIP by SHA-256, with 25 Agon and 25 Dardan. The
  embedded clip list retained the original IDs, texts and order. Git ignores
  the audio folder and the `llafazani-vleresimet*.csv` exports.
- In an isolated Chrome profile with HTTP and HTTPS blocked for the page,
  all 50 WAVs loaded. Playback and pause worked from the button and Space.
  Test ratings 0–2 advanced to the next clip and triggered autoplay.
  The current clip, ratings and notes survived a browser restart. The
  CSV export contained all 50 rows in order and preserved scores, blanks,
  accents, quotation marks and line breaks in notes.
- Both regression tests passed for the original clip manifest and all 50
  relative WAV URLs. `git check-ignore` confirmed all WAVs and the CSV names
  checked inside and outside the pilot folder.
- The interface verification used trial ratings in an isolated profile.
  The author's completed review is recorded below.

## Llafazani pilot closure — 2026-12-07

- The author completed listening and accepted Llafazani for the thesis dataset
  with both Agon and Dardan. The verified export contains 50 unique pilot IDs
  in manifest order. All 50 received 2/2 for intelligibility, with 25 Agon,
  25 Dardan and no notes. The author heard the two voices as nearly identical.
  This is one listener's subjective observation. The ratings measure
  intelligibility, and the pilot contains no acoustic comparison.
- The original CSV was preserved byte for byte at
  `data/interim/llafazani_listening_review/llafazani-vleresimet.csv`.
  SHA-256 `2a8991902b7cd927ab278a9a2117e978c7f84d7e3020ae9508cf34e12e798ae7`.
  The [offline review page](scripts/llafazani_listening_review.html) uses the
  original pilot list. The local WAVs in
  `data/interim/llafazani_listening_review/wav/` match all 50 members of the
  source ZIP by SHA-256. See the [opening instructions](README.md#dëgjimi-i-pilotit-llafazani).
- All 50 pilot texts match the v1 source texts exactly and map to distinct
  Common Voice IDs in train. The WAV voice labels match the filenames and
  pilot list. The model revision, synthesis parameters and settings behind the
  two voice labels still need provenance verification. A WAV counts toward the
  Llafazani quota only after its source, configuration, voice and SHA-256
  are verified against the approved generation setup.

## Thesis dataset design — 2026-12-07

The local v1 source is `data/manifests/final_split_5000_v1.jsonl` with SHA-256
`97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896`.
It has 5,000 unique Common Voice IDs and normalized texts
(4,000 train, 500 validation, 500 test). The target is 4,500 real–AI pairs.
Each pair shares one text and split. MMS-TTS, CosyVoice3 and Llafazani each
target a disjoint set of 1,500 sentences. The remaining 500 are outside
that target. The table records planned quotas, including future test assignment.

| Allocation | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Each generator | 1,200 | 150 | 150 | 1,500 |
| Three generators | 3,600 | 450 | 450 | 4,500 |
| Undecided | 400 | 50 | 50 | 500 |

Select within the fixed v1 splits with a documented seed and balance sentence
length across generator groups. Reserve the 50 Llafazani pilot sentences in
train. The Llafazani target is 750 Agon and 750 Dardan clips. Existing
MMS-TTS and CosyVoice3 WAV candidates shared by both sources do not constitute
assignments.

**Historical exposure.** The baseline manifest intersects v1 test at 19
historical train IDs, 4 historical validation IDs and 75 historical test IDs.
The provisional test was already evaluated. Audit the eventual test IDs
against historical training and model or threshold selection inputs, and
record prior evaluation exposure before describing any test set as untouched.

## Verified v1 generator assignment — 2026-12-09

The three frozen lists cover 4,050 distinct Common Voice IDs with seed 42.
Each generator has 1,200 train and 150 validation IDs. Within each split,
the three lists have identical normalized word-count histograms. The 50
Llafazani pilot IDs are reserved within its train quota. Unassigned counts
are 400 train, 50 validation and all 500 test.

The local evidence is `data/interim/generator_assignment_v1/audit_report.json`
and the three SHA-256-pinned assignment lists in the same directory.
The closure matched the lists to the source manifest by ID, original and
normalized text, split, speaker metadata ID and real-audio path. Historical
exposure covers 98 of the 500 v1 test IDs (19 for training, 4 for model or
threshold selection and 75 in earlier test evaluation). The other 402 have
no exposure evidenced by the inspected records. The final v1 evaluation
still needs a protocol that accounts for this history.


## Llafazani train and validation batch — 2026-12-07

- The approved local source is
  `data/interim/generator_assignment_v1/llafazani_train_validation.jsonl`.
  Its verified SHA-256 is
  `441185f10a3a9d10956d4c5964cbfde98363abed5b475d590fe16105c5e424d3`.
- The frozen ID-to-voice assignment is
  `data/interim/llafazani_train_validation_001/voice_assignment.jsonl`.
  SHA-256 `10ec4c705a109e03ba985113d7d0435fab66b59f1497cb0fb60259629673ec47`.
  The assignment script preserves 25 Agon and 25 Dardan pilot voices.
  Within split and exact word count, it ranks other IDs by SHA-256 with seed
  42. Per-length clip counts differ by at most one between voices. The total
  word counts are 5,084 each in train and 574 Agon / 575 Dardan in validation.
  The assignment covers 1,350 unique IDs in train and validation.
- The extracted pilot artifacts are `data/interim/report.json`,
  `data/interim/manifest.csv` and `data/interim/wav/`. The report pins
  `llafazani/kokoro-shqip` at revision
  `d5a6ca48bcec92277ee34e68e7ab1bdfc8efffc1`. All seven downloaded files
  match the report SHA-256 values, including the two voice packs. The pilot
  used the official PyTorch reader on CPU with four threads, speed 1.0, and
  mono float32 WAV at 24 kHz. The 50 pilot seeds are 42–91.
- All 50 pilot WAVs match the original manifest and the listening archive by
  SHA-256, and the original manifest matches the frozen ID, text, split and
  voice for all 50. Frame counts, durations and waveform data passed
  verification. The published clips and their metadata are in
  `data/interim/llafazani_train_validation_001/clips/<sentence_id>/`.
  `pilot_results.jsonl` records 25 reuses per voice in train.
- The runner uses seed `92 + zero-based assignment row index` for new clips.
  It publishes each WAV and its metadata together, and rereads both before
  skipping an existing clip. The smoke test generated one new train WAV for
  each voice. The second invocation verified and skipped all 52 pairs,
  with unchanged WAV and metadata modification times. The full batch used
  the same settings and included both smoke clips.
- New synthesis uses Windows CPU, Python 3.12.16, Torch 2.15.0+cpu,
  Kokoro 0.9.4, NumPy 2.3.5 and SoundFile 0.14.0. The pilot used Linux;
  the four reported package versions match. The local `runtime.json` and
  `runtime_packages.json` record the environment. The local runner is
  `scripts/run_llafazani_batch.py` with `--batch` and `--verify`.
- The full repository Python suite passed (83 tests), including six
  Llafazani tests. The resume regression test rejects changed audio and
  mismatched metadata.

The batch completed with **1,350 verified WAVs**, including **1,300 newly
generated and 50 reused**. A separate verification invocation reread all
1,350 WAV–metadata pairs and produced an identical ledger.

| Split | Voice | Generated | Reused | Failed | Verified | Audio (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | Agon | 575 | 25 | 0 | 600 | 2,251.953 |
| Train | Dardan | 575 | 25 | 0 | 600 | 2,243.916 |
| Validation | Agon | 75 | 0 | 0 | 75 | 250.222 |
| Validation | Dardan | 75 | 0 | 0 | 75 | 255.788 |
| Total | | 1,300 | 50 | 0 | 1,350 | 5,001.879 |

`data/interim/llafazani_train_validation_001/batch_results.jsonl` and
`verification.jsonl` in the same directory have SHA-256
`f77a8e0bdf4bd0f34ccda6985495d57c204b84c4a6b0b8663a8105a3da9ccfe0`. Each row records the
ID, voice, split, origin status, duration, frames, SHA-256 and path.
The source list still matches its pinned hash. The WAVs, metadata and
ledgers are Git-ignored. The verification covers train and validation.

## Local MMS-TTS train and validation batch — 2026-12-07

The [batch runner](scripts/run_assigned_mms_tts.py) verified the fixed
`data/interim/generator_assignment_v1/mms_tts_train_validation.jsonl`
assignment at SHA-256
`9e1eeed234f2383ffc10d8cdf5a8e827da95129005cf6708eef22f6b5316ef20`.
All 1,350 unique Common Voice IDs, original texts, split labels, speaker IDs
and real-audio paths match the pinned v1 manifest. This run covers train
and validation.

The batch uses the single built-in voice of `facebook/mms-tts-sqi` at
revision `1ff16df5f391884d5ea36627298acb2e68b45be2`, from the local
cache. It follows the pilot settings of CPU float32, four threads,
speaking rate 1.0, noise scale 0.667 and duration noise scale 0.8.
New clips use seed `1234 + zero-based assignment row index`.
Reused clips retain their recorded seeds. Reuse requires the assigned
Common Voice ID and split, the exact original text, the pilot settings,
and the recorded WAV SHA-256. The 44 historical candidates with a
different split were synthesized anew.

| Split | Verified | Generated | Reused | Failed |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,200 | 1,142 | 58 | 0 |
| Validation | 150 | 134 | 16 | 0 |
| Total | 1,350 | 1,276 | 74 | 0 |

The generated total includes the one-ID probe. It produced WAV SHA-256
`2c43d3f43b6043b9ce54a7c1d81b4b403116222e3b15e42bf97028f76f8fa032`.
Repeating the command verified the WAV and its metadata before skipping
it and preserved both modification times. The full run took 1 h 55 min
35 s after the probe. The 74 reuses comprise 73 baseline WAVs and one
baseline probe WAV.

A separate verification run decoded and rehashed all 1,350 mono float32
16 kHz WAVs, matched the saved manifest byte for byte and generated zero
clips. Total decoded duration was 5,762.176 seconds. The 80 Python tests
run during this task passed, including resume checks for changed audio
and mismatched metadata. Verification covered file integrity and lineage.
Listening review remains open.

Local manifest `data/interim/mms_tts_train_validation_001/manifest.jsonl`,
SHA-256 `8cc409fea43320b24c8964663aefed3f597175f5708f647326dca1014fa69a58`.
The adjacent `progress.jsonl` records generation, reuse, and verification
events. The manifest, log and WAVs are Git-ignored.

```powershell
.\.venv313\Scripts\python.exe -B -m scripts.run_assigned_mms_tts --verify
```

<a id="gemini-multi-voice-pilot-restart"></a>
## Gemini multi-voice listening pilot — 2026-12-09

The author confirmed a **US$5 Prepay** payment. The listening pilot
generated 20 clips with `gemini-3.8-flash-lite-tts` on the v1beta
Interactions API. Each of Kore, Puck, Charon, Aoede and Algenib read
the same four Albanian sentences with the fixed delivery instruction.
All four original sentences stayed unchanged after the normalized
comparison against the 5,000 v1 texts. The Kore probe passed decoding
and was reused as the first clip of the 20. The run made 20 requests.

All 20 WAVs passed decoding and independent SHA-256 verification as
24 kHz mono PCM16. The total duration is 57.03 s. Gemini reported 370
text input tokens and 1,435 audio output tokens. At standard paid rates
of US$0.50 and US$6.00 per million tokens, respectively, the estimated
cost is **US$0.008795**. [Gemini API pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash-lite-tts).

The [local listening page](data/interim/gemini_multivoice_pilot_001/index.html)
groups the five voices by sentence. It saves pronunciation scores, text
agreement and optional notes in the browser profile and exports a CSV
with sentence IDs and voices. A fresh Chrome profile verified playback,
progress after reload and CSV contents. The author ratings and follow-up
are recorded below. The older Kore and 7/75 detector experiments remain
historical evidence under their own protocols. This pilot made zero
test-set inference calls.

The [original summary](data/interim/gemini_multivoice_pilot_001/summary.json)
records usage, estimated cost and per-clip hashes. The frozen configuration,
progress log, WAV files and listening artifacts are local and Git-ignored.

### Extension and listening status — 2026-12-09

The author listened to all 20 original clips and reported no errors. The
[original ratings CSV](data/interim/gemini_multivoice_pilot_001/gemini-multivoice-vleresime.csv)
records pronunciation 2/2 and text match “po” for each, with optional notes blank.

The extension added 60 verified WAVs, three for each of the 20 additional
voices, using exactly `gemini-listen-01`, `gemini-listen-03` and
`gemini-listen-04` with the original model and delivery instruction. All
60 new clips passed independent WAV decoding and SHA-256 verification.
The original 20 WAVs, configuration, report, request log and author CSV
matched their saved hashes. The combined listening page imports the
original ratings and offers a “Të pavlerësuara” filter.

Gemini reported 1,200 text input tokens and 4,545 audio output tokens for
the extension. The estimated standard paid cost was **US$0.027870**.
One request returned HTTP 429. The run resumed after the indicated wait
at a lower request rate and verified all 60 clips. See the
[extension report](data/interim/gemini_multivoice_pilot_001/extension_001/summary.json)
and [request log](data/interim/gemini_multivoice_pilot_001/extension_001/progress.jsonl).
The author also listened to all 60 extension clips and reported no
errors. The [combined author CSV](data/interim/gemini_multivoice_pilot_001/gemini-multivoice-zgjerim-vleresime-autori.csv)
records pronunciation 2/2 and text match “po” for all 80 clips. The
listening page imports those ratings, and the original 20-row CSV is
retained. These are the author's listening judgments. The later
[train batch approval](#gemini-train-batch--2026-12-09) includes 30 voices.

### Exploratory masked CNN check on the Gemini pilot — 2026-12-09

The three frozen v1 masked CNNs scored all 80 verified Gemini WAVs using
their original 16 kHz log-Mel preprocessing, 1,337-frame inputs, masks
and thresholds selected on validation. The 75-clip shared-sentence subset
covers `gemini-listen-01`, `gemini-listen-03` and `gemini-listen-04`
with one rendition per sentence for each of the 25 voices.

| Seed | Epoch | Original threshold | All Gemini clips detected | Shared sentences detected |
| --- | ---: | ---: | ---: | ---: |
| 42 | 6 | 0.5026289727108639 | 80/80 (100%) | 75/75 (100%) |
| 43 | 7 | 0.5484692578868762 | 80/80 (100%) | 75/75 (100%) |
| 44 | 7 | 0.6505839189001069 | 80/80 (100%) | 75/75 (100%) |

For each seed, Kore, Puck, Charon, Aoede and Algenib each scored 4/4
overall. Each of the 20 extension voices scored 3/3 overall. On the
shared sentences every voice scored 3/3 for every seed. These are
recall results on a small AI-only listening pilot. Human-audio false
positives and performance on a broader Gemini sample remain unmeasured
by this check. No retraining, threshold selection, synthesis or v1 test
evaluation was performed.

The [summary](runs/v1_cnn_masked_seed_comparison/gemini_pilot_evaluation/summary.json),
[per-voice counts](runs/v1_cnn_masked_seed_comparison/gemini_pilot_evaluation/recall_by_voice.csv)
and [240 per-clip predictions](runs/v1_cnn_masked_seed_comparison/gemini_pilot_evaluation/predictions.csv)
are local and Git-ignored.

## Open Questions

- Which real and synthetic audio sources will be included?
- Which Deep Learning models will be compared?
- What evaluation protocol will be used?
- What application architecture will be finalized?

<!-- cosyvoice3-train-validation-v1:start -->
## CosyVoice3 Albanian train and validation batch — 2026-12-07

Historical CPU snapshot with **357/1,350 verified WAVs**. The completed
[hybrid audit](#parallel-cosyvoice3-albanian-batch) supersedes the counts below.
The pinned allocation SHA-256 is `38b8377ec638a93e3b4e2019385295e4e1bba238735b9927d1537b5426a41654`.
All 1,350 distinct Common Voice IDs, original texts and split labels match v1.
The voice seed is 42. The assignment retains verified historical voices and
balances normalized-text word counts within each split.

| Split | Voice | Generated | Reused | Failed | Pending |
| --- | --- | ---: | ---: | ---: | ---: |
| train | Female | 232 | 32 | 0 | 336 |
| train | Male | 1 | 32 | 0 | 567 |
| validation | Female | 0 | 30 | 0 | 45 |
| validation | Male | 0 | 30 | 0 | 45 |

The batch uses the offline Windows CPU float32 pilot, synthesis seed 1986
per clip and mono float32 WAV at 24 kHz. The pinned revisions, local model
files, built-in Female/Male reference audio hashes and package versions are in
`data/interim/cosyvoice3_train_validation_001/configuration.json` (SHA-256 `f0974b3fd761516aa20a7011335ba12140c6019685c15547e157e95e904e8e6b`).
`data/interim/cosyvoice3_train_validation_001/voice_assignment.json` (SHA-256 `c592ba7ed15d6d80d30e4f7d72c23ceae2ab47d1972114b7c81b01251db1264f`)
contains the per-ID voice assignments and word-count histograms.
Of the 124 reused baseline WAVs, 40 have a different historical split label.
Their verified Common Voice IDs and original texts match v1. The batch uses
the v1 split for each, and the assignment records the historical split.
The new batch covers train and validation only.

The two new smoke WAVs passed synthesis and were reopened and hash-verified on a separate run with zero model loads.
Measured elapsed time from the first progress record to this checkpoint was
4 h 43 min 54 s, with 4 h 37 min 58 s of successful new synthesis.
Progress is in `data/interim/cosyvoice3_train_validation_001/progress.jsonl` and new WAVs and their metadata are
in `data/interim/cosyvoice3_train_validation_001/wav/`.
<!-- cosyvoice3-train-validation-v1:end -->

## CosyVoice3 Albanian Colab GPU probe — 2026-12-07

A separate Colab probe used two newly written texts without dataset IDs.
The first notebook requested T4 with the latest runtime, but the connected
kernel reported zero CUDA devices and CPU-only PyTorch. A fresh notebook on
runtime version 2026.10 connected to a Tesla T4 with PyTorch 2.11.0+cu130.

The successful probe used CUDA float32 with TF32 disabled for both the Albanian
LLM and the acoustic model, the local pilot's pinned revisions, the same two
reference WAV hashes and synthesis seed 1986. It downloaded assets in 84.94 s
and loaded the models and prompts once in 29.07 s. Synthesis took 9.683 s for
Female (3.92 s of audio) and 3.410 s for Male (2.72 s of audio).

A second verification pass in the same runtime skipped both WAVs with zero
model loads. After downloading the archive, both WAVs independently matched
their SHA-256 records and decoded as nonzero, finite mono float32 WAV at 24 kHz.
The two texts were outside the batch allocation. The ongoing Windows CPU
batch continued in parallel. The probe has two observations and no
matched CPU-vs-GPU timing on those texts.

The local report is `data/interim/cosyvoice3_colab_probe_001/report.json` with SHA-256 `9382772124cda03d0ec55cf5b6e5f994a6785fd86336944b2d6db4344c5c9330`.
The archive, WAVs and per-voice metadata are in the same ignored folder.

<!-- cosyvoice3-hybrid-v1:start -->
## Parallel CosyVoice3 Albanian batch

The approved run combines Windows CPU float32 and Colab Tesla T4 CUDA float32.
Both use the original allocation, frozen voices, pinned model revisions and
references, and synthesis seed 1986. The CPU worker continues in source order.
The GPU dispatch reserves up to 950 pending IDs in reverse CPU order. The
per-ID index gives a verified CPU result precedence if both workers reach an ID.

Status **complete** with **1,350/1,350 unique verified WAVs**.

| Split | Voice | Generated CPU | Generated GPU | Baseline reuse | Failed | Pending |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| train | Female | 315 | 253 | 32 | 0 | 0 |
| train | Male | 1 | 567 | 32 | 0 | 0 |
| validation | Female | 0 | 45 | 30 | 0 | 0 |
| validation | Male | 0 | 45 | 30 | 0 | 0 |

The observed time since the first CPU progress record is 5 h 58 min 21 s.
Imported GPU ranges took 1 h 1 min 57 s overall and 1 h 1 min 20 s of verified
GPU synthesis. The local audit checks identities, configurations, format and
SHA-256, with 0 IDs produced by both workers so far.
CUDA repeat synthesis in a fresh Colab runtime produced different SHA-256
values for the two probe WAVs. The captured WAVs verify on reopen in their
respective sessions. The seed is recorded per clip.

The [per-ID report](data/interim/cosyvoice3_colab_batch_001/final_report.json) lists the selected WAV paths and
backends. Report SHA-256 `2ede8d910068cc6ae975b5804d5c7c1061bef1c8212f2573b210edb8472eea6d`. The dispatch plan, imported
archives and GPU WAVs are under `data/interim/cosyvoice3_colab_batch_001/`, ignored by Git. The allocation
covers train and validation.
<!-- cosyvoice3-hybrid-v1:end -->

## First CNN training on the v1 dataset — 2026-12-07

[Notebook 13](notebooks/13_v1_cnn_training.ipynb) records the first v1 SmallCNN
run. The [joined manifest](data/interim/v1_cnn_001/audio_manifest.jsonl) has SHA-256
`661dce4ac43b4f8f518f7927292ae4aca46f4de434a37b7adb424990046cbe6b`. Its
[audit](data/interim/v1_cnn_001/manifest_audit.json) verified 3,600 train pairs
and 450 validation pairs (7,200 and 900 files). Each pair links the original
Common Voice ID and sentence to one verified MMS-TTS, CosyVoice3, or Llafazani
WAV. CosyVoice3 paths come from the final CPU/GPU audit. All 4,050 IDs and
normalized texts are disjoint between the two splits. All 4,050 synthetic WAV
hashes match the source ledgers. The listening review of these batches remains
pending.

The [smoke record](data/interim/v1_cnn_001/smoke.json) verifies one train batch
of six examples, covering Common Voice and the three synthetic sources.
The finite BCE was 0.702173 and all six parameter
tensors changed. The full run started from a new model with seed 42, eight
epochs, batch size 24, four CPU threads, Adam (0.001) and unweighted BCE.
It reused the 16 kHz, 64-band log-Mel pipeline. The fixed padding is
1,337 frames for both splits, based on the longest header estimate.
The validation error audit measured a maximum of 1,336 log-Mel frames.
Training and log-Mel preparation took
910.8 seconds. The run covers
train and validation only.

Validation selected epoch **8** at threshold
`0.5282939757316055`. Balanced accuracy was
**72.33%**. The confusion matrix was
`[[282, 168], [81, 369]]` with actual labels in rows and predicted
labels in columns, ordered human then AI. **168/450**
real clips were classified as AI.

| AI source | Detected in validation |
| --- | ---: |
| CosyVoice3 | 150/150 |
| Llafazani | 149/150 |
| MMS-TTS | 70/150 |

Reloading the checkpoint reproduced the matrix and each source count on all
900 validation clips. The reported scores describe the validation split used
to select the checkpoint and threshold.

- [Checkpoint](runs/v1_cnn_seed42/run_yuy15c1v/checkpoint.pt), SHA-256 `c969ba71d2bf9a394d4e1a8fbb9cac1b7dbe300c6f0be4e3cc964cf6785cc4ca`.
- [Training history and configuration](runs/v1_cnn_seed42/run_yuy15c1v/training_history.json).
- [Verified summary](runs/v1_cnn_seed42/run_yuy15c1v/verified_summary.json).
- [Validation predictions](runs/v1_cnn_seed42/run_yuy15c1v/validation_predictions.jsonl).

## v1 CNN validation error audit — 2026-12-07

The frozen epoch-8 checkpoint replayed the same 900 validation WAV/MP3
files at `0.5282939757316055`. All audio SHA-256 values matched the joined
manifest. All decisions and AI probabilities matched the saved predictions
exactly. The confusion matrix was `[[282, 168], [81, 369]]`, rows actual
and columns predicted, human then AI. The checkpoint was used for inference
on validation only.

| Threshold | Real clips flagged AI / 450 | Balanced accuracy | CosyVoice3 / 150 | Llafazani / 150 | MMS-TTS / 150 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5282939757316055 | 168 | 72.33% | 150 | 149 | 70 |
| 0.54 | 158 | 71.67% | 150 | 148 | 55 |
| 0.56 | 122 | 71.78% | 150 | 131 | 37 |
| 0.58 | 107 | 66.78% | 150 | 90 | 18 |
| 0.60 | 88 | 63.00% | 146 | 53 | 6 |
| 0.62 | 75 | 59.33% | 130 | 27 | 2 |
| 0.65 | 61 | 53.11% | 89 | 0 | 0 |
| 0.70 | 31 | 47.33% | 7 | 0 | 0 |

The full sweep includes every decision boundary from the current threshold
upwards. Balanced accuracy never exceeded 72.33%. At 0.56, false alarms fell
by 46 and AI detections fell by 51, including 33 MMS-TTS and 18 Llafazani
clips. The comparison retains the original threshold.

| Source and outcome at the current threshold | n | Median decoded seconds | Median low-energy audio | Median padding |
| --- | ---: | ---: | ---: | ---: |
| Common Voice correct | 282 | 5.58 | 38.50% | 58.19% |
| Common Voice flagged AI | 168 | 4.32 | 40.43% | 67.61% |
| MMS-TTS detected | 70 | 2.69 | 28.32% | 79.84% |
| MMS-TTS missed | 80 | 4.90 | 23.41% | 63.35% |
| CosyVoice3 detected | 150 | 3.12 | 12.27% | 76.59% |
| Llafazani detected | 149 | 3.34 | 12.84% | 74.94% |
| Llafazani missed | 1 | 7.27 | 11.73% | 45.55% |

Low energy is the sample-weighted share of the decoded mono waveform in
nonoverlapping 20 ms windows at least 40 dB below the clip's peak frame
RMS. This is a proxy for silence. Padding measures the share of the 1,337
model input frames appended after log-Mel extraction. Across the 450
Common Voice clips, 326 header estimates exceeded the measured feature
length by one to three frames. The padding statistics use measured lengths.

Shorter clips received higher AI scores within Common Voice (Spearman
`ρ = −0.408` for duration) and especially within MMS-TTS (`ρ = −0.963`).
Low-energy fraction had weaker positive associations with score
(`ρ = +0.116` and `+0.304`, respectively). Duration and padding are coupled by
the fixed input width. These are descriptive associations, with no separate
effect estimated for silence, duration or padding.

The local artifacts are [per-clip logits, scores and measurements](runs/v1_cnn_seed42/run_yuy15c1v/validation_error_audit/per_clip.jsonl),
[full threshold sweep](runs/v1_cnn_seed42/run_yuy15c1v/validation_error_audit/threshold_sweep.csv),
[threshold plot](runs/v1_cnn_seed42/run_yuy15c1v/validation_error_audit/threshold_tradeoffs.png)
and [summary with quartiles](runs/v1_cnn_seed42/run_yuy15c1v/validation_error_audit/summary.json).
The [listening queue](runs/v1_cnn_seed42/run_yuy15c1v/validation_error_audit/listening_errors.csv)
contains five Common Voice false alarms and five MMS-TTS misses at evenly
spaced ranks of absolute distance from the cutoff. Listening remains pending.

The [padding comparison below](#v1-cnn-validation-padding-comparison--2026-12-07)
measured paired score and decision changes at the original threshold.

## v1 CNN validation padding comparison — 2026-12-07

The frozen epoch-8 checkpoint scored the same 900 validation clips in the
original order at threshold `0.5282939757316055`. The 1,337-frame baseline
reproduced all archived probabilities exactly. Both variants reused the
same decoded log-Mel features. The second variant used the same padding
operation with 264 additional right-padding frames at −100 dB (−1 after
normalization). For all 900 clips, the first 1,337 frames were bitwise
identical and every additional frame had the padding value. The model
accepted both input widths and the run used validation inference only.

| Frames | Confusion matrix | Balanced accuracy |
| ---: | --- | ---: |
| 1,337 | `[[282, 168], [81, 369]]` | 72.33% |
| 1,601 | `[[239, 211], [60, 390]]` | 69.89% |

Matrix rows are actual labels and columns are predictions, in human, AI order.

| Source | Predicted AI at 1,337 | Predicted AI at 1,601 | Human → AI | AI → human | Mean change in AI probability (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common Voice | 168/450 | 211/450 | 43 | 0 | +2.37 |
| CosyVoice3 | 150/150 | 150/150 | 0 | 0 | −0.07 |
| Llafazani | 149/150 | 150/150 | 1 | 0 | +0.99 |
| MMS-TTS | 70/150 | 90/150 | 20 | 0 | +2.30 |
| Total | 537/900 | 601/900 | 64 | 0 | +1.72 |

Positive deltas mean a higher AI probability with 1,601 frames. Scores
increased on 747 clips and decreased on 153. The observed per-clip delta
ranged from −2.59 to +5.80 percentage points. At the fixed threshold,
the additional padding produced 43 more false alarms and 21 additional
AI detections. Balanced accuracy fell by 2.44 percentage points. This
measures sensitivity to input padding for this checkpoint and validation set.

- [Per-clip probabilities, deltas and decisions](runs/v1_cnn_seed42/run_yuy15c1v/validation_padding_comparison/per_clip.csv).
- [Verified results and input hashes](runs/v1_cnn_seed42/run_yuy15c1v/validation_padding_comparison/summary.json).

## v1 CNN with masked pooling — 2026-12-07

The experiment uses the same v1 manifest, seed 42, log-Mel preprocessing,
8 epochs, batch size 24, Adam learning rate 0.001 and unweighted BCE as the
baseline. Model training uses the 7,200 train clips. Checkpoint and threshold
selection use the 900 validation clips and the original ranking rules.

The model carries the actual decoded log-Mel length for each clip through
the pipeline. MaxPool2d with stride 2 retains complete pairs, so the valid
length after pooling is `floor(length / 2)`. The final mean divides the sum
of valid activations by the number of valid time-frequency positions.

Before training, the seed-42 initialization was evaluated on all 900
validation clips at 1,337 and 1,601 frames. Both inputs had bitwise identical
shared frames. The additional 264 frames contained normalized padding at −1.

| Pre-training measurement | Final pooling mask | Final pooling and second-convolution input masks |
| --- | ---: | ---: |
| Maximum absolute valid activation difference after MaxPool2d | 0 | 0 |
| Maximum absolute valid activation difference after the second convolution and ReLU | 0.12918383 | 0 |
| Maximum absolute logit difference | 0.00001484155655 | 0 |

The pooling-only variant exceeded the absolute logit tolerance of `1e-5`
on one Common Voice clip, `common_voice_sq_40870447.mp3`, with 1,336 valid
frames. At 1,337 input frames, its 668 valid pooled positions reach the
second convolution's implicit zero boundary. At 1,601 input frames, the
last valid position can receive a nonzero contribution from an additional
pooled padding position. The trained variant zeros invalid pooled positions
before the second convolution and excludes them from the final mean. The
first convolution still sees the original padded log-Mel input. These
checks measure invariance to the two tested widths.

- [Pre-training probe results](runs/v1_cnn_masked_seed42/pretraining_probe.json).
- [Per-clip probe deltas and measured frame counts](runs/v1_cnn_masked_seed42/pretraining_probe.csv).

All eight epochs completed. The baseline and masked runs matched the
manifest SHA-256 `661dce4ac43b4f8f518f7927292ae4aca46f4de434a37b7adb424990046cbe6b`,
initial weights, per-epoch shuffle hashes, optimizer, loss and software
versions. Epochs 6 and 7 tied on validation balanced accuracy. Epoch 6
had lower validation BCE (0.39029 versus 0.39474) and was selected at
threshold `0.5026289727108639`. The baseline retained epoch 8 and
threshold `0.5282939757316055`. Each threshold stayed fixed across widths.

| Model | Frames | Balanced accuracy | Confusion matrix | Common Voice false alarms | MMS-TTS detected | CosyVoice3 detected | Llafazani detected |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Baseline | 1,337 | 72.33% | `[[282, 168], [81, 369]]` | 168/450 | 70/150 | 150/150 | 149/150 |
| Baseline | 1,601 | 69.89% | `[[239, 211], [60, 390]]` | 211/450 | 90/150 | 150/150 | 150/150 |
| Masked | 1,337 | 82.22% | `[[373, 77], [83, 367]]` | 77/450 | 82/150 | 136/150 | 149/150 |
| Masked | 1,601 | 82.22% | `[[373, 77], [83, 367]]` | 77/450 | 82/150 | 136/150 | 149/150 |

Matrix rows are actual labels and columns are predictions, in human, AI
order. At 1,337 frames, masking improved balanced accuracy by 9.89
percentage points and reduced false alarms by 91. It detected 12 more
MMS-TTS clips and 14 fewer CosyVoice3 clips, with 367 total AI detections
versus 369 for the baseline. These metrics describe the validation set
used for checkpoint and threshold selection.

The saved checkpoints were replayed on all 900 validation clips in the
same order at both widths. The baseline reproduced its archived
1,337-frame scores exactly. With more padding, the baseline changed
64 decisions from human to AI (43 Common Voice, 20 MMS-TTS, one
Llafazani) and zero in the reverse direction. Its maximum absolute
probability change was 5.80 percentage points. The masked checkpoint
returned identical logits and probabilities at both widths for every
clip and had zero changes in either direction. All input prefixes
matched bitwise. Both CSVs were independently checked against the
manifest order, fixed thresholds, confusion matrices and decision flips.

The run took 19 min 10 s including log-Mel preparation and training,
and 20 min 47 s including the probe and checkpoint verification. The
baseline checkpoint SHA-256 remained
`c969ba71d2bf9a394d4e1a8fbb9cac1b7dbe300c6f0be4e3cc964cf6785cc4ca`.
The masked checkpoint SHA-256 is
`894dc1777224d7a673596a8c03c6d60fe22638a4f7fa4adfae5d9f67c8d45697`.
Test audio decoded was zero.

- [Comparison report](runs/v1_cnn_masked_seed42/run_bucx2blu/comparison.json).
- [Masked checkpoint](runs/v1_cnn_masked_seed42/run_bucx2blu/checkpoint.pt) and [training history](runs/v1_cnn_masked_seed42/run_bucx2blu/training_history.json).
- [Baseline per-clip predictions](runs/v1_cnn_masked_seed42/run_bucx2blu/baseline_padding.csv) and [masked per-clip predictions](runs/v1_cnn_masked_seed42/run_bucx2blu/masked_padding.csv).

## v1 CNN paired baseline and masked runs for seeds 42–44

The replication reuses the archived seed-42 runs and adds paired runs
for seeds 43 and 44. For each new pair, the frozen v1 manifest contains
7,200 train and 900 validation clips. All manifest audio hashes were
verified. The runs share the decoded log-Mel arrays in memory and use
1,337 frames, batch size 24, eight epochs, Adam at 0.001 and unweighted
BCE. Within a seed, the baseline and masked runs verify matching initial
state hashes and all eight shuffle hashes. The masked arm uses the
seed-42 architecture with both the second-convolution input mask and
masked final pooling.

Each checkpoint and threshold is selected using the original validation
ranking rules. Each new checkpoint's 1,337- and 1,601-frame replays use
its own fixed threshold and the same validation order. Paired differences
are masked minus baseline at 1,337 frames. Their standard deviation is
the sample standard deviation over the three seed differences.

All four new training runs and their validation replays completed on
2026-12-08. The replication took 57 min 35 s, including hash verification,
log-Mel preparation, training and replays. The seed-42 checkpoint hashes
matched the archived values before and after the replication. Test audio
decoded was zero.

| Seed | Model | Epoch | Threshold | Balanced accuracy | Common Voice false alarms | MMS-TTS detected | CosyVoice3 detected | Llafazani detected |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Baseline | 8 | `0.5282939757316055` | 72.33% | 168/450 | 70/150 | 150/150 | 149/150 |
| 42 | Masked | 6 | `0.5026289727108639` | 82.22% | 77/450 | 82/150 | 136/150 | 149/150 |
| 43 | Baseline | 5 | `0.493241073655739` | 76.78% | 128/450 | 76/150 | 149/150 | 144/150 |
| 43 | Masked | 7 | `0.5484692578868762` | 82.78% | 66/450 | 75/150 | 136/150 | 150/150 |
| 44 | Baseline | 1 | `0.5205404668514324` | 62.89% | 205/450 | 53/150 | 150/150 | 118/150 |
| 44 | Masked | 7 | `0.6505839189001069` | 83.11% | 37/450 | 52/150 | 134/150 | 149/150 |

Paired changes at 1,337 frames use percentage points for balanced accuracy
and clip counts for the other metrics.

| Seed | Balanced accuracy (pp) | Common Voice false alarms | MMS-TTS detections | CosyVoice3 detections | Llafazani detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | +9.89 | -91 | +12 | -14 | 0 |
| 43 | +6.00 | -62 | -1 | -13 | +6 |
| 44 | +20.22 | -168 | -1 | -16 | +31 |
| Mean | +12.04 | -107.00 | +3.33 | -14.33 | +12.33 |
| Sample SD | 7.35 | 54.78 | 7.51 | 1.53 | 16.44 |

Balanced accuracy improved for all three seeds and Common Voice false
alarms fell for all three. CosyVoice3 detections fell in every pair.
MMS-TTS detections improved for seed 42 and fell by one clip for seeds
43 and 44. These are descriptive results on the same validation set used
for checkpoint and threshold selection.

| Seed | Model | Balanced accuracy, 1,337 → 1,601 | Confusion matrix, 1,337 → 1,601 | Human → AI | AI → human | Max absolute logit change | Max probability change (pp) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 43 | Baseline | 76.78% → 75.89% | `[[322,128],[81,369]]` → `[[282,168],[49,401]]` | 72 | 0 | 0.052815 | 1.2996 |
| 43 | Masked | 82.78% → 82.78% | `[[384,66],[89,361]]` → `[[384,66],[89,361]]` | 0 | 0 | 0.000000 | 0.0000 |
| 44 | Baseline | 62.89% → 61.44% | `[[245,205],[129,321]]` → `[[189,261],[86,364]]` | 99 | 0 | 0.007185 | 0.1795 |
| 44 | Masked | 83.11% → 83.11% | `[[413,37],[115,335]]` → `[[413,37],[115,335]]` | 0 | 0 | 0.000000 | 0.0000 |

Confusion matrix rows are actual labels and columns are predictions, in
human, AI order. The first 1,337 frames matched bitwise for all 900 clips.
The extra 264 frames were normalized padding at −1. Both masked checkpoints
gave identical logits and probabilities at the two widths. At the fixed
threshold, the seed-43 baseline moved 72 decisions from human to AI and
the seed-44 baseline moved 99.

| Seed | Model | Common Voice false alarms, 1,337 → 1,601 | MMS-TTS | CosyVoice3 | Llafazani |
| ---: | --- | ---: | ---: | ---: | ---: |
| 43 | Baseline | 128 → 168 | 76 → 102 | 149 → 150 | 144 → 149 |
| 43 | Masked | 66 → 66 | 75 → 75 | 136 → 136 | 150 → 150 |
| 44 | Baseline | 205 → 261 | 53 → 76 | 150 → 150 | 118 → 138 |
| 44 | Masked | 37 → 37 | 52 → 52 | 134 → 134 | 149 → 149 |

The replays were checked independently against the validation manifest order,
checkpoint hashes, fixed thresholds, confusion matrices and decision flips.
The paired differences and sample standard deviations were recomputed from
the saved results. All 18 targeted unit tests passed.

- [Aggregate report with seed-42 references and paired statistics](runs/v1_cnn_masked_seed_comparison/summary.json).
- Seed 43 [paired report](runs/v1_cnn_masked_seed_comparison/seed_43/comparison.json), [baseline checkpoint](runs/v1_cnn_masked_seed_comparison/seed_43/baseline/run_k8ztog9g/checkpoint.pt), [masked checkpoint](runs/v1_cnn_masked_seed_comparison/seed_43/masked/run_zx6056s5/checkpoint.pt), [baseline per-clip replay](runs/v1_cnn_masked_seed_comparison/seed_43/baseline_padding.csv) and [masked per-clip replay](runs/v1_cnn_masked_seed_comparison/seed_43/masked_padding.csv).
- Seed 44 [paired report](runs/v1_cnn_masked_seed_comparison/seed_44/comparison.json), [baseline checkpoint](runs/v1_cnn_masked_seed_comparison/seed_44/baseline/run_vo82cioc/checkpoint.pt), [masked checkpoint](runs/v1_cnn_masked_seed_comparison/seed_44/masked/run_y6txky25/checkpoint.pt), [baseline per-clip replay](runs/v1_cnn_masked_seed_comparison/seed_44/baseline_padding.csv) and [masked per-clip replay](runs/v1_cnn_masked_seed_comparison/seed_44/masked_padding.csv).

<!-- gemini-train-001:start -->
## Gemini train batch — 2026-12-09

The author approved 30 voices, including five that were outside the
25-voice listening pilot. The frozen batch contains 1,350 unique v1 train
IDs and normalized texts. It includes all 400 IDs without a synthetic
pair in the joined v1 data and 950 IDs with an existing pair
(317 CosyVoice3, 317 Llafazani and 316 MMS-TTS). Real-audio paths remain
unique references. Adding the full batch to v1 train would give 4,000
unique real references and 4,950 synthetic clips.

Seed 42 fixes the selections, voices and request order. Each voice has 45
assignments, with one assignment in each consecutive block of 30 after
ordering by text length. Mean words per voice range from 8.38 to 8.51.
All pilot texts and v1 validation and test texts are excluded. The five
technical probes use batch IDs and count toward the same voice quotas.

The [frozen manifest](data/interim/gemini_train_001/manifest.jsonl) has SHA-256
`970893491890ac7e9c961ef47ee3dede642a09df9ff886e0d0ffd184c7cf01e4`. The [configuration](data/interim/gemini_train_001/configuration.json)
records the approved model, delivery instruction and pinned sources.
Pilot-based estimates were US$0.57–0.62. The author confirmed sufficient
Prepay credit and disabled auto-reload. The runner checks the remaining
budget before each request.

**Standard API before the Batch API probe** 18/1,350 verified from
20 requests. Verified technical probes: Sulafat, Gacrux, Enceladus, Despina, Zephyr.
Reported usage was 417 input tokens and
1818 output tokens, with estimated standard
paid cost US$0.011116. 2 unsuccessful attempts are retained in the request log. The latest recorded issue was http_error (429) for Orus. The provider's retry deadline is `2026-12-10T09:00+01:00`. All published clips passed the final decoding, format, provenance and SHA-256 audit.

The [local audit summary](data/interim/gemini_train_001/summary.json) includes counts for all
30 voices. The [request log](data/interim/gemini_train_001/progress.jsonl) and all WAVs are
Git-ignored. The batch uses train only.

### Three-sentence Batch API probe

The Gemini Batch API job `batches/n824t03aroanzepzfq2625ro7kj6g8cs80n2`
completed in 137.19 seconds from submission. It used the frozen model, delivery
instruction and assignments for Orus, Alnilam and Schedar. All three returned
sentence IDs matched the requests, and all three WAVs passed decoding and
SHA-256 verification. A fresh audit verified 21/1,350 clips, including the
original 18 with unchanged SHA-256 values. The Batch API reported 41 input
tokens and 192 audio output tokens, for an estimated Batch cost of US$0.00058625.
The job completed without a quota error or retry instruction.

The [job ID](data/interim/gemini_train_001/batch_api_probe_001/job.json)
and [result report](data/interim/gemini_train_001/batch_api_probe_001/report.json)
are local and Git-ignored. The standard runner is paused by the local
reservation file. The author approved submission of the remaining 1,329 IDs
via Batch API. The [continuation report](data/interim/gemini_train_001/batch_api_full_001/report.json)
tracks the saved job IDs, clip audit and reported usage. The frozen manifest
and the SHA-256 values of the 21 starting WAVs are pinned in the local plan.

### Batch API continuation

All 1,329 remaining IDs completed in seven Batch API jobs in
10 minutes 37 seconds from the start of the continuation through the final audit.
The continuation reported 27,299 input tokens and
124,317 audio tokens for
US$0.37977575 at the Batch rate. No continuation jobs or responses
failed. The final audit decoded all 1,350 WAVs and checked their manifest
IDs, metadata and SHA-256 hashes. All 21 starting hashes matched and all 30
voices have 45 clips each. The standard API runner remains paused.

### Gemini train provenance audit and listening sample

All 1,350 Gemini WAVs passed fresh decoding, file-hash and manifest identity
checks. Each links to a distinct Common Voice clip ID, verified against the
v1 train row and Common Voice's `validated.tsv`. All 1,350 real-file hashes
are distinct, and the 950 shared real references also match the joined v1
manifest hashes. There was zero overlap by sentence ID, normalized text or
real clip ID against the full v1 validation and test lists (500 each) and
against the generator-assigned validation subset (450).

Of the 1,350 Gemini sentences, 400 had no synthetic pair in the verified
joined train set. The other 950 also have a synthetic variant from CosyVoice3
(317), Llafazani (317) or MMS-TTS (316). Keep one real recording per Common
Voice clip ID when merging these variants. The combined inventory contains
4,000 distinct real recordings and 4,950 synthetic clips.

The [listening page](data/interim/gemini_train_001/listening_review_001/review.html)
contains one clip per voice. Seed 42 selects ten clips from each within-voice
duration third (range 0.67–6.29 s). Zephyr, Enceladus, Despina, Gacrux and Sulafat
are marked as absent from the listening pilot. The
[audit report](data/interim/gemini_train_001/listening_review_001/audit_report.json)
and [per-ID links](data/interim/gemini_train_001/listening_review_001/real_synthetic_links.jsonl)
record the checks and synthetic variants. The
[sample manifest](data/interim/gemini_train_001/listening_review_001/sample.json)
records the chosen clip IDs and WAV hashes. The author listened to all 30
samples and reported no issues. All 30 are recorded as pronunciation 2/2
and text match yes in the [author ratings CSV](data/interim/gemini_train_001/listening_review_001/gemini-train-30-zera-vleresime.csv).
The CSV matched all 30 entries in the listening list by sentence ID, voice,
original text and WAV SHA-256. Every rating is 2/2 and yes. CSV SHA-256
`0e438edc60209ba276f314bccdca7994076f032d2795fed7c6b05511a100baf7`. This result covers the listening sample.

The technical audit qualifies all 1,350 Gemini WAVs for train, with 1,350
corresponding unique real recordings. Of those, 950 are already referenced
by the joined train set and 400 extend the real inventory. Gemini training
was held pending review of this audit. The author then authorized the
seed-42 masked CNN comparison below.
<!-- gemini-train-001:end -->

<!-- masked-cnn-gemini-seed42:start -->
## Masked CNN with and without Gemini, seed 42

The [extended manifest](data/interim/v1_cnn_gemini_001/audio_manifest.jsonl) has SHA-256
`617c695fac25bbfff4bfce030cc17679c5f779ed64e93a849486a5a93aa79f28`.
Its [audit](data/interim/v1_cnn_gemini_001/audit.json) verifies 4,000 unique real recordings and 4,950
synthetics in train. The 950 sentences with two synthetic versions share one
real clip each. There is zero overlap by sentence ID, normalized text or real
clip ID with either v1 held-out split. All 900 v1 validation rows, audio hashes
and their order are identical. The test audio remains reserved for final
evaluation.

Both runs use the seed-42 v1 boundary and pooling masks, 8 epochs, Adam 0.001,
batch size 24, CPU with four threads, and the same 1,337-frame input format.
Log-Mel uses 16 kHz audio, 64 bands, FFT 400, hop 160 and a −100 dB floor.
The original validation ranking selects the threshold by balanced accuracy,
then proximity to 0.5, then lower threshold. It selects the epoch by balanced
accuracy, then lower validation BCE, then earlier epoch.

Training uses per-clip weight `N/(2*n_class)` and a weighted mean per mini-batch.
With Gemini the weights are 1.11875 for human and 0.9040404040 for AI, each
class totaling 4,475 before mini-batch normalization. Without Gemini both
weights are 1.0 with total 3,600 per class. This rerun uses the weighted loss
path for comparability. The archived v1 result used unweighted BCE.
Validation BCE remains unweighted in both runs.

| Arm | Epoch | Threshold | Balanced accuracy | Confusion matrix | Common Voice false alarms | MMS-TTS recall | CosyVoice3 recall | Llafazani recall |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Without Gemini | 6 | `0.5026288535048461` | 82.22% | `[[373, 77], [83, 367]]` | 77/450 | 82/150 (54.67%) | 136/150 (90.67%) | 149/150 (99.33%) |
| With Gemini | 7 | `0.4499451536299294` | 82.22% | `[[375, 75], [85, 365]]` | 75/450 | 80/150 (53.33%) | 136/150 (90.67%) | 149/150 (99.33%) |

Rows of the confusion matrix are actual labels and columns are predictions
in human, AI order. The change in balanced accuracy is
+0.00 percentage points. The change in Common
Voice false alarms is -2. The expanded
set adds 400 real recordings and uses 373 batches per epoch versus 300 for
the control. This is a single-seed comparison on the validation set used for
model selection. No Gemini clips are present in validation, so the
comparison does not estimate recall on unseen Gemini audio.

- [with_gemini checkpoint](runs/v1_cnn_masked_gemini_seed42/with_gemini/run_w6zyqw2r/checkpoint.pt) and [validation scores](runs/v1_cnn_masked_gemini_seed42/with_gemini/run_w6zyqw2r/validation_predictions.jsonl).
- [control_no_gemini checkpoint](runs/v1_cnn_masked_gemini_seed42/control_no_gemini/run_p_gq8wwr/checkpoint.pt) and [validation scores](runs/v1_cnn_masked_gemini_seed42/control_no_gemini/run_p_gq8wwr/validation_predictions.jsonl).
- [Comparison report](runs/v1_cnn_masked_gemini_seed42/comparison.json) and
  [independent validation replay summary](runs/v1_cnn_masked_gemini_seed42/validation_comparison_verified.json).
<!-- masked-cnn-gemini-seed42:end -->

<!-- masked-cnn-gemini-diagnostic:start -->
### Masked CNN validation diagnostics, seed 42

This analysis uses the two checkpoints' archived decisions on the same 900
validation clips and their stored thresholds (0.5026288535048461 without Gemini,
0.44994515362992943 with Gemini). The checkpoint and prediction hashes,
manifest order and confusion matrices were verified. Test audio was untouched.

| Model | Both correct | Real only wrong | MMS-TTS only wrong | Both wrong | MMS-TTS score higher |
| --- | ---: | ---: | ---: | ---: | ---: |
| Without Gemini | 66 | 16 | 58 | 10 | 128/150 |
| With Gemini | 65 | 15 | 59 | 11 | 128/150 |

The same 128 pairs ranked MMS-TTS higher for both checkpoints. The other 22
ranked Common Voice higher, with zero ties. Median MMS-TTS-minus-real score
gaps were +0.312 without Gemini and +0.297 with Gemini.

| Source | Without Gemini errors | With Gemini errors |
| --- | ---: | ---: |
| Common Voice | 77/450 (17.11%) | 75/450 (16.67%) |
| MMS-TTS | 68/150 (45.33%) | 70/150 (46.67%) |
| CosyVoice3 | 14/150 (9.33%) | 14/150 (9.33%) |
| Llafazani | 1/150 (0.67%) | 1/150 (0.67%) |

Activity is an energy proxy from 20 ms windows above both −50 dBFS and
40 dB below the peak frame RMS. Internal pauses are inactive runs of at
least 200 ms between active frames. Whole-file and active-only RMS use
mono 16 kHz audio. Near clipping is any native-channel sample at absolute
amplitude 0.999 or above. Results compare correct and incorrect clips
overall and within source-specific duration quartiles. MP3 duration uses
decoded samples and can be slightly shorter than the container header value.

Common Voice false positives were longer (median 6.23 vs 4.90 s) with more
active audio (4.28 vs 2.70 s) and less leading plus trailing quiet
(1.17–1.18 vs 1.61–1.62 s). Higher activity fraction and less quiet at the
edges corresponded to higher error in all four duration quartiles in both
models. Whole-file RMS was about 2 dB higher for false positives and had the
same direction in three quartiles. Internal-pause medians differed by at
most 0.02 s. Only 9/450 real clips met the near-clipping criterion. Errors
were 3/9 among them in both models, compared with 74/441 and 72/441 on the
other real clips. The association was inconsistent across duration groups.

Missed MMS-TTS clips were shorter (3.27 vs 4.26 s), had less active audio
(2.10 vs 3.11 s), more edge quiet (0.76 vs 0.67 s) and lower whole-file RMS
(about −28.04 vs −27.50 dBFS). The activity fraction, interior active time,
edge quiet and whole-file RMS directions held in all four quartiles in both
models. Clips with more internal pauses had higher error in the three
quartiles where that comparison was possible. The overall median internal
pause time was zero in both outcome groups. No synthetic clips met the
near-clipping criterion.

For Common Voice, 53 speakers contributed between 1 and 40 clips each.
Two speakers with at least 14 clips had 9/17 and 7/14 false alarms in both
models. At the pooled error rates for the corresponding duration strata,
the expected counts were about 2.6 and 2.2. This is a descriptive check
with sparse speakers and possible recording or text differences.

The [blind A/B page](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/review.html) presents eight sentence pairs
with shuffled A/B positions. Four error examples are matched to four pairs
classified correctly by both models using the closest sum of absolute
duration differences for the two members. The local answer key is separate.
[Pair scores](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/mms_pairs.csv), [clip measures](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/per_clip.csv),
[acoustic group summaries](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/acoustic_groups.csv),
[length-stratified errors](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/stratified_error_rates.csv),
[speaker counts and rates](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/common_voice_speakers.csv) and
[summary](runs/v1_cnn_masked_gemini_seed42/validation_diagnostics/summary.json) contain the supporting results.

Proposed next experiment: randomize the amount of leading and trailing
quiet during training, drawing from the same distribution for human and AI.
Keep the validation audio and model-selection procedure fixed and measure
whether the error-rate gap by edge quiet shrinks within duration quartiles.
This tests sensitivity to edge quiet while the current associations remain
observational. The [seed-42 experiment](#masked-cnn-gemini-edge-quiet-seed42) below records the outcome.
<!-- masked-cnn-gemini-diagnostic:end -->

<!-- masked-cnn-gemini-edge-quiet:start -->
<a id="masked-cnn-gemini-edge-quiet-seed42"></a>
## Train-only edge quiet on the masked CNN with Gemini, seed 42

The run reused the frozen 8,950-clip train manifest, seed, eight epochs,
CPU configuration, initialization, shuffle order, class weights, 1,337-frame
width and checkpoint selection procedure from the archived with-Gemini run.
The original 900 validation audio files passed their SHA-256 checks. Replaying
the archived checkpoint reproduced all 900 saved prediction records.

The waveform transform located activity in 20 ms frames using the diagnostic
RMS cutoff (above both −50 dBFS and 40 dB below peak frame RMS), with an
additional −45 dBFS sample-peak guard and a 100 ms margin on either side.
A clip with no detected activity keeps its entire original waveform. The
transform replaces quiet outside the protected interval with digital
silence. PCG64 seeded with 42 draws each side independently, per clip and
epoch, from the same discrete uniform distribution of 0–500 ms in
10 ms steps for both classes. The shared range fits the fixed input width
without truncating audio or capping individual draws.

The pre-training audit verified all 71,600 scheduled transforms across
8,950 clips. The retained waveform was bitwise identical, including all
internal pauses. All replacement samples were zero. The longest augmented
input fit in 1,277 Mel frames. The transform removed quiet samples from at
least one side of 3,865/4,000 human and 2,284/4,950 synthetic clips.
The run took 50 min 55 s, including that audit and both replays.
The 19 targeted unit tests passed. The final test audio remained untouched.

| Model | Epoch | Threshold | Balanced accuracy | Common Voice false alarms | MMS-TTS recall | CosyVoice3 recall | Llafazani recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| With Gemini | 7 | `0.44994515362992943` | 82.22% | 75/450 (16.67%) | 80/150 (53.33%) | 136/150 (90.67%) | 149/150 (99.33%) |
| With Gemini + edge-quiet augmentation | 3 | `0.54804828966479` | 82.33% | 65/450 (14.44%) | 70/150 (46.67%) | 137/150 (91.33%) | 149/150 (99.33%) |

Balanced accuracy changed by +0.11 percentage points and Common Voice
false alarms changed by -10. These are single-seed results on the
validation set used for epoch and threshold selection. Gemini has no
validation clips, so the experiment does not estimate recall for Gemini.
The activity detector is an energy proxy for quiet boundaries.

| Model | MMS-TTS higher | Common Voice higher | Ties | Median MMS-TTS minus Common Voice |
| --- | ---: | ---: | ---: | ---: |
| With Gemini | 128/150 | 22/150 | 0 | +0.297 |
| With Gemini + edge-quiet augmentation | 120/150 | 30/150 | 0 | +0.191 |

Pair rankings changed for 8 pairs (8 from MMS-TTS higher to Common Voice higher).

Within each source-specific duration quartile, the original diagnostic
cutoffs split clips at median edge quiet. The table compares the magnitude
of the low-minus-high error-rate gap between models.

| Source | Gap narrowed | Gap widened | Gap unchanged |
| --- | ---: | ---: | ---: |
| Common Voice | 4/4 | 0/4 | 0/4 |
| MMS-TTS | 0/4 | 4/4 | 0/4 |
| CosyVoice3 | 1/4 | 0/4 | 3/4 |
| Llafazani | 0/4 | 0/4 | 4/4 |

- [Comparison and checkpoint references](runs/v1_cnn_masked_gemini_edge_quiet_seed42/comparison.json) and [independent verification](runs/v1_cnn_masked_gemini_edge_quiet_seed42/independent_verification.json).
- [Pre-training transform audit](runs/v1_cnn_masked_gemini_edge_quiet_seed42/transform_audit.json) and [train bounds for each clip](runs/v1_cnn_masked_gemini_edge_quiet_seed42/train_edge_bounds.csv).
- [All 150 MMS-TTS/Common Voice pairs](runs/v1_cnn_masked_gemini_edge_quiet_seed42/mms_pairs.csv), [stratified rates](runs/v1_cnn_masked_gemini_edge_quiet_seed42/edge_quiet_stratified_error_rates.csv) and [quiet-error gaps](runs/v1_cnn_masked_gemini_edge_quiet_seed42/edge_quiet_error_gaps.csv).
<!-- masked-cnn-gemini-edge-quiet:end -->

### Exploratory validation comparison at a common false-alarm cap

The two existing seed-42 checkpoints were compared using their saved scores
for the same 900 validation clips. Each threshold is the smallest binary64
value strictly above the 66th-highest Common Voice score under the rule
`score_ai >= threshold`. For both models, the immediately lower threshold
produces 66 false alarms.

| Model | Threshold | Common Voice false alarms | MMS-TTS detected | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| With Gemini | `0.496590615006752` | 65/450 | 70/150 | 81.56% |
| With Gemini + edge-quiet augmentation | `0.5480335039638236` | 65/450 | 70/150 | 82.33% |

At the common cap, the augmented model detected seven additional synthetic
clips overall and gained 0.78 percentage points in balanced accuracy.
These are exploratory results because the same validation set supplied
both the thresholds and the metrics. The test split remained untouched.
[Operating-point report](runs/v1_cnn_masked_gemini_edge_quiet_seed42/validation_false_alarm_cap65.json).

<!-- masked-cnn-gemini-edge-trim:start -->
<a id="masked-cnn-gemini-edge-trim-seed42"></a>
## Train-only edge trimming with Gemini, seed 42

The approved rule reused the activity boundary detector from the edge
silence audit. After mono conversion to 16 kHz, a 20 ms frame is protected
if its RMS exceeds both −50 dBFS and the clip peak frame RMS minus 40 dB,
or if any sample exceeds −45 dBFS in absolute amplitude. The contiguous
interval from the first protected frame through the last is kept with
up to 100 ms of original audio at each end. Clips with no detected activity
are kept whole. Trimming precedes log-Mel extraction and applies to train.
The original recordings and the 900 validation clips were preserved.

The eight-epoch run used the same manifest, masked CNN architecture,
initialization, epoch shuffles, CPU configuration, Adam setup, and
checkpoint selection as the no-augmentation with-Gemini control. Both
use the same train BCE weights (human 1.11875 and AI
0.9040404040404041) and unweighted validation BCE. The selected epochs were
7 for the control and 3 for the trimmed model.

The pre-training audit reproduced the 10 pilot examples and all archived
train boundaries. The counts include clips with at least one sample
removed from either end. All 8,950 train and 900 validation file hashes
were verified.

| Source | Shortened | Train clips |
| --- | ---: | ---: |
| Common Voice | 3865 | 4000 |
| MMS-TTS | 1188 | 1200 |
| CosyVoice3 | 809 | 1200 |
| Llafazani | 192 | 1200 |
| Gemini | 95 | 1350 |

The operating threshold was set for each saved checkpoint after model
selection, as the smallest binary64 above the 66th-highest Common Voice
score under the rule `score_ai >= threshold`.

| Model | Threshold | Common Voice false alarms | Balanced accuracy | MMS-TTS recall | CosyVoice3 recall | Llafazani recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| With Gemini | `0.496590615006752` | 65/450 | 81.56% | 70/150 (46.67%) | 131/150 (87.33%) | 148/150 (98.67%) |
| With Gemini and edge trim | `0.3343596780377874` | 65/450 | 81.67% | 71/150 (47.33%) | 131/150 (87.33%) | 148/150 (98.67%) |

The trimmed model detected one additional MMS-TTS clip. Balanced
accuracy increased by 0.11 percentage points. The threshold
and metrics use the same validation partition and the result covers one
seed. Validation contains no Gemini clips. Test audio remained untouched.
All 23 targeted tests passed, and the per-clip decisions and trim counts
were independently recomputed.

- [Approved preflight evidence](runs/v1_cnn_masked_gemini_trim_seed42/preflight/preflight.json) and [configuration](runs/v1_cnn_masked_gemini_trim_seed42/configuration.json).
- [Trim audit](runs/v1_cnn_masked_gemini_trim_seed42/trim_audit.json) and [per-clip trim boundaries](runs/v1_cnn_masked_gemini_trim_seed42/train_trim_bounds.csv).
- [Comparison](runs/v1_cnn_masked_gemini_trim_seed42/comparison.json), [predictions at the cap](runs/v1_cnn_masked_gemini_trim_seed42/run_96tbh2tp/validation_cap65_predictions.jsonl) and [independent verification](runs/v1_cnn_masked_gemini_trim_seed42/independent_verification.json).
<!-- masked-cnn-gemini-edge-trim:end -->

<a id="final-v1-test-package"></a>
## Final v1 test package — 2026-12-10

The [readiness audit](runs/v1_final_test_readiness_2026-12-10/readiness_protocol.json)
identified 175 eligible sentences among the 500 reserved v1 test IDs. The
[frozen assignment](data/interim/v1_final_test_001/assignment.json) allocates
174 pairs and one reserve with seed 42. Each pair uses one original Common
Voice recording and one rendition of the same sentence. The 46 selected
Common Voice speaker IDs appeared in the earlier test on different sentences.
The sentence IDs and normalized texts have no prior exposure in the audited
experiments. The selected speaker IDs are disjoint from historical fitting
and selection and from v1 train and validation.

| Generator | Pairs | Frozen voices |
| --- | ---: | --- |
| MMS-TTS | 58 | 58 single built-in voice |
| CosyVoice3 | 58 | 29 Female and 29 Male |
| Llafazani | 58 | 29 Agon and 29 Dardan |

The 58 MMS-TTS and 58 Llafazani WAVs already present passed decoding, identity
and SHA-256 checks against the frozen assignment. The local CosyVoice3 worker
generated the missing 58 WAVs with the frozen settings after a cache-path type
correction in `scripts/prepare_v1_final_test.py`. All assigned slots passed and
the reserve was unused.

| Role | Run | Seed | Epoch | Validation threshold | Checkpoint SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| Primary | `run_8xs77aw2` | 44 | 8 | `0.3232223806325614` | `b15e30902e178936b10b373f2164d266990c4e8d1f017b1ef71e94093759af49` |
| Paired MMS-weighted model | `run_8k4pk7d0` | 44 | 8 | `0.31449751763725203` | `3c86e669013a1fd9e64ff324498e7aab56ba4a28569be7aac4981f4389e8fd60` |

All six checkpoint hashes match the audit. Recalculation from the saved
validation predictions gives the primary model the highest combined
CosyVoice3 and Llafazani recall, 289/300 (140/150 and 149/150), at the
common operating point of 65/450 Common Voice false alarms. The paired
model detects 287/300 at the same validation false-alarm count.

The validation comparisons also tracked the effects of extra training
weight for MMS-TTS. At 65/450 Common Voice false alarms, the weighted model
caught 2, 6 and 40 additional MMS-TTS clips for seeds 42, 43 and 44,
respectively. These are validation comparisons. [Seed 42 evidence](runs/v1_cnn_masked_gemini_mms_weighted_seed42/comparison.json), [seeds 43–44 evidence](runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44/comparison.json).

The [scoring protocol](data/interim/v1_final_test_001/scoring_protocol.json)
fixes the same manifest order and audio bytes for both models, with the
original log-Mel settings and length masks. The rule is `score_ai >= threshold`
at each checkpoint's fixed validation threshold. The metrics are recall for
CosyVoice3 and Llafazani individually (each denominator 58) and together
(denominator 116), MMS-TTS recall (denominator 58), Common Voice false-alarm
count and rate (denominator 174), and balanced accuracy across all 348 clips
(the mean of synthetic recall and Common Voice specificity). The false-alarm
cap applies in validation. Test thresholds are fixed throughout the evaluation.

The [final manifest](data/interim/v1_final_test_001/test_pairs.jsonl) has SHA-256
`786a685856e31321be69e10a5f7017c0e5f6cfbbb061c73c5d622eba77edb13a`.
The [package audit](data/interim/v1_final_test_001/verification.json) decoded
all 174 original MP3s and 174 synthetic WAVs and checked their format,
waveform quality, provenance and hashes. The largest projected log-Mel
input is 1,027 frames within the fixed 1,337-frame width. The audit accepts
relative rounding differences of up to `1e-15` for RMS across the pinned
NumPy environments and compares SHA-256 and all other waveform fields exactly.
The [independent verification](data/interim/v1_final_test_001/independent_verification.json)
confirmed the manifest, all 348 audio hashes and all six checkpoint hashes.
Pronunciation and intelligibility remain pending author listening review.
This milestone ended at technical verification, before classifier inference.

<a id="final-v1-test-inference"></a>
## Final v1 test inference — 2026-12-10

The [pre-inference exposure audit](runs/v1_final_test_evaluation_2026-12-10/exposure_audit.json)
linked the 58 MMS-TTS and 58 Llafazani WAVs reused from package preparation
to their frozen test assignments through the generation journals, per-clip
sidecars and SHA-256 hashes. All 174 pairs passed checks for original audio,
synthetic provenance, exposure by sentence ID and normalized text, and
speaker eligibility. The 46 speaker IDs had appeared in the earlier test on
different sentences. Author listening review of pronunciation and
intelligibility is pending.

Two epoch-8 seed-44 checkpoints scored the 348 clips in manifest order,
with the Common Voice clip first in each pair. Both used the same
1,337-frame log-Mel input width and length masks. The fixed validation
thresholds were `0.3232223806325614` for the primary and
`0.31449751763725203` for the paired MMS-weighted model. Each decision
used `score_ai >= threshold`.

| Final test metric | Primary `run_8xs77aw2` | Paired `run_8k4pk7d0` |
| --- | ---: | ---: |
| MMS-TTS recall | 30/58 (51.72%) | 41/58 (70.69%) |
| CosyVoice3 recall | 57/58 (98.28%) | 56/58 (96.55%) |
| Llafazani recall | 58/58 (100.00%) | 58/58 (100.00%) |
| CosyVoice3 and Llafazani recall | 115/116 (99.14%) | 114/116 (98.28%) |
| Common Voice false alarms | 48/174 (27.59%) | 51/174 (29.31%) |
| Balanced accuracy, all 348 clips | 77.87% | 79.89% |

The paired MMS-weighted model detected 11 more MMS-TTS clips and one fewer
CosyVoice3 clip, with three more Common Voice false alarms. Balanced
accuracy increased by 2.01 percentage points in this seed-44 comparison.
An independent pass reread both prediction files, verified all 696 clip
records against manifest order and the frozen thresholds, and recomputed
all metrics and confusion matrices.

- [Primary clip predictions](runs/v1_final_test_evaluation_2026-12-10/run_8xs77aw2_predictions.jsonl)
- [Paired clip predictions](runs/v1_final_test_evaluation_2026-12-10/run_8k4pk7d0_predictions.jsonl)
- [Independently recomputed metrics and artifact hashes](runs/v1_final_test_evaluation_2026-12-10/metrics.json)

## Exploratory OpenAI Realtime Albanian pilot — 2026-12-10

Six author-supplied sentences showed zero normalized text matches across
five pinned train, validation and test manifests, including a comparison
that ignored punctuation. After the cost estimate was approved, OpenAI
Realtime `gpt-realtime-2.1-mini` generated six clips in separate requests
with the built-in `marin` voice. The original samples are preserved as mono
24 kHz PCM16 WAVs. Total duration is 20.7 seconds and the estimated cost
from API usage is USD 0.009246. The API transcripts match all six prompts
when compared as normalized words.

The author listened to all six clips, rated all six positively and reported
no errors. The frozen primary checkpoint `run_8xs77aw2`, epoch 8, classified
all six clips as AI at threshold `0.3232223806325614`. AI scores ranged from
0.650131 to 0.916569. This separate exploratory result covers one voice and
six synthetic clips.

- [Preflight and overlap audit](data/interim/openai_realtime_albanian_pilot_001/preflight.json)
- [Pilot manifest and clip hashes](data/interim/openai_realtime_albanian_pilot_001/pilot_manifest.json)
- [Listening page](data/interim/openai_realtime_albanian_pilot_001/degjimi.html) and [author's recorded review](data/interim/openai_realtime_albanian_pilot_001/listening_review.json)
- [Per-clip predictions](data/interim/openai_realtime_albanian_pilot_001/predictions.json) and [inference summary](data/interim/openai_realtime_albanian_pilot_001/inference_summary.json)

<a id="realtime-extension"></a>
## Exploratory OpenAI Realtime extension — 2026-12-10

This extension contains 50 new Albanian sentences. The frozen plan uses the
project's whitespace-based length categories of 2–6, 7–11 and 12–14 words.
Normalized text, also compared without punctuation, produced zero matches
within the extension, against the first six pilot texts or across the five
pinned train, validation and test manifests. The frozen distribution is
9/8/8 for `marin` and 8/9/8 for `cedar` in short/medium/long order. The mean
word counts are 8.80 and 8.84, respectively. Each sentence has one voice.

`gpt-realtime-2.1-mini` used the same reading instruction as the first pilot.
The final 50 mono PCM16 WAVs at 24 kHz were verified by decoded PCM and WAV
SHA-256. Every final API transcript matches its prompt after normalization
and punctuation removal. The API marked the first attempt for clip 08
incomplete at the output token limit. One retry at 240 tokens recovered the
clip with the same text, voice and instructions. Both attempts were retained.
Total final duration is 181.65 seconds. The usage-based cost estimate is
USD 0.0825566, including the incomplete attempt. Manual listening is pending.

The frozen `run_8xs77aw2` epoch 8 checkpoint scored the 50 clips with
threshold `0.3232223806325614`. The counts below were recomputed from the
saved per-clip scores and decisions.

| Voice | Short | Medium | Long | Overall |
| --- | ---: | ---: | ---: | ---: |
| `marin` | 9/9 | 8/8 | 8/8 | 25/25 |
| `cedar` | 7/8 | 9/9 | 8/8 | 24/25 |
| Total | 16/17 | 17/17 | 16/16 | 49/50 |

The only missed clip was `realtime-sq-ext-10` (`cedar`, short), with an AI
score of 0.184968. The 98% recall is for this synthetic-only extension.
Each voice received different sentences, so the results describe these
assignments. The six-clip pilot and final v1 test retain their own results.

- [Frozen assignment and overlap audit](data/interim/openai_realtime_albanian_extension_001/frozen_plan.json)
- [Audio manifest, API usage and recovered attempt](data/interim/openai_realtime_albanian_extension_001/extension_manifest.json)
- [Listening page](data/interim/openai_realtime_albanian_extension_001/degjimi.html)
- [Per-clip predictions](data/interim/openai_realtime_albanian_extension_001/predictions.json) and [recomputed counts](data/interim/openai_realtime_albanian_extension_001/inference_summary.json)

<a id="long-mms-pilot"></a>
## Exploratory MMS-TTS pilot on 12–14-word Albanian sentences — 2026-12-10

The frozen plan holds 17 sentences of 12 words, 17 of 13 and 16 of 14.
All 50 are distinct under project normalization and a punctuation-insensitive
comparison. The audit found zero overlaps across 19 local text inventories
covering train, validation, the final v1 test and earlier pilots. Master
seed 42 and the per-sentence seeds were frozen before synthesis.

Local CPU generation reused the v1 MMS-TTS synthesis pipeline with
`facebook/mms-tts-sqi`, revision `1ff16df5f391884d5ea36627298acb2e68b45be2`,
and its single built-in voice. Speaking rate was 1.0, noise scale 0.667,
and noise-scale duration 0.8. All 50 original mono 16 kHz float32 WAVs
passed decoding and SHA-256 checks. Total duration was 288.672 seconds.
Manual review of pronunciation and text match is pending.

The primary `run_8xs77aw2` checkpoint at epoch 8 scored the pilot at the
fixed validation threshold `0.3232223806325614`. The v1 column uses
archived predictions from the same checkpoint and threshold, joined to
the final v1 manifest by sentence ID and verified audio identity.

| Word count | New pilot AI recall | Final v1 MMS-TTS AI recall |
| --- | ---: | ---: |
| 12 | 9/17 (52.94%) | 1/4 (25.00%) |
| 13 | 8/17 (47.06%) | 3/6 (50.00%) |
| 14 | 12/16 (75.00%) | 6/7 (85.71%) |
| 12–14 | 29/50 (58.00%) | 10/17 (58.82%) |

Both sets of counts were recomputed from saved predictions. This
synthetic-only pilot has its own sentences and length quotas, and its
results are reported separately from the final v1 test.

- [Frozen prompts, seeds and overlap audit](data/interim/mms_tts_long_albanian_pilot_001/frozen_plan.json)
- [WAV manifest and audio hashes](data/interim/mms_tts_long_albanian_pilot_001/pilot_manifest.json) and [listening page](data/interim/mms_tts_long_albanian_pilot_001/degjimi.html)
- [Pilot predictions](data/interim/mms_tts_long_albanian_pilot_001/predictions.json), [archived v1 slice](data/interim/mms_tts_long_albanian_pilot_001/v1_mms_12_14_predictions.json) and [recomputed counts](data/interim/mms_tts_long_albanian_pilot_001/inference_summary.json)

<a id="long-common-voice-pilot"></a>
## Exploratory Common Voice pilot on 12–14-word Albanian sentences — 2026-12-10

The local validated Common Voice 27 Albanian pool supplied 26 eligible
original MP3s for the requested quotas of 17, 17 and 16. The frozen
seed-42 selection uses all eligible recordings and all six eligible
speaker IDs, with 15, 4, 3, 2, 1 and 1 clips per speaker. The audit found
zero overlap in speaker ID, sentence ID, normalized text, recording path
or audio SHA-256 with used v1 train, validation and final test data. It
also checked text uniqueness within the pilot and against earlier
audited pilot texts. All 26 originals passed decoding and hash checks.

The disjointness claim is scoped to the evaluated v1 model data. All 26
sentences were in the unused v1 test reservation. All six speaker IDs
appeared in the older provisional baseline train or validation, which
also used nine of these recordings and their texts. Expanding the
speaker exclusion to that historical baseline leaves zero eligible
validated recordings of these lengths. Manual listening remains pending.

The primary `run_8xs77aw2` checkpoint (epoch 8) scored the original MP3s
through the same feature and mask pipeline as the final v1 test at the
frozen validation threshold `0.3232223806325614`.

| Word count | Eligible and scored | Recognized as human | False alarms as AI |
| --- | ---: | ---: | ---: |
| 12 | 7 | 1 | 6 |
| 13 | 13 | 3 | 10 |
| 14 | 6 | 1 | 5 |
| Total | 26 | 5 (19.23%) | 21 (80.77%) |

The counts were recomputed from the saved predictions. The exploratory
false-alarm rate describes this pool of 26 clips with unequal speaker
contributions. It is recorded separately from the final v1 test result.

- [Frozen manifest and exposure audit](data/interim/common_voice_long_albanian_pilot_001/frozen_manifest.json)
- [Listening page for original recordings](data/interim/common_voice_long_albanian_pilot_001/degjimi.html)
- [Per-clip predictions](data/interim/common_voice_long_albanian_pilot_001/predictions.json) and [recomputed counts](data/interim/common_voice_long_albanian_pilot_001/inference_summary.json)

<a id="omnilingual-aln-audit"></a>
## Omnilingual ASR `aln_Latn` metadata audit — 2026-12-10

The two Parquet shards at revision `8648ba8946377697b427ae952076e49fc0e5e44d`
are in `data/raw/omnilingual_asr/aln_Latn/`. Both match the upstream LFS
SHA-256 values. The audit read Parquet metadata columns, including
`duration` and `raw_text`, without decoding waveforms. It found 597 clips
across two speaker IDs (`spk01` 298, `spk02` 299), with a median duration of
23.61 s and a range of 14.22–35.26 s. After removing transcription tags,
two segments had 14 words. Both are from `spk02`. There were zero exact
normalized text matches across the 21 local inventories checked.

All clips exceed the evaluation pipeline's input width of 1,337 log-Mel
frames (approximately 13.37 s). The proposal is to assess segmentation
on the 298 source recordings of `spk01` and reserve `spk02`'s 299 source
recordings for evaluation if the corpus is used. This split would leave
one evaluation speaker and no third speaker for independent validation.
The milestone ended at metadata audit. [Pinned dataset card](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus/blob/8648ba8946377697b427ae952076e49fc0e5e44d/README.md) · [Download evidence](data/interim/omnilingual_asr_aln_Latn_audit_001/download_manifest.json) · [Metadata audit](data/interim/omnilingual_asr_aln_Latn_audit_001/metadata_audit.json).

<a id="aasist-v1-validation"></a>
## Exploratory AASIST comparison on v1 validation — 2026-12-12

Official AASIST and the frozen seed-44 CNN `run_8xs77aw2`, epoch 8,
were compared on the same 900 v1 validation clips. CNN predictions came
from the archive at `0.3232223806325614`. All IDs, source labels, paths and
audio SHA-256 hashes matched the pinned manifest. The 8-clip smoke run
covered two clips from each source before full inference.

| Metric | AASIST | CNN, epoch 8 |
| --- | ---: | ---: |
| Balanced accuracy | 45.44% | 82.44% |
| ROC-AUC | 0.515062 | 0.911595 |
| Common Voice false alarms | 65/450 (14.44%) | 65/450 (14.44%) |
| Recall MMS-TTS | 0/150 (0.00%) | 68/150 (45.33%) |
| Recall CosyVoice3 | 9/150 (6.00%) | 140/150 (93.33%) |
| Recall Llafazani | 15/150 (10.00%) | 149/150 (99.33%) |

AASIST used commit `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` and `models/weights/AASIST.pth`
with SHA-256 `51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0`. SoundFile decoding and conditional mono
conversion and 16 kHz resampling fed the official 64,600-sample eval
padding. The AI score was the negative of the official bona-fide
logit. The minimum binary64 threshold giving at most 65 false alarms
was `4.016286849975587`. Its immediate predecessor
`4.016286849975586` gave
66 false alarms.

AASIST corrected 0 CNN errors and added
68 new errors on MMS-TTS. On Common Voice, it
corrected 52 and added 52.
The same validation clips were used to choose the operating point and
measure performance. The comparison is exploratory.

- [Report and reproduction instructions](reports/v1_aasist_validation_comparison.md)
- [Configuration, hashes and metrics](runs/v1_aasist_comparison_2026-12-12/summary.json) · [Smoke run](runs/v1_aasist_comparison_2026-12-12_smoke/summary.json)
- [AASIST scores](runs/v1_aasist_comparison_2026-12-12/aasist_scores.jsonl) · [Paired predictions](runs/v1_aasist_comparison_2026-12-12/paired_predictions.jsonl) · [Independent verification](runs/v1_aasist_comparison_2026-12-12/verification.json)

<a id="nes2net-v1-validation"></a>
## Exploratory WavLM + Nes2Net-X comparison on v1 validation — 2026-12-12

The author-linked ASVspoof 5 checkpoint `epoch_14_0.051.pth`
from `asvspoof5` commit `fceab5f2e30a96bcfaee941f5fc5a002b59fc3be` loaded strictly.
Its SHA-256 is `153bc119a47a7c826d1e822ca898525889a1b615e88f442ae947bbd0961e0a7f`. The official configuration
uses WavLM-Large, nested ratios 8×8, SE ratio 1, dilation 1 and mean
pooling. The frozen model scored the same 900 clips as the archived
CNN `run_8xs77aw2`, epoch 8, and the official AASIST baseline.

| Metric | WavLM + Nes2Net-X | CNN, epoch 8 | AASIST |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.667210 | 0.911595 | 0.515062 |
| Balanced accuracy | 62.33% | 82.44% | 45.44% |
| Common Voice false alarms | 65/450 (14.44%) | 65/450 (14.44%) | 65/450 (14.44%) |
| Recall MMS-TTS | 85/150 (56.67%) | 68/150 (45.33%) | 0/150 (0.00%) |
| Recall CosyVoice3 | 17/150 (11.33%) | 140/150 (93.33%) | 9/150 (6.00%) |
| Recall Llafazani | 74/150 (49.33%) | 149/150 (99.33%) | 15/150 (10.00%) |

The CPU smoke run scored 8 clips in
17.42 s. Audio was adapted to mono 16 kHz before
the official 64,600-sample prefix or repeat padding. The AI score was
the negative of the official bona-fide logit. The minimum binary64
threshold was `-4.067438125610351`. Its immediate predecessor
gave 66 false alarms.
Nes2Net-X corrected 41 CNN errors on
MMS-TTS and introduced 24. On Common Voice
it corrected 55 and introduced 55.
Threshold selection and reporting used the same validation clips.

- [Report and reproduction instructions](reports/v1_nes2net_validation_comparison.md)
- [Smoke run](runs/v1_nes2net_comparison_2026-12-12_smoke/summary.json) · [Checkpoint provenance](runs/v1_nes2net_comparison_2026-12-12_smoke/checkpoint_provenance.json) · [Configuration and results](runs/v1_nes2net_comparison_2026-12-12/summary.json)
- [Nes2Net-X scores](runs/v1_nes2net_comparison_2026-12-12/nes2net_scores.jsonl) · [Paired predictions](runs/v1_nes2net_comparison_2026-12-12/paired_predictions.jsonl) · [Independent verification](runs/v1_nes2net_comparison_2026-12-12/verification.json)

<a id="verispoof-plus-v1-preflight"></a>
## VeriSpoof-Plus validation preflight — 2026-12-12

All 900 v1 validation audio files matched the pinned manifest by ID and
SHA-256 and decoded to finite, nonempty mono audio. The saved CNN,
AASIST and Nes2Net-X predictions matched the same manifest. Official
VeriSpoof code is pinned to `cd98143d59bdf0e90276ab792e8df240cd76020b`
and `AustinXiao/VeriSpoof-Plus` to `ef5b12112da17e0949b5e19fe0f9f198c9570fd9`.
Detection exports the official spoof-minus-bona-fide log-likelihood.

The local GeForce 930MX (compute capability 5.0, 2,048 MiB) is below
the official native CUDA bf16 requirement. The author approved a
private Colab probe with a notebook-generated WAV and zero extra
cost. Browser automation stopped before opening Colab because the
selected Node 22.15.0 runtime is below its 22.22.0 minimum. No Colab GPU
was assigned. This attempt transferred no audio or project files. The
probe and full validation were subsequently completed in Lightning.
See the [successful comparison](#verispoof-plus-v1-results).

- [Preflight report](reports/v1_verispoof_plus_preflight.md)
- [Local verification evidence](runs/v1_verispoof_plus_preflight_2026-12-12/preflight.json)
- [Prepared validation notebook](notebooks/14_v1_verispoof_plus_gpu_validation.ipynb)

<a id="verispoof-plus-v1-results"></a>
## VeriSpoof-Plus exploratory validation comparison — 2026-12-13

The frozen VeriSpoof-Plus checkpoint scored the same 900 v1 validation clips
on an NVIDIA L4 in the private Lightning Studio. At 65/450 Common Voice
false alarms, it detected all 450 synthetic clips. Balanced accuracy was
92.78% and ROC-AUC was 0.995462. It corrected 152 CNN errors and introduced
59. The 8-clip smoke test passed, and independent recomputation from the
paired predictions matched the reported metrics. Threshold selection and
reporting used the same validation set.

- [Report](reports/v1_verispoof_plus_preflight.md)
- [Metrics](runs/v1_verispoof_plus_comparison_2026-12-13/summary.json)
- [Paired predictions](runs/v1_verispoof_plus_comparison_2026-12-13/paired_predictions.jsonl)

<a id="v1-band-stats-cnn"></a>
## CNN with masked spectral-band statistics — 2026-12-13

The seed-44 run kept the MMS-weighted training recipe, frozen v1
train/validation manifest, preprocessing and epoch selection. The two
convolutions feed masked means and population standard deviations in four
Mel bands. The new readout has 1,377 trainable parameters overall.
Checkpoint `run_mmgkus9y`, epoch 8, scored 92.56% balanced accuracy and
0.993175 ROC-AUC at 65/450 false alarms. It detected 150/150 MMS-TTS,
148/150 CosyVoice3 and 150/150 Llafazani. The MMS-weighted reference
achieved 86.67% balanced accuracy at the same alarm count.

At equal recall of 395/450 synthetic clips, the new CNN needed 5/450
false alarms. The weighted CNN needed 65/450 and VeriSpoof-Plus needed
8/450. The new CNN's validation threshold of `0.4237190944994857`
maximizes balanced accuracy under the existing rule, giving 13/450 false
alarms and 430/450 synthetic detections. The matched-recall threshold
`0.6450249700538023` is documented separately. These operating points
were explored on validation. The final test was outside this experiment.

- [Analysis and results](reports/v1_verispoof_inspired_cnn_analysis.md)
- [Configuration](runs/v1_cnn_band_stats_seed44_2026-12-13/protocol.json) · [Metrics](runs/v1_cnn_band_stats_seed44_2026-12-13/summary.json)
- [False-alarm and recall tradeoff](runs/v1_cnn_band_stats_seed44_2026-12-13/real_voice_tradeoff.json) · [Paired predictions](runs/v1_cnn_band_stats_seed44_2026-12-13/paired_predictions.jsonl)

<a id="v1-band-stats-test-preflight"></a>
## Band-statistics CNN on the final v1 test — preflight, 2026-12-13

The epoch-8 candidate `run_mmgkus9y` reproduced all 900 archived
validation scores exactly. Its two frozen thresholds are
`0.4237190944994857` (430/450 synthetic detections, 13/450 false alarms)
and `0.6450249700538023` (395/450 detections, 5/450 false alarms).
The preflight verified all 348 test audio hashes and the 348 archived
application decisions at `0.3232223806325614`.

Exact checks found no overlap by ID, normalized text, audio path, SHA-256
or Common Voice speaker metadata. A further punctuation-insensitive check
found one test sentence (CosyVoice3 pair `030dd51e…`) with the same
wording as a train sentence (`0ac7d43d…`) after removing the final period.
Candidate inference on the 174-pair manifest stopped at the author's
requested checkpoint. The author then approved a 173-pair comparison
excluding that pair for both models. The full manifest and original
application results were retained. The approved comparison is recorded below.

- [Preflight report](reports/v1_band_stats_vs_app_test_preflight.md)
- [Frozen thresholds, hashes and exact collision](runs/v1_band_stats_vs_app_test_2026-12-13/preflight_blocked.json)

<a id="v1-band-stats-test173"></a>
## Band-statistics CNN on the 173-pair v1 test subset — 2026-12-13

The repeated full-manifest text audit reproduced one match with train
and zero with validation. It used NFC, casefold and whitespace collapse,
then replaced Unicode punctuation with spaces and collapsed whitespace
again. The CosyVoice3 pair `030dd51e…` was excluded for both models.
The manifest of 173 Common Voice, 58 MMS-TTS, 57 CosyVoice3 and 58
Llafazani clips was hashed and locked before the epoch-8 candidate's
single inference pass. Archive identity and all saved decisions were
verified against the fixed thresholds.

| Model and threshold | False alarms | Synthetic detections | MMS-TTS | CosyVoice3 | Llafazani | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Application `run_8xs77aw2`, `0.3232223806325614` | 48/173 | 144/173 | 30/58 | 56/57 | 58/58 | 77.75% |
| Candidate `run_mmgkus9y`, `0.4237190944994857` | 18/173 | 168/173 | 55/58 | 55/57 | 58/58 | 93.35% |
| Candidate `run_mmgkus9y`, `0.6450249700538023` | 8/173 | 159/173 | 53/58 | 48/57 | 58/58 | 93.64% |

Against the application, the main threshold corrected 31 human false
alarms and added one. The higher threshold corrected 40 and added zero.
Moving to the higher threshold avoided 10 additional false alarms at
the cost of 9 synthetic detections, including 7 CosyVoice3 clips.
This was a paired comparison on the reused v1 test subset. At the
author's request, the local application now serves `run_mmgkus9y`,
epoch 8, at the fixed operating point `0.6450249700538023`, prioritizing
fewer false alarms. All seven API regression clips matched their
archived labels, with maximum absolute score difference `5.44669182e-08`.
The next evaluation is to measure false alarms and generator recall
at the fixed thresholds on a new independent cohort.

- [Results report](reports/v1_band_stats_vs_app_test173.md)
- [Frozen subset](runs/v1_band_stats_vs_app_test173_2026-12-13/test_pairs_173.jsonl) · [Pre-inference lock](runs/v1_band_stats_vs_app_test173_2026-12-13/pre_inference_lock.json)
- [Paired predictions](runs/v1_band_stats_vs_app_test173_2026-12-13/paired_predictions.jsonl) · [Recomputed metrics](runs/v1_band_stats_vs_app_test173_2026-12-13/summary.json)

<a id="phase-07-full-stack"></a>
## 07 – Aplikacioni full-stack për detektimin e audios AI

The initial application used `run_8xs77aw2`, epoch 8, based on the
[174-pair test](#final-v1-test-inference). Zëri now runs locally from the
separate repository `Albanian-Voice-Detection-App` with `run_mmgkus9y`,
epoch 8, based on the [paired 173-pair comparison](#v1-band-stats-test173).
The frontend, Django API, inference code and application tests are in
that repository at commit `bb29da1`. The local API retains the former
model version on historical analyses.

The [research and application handoff](reports/v1_research_and_app_handoff.md)
records the user flow, private audio storage, segmentation and model
integration. Independent evaluation of long recordings and the audio
retention period remain open.

Listening review remains pending for the full train/validation batches,
the final v1 package, the 50-clip Realtime extension, the 50-clip MMS-TTS
pilot and the 26-clip Common Voice pilot. The Gemini 30-voice sample and
the first six OpenAI Realtime clips have author listening records.

On 2026-12-10 at 18:02 (Europe/Budapest), the author sent Prof. Bardh Rugova
an Outlook request for access to a recording subset of *Albanian Spoken Corpus
in Kosovo 1.0* spanning several regions, with anonymized speaker IDs. The
request asks about academic training and evaluation permissions, access terms
and citation. The supplied `.eml` verifies the request. Access and permission
remain unconfirmed. Keep the follow-up in the thesis journal.
