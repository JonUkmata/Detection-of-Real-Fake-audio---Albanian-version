
# Project State — Albanian Real/Fake Audio Detection

Last Updated: 2026-11-26

## Project Overview

Bachelor's thesis project focused on detecting AI-generated
versus real human speech in the Albanian language using
Deep Learning.

## Current Phase

Phase 1 — Dataset Collection & Analysis

Status: MMS-TTS pilot implementation, technical verification and the author's
manual listening review are complete: 50 reviewed, 47 ratings of 2 and 3 of 1.
Phase 1 remains in progress. The three pilot commits are verified locally and
in fetched origin/main as of 2026-11-12. The approved read-only technical audit
of the 51 linked real recordings is complete. The author's existing export now
documents completed manual audio/text review: 51 reviewed, 51 matches, no differs,
uncertain, pending or recorded playback errors. Notebook 05 was executed from a
clean .venv313 kernel on 2026-11-18, reading a pinned export without audio access.
The exact listening date/order and current browser storage are not independently
verified. Human origin remains unverified. No trained classifier or final thesis
splits exist. Do not start checks or experiments automatically.

Historical handoff (2026-11-18): “03 – Azure TTS Pilot”, considering Azure Speech as a
second generator. Voice availability, access, cost/quota and output terms remain
to be checked before implementation; no Azure generation or spending is authorized
by this documentation handoff.

The local CosyVoice3 Albanian pilot is complete: 50 technically verified WAVs
and 50/50 author ratings of 2/2. Phase 1 remains in progress. The next discussion
is “03 – Zani: Model Verification & TTS Pilot”. See the pilot closure and return
point below.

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
  No new splits or classifier experiments have been created.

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

## Current Task

The local CosyVoice3 Albanian pilot and the author's listening review are
complete. Phase 1 remains open. TikTok videos are candidates for exploratory
testing, with provenance and audio labels to be verified. Keep them outside
the labeled evaluation dataset while that evidence is missing.

## Return Point

Open “03 – Zani: Model Verification & TTS Pilot”. Zani is a candidate for
a mini-pilot. Its underlying model and model origin are unverified. Establish
the available evidence for the provider, model, version, access and terms
before deciding whether to run a mini-pilot.

## Next Steps

1. Verify Zani's provenance and practical access. Agree on the mini-pilot scope
   before implementation or generation.
2. Record TikTok candidate provenance and the evidence for audio attribution.
   Treat uncertain labels as exploratory.
3. Agree on speaker/text grouping and final-test isolation before dataset
   expansion or training. Azure Speech remains paused pending access.

## Open Questions

- Which real and synthetic audio sources will be included?
- Which Deep Learning models will be compared?
- What evaluation protocol will be used?
- What application architecture will be finalized?
