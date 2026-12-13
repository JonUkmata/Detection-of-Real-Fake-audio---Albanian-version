# Albanian AI-Generated Speech Detection

A Bachelor's thesis project developing a system to classify Albanian speech as
**Human** or **AI-generated** using deep learning. The repository documents
the provisional baseline, the final v1 evaluation and the exploratory audio
pilots.

## Current status

The [original final v1 evaluation](PROJECT_STATE.md#final-v1-test-inference)
used 174 pairs. The primary checkpoint, `run_8xs77aw2`, epoch 8, reached
77.87% balanced accuracy at its frozen validation threshold. The paired
seed-44 model reached 79.89%. The [later paired comparison](reports/v1_band_stats_vs_app_test173.md)
used a common subset of 173 pairs. On that subset, the BandStatsCNN
checkpoint `run_mmgkus9y`, epoch 8, reached 93.64% balanced accuracy
with 8/173 human false alarms at the operating point now used by the
local app.

- **Completed:** read-only Common Voice 27.0 Albanian metadata audit and notebook
  exploration, including speaker concentration, supplied-split text overlap,
  metadata durations and normalized unique-text lengths.
  The validated collection has **6,374 recordings**, **147 nonempty speaker IDs**,
  **6,364 exact unique texts** and **6,355 normalized unique texts** (NFC, casefold
  and whitespace collapse). Speaker IDs are metadata identifiers, not verified identities.
- **Completed:** human approval of 50 pilot texts, selected with seed 42:
  15 short (2–6 whitespace units), 20 medium (7–11), 15 long (12–14).
- **Completed:** MMS-TTS CPU pilot, technical verification and manual listening
  review of all 50 recordings by the project author.
- **Completed:** read-only technical audit of the **51 real recordings** linked to the pilot.
- **Completed:** retrospective notebooks 02–04 covering text selection, the synthetic
  pilot and the historical real-audio technical audit.
- **Documented:** the author's manual audio/text review of all 51 real recordings:
  51 reviewed, 51 matches, no differs/uncertain/pending or recorded playback errors.
  Notebook 05 was executed against the pinned existing export on 2026-11-18.
  This is one evaluator with text available, not classifier accuracy, MOS, WER
  or human-origin verification. The exact listening date is not established.
- **Completed:** baseline CNN training, diagnostics and a three-seed
  duration-weighting comparison on the provisional dataset. Weighting
  increased mean paired balanced accuracy by 5.33 percentage points in
  validation and 2.00 in test. It also increased the number of human clips
  labeled as AI in all three test pairs.
- **Completed:** the Gemini listening pilot with 80 WAVs from 25 voices
  and an exploratory recall check on the three frozen v1 masked CNNs.
- **Completed:** technical verification of the 1,350-clip Gemini train batch.
  The author reviewed one clip per voice. Full-batch listening is pending.
- **Exploratory:** [OpenAI Realtime](PROJECT_STATE.md#realtime-extension),
  [long MMS-TTS](PROJECT_STATE.md#long-mms-pilot),
  [long Common Voice](PROJECT_STATE.md#long-common-voice-pilot)
  and the [Omnilingual ASR metadata audit](PROJECT_STATE.md#omnilingual-aln-audit).
- **Application:** Zëri runs locally from the separate Git repository
  `Albanian-Voice-Detection-App`, which contains the frontend, backend
  and inference API. See the [research and application handoff](reports/v1_research_and_app_handoff.md).

See the [exploration notebook](notebooks/01_dataset_exploration.ipynb),
[reference metadata audit](reports/common_voice_27_sq_metadata_audit.json),
[pilot milestone report](reports/mms_tts_pilot_milestone.md) and
[project state](PROJECT_STATE.md) for evidence and limitations.

## Repository structure

```text
notebooks/          Dataset exploration, CNN experiments and aggregate plots
scripts/            Dataset audits, TTS generation and reusable CNN code
tests/              Local unit tests and listening-tool fixtures
reports/            Reference audit and milestone documentation
data/raw/           Local Common Voice release (ignored)
data/interim/       Local candidates, approvals, audio, reviews and cache (ignored)
runs/               Local checkpoints, training histories and predictions (ignored)
requirements.txt    Selected dependency pins for the used environment
PROJECT_STATE.md    Milestones, decisions and remaining work
```

## Environment and setup

The used environment is **Windows AMD64, Python 3.13.7, `.venv313`, CPU**, with
PyTorch **2.14.1+cpu** and Transformers **4.57.6**. Verification on 2026-11-18
passed all 46 Python unit tests, the JavaScript fixture test (Node v22.15.0)
and `pip check`. A clean installation from the current
requirements has **not** been tested; other platforms and GPU execution have
not been validated.

For a new checkout, use PowerShell from the repository root. First confirm that
the selected Python is 3.13.7. Create the environment only when `.venv313` does
not already exist:

```powershell
py -3.13 --version
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
.\.venv313\Scripts\python.exe -m pip check
```

The separate PyTorch step selects the CPU build used by this project;
[requirements.txt](requirements.txt) pins `torch==2.14.1` but does not select a wheel index.
Only `torch` is needed here, without torchvision or torchaudio.
These instructions follow the official [Python venv documentation](https://docs.python.org/3.13/library/venv.html),
[Windows launcher documentation](https://docs.python.org/3.13/using/windows.html#python-launcher-for-windows),
[PyTorch 2.14.1 CPU instructions](https://pytorch.org/get-started/previous-versions/#v2-14-1)
and [pip requirements documentation](https://pip.pypa.io/en/stable/user_guide/#requirements-files);
they are not a claim of a verified clean rebuild.

Use an existing Jupyter-compatible editor/frontend. If the project kernel is
missing, register the installed ipykernel as described in the
[official kernel instructions](https://ipython.readthedocs.io/en/stable/install/kernel_install.html):

```powershell
.\.venv313\Scripts\python.exe -m ipykernel install --user --name albanian-voice-venv313 --display-name "Python (.venv313 - Albanian Voice)"
```

Select that kernel for the notebook and check its first runtime output. The
requirements include the kernel components, not a Jupyter Notebook/Lab server.

## Local API credentials

Create the root `.env` once, then fill in the variables for the services
you plan to use. The project ignores local environment files.

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

| Service | Variable | Local caller |
| --- | --- | --- |
| Gemini Developer API | `GEMINI_API_KEY` for current workflows. The historical scripts also accept `GOOGLE_API_KEY`. | `scripts.run_gemini_multivoice_pilot`, `scripts.run_gemini_train_batch` and the archived callers under `data/interim/` |
| Hugging Face Space | `HF_TOKEN` for remote synthesis | `data/interim/cosyvoice3_albanian_pilot/resume_batch.py`. Its `--check-local` mode works without authentication. |

The shared [credential loader](scripts/api_credentials.py) checks non-empty
process variables first, then the root `.env`. For Gemini it checks
`GEMINI_API_KEY` before `GOOGLE_API_KEY` within each source. The file uses
UTF-8 and one assignment per line. Single or double quotes can protect
special characters such as `#`. The loader treats values as text.

For a new API, add its variable with an empty value to `.env.example` and
document which script uses it. Read the credential with
`require_api_key("SERVICE_API_KEY")` before the first request. Store the
actual value in the process environment or local `.env`. Error messages
should identify the variable by name and omit its value.

Azure Speech and Zani remain candidates. The local model runners use their
existing model files or caches. The archived API callers under
`data/interim/` also require their original local inputs.

## Local inputs and commands

Run commands from the repository root. Obtain Common Voice separately and
extract the Albanian release under `data/raw/common_voice_27_sq/`. The audit
discovers the directory containing `validated.tsv`; train/dev/test metadata
must also be present. Candidate preparation and the notebook require inputs
matching the SHA-256 hashes in the reference audit. They reuse the TSV-specific
quote policy; generic CSV quote handling miscounts this release's clip manifests.

Tests and the read-only audit:

```powershell
.\.venv313\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv313\Scripts\python.exe -B -m scripts.audit_common_voice data/raw/common_voice_27_sq
```

The audit prints JSON to stdout; it does not replace the saved reference report.

Prepare candidates **only when the default output files do not already exist**:

```powershell
.\.venv313\Scripts\python.exe -B -m scripts.prepare_mms_pilot_candidates
```

This writes 80 candidates/reserves and recording provenance under
`data/interim/mms_tts_pilot_candidates/`. Moving from `candidates.csv` to
`selected_texts.csv` requires **human text review and approval**, preserving
original text, columns and order. The script does not approve or export the
final 50 automatically. The synthesis scripts expect the local approved
`data/interim/mms_tts_pilot_candidates/selected_texts.csv`.

The following are the synthesis entry points, **not routine verification commands**:

```powershell
.\.venv313\Scripts\python.exe -B -m scripts.run_mms_tts_cpu_smoke
.\.venv313\Scripts\python.exe -B -m scripts.run_mms_tts_pilot_batch
```

The smoke script reads only `mms-short-001` from the approved CSV and can download
the pinned model/tokenizer into `data/interim/huggingface_mms_cache/`. Its current
output directory is `data/interim/mms_tts_cpu_smoke_mms-short-001_run02/`.
The batch requires all 50 approved rows and the already-populated cache: it uses
`local_files_only=True` and writes to `data/interim/mms_tts_pilot_batch_001/`.
Both enforce the project's `.venv313` interpreter.

**Candidate and synthesis scripts refuse to overwrite existing outputs.** The
pilot outputs already exist in the working project. Preserve them; do not delete
results to rerun these commands. A new run requires a separately reviewed output
plan. Batch directory-creation or metadata-write errors can interrupt execution;
this known I/O limitation remains unresolved.

## Pilot results and limits

Model: [facebook/mms-tts-sqi](https://huggingface.co/facebook/mms-tts-sqi), revision
`1ff16df5f391884d5ea36627298acb2e68b45be2`. The batch used CPU/float32, inference
seeds 1234–1283 and unchanged checkpoint synthesis parameters. WAVs are mono
float32 at 16 kHz, without resampling, trimming or loudness normalization.

- **Technical:** 50/50 successful generations, no failures.
- **Manual listening:** one evaluator, the project author; 47 ratings of 2,
  3 ratings of 1, and no 0. Here 2 means clear without relying on text, 1 means
  partly clear with some words requiring text, and 0 means unintelligible or no speech.
- **94% is the share rated intelligibility 2, not accuracy or MOS.** Some recordings
  rated 2 still have local pronunciation issues. The review CSV cannot establish
  the actual listening/text-reveal order; this is not a multi-listener study.

No audio was regenerated to improve these results. This small pilot uses one
model/one declared synthetic voice and preserves source-text inaccuracies.
Its 50 text groups link to 51 real recordings with a completed technical audit
and export-documented subjective audio/text review by the author. All 51 were
marked matches with the transcript available; this does not prove noise-free or
clipping-free audio, human origin or objective transcript accuracy.
Supplied Common Voice splits have speaker imbalance and some
normalized-text overlap; final leakage-safe evaluation remains to be designed.

## Baseline replay from a clean checkout

The provisional baseline was recorded at commit `973c225`. Run commands
from the repository root with the archived inputs named below. Fresh
training creates new runs, while the replay steps use the pinned artifacts.

| Step | Command or entry point | Required local inputs | Output and location |
| --- | --- | --- | --- |
| 1. Set up the CPU kernel | Follow [Environment and setup](#environment-and-setup), then run `./.venv313/Scripts/python.exe -B -m unittest discover -s tests -v`. | Python 3.13.7, the CPU PyTorch wheel and the pinned requirements | Local environment, registered kernel and test output. |
| 2. Supply the source and split | `./.venv313/Scripts/python.exe -B -m scripts.audit_common_voice data/raw/common_voice_27_sq` | Common Voice 27.0 Albanian under `data/raw/` for the metadata audit. Restore `data/interim/provisional_split_1500_001/manifest.jsonl` and its split report for the later steps. | The audit reports to stdout. The exact provisional split comes from the archive. |
| 3. Restore the three audio sources | Restore the real Common Voice recordings and the archived MMS-TTS and CosyVoice3 WAVs and reports. | Pinned split, raw clips and archived synthetic inputs under `data/interim/baseline_tts_batch_001/` and the pilot directories | The saved audio paths and hashes remain available to the manifest and notebooks. |
| 4. Supply the audio manifest | Restore the archived manifest and audit. To rebuild from the pinned inputs with the destination absent, run `./.venv313/Scripts/python.exe -B -m scripts.build_baseline_audio_manifest`. | The 500 baseline rows, Common Voice audio and duration metadata, and the two completed TTS reports at their pinned hashes with the matching WAVs | `audio_manifest.jsonl` and `audio_audit.json` under `data/interim/baseline_audio_1500_001/`. |
| 5. Check and train | [Notebook 06](notebooks/06_baseline_cnn_smoke_test.ipynb), then [Notebook 07](notebooks/07_baseline_cnn_training.ipynb) | 06 uses the 20 train pilot texts and the three local audio sources. 07 uses the pinned 1,500-audio manifest, training audio and validation audio. | 06 records smoke-test checks. 07 creates a fresh `runs/baseline_cnn/run_*/` with `checkpoint.pt` and `training_history.json`. |
| 6. Reproduce the diagnostics and validation comparison | [08](notebooks/08_duration_diagnostic.ipynb), [09](notebooks/09_mp3_robustness.ipynb), [10](notebooks/10_duration_weighted_cnn.ipynb) and [11](notebooks/11_duration_weighting_seed_comparison.ipynb) | Archived seed-42 baseline checkpoint and history, pinned audio audit and manifest. 11 also requires the original weighted seed-42 run and its saved validation comparison. | Duration diagnostics, MP3 predictions, training weights and new local weighted or comparison run directories under `runs/`. |
| 7. Evaluate the frozen models | [Notebook 12](notebooks/12_duration_weighting_test_evaluation.ipynb) | Notebook 11's archived summary, all six checkpoints/histories, 225 test clips and the historic seed-42 test report | Fixed configuration, metrics and predictions in `runs/duration_weighting_test_evaluation/evaluation_*/`. |

Before replay, verify SHA-256 for the archived sentence manifest
(`d1f6a7d08056fc0ea76a0bfc34c528b280b518e588eaed5ad58ed618581925f8`)
and audio manifest
(`10314d8645bf15420923678dd20d61a3a8cd9477358779f202fc9a1ecd1618dd`).
Notebook cells document additional archived hashes and paths. Keep new runs
separate and record their own manifests, checkpoints and results. See the
[baseline closure and current limits](PROJECT_STATE.md#verified-documentation-status).

## Baseline CNN experiments

Use the Windows CPU environment described above and start each notebook from a
fresh project kernel. The provisional baseline contains 500 sentences
(350 train, 75 validation, 75 test), each with a Common Voice recording and
one clip each from MMS-TTS and CosyVoice3.

1. Supply the pinned local sentence manifest at
   `data/interim/provisional_split_1500_001/manifest.jsonl` and the underlying
   recordings and TTS reports. For a separate synthesis experiment, the
   entry points are `scripts.run_baseline_tts_probe`, `scripts.run_baseline_mms_tts`
   and `scripts.run_baseline_cosyvoice3`. CosyVoice3 uses its local pilot
   interpreter, model cache and runner. The optional supervisor takes the
   PID of a running CosyVoice3 worker and can update the project and private
   experiment notes after verification. Keep newly synthesized inputs and
   their provenance separate from the pinned archived replay.
2. To rebuild the audio manifest from those existing inputs, use
   `./.venv313/Scripts/python.exe -B -m scripts.build_baseline_audio_manifest`.
   The builder expects a new output directory. The notebooks verify the pinned
   `data/interim/baseline_audio_1500_001/audio_manifest.jsonl` by SHA-256.
3. [06](notebooks/06_baseline_cnn_smoke_test.ipynb) checks the input and training
   pipeline. [07](notebooks/07_baseline_cnn_training.ipynb) trains the first CPU
   baseline. [08](notebooks/08_duration_diagnostic.ipynb) examines duration and
   [09](notebooks/09_mp3_robustness.ipynb) checks one MP3 encoding setting.
4. [10](notebooks/10_duration_weighted_cnn.ipynb) trains the first weighted
   model, [11](notebooks/11_duration_weighting_seed_comparison.ipynb) records
   the three validation pairs, and
   [12](notebooks/12_duration_weighting_test_evaluation.ipynb) evaluates the six
   frozen models on the test split.

Notebooks 08–12 refer to specific archived run paths and SHA-256 values.
To replay the recorded runs, restore their archived inputs at the paths in
the notebook cells. Training creates fresh run directories. A new experiment
needs its own run references and provenance. A clone supplies the code and
saved aggregate outputs. The local manifests, WAVs, checkpoints, histories,
predictions and Gemini batch tools are supplied separately.

The historical Gemini Kore pilot passed author listening review on all six
clips, and the follow-up on the provisional test sentences reached 7/75 WAVs.
The [separate multi-voice listening pilot](PROJECT_STATE.md#gemini-multi-voice-pilot-restart)
and its extension use four Albanian sentences outside v1.

## Existing local real-audio review workflow

[Notebook 05](notebooks/05_real_audio_listening_review.ipynb) documents the procedure
and computed aggregate results from one pinned, validated author export. All four
code cells were executed in a clean .venv313 kernel on 2026-11-18 without audio access.
It records the relative export path and SHA-256; future exports are not selected
automatically. A missing pinned file produces an explicit local-unavailability
message. The older page hint about selecting the newest filename does not control
this notebook's pinned source.
The generic [HTML template](scripts/real_audio_listening_review.html) is versioned.
The generated page, individual manifest and exports remain ignored under
`data/interim/real_audio_listening_review_001/`. Do not regenerate an existing
manifest or overwrite progress. A fresh clone does not contain that local page.

From the repository root, serve the existing page only on localhost:

```powershell
.\.venv313\Scripts\python.exe -B -m http.server 8765 --bind 127.0.0.1 --directory .
```

Open `http://127.0.0.1:8765/data/interim/real_audio_listening_review_001/index.html`.
Use the same browser/profile and origin to recover any saved localStorage progress.
Playback is manual; each of the 51 recordings has a separate answer. Export JSON
regularly into the local review folder using the unique generated filename; retain
older exports. Import validates the manifest and recording identities, then asks
for confirmation before replacing browser progress. Export current progress first.
Browser storage and exported files do not synchronize automatically. Stop the
server with **Ctrl+C** in its terminal. Automated fixture tests passed previously.
The author has now supplied completed review responses; zero recorded playback
errors does not prove testing of every interface function. Browser behavior and
real export/import dialogs have not been independently tested by Codex, and current
browser progress was not inspected. The exact listening date/order is unproven;
2026-11-18 is the documentation/verification date.

Phase 1 remains in progress. Next discuss data expansion and a leakage-safe
speaker/text-aware split protocol before new synthesis or training. No final
dataset, implemented pilot-text isolation or final splits are claimed.

> Historical scope. The preceding paragraph records the state at the earlier
> real-audio review. The provisional split and CNN have since been completed.
> See the [baseline replay workflow](#baseline-replay-from-a-clean-checkout) and
> [current status](PROJECT_STATE.md#verified-documentation-status).

## Local Common Voice audio-quality review

The [quality review](scripts/real_audio_quality_review.html) uses the same 51
pilot recordings as Notebook 05. It records noise, silence and clipping,
with an optional note. Its ratings are separate from the transcript-match
review documented in that notebook.

Run the dedicated localhost server from the repository root with the existing
review manifest and Common Voice release in place.

```powershell
.\.venv313\Scripts\python.exe -B -m scripts.real_audio_quality_review
```

Open `http://127.0.0.1:8767/`. Use **Space** to play or pause and **Enter**
to mark all three criteria as passing. For a separate rating on each
criterion, use the form. Progress is stored in the browser profile for
the same manifest and origin. Export the local CSV to
`data/interim/real_audio_listening_review_001/`. Stop the server with
**Ctrl+C**. The quality review uses its own browser storage.

## Local CosyVoice3 Albanian listening review

The completed Windows CPU pilot has 50 verified, mono float32 WAVs at 24 kHz
(25 Female, 25 Male). The local run generated 47 and reused three verified
samples from the local trials. The author's listening review rated 50/50
as 2/2, compared with 47/50 for MMS-TTS on the same 50 texts. These are
single-listener intelligibility ratings. See [project state](PROJECT_STATE.md#cosyvoice3-albanian-pilot-closure--2026-11-26)
for provenance, timings and limits.

From the repository root, serve the existing local results with Python:

```powershell
python -B .\scripts\cosyvoice3_listening_review.py --port 8766
```

Open `http://127.0.0.1:8766/`. The tool expects the local batch report and
WAVs under `data/interim/cosyvoice3_albanian_pilot/local_cpu_batch_001/`, its
sibling `voice_assignment.csv` and the approved `selected_texts.csv`. It
checks IDs, text, voices and WAV hashes at startup. Ratings save to
`cosyvoice3_albanian_local_cpu_batch_001_review.json`. CSV export uses the
same basename and the columns `text_id,rating,notes`. Both review files are
local and Git-ignored. The server serves existing artifacts and can be
stopped with **Ctrl+C**.

## Dëgjimi i pilotit Llafazani

Hap [faqen lokale](scripts/llafazani_listening_review.html) nga disku në Chrome.
Faqja punon offline. Në një kopje të re të repos, nxirr dosjen `wav/` nga
`Llafazani-website-vleresimi.zip` te
`data/interim/llafazani_listening_review/wav/`, duke ruajtur emrat e skedarëve.

Përdor **Space** për të luajtur ose ndalur audion dhe **0–2** për të vlerësuar
kuptueshmërinë. Vlerësimi të çon te klipi pasues i pavlerësuar. Shënimi
ruhet gjatë shkrimit. Për të vazhduar, rihap të njëjtin skedar me të njëjtin
profil të shfletuesit. Progresi nga faqja e hapur më parë në një shteg tjetër
ruhet në atë shteg. **Shkarko CSV** eksporton listën e pilotit me vlerësimet
dhe shënimet e deritanishme. Mund ta ruash eksportin te
`data/interim/llafazani_listening_review/`.

## Sources, licensing and local-only artifacts

- **Dataset:** [Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets),
  Albanian release `cv-corpus-27.0-2026-09-11`. The bundled dataset README declares
  CC0 and an agreement not to determine speakers' identities.
- **Model:** the [MMS-TTS model card](https://huggingface.co/facebook/mms-tts-sqi#license)
  declares CC-BY-NC 4.0, including attribution and non-commercial restrictions.
  Dataset and model terms are distinct; redistribution rights for the selected
  texts, generated audio and any future combined dataset have not been resolved.

The dataset, real/generated audio, individual candidate/selection/review CSVs,
local provenance, model cache and raw environment reports are excluded from Git.
They must be supplied locally to reproduce the pilot; cloning this repository
does not provide them. Personal thesis notes are kept outside the repository.

## v1 train and validation workflow

The local v1 sentence manifest is `data/manifests/final_split_5000_v1.jsonl`.
Restore it and the frozen generator lists from the local archive. The
[split verifier](scripts/build_final_split_5000.py) and
[assignment audit notes](PROJECT_STATE.md#verified-v1-generator-assignment--2026-12-09)
document their inputs, quotas and hashes.

The MMS-TTS, CosyVoice3 and Llafazani batches each have 1,200 train and
150 validation WAVs. Restore the verified audio and batch ledgers under
`data/interim/`. The [join script](scripts/build_v1_cnn_manifest.py) builds
the 7,200-clip train and 900-clip validation audio manifest, using the
CosyVoice3 hybrid audit for final paths.

[Notebook 13](notebooks/13_v1_cnn_training.ipynb) documents the seed-42
SmallCNN. The [masked pooling experiment](scripts/compare_masked_v1_cnn.py)
and the [paired seed comparison](scripts/compare_masked_v1_cnn_seeds.py)
use the same v1 train and validation data. Preserve the archived runs
under `runs/` to inspect or reproduce the saved comparisons. The
[phase results](PROJECT_STATE.md#v1-cnn-paired-baseline-and-masked-runs-for-seeds-4244)
include validation-only model and threshold selection, fixed-threshold
padding replays and references to the local evidence.

The [final v1 evaluation](PROJECT_STATE.md#final-v1-test-inference) is complete.
Full-batch listening remains pending. The [Gemini train-batch record](PROJECT_STATE.md#gemini-train-batch--2026-12-09)
records the frozen plan, verified WAVs and the author's listening sample.
The archived audio, manifests, checkpoints and predictions linked from
the project state are local artifacts under the repository's Git ignore rules.

## Gemini listening pilot and train batch

The [pilot runner](scripts/run_gemini_multivoice_pilot.py) builds the
local review page at `data/interim/gemini_multivoice_pilot_001/index.html`.
With the archived pilot inputs in place, run it with `extend-prepare` to
rebuild the combined review offline. The [recall check](scripts/evaluate_masked_cnn_gemini_pilot.py)
uses the 80 verified pilot WAVs and original checkpoints for seeds 42–44.
The local CSV reports recall for the 75 shared-sentence clips as well as
for the full AI-only pilot.

The [train runner](scripts/run_gemini_train_batch.py) verifies the pinned
v1 and pilot reports and freezes the train assignment before requesting
audio. Restore those local inputs and the Common Voice files to rebuild
the plan. For a new run, `prepare` writes the manifest and its SHA-256.
`run --budget-usd` takes the confirmed available Prepay amount, verifies
existing files before skipping them and follows the provider's retry
deadline. Confirm auto-reload is off before running. When the local job
is active, read `data/interim/gemini_train_001/summary.json` for progress.
The `audit` mode rechecks the published WAVs offline after the worker has
stopped. Keep the credential file, audio, request logs and author ratings
local.
