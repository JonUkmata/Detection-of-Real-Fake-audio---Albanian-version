# VeriSpoof-Plus në validation v1 — verifikimi paraprak

## Rezultati i plotë në validation — 2026-12-13

VeriSpoof-Plus kapi 450/450 klipe sintetike te 65/450 alarme të
rreme. Audioja e Common Voice erdhi nga kopja lokale e shkarkuar
më parë. Pas miratimit të autorit, 450 MP3-të e manifestit u kopjuan
në studion private Lightning. Të 900 hash-et u kontrolluan para
inferencës. Modeli i ngrirë përdori `detect()` me batch 1 dhe bf16
native në NVIDIA L4. Prova me 8 klipe zgjati 2.445 s, ndërsa 900
klipet 141.304 s. Kulmi i VRAM-it të alokuar në të dyja ishte 6.002 GiB.
Score-t e tetë klipeve të provës përputheshin saktësisht me ato të
ekzekutimit të plotë.

| Metrika | VeriSpoof-Plus | CNN | AASIST | Nes2Net-X |
| --- | ---: | ---: | ---: | ---: |
| ROC-AUC | 0.995462 | 0.911595 | 0.515062 | 0.667210 |
| Balanced accuracy | 92.78% | 82.44% | 45.44% | 62.33% |
| Alarme të rreme | 65/450 | 65/450 | 65/450 | 65/450 |
| Recall MMS-TTS | 150/150 | 68/150 | 0/150 | 85/150 |
| Recall CosyVoice3 | 150/150 | 140/150 | 9/150 | 17/150 |
| Recall Llafazani | 150/150 | 149/150 | 15/150 | 74/150 |

Pragu minimal binary64 ishte `-7.875157833099364`. Pragu fqinj
`-7.875157833099365` jepte 66 alarme. VeriSpoof-Plus korrigjoi 152
gabime të CNN-së dhe shtoi 59. Në MMS-TTS korrigjoi 82 dhe shtoi 0.
Në Common Voice korrigjoi 59 dhe shtoi 59. Metrikat u rillogaritën
nga parashikimet e ruajtura. Krahasimi është eksplorues, sepse pragu
u zgjodh dhe u mat në të njëjtin validation.

[Score-t sipas ID-së](../runs/v1_verispoof_plus_returned_2026-12-13/verispoof_scores.jsonl) · [Predikimet e çiftuara](../runs/v1_verispoof_plus_comparison_2026-12-13/paired_predictions.jsonl) · [Metrikat](../runs/v1_verispoof_plus_comparison_2026-12-13/summary.json) · [Verifikimi](../runs/v1_verispoof_plus_comparison_2026-12-13/verification.json)

U verifikuan ID-të dhe SHA-256 i të 900 skedarëve audio. Të gjithë
skedarët u dekoduan në sinjale mono të fundme dhe jo bosh. Tre arkivat
e predikimeve përputhen me manifestin. Përmbledhja përfshin metrikat e
rillogaritura të modeleve referencë. [Evidenca lokale](../runs/v1_verispoof_plus_preflight_2026-12-12/preflight.json)

| Burimi | Klipe | Sample rate |
| --- | ---: | ---: |
| Common Voice | 450 | 32 kHz |
| MMS-TTS | 150 | 16 kHz |
| CosyVoice3 | 150 | 24 kHz |
| Llafazani | 150 | 24 kHz |

## Versionet dhe score-i

- Kodi zyrtar `swagshaw/verispoof` në commit
  `cd98143d59bdf0e90276ab792e8df240cd76020b`. [Kodi](https://github.com/swagshaw/verispoof/tree/cd98143d59bdf0e90276ab792e8df240cd76020b)
- Checkpoint-i `AustinXiao/VeriSpoof-Plus` në revision
  `ef5b12112da17e0949b5e19fe0f9f198c9570fd9`. Konfigurimi ka
  `llm_dtype=bfloat16` dhe dritare 128 000 mostrash. Arkitektura e
  encoder-it dhe filtrat mel merren nga
  `Qwen/Qwen3-ASR-1.7B-hf` në revision `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`.
  [Checkpoint-i](https://huggingface.co/AustinXiao/VeriSpoof-Plus/tree/ef5b12112da17e0949b5e19fe0f9f198c9570fd9) · [Qwen](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf/tree/bcd2b5b7f32b480ab5790554cfa8347f246a14f3)
- `model.detect()` raporton diferencën midis log-likelihood të
  përgjigjes `spoof` dhe asaj `bonafide`. Score-i më i lartë tregon
  më shumë evidencë për klasën sintetike. API-ja merr kanalin e parë,
  riformaton në 16 kHz dhe pret ose përsërit sinjalin në 8 s. Krahasimi
  përdor score-in e papërpunuar. [Implementimi zyrtar](https://github.com/swagshaw/verispoof/blob/cd98143d59bdf0e90276ab792e8df240cd76020b/verispoof/inference.py)

## Statusi i GPU-së dhe i provës

GPU-ja lokale GeForce 930MX, compute capability 5.0 dhe 2 048 MiB VRAM,
është nën kërkesën zyrtare për bf16 native në CUDA. PyTorch lokal
`2.14.1+cpu` raporton 0 pajisje CUDA. [Kërkesat zyrtare](https://github.com/swagshaw/verispoof#installation)

Destinacioni i autorizuar për provën teknike është një notebook privat
në Google Colab, me buxhet shtesë 0 € dhe një WAV të krijuar brenda
notebook-ut. Kontrolli i browser-it dështoi para hapjes së Colab:
`node_repl` zgjodhi `C:\Program Files\nodejs\node.exe` v22.15.0
dhe kërkon të paktën v22.22.0. Rinicializimi dha të njëjtin gabim.
Nuk u krijua notebook privat në Colab dhe nuk ka caktim GPU, kohë
inference, VRAM të matur ose score për këtë provë.

## Rikonfigurimi i browser-it dhe prova teknike në Colab

U ndryshua vetëm `NODE_REPL_NODE_PATH` në tabelën
`[mcp_servers.node_repl.env]` të konfigurimit personal të Codex.
Rruga e re tregon te Node v24.22.1 i paketuar. Një nisje diagnostike
e serverit zyrtar me këtë konfigurim nisi pikërisht atë ekzekutues dhe
përfundoi një qelizë REPL. Pas reset-it të kernelit, mjeti i browser-it
në sesionin aktiv raportoi sërish `C:\Program Files\nodejs\node.exe`
v22.15.0. Ky reset nuk zbatoi konfigurimin e ri në procesin e mjetit
të sesionit aktiv. [Konfigurimi i mjedisit MCP](https://learn.chatgpt.com/docs/config-file/config-reference)

Në këtë përpjekje nuk u hap Colab. GPU-ja, VRAM-i, bf16 native,
koha dhe score-i mbeten të pamatura. Nuk u transferua audio e
projektit dhe nuk pati shpenzim. Qelizat më poshtë janë për një Colab
privat bosh, me GPU brenda kuotës ekzistuese. Qeliza e dytë krijon
brenda runtime-it një ton WAV dysekondësh për provën teknike.

### Kontrolli i GPU-së

```python
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Colab nuk ka caktuar një GPU CUDA.")

device = torch.device("cuda:0")
torch.cuda.set_device(device)
gpu = torch.cuda.get_device_properties(device)
native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
print({
    "gpu": gpu.name,
    "vram_gib": round(gpu.total_memory / 2**30, 2),
    "compute_capability": f"{gpu.major}.{gpu.minor}",
    "native_bf16": native_bf16,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
})
if not native_bf16 or gpu.major < 8:
    raise RuntimeError("GPU-ja e caktuar nuk plotëson kërkesën për bf16 native.")
```

### Prova teknike me një WAV të krijuar në Colab

```python
import json
import math
import os
from importlib.metadata import distribution, version
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import wave

import numpy as np
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError("Prova kërkon GPU CUDA me bf16 native.")

commit = "cd98143d59bdf0e90276ab792e8df240cd76020b"
revision = "ef5b12112da17e0949b5e19fe0f9f198c9570fd9"
qwen_revision = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
subprocess.run(
    [sys.executable, "-m", "pip", "install",
     f"verispoof @ git+https://github.com/swagshaw/verispoof.git@{commit}"],
    check=True,
)
origin = json.loads(distribution("verispoof").read_text("direct_url.json"))
assert origin["vcs_info"]["commit_id"] == commit

from huggingface_hub import snapshot_download
from verispoof import VeriSpoof
import verispoof.encoder as encoder

qwen = snapshot_download(
    "Qwen/Qwen3-ASR-1.7B-hf", revision=qwen_revision,
    allow_patterns=["config.json", "processor_config.json", "preprocessor_config.json"],
)
assert Path(qwen).name == qwen_revision
encoder.AUT_REPO = qwen
checkpoint = snapshot_download(
    "AustinXiao/VeriSpoof-Plus", revision=revision,
    allow_patterns=["config.json", "audio_encoder.safetensors", "audio_tokenizer.safetensors",
                    "token_head.safetensors", "llm/*"],
)
assert Path(checkpoint).name == revision

sample_rate = 16_000
t = np.arange(sample_rate * 2) / sample_rate
tone = 0.12 * np.sin(2 * np.pi * 440 * t) * np.sin(np.pi * t / 2) ** 2
path = Path("verispoof_probe.wav")
with wave.open(str(path), "wb") as wav:
    wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
    wav.writeframes((32767 * tone).astype("<i2").tobytes())

device = torch.device("cuda:0")
torch.cuda.set_device(device)
torch.cuda.reset_peak_memory_stats(device)
model = VeriSpoof.from_pretrained(checkpoint, device=str(device))
model.net.requires_grad_(False)
torch.cuda.synchronize(device)
load_peak = torch.cuda.max_memory_allocated(device)
torch.cuda.reset_peak_memory_stats(device)
start = perf_counter()
with torch.inference_mode():
    result = model.detect(str(path), batch_size=1)
torch.cuda.synchronize(device)
detect_seconds = perf_counter() - start

score = result["score"]
if type(score) not in (int, float) or not math.isfinite(score):
    raise ValueError(f"Score i pavlefshëm: {score!r}")
print({
    "code_commit": commit,
    "checkpoint_revision": revision,
    "transformers": version("transformers"),
    "score": score,
    "label": result["label"],
    "first_detect_seconds": round(detect_seconds, 3),
    "load_peak_allocated_gib": round(load_peak / 2**30, 3),
    "detect_peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
    "detect_peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
})
```

## Prova teknike e ekzekutuar nga autori — 2026-12-13

Sipas logut të autorit, `model.detect()` përfundoi me commit-in
`cd98143d59bdf0e90276ab792e8df240cd76020b`, checkpoint-in
`ef5b12112da17e0949b5e19fe0f9f198c9570fd9` dhe Transformers 5.27.1.
Score-i ishte i fundëm, `1.7499734163284302`, me etiketën `spoof`.
Thirrja e parë zgjati 2.019 s. Kulmi i VRAM-it të alokuar ishte 5.925
GiB gjatë ngarkimit dhe 6.002 GiB gjatë inferencës. Kulmi i rezervuar
gjatë inferencës ishte 6.219 GiB.

Qeliza e provës krijon një ton WAV dysekondësh. Ky rezultat konfirmon
funksionimin e inferencës. Matja e mëvonshme në të folur jepet në
seksionin e rezultateve në fillim të raportit.
Logu identifikon mjedisin `cloudspace` me Python 3.14 dhe nuk
përmban daljen e qelizës për emrin e GPU-së, VRAM-in total apo bf16
native. Paralajmërimi për `past_key_values` nuk e ndërpreu ekzekutimin.

## Qasja në të dhënat e validimit

Autorizimi për Colab mbulon WAV-in teknik të krijuar aty. Për validimin
me audion e projektit mbetet të përcaktohet qasja e lejuar për secilin
burim. Mozilla deklaron CC0 për Common Voice dhe kufizime për
rihostim/rishpërndarje. Mundësia për ta marrë drejtpërdrejt nga Mozilla
brenda një mjedisi të miratuar duhet verifikuar përpara përdorimit.
MMS-TTS ka checkpoint CC BY-NC 4.0. Licencat e modeleve të sintezës,
zërat hyrës dhe të drejtat mbi klipet e gjeneruara duhen kontrolluar
veçmas. [Common Voice 27 Shqip](https://mozilladatacollective.com/datasets/cmu5z0t4t00genq07z8zelxlo) · [Kushtet Common Voice](https://commonvoice.mozilla.org/en/terms) · [MMS-TTS](https://huggingface.co/facebook/mms-tts-sqi) · [CosyVoice3](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) · [Llafazani](https://huggingface.co/llafazani/kokoro-shqip)

## Krahasimi i përgatitur

- [Notebook-u lokal i validimit në GPU](../notebooks/14_v1_verispoof_plus_gpu_validation.ipynb)
  kontrollon bf16 native, hash-et e audios, score-t e fundme për provën
  me 8 klipe, kohën dhe VRAM-in. Ekzekutimi i 900 klipeve ka një hap të
  veçantë pas provës dhe lejes për audion.
- [Script-i lokal](../scripts/compare_verispoof_validation.py) verifikon
  arkivat dhe skedarët e kthyer, cakton pragun minimal binary64 me
  maksimum 65/450 alarme dhe rillogarit metrikat e çiftuara nga skedari
  i ruajtur. Krahasimi i kryer në Lightning është eksplorues. Zgjedhja
  e pragut dhe raportimi përdorën të njëjtin validation.
