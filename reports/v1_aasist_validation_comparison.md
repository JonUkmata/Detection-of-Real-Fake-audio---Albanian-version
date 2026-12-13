# AASIST dhe CNN në validation v1 — 2026-12-12

Krahasim eksplorues i modeleve të ngrira në të njëjtat 900 audio të
validation v1. Kampioni ka 450 klipe Common Voice dhe nga 150 për MMS-TTS,
CosyVoice3 dhe Llafazani. Me 65 alarme të rreme për secilin model,
CNN-ja pati 37.00 pikë përqindjeje
më shumë balanced accuracy dhe kapi 333 klipe sintetike më shumë.

| Metrika | AASIST | CNN, epoka 8 |
| --- | ---: | ---: |
| Balanced accuracy | 45.44% | 82.44% |
| ROC-AUC | 0.515062 | 0.911595 |
| Alarme të rreme në Common Voice | 65/450 (14.44%) | 65/450 (14.44%) |
| Recall MMS-TTS | 0/150 (0.00%) | 68/150 (45.33%) |
| Recall CosyVoice3 | 9/150 (6.00%) | 140/150 (93.33%) |
| Recall Llafazani | 15/150 (10.00%) | 149/150 (99.33%) |

| Burimi | Gabime të CNN-së të korrigjuara | Gabime të reja nga AASIST | Të dy gabim | Të dy saktë |
| --- | ---: | ---: | ---: | ---: |
| MMS-TTS | 0 | 68 | 82 | 0 |
| Common Voice | 52 | 52 | 13 | 333 |

Balanced accuracy është mesatarja e recall-it për klasën AI dhe
specificity për Common Voice. ROC-AUC përdor të gjithë score-t e paprerë,
me AI si klasë pozitive. Për dy burimet në tabelën e çiftuar, një gabim
i korrigjuar është një klip që CNN-ja klasifikoi gabim dhe AASIST saktë.
Gabimi i ri ka drejtimin e kundërt.

## Modelet dhe përpunimi i audios

- U përdor konfigurimi zyrtar `config/AASIST.conf` në commit-in `a04c9863f63d44471dde8a6abcb3b082b07cd1d1`.
  SHA-256 e `models/weights/AASIST.pth` është `51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0`.
  [Konfigurimi](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/config/AASIST.conf) · [Checkpoint-i](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/models/weights/AASIST.pth)
- Dekodimi përdori SoundFile. Rregulli i përshtatjes për këtë validim
  ishte mesatarja e kanaleve për hyrjet shumëkanalëshe dhe resampling
  në 16 kHz vetëm kur duhej, me `librosa` dhe `soxr_hq`.
  Formatet e dekoduara ishin 16000 Hz / 1ch × 150, 24000 Hz / 1ch × 300, 32000 Hz / 1ch × 450.
  U thirr drejtpërdrejt `data_utils.pad` i AASIST me 64 600 mostra
  (4,0375 sekonda). Klipet e gjata merren nga fillimi, të shkurtrat
  përsëriten. U prenë 496 klipe dhe u përsëritën 404.
  [Përpunimi zyrtar](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/data_utils.py#L39-L46) · [Dataset-i zyrtar i vlerësimit](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/data_utils.py#L83-L99)
- Kodi zyrtar etiketon `bonafide` me indeksin 1 dhe eksporton
  `batch_out[:, 1]`. U ruajt logiti zyrtar dhe u përdor
  `aasist_score_ai = -aasist_score_bonafide` që score më i lartë të
  nënkuptojë AI për të dy modelet.
  [Etiketat zyrtare](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/data_utils.py#L16-L36) · [Eksporti zyrtar i score-it](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/main.py#L291-L309)
- Për CNN-në `run_8xs77aw2`, seed 44, epoka 8, u përdorën score-t dhe
  vendimet e arkivuara te pragu `0.3232223806325614`. ID-ja e klipit
  identifikohet me çiftin `(sentence_id, source)`. Të 900 rekordet
  përputhen me manifestin në ID, renditje, burim, etiketë, shteg dhe
  SHA-256 të audios. U kontrolluan edhe SHA-256 i arkivit, i checkpoint-it
  të CNN-së dhe i çdo skedari audio.
  [Arkivi i CNN-së në pragun e dokumentuar](../runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44/seed_44/control/run_8xs77aw2/validation_cap65_predictions.jsonl)

## Pragu dhe verifikimi

Rregulli është `AI` kur `score_ai >= threshold`. Për AASIST, score-i i
66-të më i lartë mes score-ve të Common Voice ishte
`4.016286849975586`. Ky prag do të jepte
66 alarme të rreme.
U përdor numri pasues binary64 `4.016286849975587`, pragu më i ulët që
respekton maksimumin 65. U arritën 65/450 alarme të rreme.
CNN-ja përdori pikën e dokumentuar me 65/450.

Prova teknike u bë së pari me dy klipe nga secili burim, gjithsej tetë.
Inference u ekzekutua në CPU, float32, me batch 4, 4 threads,
`model.eval()`, `torch.inference_mode()`, seed 0 dhe algoritme
deterministe. U përdorën Python 3.13.7, PyTorch 2.14.1+cpu, NumPy 2.5.4,
SoundFile 0.14.0 (libsndfile 1.2.2), librosa 1.0.0 dhe soxr 1.1.0.
Krahasimi i score-ve të provës me ekzekutimin e plotë dha diferencë
maksimale absolute `1.1920929e-07`.
Kontrolli i pavarur rilexoi 900 çiftet, verifikoi hash-et e audios dhe
rillogariti ROC-AUC me të gjitha 202 500 çiftet AI–njeri, duke numëruar
barazimet me gjysmë pike. Ai rillogariti edhe balanced accuracy, matricat
e konfuzionit, alarmin në pragun fqinj dhe kalimet e gabimeve.
Katër teste të fokusuara kaluan.

## Kufizimet

Pragu i AASIST u zgjodh dhe performanca u mat në të njëjtin validation.
Edhe pika e CNN-së ishte zgjedhur duke përdorur këtë validation, që
shërbeu po ashtu për përzgjedhjen e checkpoint-it të saj. AASIST është
checkpoint i trajnuar në ASVspoof 2019 LA. Kampioni shqiptar përdor
MP3 për Common Voice dhe WAV për gjeneratorët, me sample rates origjinale
të ndryshme. Krahasimi kap sjelljen e dy pipeline-ve të ngrira në këtë
përzierje burimesh dhe formatesh. Vlerësimi i përgjithësimit do të kërkonte
një ndarje të pavarur me pragje të ngrira paraprakisht.
[Referenca AASIST](https://arxiv.org/abs/2110.01200v1) · [Repoja zyrtare në commit-in e përdorur](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1)

## Evidenca lokale

- [Script-i i riprodhimit](../scripts/compare_aasist_validation.py) · [Testet](../tests/test_compare_aasist_validation.py)
- [Përmbledhja e provës me 8 klipe](../runs/v1_aasist_comparison_2026-12-12_smoke/summary.json) · [Score-t e provës](../runs/v1_aasist_comparison_2026-12-12_smoke/aasist_scores.jsonl)
- [Konfigurimi, hash-et dhe metrikat](../runs/v1_aasist_comparison_2026-12-12/summary.json) · [Verifikimi i pavarur](../runs/v1_aasist_comparison_2026-12-12/verification.json)
- [Score-t AASIST për 900 ID](../runs/v1_aasist_comparison_2026-12-12/aasist_scores.jsonl) · [Predikimet e çiftuara sipas ID-së](../runs/v1_aasist_comparison_2026-12-12/paired_predictions.jsonl)

Nga rrënja e projektit, me klonin e fiksuar të AASIST në
`../aasist-official`, përdor një direktori të re për secilin ekzekutim.

~~~powershell
.venv313/Scripts/python.exe -m scripts.compare_aasist_validation ../aasist-official runs/aasist_recheck_smoke --smoke
.venv313/Scripts/python.exe -m scripts.compare_aasist_validation ../aasist-official runs/aasist_recheck_validation
~~~
