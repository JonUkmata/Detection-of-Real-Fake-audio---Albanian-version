# Detektimi i audios AI në shqip — raport për ChatGPT

Ky projekt diplome klasifikon të folurin në shqip si njerëzor ose
të gjeneruar me AI. Kërkimi krahasoi modele të ngrira, trajnoi një
variant të ri të CNN-së dhe kontrolloi sa zëra njerëzorë etiketohen
gabimisht si AI. Aplikacioni lokal **Zëri** përdor tani modelin e ri
`run_mmgkus9y`, epoka 8, në pragun `0.6450249700538023`. Në
nëngrupin e testit v1 kjo pikë dha **8/173 alarme të rreme**
kundrejt **48/173** të modelit të mëparshëm dhe kapi **159/173**
klipe sintetike kundrejt **144/173**.

## Krahasimi i modeleve të gatshme

Krahasuam checkpoint-et zyrtare AASIST, WavLM + Nes2Net-X të trajnuar
në ASVspoof 5 dhe VeriSpoof-Plus me CNN-në origjinale `run_8xs77aw2`,
epoka 8. Të gjitha matjet përdorën të njëjtat 900 klipe të validimit,
me 450 Common Voice dhe nga 150 për MMS-TTS, CosyVoice3 dhe
Llafazani. Fiksuam versionet dhe origjinën e checkpoint-eve, verifikuam
përpunimin hyrës dhe drejtimin e score-it, dhe përdorëm prova të vogla
para inferencës së plotë. I bashkuam rezultatet sipas ID-së dhe
rillogaritëm metrikat nga predikimet e ruajtura.

| Modeli në validation | Balanced accuracy | ROC-AUC | Alarme të rreme | Kapje AI |
| --- | ---: | ---: | ---: | ---: |
| CNN origjinale | 82,44% | 0,911595 | 65/450 | 357/450 |
| AASIST | 45,44% | 0,515062 | 65/450 | 24/450 |
| WavLM + Nes2Net-X | 62,33% | 0,667210 | 65/450 | 176/450 |
| VeriSpoof-Plus | 92,78% | 0,995462 | 65/450 | 450/450 |

Prova në Colab u bllokua te runtime-i i shfletuesit. Prova teknike
me një WAV të gjeneruar dhe më pas inferenca e validimit u kryen në
Lightning. Verifikimi i plotë përdori një NVIDIA L4 me bf16 native
dhe zgjati 141,3 sekonda. Me pragun zyrtar `score > 0`,
VeriSpoof-Plus kapi po 450/450 dhe dha 11/450 alarme të rreme.
Pragjet e përshtatura dhe metrikat u nxorën nga i njëjti validation,
prandaj tabela është eksploruese. Mbivendosja e mundshme e të dhënave
tona me korpuset e trajnimit të VeriSpoof-Plus mbetet e paverifikuar.

Për provën manuale u përgatit edhe një dosje lokale. CSV-ja e
disponueshme përmban 17 klipe sintetike. CNN-ja origjinale etiketoi
14 si AI dhe 3 si njerëzore. Ajo provë nuk ka klipe njerëzore ose
rezultate manuale të çiftuara për VeriSpoof, ndaj shërben si ushtrim
i veçantë.

[AASIST](v1_aasist_validation_comparison.md) ·
[Nes2Net-X](v1_nes2net_validation_comparison.md) ·
[VeriSpoof-Plus](v1_verispoof_plus_preflight.md)

## Ndryshimi në CNN dhe evidenca e përmirësimit

Te CNN-ja origjinale, një mesatare globale pas konvolucioneve
përmblidhte secilin kanal dhe humbiste pozicionin në frekuencë dhe
shpërndarjen e aktivizimeve. Në validation, **82 nga 93** klipet
sintetike që modeli origjinal i quajti njerëzore ishin MMS-TTS.
VeriSpoof-Plus na dha hipotezën se një përfaqësim audio më i pasur
mund të ndihmonte edhe një model të vogël.

Ruajtëm dy konvolucionet dhe shtuam pooling të maskuar mbi katër
breza frekuencash. Për secilin kanal dhe brez, modeli llogarit
mesataren dhe devijimin standard nga kornizat e vlefshme. Klasifikuesi
linear merr 128 vlera dhe i gjithë modeli ka 1 377 parametra.
Statistikat përshkruajnë ndryshimet e aktivizimeve përgjatë klipit
pa koduar rendin e tyre kohor. Përpunimi mbeti mono, 16 kHz, 64
breza log-Mel dhe maksimum 1 337 korniza të maskuara.

Përfunduam një trajnim me seed 44, 8 950 klipe train, 900 validation,
8 epoka, batch 24 dhe Adam me learning rate 0,001. Ashtu si referenca
e peshuar, MMS-TTS kishte peshë dyfish brenda klasës sintetike.
Te 65/450 alarme, CNN-ja
e re kapi 448/450 klipe sintetike dhe arriti **92,56% balanced
accuracy**, kundrejt **86,67%** të CNN-së së peshuar. Për të arritur
395/450 kapjet e asaj reference, CNN-së së re i mjaftuan **5/450**
alarme, kundrejt **65/450**. Krahasimi me recetën e njëjtë mbështet
hipotezën për pooling-un në këtë eksperiment me një seed. Rezultati
nuk përcakton nëse fitimi vjen kryesisht nga brezat apo nga
devijimi standard dhe nuk izolon dallimet me VeriSpoof-Plus.

Checkpoint-i i modelit aktiv ruhet lokalisht te
`runs/v1_cnn_band_stats_seed44_2026-12-13/run_mmgkus9y/checkpoint.pt`
me SHA-256
`82b146660f8bea9980a1c582c16aeac106c9de2ee97ad529f4749f0b47597846`.
Versioni dhe pragu regjistrohen veçmas nga kodi i trajnimit.

[Analiza e modelit dhe receta e trajnimit](v1_verispoof_inspired_cnn_analysis.md) ·
[Arkitektura](../scripts/band_stats_cnn.py)

## Testi i çiftuar dhe zgjedhja e pragut për API-në

Para inferencës së kandidatit, riprodhuam saktësisht të 900 score-t
e validimit. Pragu kryesor `0.4237190944994857` dha 430/450 kapje
me 13/450 alarme. Pragu `0.6450249700538023` dha 395/450 kapje
me 5/450 alarme. Kontrolli i 174 çifteve origjinale zbuloi një
fjali të përbashkët me train pasi normalizuam tekstin me NFC,
`casefold()`, zëvendësim të pikësimit Unicode me hapësira dhe
bashkim të hapësirave. Me miratimin e autorit u hoqën të dy
klipet e çiftit CosyVoice3 të prekur. Pas përjashtimit, mbetën
173 çifte pa përputhje me train ose validation sipas tekstit,
ID-ve, hash-eve audio dhe ID-ve të folësve Common Voice.

Manifesti me 346 klipe dhe pragjet u fiksuan para inferencës.
Kandidati dha nga një score për klip. Krahasimi ripërdori
predikimet e arkivuara të modelit të mëparshëm mbi të njëjtat klipe.

| Modeli dhe pragu | Alarme të rreme | Kapje AI | MMS-TTS | CosyVoice3 | Llafazani | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN e mëparshme · `0.3232223806325614` | 48/173 (27,75%) | 144/173 | 30/58 | 56/57 | 58/58 | 77,75% |
| CNN e re · `0.4237190944994857` | 18/173 (10,40%) | 168/173 | 55/58 | 55/57 | 58/58 | 93,35% |
| CNN e re · `0.6450249700538023` | 8/173 (4,62%) | 159/173 | 53/58 | 48/57 | 58/58 | 93,64% |

Pragu kryesor korrigjoi 31 alarme të modelit të mëparshëm dhe shtoi
1 të ri. Pragu më i lartë korrigjoi 40 dhe nuk shtoi asnjë. Kalimi
nga pragu kryesor te pragu më i lartë shmangu 10 alarme shtesë,
me koston e 9 kapjeve sintetike, prej të cilave 7 ishin CosyVoice3.
Për API-në u vendos pragu më i lartë sipas prioritetit të autorit
për zërat njerëzorë. Ai prag ishte përcaktuar në validation. Krahasimi
në v1 tregon kompromisin e vëzhguar për vendimin e aplikacionit.

[Protokolli dhe rezultatet e testit me 173 çifte](v1_band_stats_vs_app_test173.md) ·
[Predikimet e ruajtura lokalisht](../runs/v1_band_stats_vs_app_test173_2026-12-13/paired_predictions.jsonl)

## Frontend-i, backend-i dhe integrimi

Biseda e mëparshme **Ndërto aplikacionin e detektimit audio** dokumenton
ndërtimin fillestar. Frontend-i përdor HTML, CSS dhe JavaScript me
ndërfaqe në shqip dhe anglisht, tema të çelëta e të errëta, përparimin
e ngarkimit, score-in, detajet e segmenteve, historikun dhe panelin
e adminit. Django 5.2 shërben edhe faqen, edhe API-në në të njëjtën
origjinë, që aplikacioni lokal të nisë si një proces dhe të përdorë
sesione me cookie dhe mbrojtje CSRF.

`POST /api/analyze` merr skedarin nga një përdorues i autentikuar.
API-ja kontrollon formatin, madhësinë e kohëzgjatjen dhe pranon WAV,
MP3 dhe MP4 deri në 60 sekonda. Për MP4 analizon pistën e parë të
audios. Për regjistrime mbi kufirin hyrës të CNN-së, llogarit score
për segmente dhe i kombinon me mesatare të peshuar sipas gjatësisë.
Pas inferencës së suksesshme ruan regjistrimin privatisht dhe në
SQLite regjistron etiketën, score-in, segmentet dhe versionin e
modelit. Pronari mund të shohë historikun dhe të raportojë gabime.
Admini i autorizuar mund t'i shqyrtojë raportet dhe të dëgjojë
audion. Dëgjimi nga API-ja zbaton kontrollin e qasjes.

Aplikacioni përdori fillimisht një model demo, pastaj CNN-në origjinale.
Pas krahasimit të çiftuar, backend-i ngarkon checkpoint-in e
`BandStatsCNN` në CPU me hash dhe metadata të verifikuara. Vendimi
është AI kur `score_ai >= 0.6450249700538023`, edhe për segmentet.
Formati i përgjigjes mbeti i njëjtë dhe analizat e vjetra ruajnë
versionin dhe etiketën fillestare. Aplikacioni u provua lokalisht në
`http://127.0.0.1:8000` me `model_version: run_mmgkus9y-epoch8`.

Verifikimi i fundit kaloi 140 teste te repoja e kërkimit dhe 6 teste
të Django-s. Në Chromium kaluan rrjedhat në demo dhe në modalitetin
normal. Në 7 ngarkime të API-së me checkpoint-in real, përfshirë
klipet më të afërta me pragun nga të dyja anët, etiketat u përputhën
me arkivin dhe diferenca maksimale absolute e score-it ishte
`5.44669182e-08`. Kaluan edhe ngarkimet WAV, MP3 dhe MP4 deri në
60 sekonda, kontrolli i qasjes dhe sjellja ndaj skedarëve të
pavlefshëm. Këto janë teste integrimi. Matja e cilësisë shkencore
të kombinimit të segmenteve për regjistrime të gjata mbetet e hapur.

## Dy repository të pavarura

```text
Detection-of-Real-Fake-audio---Albanian-version/
├── notebooks/                       auditime, eksperimente dhe notebook-u GPU
├── scripts/                         përpunimi, trajnimi dhe vlerësimi
├── tests/                           testet e kërkimit
├── reports/                         raportet dhe ky dokument
├── PROJECT_STATE.md                 gjendja dhe pika e vazhdimit
├── data/                            audio dhe manifeste lokale të përjashtuara
└── runs/                            checkpoint-e dhe predikime lokale të përjashtuara

Albanian-Voice-Detection-App/
├── frontend/index.html              faqja e aplikacionit
├── frontend/static/                 JavaScript, përkthimet dhe CSS
├── backend/voice/                   Django, API, inferencë dhe migrime
├── docs/MODEL.md                    konfigurimi i checkpoint-it dhe i API-së
├── tests/                           verifikimi në shfletues dhe regresioni i modelit
└── .local/                          checkpoint, SQLite dhe audio lokale, jashtë Git-it
```

Repoja e kërkimit përmban kodin dhe evidencën shkencore të
përmbledhur. Aplikacioni ka historik Git të vetin për frontend-in,
backend-in dhe testet. Lidhja operative është një checkpoint lokal i
verifikuar, me shtegun e caktueshëm me `VOICE_CHECKPOINT_PATH`.
Testi i regresionit të aplikacionit mund të lexojë artefaktet lokale
të kërkimit kur i jepet shtegu i repos. Çelësat, audioja, checkpoint-et,
predikimet për çdo klip dhe bazat SQLite ruhen jashtë commit-eve.

| Repoja | Commit | Përmbajtja |
| --- | --- | --- |
| Kërkimi | `5dc0994` | AASIST |
| Kërkimi | `b1046ba` | WavLM + Nes2Net-X |
| Kërkimi | `d93479b` | VeriSpoof-Plus dhe notebook-u GPU |
| Kërkimi | `7c5f0b0` | BandStatsCNN dhe ritrajnimi |
| Kërkimi | `5e76d8a` | Auditi i ndarjeve dhe krahasimi me 173 çifte |
| Kërkimi | `9838a4f` | Fusha bosh për çelësin Mozilla te `.env.example` |
| Aplikacioni | `bb29da1` | Zëri, frontend-i, Django, API-ja dhe modeli i ri |

Commit-et e aplikacionit janë lokale dhe repoja e tij ende nuk ka
remote të konfiguruar. Raporti përmbledh të dyja repo-t nga ana e
kërkimit.

## Çfarë mbetet e hapur

Vlerësimi i radhës duhet të masë pragjet e fiksuara në një grup
të ri me folës e fjali të tjera, me burime reale përtej Common Voice
dhe me gjeneratorë të tjerë. Në v1 duhen dalluar rezultatet për
kampionin me 173 çifte nga ato të historikut origjinal me 174.
Për aplikacionin, duhen matur veçmas regjistrimet e gjata dhe
mbetet i hapur afati i ruajtjes së audios. Modeli jep score
të dobishëm për klasifikim, pa kalibrim probabilistik.
