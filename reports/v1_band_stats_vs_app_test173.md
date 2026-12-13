# Dy CNN me pragje të fiksuara në 173 çifte të testit v1

Në të njëjtat 346 klipe, CNN-ja e re dha **18 ose 8 alarme të rreme**
nga 173 klipe njerëzore, kundrejt **48** të CNN-së së aplikacionit.
Në pragun kryesor kapi **168/173** klipe sintetike dhe në pragun me
më pak alarme **159/173**. Referenca kapi **144/173**. Të dy
checkpoint-et janë nga epoka 8.

## Protokolli i fiksuar para inferencës

Ky është një krahasim i çiftuar në një nëngrup të testit ekzistues v1,
i cili ishte përdorur më parë për CNN-në e aplikacionit. Kontrolli
filloi nga teksti origjinal i të 174 çifteve dhe i manifestit të
trajnimit e validimit. Normalizimi i repos zbaton Unicode NFC, përdor
`casefold()` dhe bashkon hapësirat e njëpasnjëshme në një hapësirë.
Për kontrollin pa pikësim, çdo karakter në një kategori Unicode
`P*` zëvendësohet me një hapësirë dhe hapësirat bashkohen përsëri.
Shenjat diakritike ruhen.

Kontrolli i plotë gjeti vetëm një çift test me tekst të përbashkët
me train dhe asnjë me validation. Çifti Common Voice + CosyVoice3
`030dd51e3678e403de34c566015a5a55ebb3940e01afe2e6be72fbcdf70400c8`
(indeksi origjinal 128, klipet 255 dhe 256) përputhej pas heqjes së
pikës në fund me fjalinë e train
`0ac7d43d3b1775a362cdb3918bcf39772c44e949a680bdf08caac24a4b7a9d42`,
të pranishme në Common Voice dhe Llafazani. Me miratimin e autorit
u hoqën të dy klipet për të dy modelet. Në 173 çiftet e mbetura,
kontrolli dha zero mbivendosje me train ose validation sipas
ID-së së fjalisë, tekstit me ose pa pikësim, shtegut, hash-it të
audios dhe ID-së së folësit Common Voice. U ruajtën 46 ID folësish
dhe rendi origjinal i çifteve.

| Artefakti | SHA-256 |
| --- | --- |
| Manifesti origjinal me 174 çifte | `786a685856e31321be69e10a5f7017c0e5f6cfbbb061c73c5d622eba77edb13a` |
| Manifesti i ri me 173 çifte | `913bbc8fef2c6cde3bad1559e0832d60143b35b8e751291c70bb6368e541a3f9` |
| Fiksimi para inferencës | `39666c399c8860f5050ce2cfdaccdf9c40ac93e706874c5cd4a609b1ac42b9e8` |
| Checkpoint-i `run_mmgkus9y` | `82b146660f8bea9980a1c582c16aeac106c9de2ee97ad529f4749f0b47597846` |
| Checkpoint-i `run_8xs77aw2` | `b15e30902e178936b10b373f2164d266990c4e8d1f017b1ef71e94093759af49` |
| Predikimet e arkivuara të `run_8xs77aw2` | `2d14604eb62a6855e27e4d7b3f98b172d788e1adf9b8ac91a4f9a839ab436211` |
| Predikimet e çiftuara për 346 klipe | `2a0e19c58a99b1bdd68d7ac48e6da18dccbce08ca4fe138f15389838d4cf90a2` |

Pragjet e kandidatit u riprodhuan nga 900 klipet e validimit para
testit. Pragu `0.4237190944994857` dha 430/450 kapje AI me 13/450
alarme të rreme dhe pragu `0.6450249700538023` dha 395/450 kapje
me 5/450 alarme. Vendimi është AI kur score-i është më i madh ose
i barabartë me pragun. Arkivi i aplikacionit përdor pragun e fiksuar
`0.3232223806325614`. U verifikuan indekset e çiftit dhe të klipit,
ID-ja e fjalisë, burimi, etiketa, shtegu dhe SHA-256 e çdo audioje.

Kandidati `run_mmgkus9y` përpunoi 346 klipet një herë, në CPU me batch
24 dhe katër threads. Përpunimi dhe inferenca zgjatën 5,43 sekonda.
I njëjti score i çdo klipi u përdor për të dy pragjet. Referenca
përdori score-t e arkivuara. Metrikat më poshtë u rillogaritën nga
predikimet e ruajtura dhe u verifikuan me një rillogaritje të pavarur.

## Rezultatet

| Modeli dhe pika e punës | Alarme të rreme | Kapje AI gjithsej | MMS-TTS | CosyVoice3 | Llafazani | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aplikacioni, `0.3232223806325614` | 48/173 (27,75%) | 144/173 (83,24%) | 30/58 (51,72%) | 56/57 (98,25%) | 58/58 (100%) | 77,75% |
| CNN e re, `0.4237190944994857` | 18/173 (10,40%) | 168/173 (97,11%) | 55/58 (94,83%) | 55/57 (96,49%) | 58/58 (100%) | 93,35% |
| CNN e re, `0.6450249700538023` | 8/173 (4,62%) | 159/173 (91,91%) | 53/58 (91,38%) | 48/57 (84,21%) | 58/58 (100%) | 93,64% |

Rreshtat e matricës së konfuzionit janë etiketat e vërteta dhe
kolonat janë vendimet, në rendin `njeri`, `AI`.

| Pika e punës | Matrica | Alarme të aplikacionit të korrigjuara | Alarme të reja | Mbetën saktë | Mbetën alarme |
| --- | --- | ---: | ---: | ---: | ---: |
| Aplikacioni | `[[125, 48], [29, 144]]` | — | — | — | — |
| CNN e re, pragu kryesor | `[[155, 18], [5, 168]]` | 31 | 1 | 124 | 17 |
| CNN e re, më pak alarme | `[[165, 8], [14, 159]]` | 40 | 0 | 125 | 8 |

## Kompromisi dhe pika e vazhdimit

Kalimi te pragu më i lartë shmang edhe 10 alarme te regjistrimet
njerëzore dhe humb 9 kapje sintetike, 7 CosyVoice3 dhe 2 MMS-TTS.
Balanced accuracy është 0,29 pikë përqindjeje më e lartë në këtë
nëngrup. Pragu kryesor jep 30 alarme më pak dhe 24 kapje sintetike
më shumë kundrejt aplikacionit. Pragu më i lartë jep 40 alarme më
pak dhe 15 kapje më shumë, me humbjen më të madhe te CosyVoice3.

Këto shifra vlejnë për këtë nëngrup të v1. Të dy pragjet dhanë
përqindje më të lartë alarmesh në test sesa në validation.
Hapi pasues është diskutimi i kompromisit për aplikacionin dhe
matja me pragjet e fiksuara në një grup të ri të pavarur. Ai grup
duhet të përfshijë folës e fjali të reja, larmi regjistrimesh
njerëzore dhe gjeneratorë të tjerë, për të matur alarmet sipas
burimit dhe kushtit të regjistrimit dhe recall-in sipas gjeneratorit.
Vendimi për checkpoint-in e API-së mbetet i hapur.

[Kontrolli fillestar](v1_band_stats_vs_app_test_preflight.md) ·
[Manifesti origjinal](../data/interim/v1_final_test_001/test_pairs.jsonl) ·
[Manifesti i fiksuar](../runs/v1_band_stats_vs_app_test173_2026-12-13/test_pairs_173.jsonl) ·
[Fiksimi para inferencës](../runs/v1_band_stats_vs_app_test173_2026-12-13/pre_inference_lock.json) ·
[Nisja e inferencës](../runs/v1_band_stats_vs_app_test173_2026-12-13/inference_started.json) ·
[Predikimet e çiftuara](../runs/v1_band_stats_vs_app_test173_2026-12-13/paired_predictions.jsonl) ·
[Metrikat](../runs/v1_band_stats_vs_app_test173_2026-12-13/summary.json) ·
[Skripti](../scripts/compare_band_stats_test173.py)
