# Çfarë mund të mësojë CNN-ja jonë nga VeriSpoof-Plus

Në të njëjtat 900 klipe të validation-it, VeriSpoof-Plus renditi më mirë
audion sintetike përballë audios reale. Te 65 alarme të rreme nga 450,
ai kapi 450/450 klipe sintetike kundrejt 357/450 të CNN-së origjinale.
Edhe me vendimin zyrtar `score > 0`, score-t e arkivuara japin të njëjtat
450 kapje dhe vetëm 11 alarme të rreme, pra 98,78% balanced accuracy.
Kjo pikë ilustron renditjen e fortë të score-ve në këtë kampion.
Pika e përbashkët me 65 alarme përdoret për të krahasuar recall-in me
të njëjtin buxhet të gabimeve te audioja reale.
[Predikimet e çiftuara](../runs/v1_verispoof_plus_comparison_2026-12-13/paired_predictions.jsonl) · [Raporti VeriSpoof](v1_verispoof_plus_preflight.md)

## Shpjegimi teknik

VeriSpoof kombinon enkoderin e trajnuar paraprakisht Qwen3-ASR me
MiniCPM5-2B. Për një dritare 8-sekondëshe përzien 25 shtresa të
enkoderit dhe prodhon 16 tokenë për klipin dhe 52 tokenë lokalë.
Score-i i `detect()` është diferenca midis log-gjasave të përgjigjeve
spoof dhe bona fide. Ky modalitet e jep score-in drejtpërdrejt.
Modeli ka rreth 2,85 miliardë parametra, nga të cilët autorët
trajnuan 29,7 milionë. Plus përdori rreth 4,4 milionë klipe dhe
balancoi shembujt sintetikë nga 211 burime dhe shembujt realë
nga 18 korpuse. [Punimi, §§3–4 dhe §6.9](https://arxiv.org/html/2611.04634v1#S3) · [Karta e modelit](https://huggingface.co/AustinXiao/VeriSpoof-Plus)

Studimet e autorëve mbështesin rëndësinë e përfaqësimit audio.
Në serinë e tyre të provave, bashkimi i 25 shtresave uli EER-in
në ASVspoof 5 nga 8,54% në 5,80%. Me përfaqësimin fiks, ndërrimi
i modelit gjuhësor ndryshoi EER-in mesatar të detektimit me afërsisht
0,5 pikë përqindjeje. Përpunimi i njëjtë i kanalit për të dy klasat
uli gabimet në provat me filtrim, heshtje dhe clipping. Këto rezultate
vijnë nga protokollet e autorëve. Vlerësimi ynë nuk izolon efektin e
arkitekturës, të të dhënave ose të përpunimit. [Ablacionet, §§6.3–6.5](https://arxiv.org/html/2611.04634v1#S6.SS3)

CNN-ja jonë merr log-Mel me 64 breza dhe përdor dy konvolucione.
Pas maskimit të padding-ut, një mesatare globale e ngjesh secilin
nga 16 kanalet në një numër, duke humbur pozicionin në frekuencë
dhe shpërndarjen e aktivizimeve. Në validation, 82 nga 93 klipet
sintetike që CNN-ja origjinale klasifikoi si reale ishin MMS-TTS.
Ajo humbi 28/37 klipe të MMS-TTS në kuartilin më të shkurtër dhe
14/38 në kuartilin më të gjatë. Te Common Voice dha 3/112 alarme
në kuartilin më të shkurtër dhe 28/113 në më të gjatin. Këto janë
lidhje të vëzhguara. Burimi, formati dhe frekuenca origjinale e
mostrimit ndryshojnë bashkë në këtë kampion. [CNN me maskë](../scripts/masked_v1_cnn.py) · [Përpunimi audio](../scripts/audio_features.py) · [Predikimet](../runs/v1_verispoof_plus_comparison_2026-12-13/paired_predictions.jsonl)

Punimi liston një nëngrup të Common Voice 15.0 në trajnimin e
VeriSpoof-Plus. Mbivendosja e mundshme e fjalive, folësve apo klipeve
me Common Voice 27.0 Shqip mbetet e paverifikuar. Rezultati 450/450
vlen për tre gjeneratorët e këtij validation-i. [Të dhënat e trajnimit, §4](https://arxiv.org/html/2611.04634v1#S4)

Në 391 klipe me gjatësi 3 deri nën 5 sekonda, dallimi në ROC-AUC
mbetet 0,999686 për VeriSpoof-Plus dhe 0,955173 për CNN-në origjinale.
Në 29 çifte MMS-TTS/Common Voice me të njëjtën fjali dhe gjatësi
brenda 0,5 sekondash nga njëri-tjetri, VeriSpoof-Plus renditi
29/29 klipet sintetike mbi klipin real përkatës dhe CNN-ja 21/29.
Ky kontroll e ngushton diferencën e gjatësisë. Formati dhe kanali
i origjinës ende ndryshojnë sipas burimit.

## Hipoteza dhe ritrajnimi i fundit

Hipoteza është që mesatarja dhe devijimi standard me maskë, të
llogaritura në grupe të veçanta të frekuencës, i japin CNN-së
informacion shtesë për shpërndarjen e aktivizimeve. Kjo frymëzohet nga
rëndësia e përfaqësimit audio në VeriSpoof dhe nga provat e autorëve me
statistika të përmbledhura mbi veçoritë e enkoderit. Në eksperimentin
tonë, ndryshimi i miratuar është pooling-u sipas brezave me statistikë
mesatare/devijim standard dhe klasifikuesi linear që pranon vektorin
më të gjerë. Rezultatet e matjes janë më poshtë.
[Provat me enkoder të ngrirë, Shtojca C](https://arxiv.org/html/2611.04634v1#A3)

Implementimi i ri ka 1 377 parametra. Për secilin nga 16 kanalet
llogarit mesataren dhe devijimin standard në katër breza të
njëpasnjëshëm të hartës mel, duke përdorur vetëm kornizat e vlefshme.
Klasifikuesi linear merr 128 vlera. Statistikat përshkruajnë
shpërndarjen e aktivizimeve dhe nuk kodojnë rendin kohor të tyre.
[Implementimi](../scripts/band_stats_cnn.py)

Trajnimi përdor recetën e arkivuar me peshim shtesë për MMS-TTS.
Seed 44, tetë epoka, batch 24, Adam me learning rate 0,001, CPU me
katër threads dhe gjerësi 1 337 korniza log-Mel. Manifesti ka 4 000
audio reale dhe 4 950 sintetike në train. Brenda klasës sintetike,
MMS-TTS ka dyfishin e peshës së një klipi nga burimet e tjera, me
peshë totale të barabartë ndërmjet dy klasave. Pika operative matet në
të njëjtat 900 audio validation me maksimumi 65 alarme në 450 audio
reale. Testi final mbetet i rezervuar për vlerësim me prag të fiksuar
nga validation. [Konfigurimi dhe rezultatet e arkivuara](../runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44/seed_44/comparison.json)

| Referenca në validation | Balanced accuracy | MMS-TTS | CosyVoice3 | Llafazani |
| --- | ---: | ---: | ---: | ---: |
| CNN origjinale `run_8xs77aw2` | 82,44% | 68/150 | 140/150 | 149/150 |
| CNN me peshim MMS-TTS `run_8k4pk7d0` | 86,67% | 108/150 | 137/150 | 150/150 |
| VeriSpoof-Plus | 92,78% | 150/150 | 150/150 | 150/150 |

Krahasimi kryesor i pooling-ut bëhet kundrejt 86,67% të CNN-së me
peshim MMS-TTS. Përzgjedhja e pragut dhe matja në të njëjtin validation
e bëjnë krahasimin eksplorues.

Për të matur gabimet ndaj zërave realë, krahasohen gjithashtu
kapjet AI nën buxhete më të ulëta alarmesh dhe numri minimal i
alarmeve për të kapur të paktën 395/450 klipe sintetike. Ky është
recall-i i arritur nga CNN-ja me peshim MMS-TTS te 65 alarme.
Nga score-t ekzistuese, CNN-ja origjinale kërkon 103 alarme për
395 kapje, CNN-ja e peshuar 65 dhe VeriSpoof-Plus 8.

## Rezultatet e ritrajnimit — 2026-12-13

Checkpoint-i `run_mmgkus9y`, epoka 8, arriti **92,56% balanced
accuracy** në pikën me 65/450 alarme të rreme, një rritje prej
5,89 pikësh përqindjeje ndaj CNN-së me peshim MMS-TTS. Në këtë
pikë, CNN-ja e re korrigjoi 76 gabime të referencës dhe shtoi 23.
Fitimi neto prej 53 erdhi nga klipet sintetike. Te Common Voice,
23 alarme u korrigjuan dhe 23 të tjera u shtuan.

| Metrika te 65/450 alarme | CNN me peshim MMS-TTS | CNN me statistika sipas brezit | VeriSpoof-Plus |
| --- | ---: | ---: | ---: |
| Balanced accuracy | 86,67% | 92,56% | 92,78% |
| ROC-AUC | 0,932835 | 0,993175 | 0,995462 |
| MMS-TTS | 108/150 | 150/150 | 150/150 |
| CosyVoice3 | 137/150 | 148/150 | 150/150 |
| Llafazani | 150/150 | 150/150 | 150/150 |

Me të njëjtat **395/450 kapje sintetike**, CNN-ja e re dha **5/450
alarme të rreme**. CNN-ja me peshim MMS-TTS dha 65/450 dhe
VeriSpoof-Plus 8/450. Pragu i ri për këtë pikë ishte
`0.6450249700538023`. Nga 65 alarmet e CNN-së së peshuar,
61 u korrigjuan dhe u shtua një alarm i ri. Me të njëjtin total
kapjesh, CNN-ja e re kapi 15 klipe MMS-TTS më shumë dhe 15
CosyVoice3 më pak. Nëse përdoret pragu minimal që ende respekton
buxhetin 5/450, CNN-ja e re kap 403/450 klipe sintetike.

| Alarme të rreme nga 450 | Kapje AI, CNN me peshim | Kapje AI, CNN e re | Kapje AI, VeriSpoof-Plus |
| ---: | ---: | ---: | ---: |
| 0 | 43/450 | 175/450 | 260/450 |
| 5 | 158/450 | 403/450 | 369/450 |
| 11 | 233/450 | 427/450 | 450/450 |
| 15 | 286/450 | 431/450 | 450/450 |
| 30 | 342/450 | 444/450 | 450/450 |
| 45 | 360/450 | 446/450 | 450/450 |
| 65 | 395/450 | 448/450 | 450/450 |

Në pragun e zgjedhur nga procedura ekzistuese që maksimizon
balanced accuracy në validation, `0.4237190944994857`, CNN-ja e
re klasifikoi saktë 437/450 klipe reale dhe 430/450 sintetike.
Balanced accuracy ishte 96,33%. Këto pika përshkruajnë sjelljen
në të njëjtin kampion validation. Përgjithësimi te regjistrime
të reja dhe ndikimi i kodekëve mbeten të paverifikuara.

Para trajnimit u verifikuan hash-et e të 8 950 klipeve train dhe
900 klipeve validation. Ndarjet nuk kishin mbivendosje në ID
fjalie, tekst të normalizuar, hash audioje apo ID folësi të
Common Voice. Prova e parë u ndërpre pas epokës së tretë.
Ekzekutimi i plotë u rinis nga i njëjti seed dhe riprodhoi
rezultatet e tri epokave të tij. U verifikuan hash-i i checkpoint-it,
rileximi i 900 predikimeve, rillogaritja e metrikave dhe pragjet
fqinje. Kaluan 13 teste të fokusuara. Testi final nuk u përdor.

[Protokolli](../runs/v1_cnn_band_stats_seed44_2026-12-13/protocol.json) · [Checkpoint-i](../runs/v1_cnn_band_stats_seed44_2026-12-13/run_mmgkus9y/checkpoint.pt) · [Metrikat](../runs/v1_cnn_band_stats_seed44_2026-12-13/summary.json) · [Pragjet dhe alarmet](../runs/v1_cnn_band_stats_seed44_2026-12-13/real_voice_tradeoff.json) · [Predikimet e çiftuara](../runs/v1_cnn_band_stats_seed44_2026-12-13/paired_predictions.jsonl)
