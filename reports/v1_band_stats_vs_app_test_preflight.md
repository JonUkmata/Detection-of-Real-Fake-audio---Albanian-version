# Kontrolli para testit v1 të CNN-së së re — 2026-12-13

**Krahasimi u ndal para inferencës së testit.** Një fjali në test
përsërit tekstin e një fjalie në train, me ndryshim vetëm te pika
përfundimtare. Të dy pragjet e raportuara në validation u verifikuan.
[Evidenca e kontrollit](../runs/v1_band_stats_vs_app_test_2026-12-13/preflight_blocked.json)

Pas miratimit të përjashtimit të çiftit të prekur, krahasimi vazhdoi
me të njëjtat pragje mbi 173 çifte. [Raporti i rezultateve](v1_band_stats_vs_app_test173.md)

## Modeli dhe pragjet

Checkpoint-i `run_mmgkus9y`, epoka 8, u ngarkua strikt në
`BandStatsCNN` me 1 377 parametra. SHA-256 i checkpoint-it ishte
`82b146660f8bea9980a1c582c16aeac106c9de2ee97ad529f4749f0b47597846`.
Riprodhuam saktësisht të 900 score-t e ruajtura në validation dhe
kontrolluam SHA-256 e të 900 klipeve. Pipeline-i përdori audio mono
16 kHz, 64 breza log-Mel, FFT 400, hap 160, dysheme −100 dB dhe deri
në 1 337 korniza me maskën e gjatësisë. Inferenca e validimit përdori
CPU, batch 24 dhe katër threads. Vendimi është AI kur
`sigmoid(logit) >= threshold`.

| Pika e punës | Pragu i fiksuar | Kapje AI në validation | Alarme të rreme në validation |
| --- | ---: | ---: | ---: |
| Kryesore | `0.4237190944994857` | 430/450 | 13/450 |
| Me më pak alarme | `0.6450249700538023` | 395/450 | 5/450 |

Për pikën me më pak alarme përdorëm vlerën e regjistruar në
`real_voice_tradeoff.json`. Me rregullin gjithëpërfshirës, çdo prag
në intervalin `(0.6433793353151539, 0.6450249700538023]` jep të
njëjtat vendime. Vlera e regjistruar është skaji i sipërm, score-i
i 395-të më i lartë ndër klipet sintetike.

## Manifesti dhe ndarjet

Manifesti i 174 çifteve përmban 348 klipe. SHA-256 i tij është
`786a685856e31321be69e10a5f7017c0e5f6cfbbb061c73c5d622eba77edb13a`.
Të 348 hash-et audio u verifikuan. Të 348 predikimet e arkivuara të
`run_8xs77aw2`, epoka 8, përputhen me indeksin e klipit dhe çiftit,
ID-në, etiketën, burimin, shtegun dhe hash-in. Vendimet e arkivit
riprodhohen me pragun e fiksuar `0.3232223806325614`.

Krahasimi i testit me train dhe validation dha zero mbivendosje
sipas ID-së së fjalisë, tekstit me normalizimin standard, shtegut,
hash-it të audios dhe ID-së së folësit real. Normalizimi standard
ruan pikësimin. Kontrolli shtesë pa pikësim gjeti një përputhje me
train dhe zero me validation.

- Në test, çifti me ID që fillon `030dd51e` është Common Voice +
  CosyVoice3.
- Në train, fjalia me ID që fillon `0ac7d43d` shfaqet në Common
  Voice dhe Llafazani. Teksti përputhet pas heqjes së pikës në fund.
  Folësit e regjistrimeve reale dhe hash-et e audios ndryshojnë.

## Pika e vazhdimit

Duhet vendosur para inferencës nëse krahasimi do të përdorë një
nënndarje të fiksuar me **173 çifte**, duke hequr të dy klipet e
çiftit të prekur për të dy modelet. Ky variant përdor score-t e
arkivuara të referencës dhe ka 57 çifte CosyVoice3. Vlerësimi me
348 klipe mund të trajtohet si krahasim me mbivendosje të
dokumentuar, pas një vendimi të veçantë mbi protokollin.

Për një matje të re të pavarur, duhen fjali pa mbivendosje edhe pas
heqjes së pikësimit dhe ID folësish të ndara, me pragjet të fiksuara
paraprakisht. Dy pikat e validimit tregojnë 8 alarme më pak për
35 kapje sintetike më pak. Ky kompromis ende s'është matur në test.

[Skripti i kontrollit](../scripts/compare_band_stats_test.py)
