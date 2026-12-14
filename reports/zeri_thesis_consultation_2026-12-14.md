# Zëri dhe kërkimi i diplomës

**Raport për konsultim me ChatGPT · 14 dhjetor 2026**

Zëri është një aplikacion dygjuhësh që vlerëson nëse një mesazh zanor i qartë në shqip ka tipare të zërit njerëzor ose të zërit të krijuar me AI. Përdorimi i synuar është të folurit i një personi, me pak zhurmë dhe pa muzikë. Një mesazh i dyshimtë ose kërcënues është shembull ku mund të shqyrtohet origjina e zërit. Kuptimin e mesazhit dhe rrezikun i vlerëson njeriu. Ky raport dallon rezultatet kërkimore të testit v1 nga provat teknike që kontrollojnë aplikacionin.

## 1. Si u përmirësua modeli

Modeli i mëparshëm i aplikacionit ishte CNN-ja `run_8xs77aw2`, epoka 8. Tek kandidati `run_mmgkus9y` u ndryshua mënyra se si CNN-ja përmbledh spektrogramin log-Mel. Në vend të një përmbledhjeje të vetme, modeli ruan mesataren dhe devijimin standard në katër breza frekuence dhe maskon pjesën që është shtuar vetëm për të barazuar gjatësitë e hyrjes. Kjo i jep modelit më shumë informacion mbi ndryshimet në kohë brenda secilit brez. Krahasimi me një seed mbështet kombinimin e këtyre ndryshimeve. Kontributi i secilit ndryshim veçmas mbetet për t’u matur.

- Në të njëjtat **900 klipe validation**, CNN-ja e re dha **5/450 alarme të rreme** me **395/450 kapje sintetike**. Modeli i mëparshëm kërkoi **65/450 alarme të rreme** për të njëjtin numër kapjesh. Me buxhet 65 alarme, balanced accuracy e modelit të ri ishte **92,56%**.
- Për krahasimin e çiftuar ruajtëm manifestin origjinal me 174 çifte. Një çift Common Voice + CosyVoice3 kishte tekst të përbashkët me train sipas kontrollit pa pikësim. Fiksuam një manifest të ri me **173 çifte dhe 346 klipe** përpara inferencës. Ai kishte 173 njerëzore, 58 MMS-TTS, 57 CosyVoice3 dhe 58 Llafazani. Raporti dokumenton normalizimin dhe auditimin e ndarjeve.

| Modeli dhe pragu i fiksuar | Alarme njerëzore | Kapje sintetike | MMS-TTS | CosyVoice3 | Llafazani | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN e mëparshme · `0.3232223806325614` | 48/173 | 144/173 | 30/58 | 56/57 | 58/58 | 77,75% |
| CNN e re · `0.4237190944994857` | 18/173 | 168/173 | 55/58 | 55/57 | 58/58 | 93,35% |
| CNN e re · `0.6450249700538023` | 8/173 | 159/173 | 53/58 | 48/57 | 58/58 | 93,64% |

Zëri përdor pragun **`0.6450249700538023`**, me përparësi ruajtjen e zërave njerëzorë nga alarmet e rreme. Krahasuar me pragun tjetër të së njëjtës CNN, ai shmangu 10 alarme dhe humbi 9 kapje sintetike në këtë nëngrup, prej të cilave 7 ishin CosyVoice3. Pragu ishte fiksuar në validation. Testi v1 ishte përdorur më parë për modelin referencë. Një grup i ri me mesazhe zanore dhe prejardhje të verifikuar nevojitet për të matur performancën në përdorimin e synuar.

Checkpoint-i aktiv është **`run_mmgkus9y`, epoka 8**. SHA-256 i tij është `82b146660f8bea9980a1c582c16aeac106c9de2ee97ad529f4749f0b47597846`. Burimet japin edhe manifestin e fiksuar dhe predikimet për çdo klip. [Analiza e modelit](v1_verispoof_inspired_cnn_analysis.md) · [Krahasimi i çiftuar](v1_band_stats_vs_app_test173.md) · [Përmbledhja e kërkimit dhe integrimit](v1_research_and_app_handoff.md)

## 2. Çfarë treguan provat me audio nga videot

Tre video të sjella nga autori dolën nën pragun e CNN-së pas nxjerrjes ose izolimit të audios. Autori i dyshonte si sintetike nga dëgjimi. Prejardhja mbeti e pakonfirmuar, ndaj klipet shërbyen për diagnostikim. GPTTrace dha sinjal AI në dy origjinale dhe në të tria pas izolimit të zërit. Në kontrollin me 18 çifte me sfond të simuluar stereo dhe AAC, GPTTrace kapi 13/18 audio sintetike, por shënoi edhe 16/18 regjistrime njerëzore si AI. Prandaj mbeti një provë më vete. Fokusi i aplikacionit u kthye te mesazhet zanore të qarta. [Raporti i provës me audio nga video](../../Albanian-Voice-Detection-App/docs/SOCIAL-AUDIO-PILOT.md)

## 3. Zëri sot

**Arkitektura.** Django shërben frontend-in HTML, CSS dhe JavaScript dhe API-n në të njëjtën origjinë. Modeli i ngrirë ekzekutohet në CPU në laptop. Repoja kërkimore dhe repoja e aplikacionit janë të pavarura. Aplikacioni ngarkon një kopje lokale të checkpoint-it, kontrollon hash-in dhe ruan versionin te rekordi i analizës.

**Rrjedha e përdoruesit.** Zgjedh një skedar WAV, MP3 ose MP4 deri në një minutë. Zgjedhja e një skedari të vlefshëm jep një njoftim të shkurtër. Shiriti tregon sa është dërguar pasi shtyp **Analizo audion**. Rezultati paraqet etiketën dhe treguesin AI si përqindje. Ky tregues shpreh sinjalin e modelit dhe mbetet i pakalibruar si probabilitet. Backend-i mund t’i vlerësojë regjistrimet e gjata sipas intervaleve dhe pastaj të kombinojë score-t. Ndërfaqja shfaq vetëm rezultatin e përgjithshëm. **Pastro analizën** shfaqet pas rezultatit dhe pastron ekranin, ndërsa analiza e ruajtur mbetet në historik.

**Llogaritë.** Regjistrimi kërkon konfirmimin e fjalëkalimit, tregon forcën e përafërt dhe hap një njoftim për linkun e verifikimit. Rrjedha **Harrove fjalëkalimin?** përdor Supabase Auth. Për funksionim me email real duhen adresat përkatëse te Redirect URLs. Provat në Chrome simuluan përgjigjen e shërbimit dhe linkun e rivendosjes. Dërgimi është kufizuar nga Supabase në disa prova reale. SMTP-ja për testues jashtë ekipit mbetet për t’u konfiguruar dhe provuar.

**Privatësia dhe raportimi.** Regjistrimet janë private derisa pronari të zgjedhë **Lejo shqyrtimin**. Te **Profili** shfaqet emaili dhe mund të ndryshohet leja. Zgjedhja zbatohet edhe për regjistrimet dhe raportet ekzistuese. Django e kontrollon lejen në listën e adminit dhe në adresën direkte të audios. Me leje, admini sheh edhe shpjegimin e përdoruesit për klasifikimin e dyshuar. Formulari i vendimit të adminit u hoq nga ndërfaqja. Përdoruesi sheh **Raportuar**. Raportet mund të ndihmojnë në mbledhjen e rasteve për analizë të mëvonshme. Trajnimi mbetet proces kërkimor i veçantë.

## 4. Ku ruhen të dhënat

| Instanca | Hyrja | Analizat, historiku, raportet dhe leja | Skedarët |
| --- | --- | --- | --- |
| `127.0.0.1:8001` | Supabase Auth | SQLite në dosjen e provës lokale | Dosje private lokale |
| `127.0.0.1:8002` | Supabase Auth | PostgreSQL, skema `zeri_pilot` | Bucket privat `zeri-audio-pilot` |

Portat kanë histori dhe role admini të veçanta. Për MP4 në 8002 ruhet vetëm pista e parë si WAV mono me 16 kHz. Inferenca përdor pistën e dekoduar nga skedari origjinal para krijimit të kopjes për dëgjim. Ky ndryshim shmangu pritjen e gjatë për transferimin e videos së plotë. Prova me MP4 sintetik rreth 30 MB dha rezultat dhe ruajti një WAV rreth 416 kB. Analiza e testit dhe skedari testues u hoqën më pas. Regjistrimet lokale të mëparshme mbetën te 8001. [Udhëzuesi i provës Supabase](../../Albanian-Voice-Detection-App/docs/SUPABASE-PILOT.md)

## 5. Çfarë është verifikuar

- **Backend dhe migrime.** 13 teste Django kaluan në auditin e fundit të plotë dhe kontrolli i migrimeve kaloi. Testet përfshijnë hyrje dhe dalje, privatësinë dhe revokimin e lejes, qasjen sipas rolit, raportimin, kufijtë e audios dhe gabimet e databazës e të ruajtjes të simuluara.
- **Chrome.** U kontrolluan regjistrimi, rikthimi i simuluar i fjalëkalimit, ngarkimi, skedari i gabuar, progresi, riprovimi pas gabimit, stopimi i pritjes, pastrimi i formularit, historiku, admini dhe shfaqja në celular. Prova pas rregullimit të fundit verifikoi njoftimin sapo zgjidhet skedari.
- **Modeli real.** Të shtatë etiketat e aplikacionit u përputhën me predikimet e arkivuara, me devijim maksimal absolut `5.44669182e-08` në score. Kaluan edhe WAV, MP3 e MP4 deri në 60 sekonda, kombinimi i intervaleve, video pa pistë audio, skedarët e dëmtuar dhe checkpoint-i që mungon.
- **Lidhjet aktive.** Të dy portat u kontrolluan lokalisht. U provua një ngarkim sintetik në PostgreSQL dhe Storage privat, përfshirë leximin e audios dhe bllokimin e qasjes së një llogarie tjetër. Ndërprerja DNS e vërejtur në 8002 u diagnostikua si problem i lidhjes me hostin e databazës.

Këto verifikime matin zbatimin dhe ruajtjen e sjelljes së checkpoint-it. Përvoja e disa testuesve dhe saktësia për mesazhe nga aplikacione komunikimi mbeten për t’u matur. [Testet Django](../../Albanian-Voice-Detection-App/backend/voice/tests.py) · [Testet në Chrome](../../Albanian-Voice-Detection-App/tests/browser_flow.py) · [Verifikimi i modelit](../../Albanian-Voice-Detection-App/tests/verify_model.py)

## 6. Pyetjet për konsultim

1. Si ta formuloj metodologjinë që të dallohen krahasimi eksplorues në validation, testi i çiftuar v1 dhe prova teknike e aplikacionit?
2. Si të ndërtoj një kampion të pavarur mesazhesh zanore në shqip, me folës dhe burime të dokumentuara, për të matur alarmet te njerëzit dhe kapjet sipas gjeneratorit?
3. Si ta shpjegoj në punim zgjedhjen e pragut që i jep përparësi zërave njerëzorë dhe kompromisin te CosyVoice3? Si ta paraqes përqindjen e modelit pa e barazuar me probabilitet?
4. Për demonstrim me 2–3 testues, çfarë duhet të verifikoj para një tuneli të përkohshëm HTTPS nga laptopi? U diskutua një instancë e veçantë me audio testuese. Publikimi përmes ngrok mbetet për t’u bërë.
5. Si ta dokumentoj lejen për shqyrtim, afatin e ruajtjes dhe kriteret për përdorimin e një raporti në kërkim apo në një dataset të ardhshëm?

**Gjendja e Git-it në këtë dorëzim.** Repoja kërkimore është në `main`, me bazë `a04ce9f`. Repoja e aplikacionit është në `master`, me bazë `bb29da1` dhe ndryshime lokale pas atij commit-i. Shënimet personale janë në një dosje më vete. Ky raport mund të ndahet si skedar më vete.
