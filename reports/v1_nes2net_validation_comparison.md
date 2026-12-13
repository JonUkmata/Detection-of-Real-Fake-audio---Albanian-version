# WavLM + Nes2Net-X në validation v1 — 2026-12-12

WavLM + Nes2Net-X, i trajnuar nga autorët në ASVspoof 5, dha ROC-AUC 0.667210, balanced accuracy 62.33% dhe 65/450 (14.44%) alarme të rreme.
Krahasimi përdori 900 klipe të validation v1, me 450 klipe Common Voice
dhe nga 150 për MMS-TTS, CosyVoice3 dhe Llafazani.

| Metrika | WavLM + Nes2Net-X | CNN, epoka 8 | AASIST |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.667210 | 0.911595 | 0.515062 |
| Balanced accuracy | 62.33% | 82.44% | 45.44% |
| Alarme të rreme në Common Voice | 65/450 (14.44%) | 65/450 (14.44%) | 65/450 (14.44%) |
| Recall MMS-TTS | 85/150 (56.67%) | 68/150 (45.33%) | 0/150 (0.00%) |
| Recall CosyVoice3 | 17/150 (11.33%) | 140/150 (93.33%) | 9/150 (6.00%) |
| Recall Llafazani | 74/150 (49.33%) | 149/150 (99.33%) | 15/150 (10.00%) |

| Burimi | Gabime të CNN-së të korrigjuara | Gabime të reja nga Nes2Net-X | Të dy gabim | Të dy saktë |
| --- | ---: | ---: | ---: | ---: |
| MMS-TTS | 41 | 24 | 41 | 44 |
| Common Voice | 55 | 55 | 10 | 330 |

Me të njëjtin numër alarmesh, Nes2Net-X kapi 17 klipe MMS-TTS më shumë
se CNN-ja. Në total kapi 176/450 klipe sintetike, kundrejt 357/450
për CNN-në dhe 24/450 për AASIST.

ROC-AUC përdor score-t e paprerë me AI si klasë pozitive. Balanced
accuracy është mesatarja e recall-it AI dhe specificity për Common
Voice. Kalimet e gabimeve përdorin të njëjtin klip dhe etiketë për
të dy modelet.

## Checkpoint-i, kodi dhe përpunimi

- Dega `asvspoof5`, commit `fceab5f2e30a96bcfaee941f5fc5a002b59fc3be`. OneDrive-i i README-së drejton
  te skedari `epoch_14_0.051.pth` në direktorinë e autorëve për
  ASVspoof 5. Punimi dokumenton WavLM + Nes2Net-X në ASVspoof 5
  në tabelën VIII. Peshat përmbajnë koduesin WavLM me 24 shtresa dhe
  parametrat e bashkimit të mësuar të Nes2Net-X. Ngarkimi strikt
  pranoi të gjithë 1048 tensorët
  në modelin me 315,965,159 parametra.
  [README dhe lidhja OneDrive](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/README.md#pretrained-model) · [Punimi](https://arxiv.org/abs/2504.05657v2) · [Arkitektura](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/models/wavlm_nes2net.py) · [Verifikimi i skedarit](../runs/v1_nes2net_comparison_2026-12-12_smoke/checkpoint_provenance.json)
- SHA-256 i checkpoint-it ASVspoof 5 është `153bc119a47a7c826d1e822ca898525889a1b615e88f442ae947bbd0961e0a7f`.
  SHA-256 i konfigurimit `config/WavLM_Nes2Net_ASVspoof5.conf` është `b27d1a6c344acad4e05260a20072d10818499d9c1289b94cae227564ec415143`.
  Ai përdor `Nes_ratio=[8, 8]`, `SE_ratio=[1]`,
  `dilation=1` dhe `pool_func=mean`.
  Konstruktori zyrtar kërkon edhe `WavLM-Large.pt`. Kopja publike e
  përdorur për inicializim u verifikua me SHA-256
  `6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f`. Checkpoint-i ASVspoof 5
  pastaj ngarkoi të gjitha peshat.
  [Konfigurimi zyrtar](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/config/WavLM_Nes2Net_ASVspoof5.conf) · [Kopja WavLM-Large për inicializim](https://huggingface.co/spaces/KGHL/NeuCoSVC-Colab/blob/21ba490f3afce76d8636ec07c0a7b695d48f08d3/pretrained/WavLM-Large.pt)
- SoundFile dekodoi audion. Për skedarët jashtë formatit hyrës u
  përdorën mono dhe resampling në 16 kHz me `librosa` dhe `soxr_hq`
  sipas nevojës. `data_utils.pad` zyrtar merr 64 600 mostrat nga
  fillimi për klipet e gjata dhe përsërit klipet e shkurtra. Ky është
  përpunimi i degës Nes2Net dhe ruan shkallën e amplitudës. U përdor
  modeli zyrtar në `eval()` me `torch.inference_mode()`.
  [TestDataset dhe padding](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/data_utils.py) · [Vlerësimi zyrtar](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/main.py#L227-L246)
- Kodi zyrtar shënon `bonafide` me 1 dhe eksporton logitin `[:, 1]`.
  U ruajt logiti origjinal dhe u përdor `nes2net_score_ai = -logit[1]`.
  CPU float32, 4 threads, batch 2,
  seed 0, algoritme deterministe. Mjedisi i izoluar përdori Python
  3.13.7 dhe PyTorch 2.14.1+cpu.
  Prova me 8 klipe zgjati 17.42 s (2.177 s/klip, me përpunimin dhe shkrimin e score-ve). Ekzekutimi i plotë zgjati 1488.2 s (1.654 s/klip).
  [Etiketat zyrtare](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW/blob/fceab5f2e30a96bcfaee941f5fc5a002b59fc3be/data_utils.py#L15-L24) · [Prova](../runs/v1_nes2net_comparison_2026-12-12_smoke/summary.json) · [Konfigurimi i plotë i ekzekutimit](../runs/v1_nes2net_comparison_2026-12-12/summary.json)

## Pragu dhe verifikimi

Rregulli është `AI` kur `score_ai >= threshold`. Pragu i Nes2Net-X
është `-4.067438125610351`, pasuesi i parë binary64 i score-it të 66-të
më të lartë të Common Voice, `-4.067438125610352`.
Ky prag fqinj jep 66
alarme. U arritën saktësisht 65/450 alarme të rreme.
CNN dhe AASIST ruajtën pikat e arkivuara
`0.3232223806325614` dhe `4.016286849975587`.

Verifikimi i pavarur rilexoi të 900 rekordet duke përdorur çiftin
`(sentence_id, source)`, hash-et e audios dhe arkivat e CNN-së e
AASIST. Ai rillogariti metrikat, pragun fqinj dhe numërimet e
gabimeve nga predikimet e ruajtura. Diferenca maksimale midis
score-ve të provës dhe ekzekutimit të plotë ishte
`0`. Gjashtë teste të fokusuara
kaluan. [Verifikimi](../runs/v1_nes2net_comparison_2026-12-12/verification.json) · [Raporti AASIST–CNN](v1_aasist_validation_comparison.md)

## Kufizimet dhe evidenca

Në të njëjtin validation u zgjodh pragu i Nes2Net-X dhe u mat
performanca. Kjo e bën krahasimin eksplorues. Pikat e CNN-së dhe
AASIST u zgjodhën po ashtu në validation. Rezultatet përshkruajnë
checkpoint-et, formatet dhe burimet e këtij kampioni shqiptar.
Vlerësimi i përgjithësimit kërkon një ndarje të pavarur me pragje të
fiksuara paraprakisht.

- [Score-t Nes2Net-X sipas ID-së](../runs/v1_nes2net_comparison_2026-12-12/nes2net_scores.jsonl) · [Predikimet e çiftuara për tre modelet](../runs/v1_nes2net_comparison_2026-12-12/paired_predictions.jsonl)
- [Konfigurimi, hash-et dhe rezultatet](../runs/v1_nes2net_comparison_2026-12-12/summary.json) · [Kodi i riprodhimit](../scripts/compare_nes2net_validation.py) · [Testet](../tests/test_compare_nes2net_validation.py)

Për riprodhim, përdor klonin zyrtar në `../nes2net-asvspoof5-official`,
me checkpoint-in e autorëve në rrënjën e tij dhe WavLM-Large te
`pretrained_models/WavLM-Large.pt`. Nga rrënja e projektit përdor
Python-in e mjedisit të izoluar dhe dy direktori të reja.

~~~powershell
$evalPython = "../nes2net-asvspoof5-official/.venv-eval/Scripts/python.exe"
& $evalPython -s -m scripts.compare_nes2net_validation ../nes2net-asvspoof5-official runs/nes2net_recheck_smoke --checkpoint-sha256 153bc119a47a7c826d1e822ca898525889a1b615e88f442ae947bbd0961e0a7f --threads 4 --batch-size 2 --smoke
& $evalPython -s -m scripts.compare_nes2net_validation ../nes2net-asvspoof5-official runs/nes2net_recheck_validation --checkpoint-sha256 153bc119a47a7c826d1e822ca898525889a1b615e88f442ae947bbd0961e0a7f --threads 4 --batch-size 2
~~~
