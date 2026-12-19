# Live runs (the game through the capture card)

Results of runs of the program in the real game: what is enabled, figures from the log, what remains. Raw logs — `data/logs/`.

## 17.12.2026, evening — Qwen 1.7B with `_x` packs, long-phrase splitting, headroom before the start

Log: [data/logs/2026-12-17_live_qwen_xvec_split.log](../data/logs/2026-12-17_live_qwen_xvec_split.log). Launch: `run_app.bat --roi 0.212,0.694,0.787,0.976` (capture, splitter, Windows OCR).

**Settings:** Qwen 1.7B Base, voices via "voice fingerprint only" packs `<name>_x.gguf`; long phrases (from 60 characters) — 2–3 requests at sentence ends; headroom before a phrase starts 0.15 s + 12 ms per character of the longest part beyond 50, no more than 1 s (`speech.qwen.head_start_*`). Details — [qwen-tts-plan.md](qwen-tts-plan.md).

**Overall:** 19 min, 46,212 frames (39.8 fps, 17.9 ms per frame with OCR), 217 utterances: Qwen 203, Silero 13 (minor characters), 1 dropped from the queue; no errors, cut-off phrases or crashes. CPU ≈1.8 cores (without the Qwen server).

**Latency:**
- the Qwen server to the first byte: median 348 ms, 90 % ≤ 490, maximum 507 (earlier with `_p` packs ~510 ms);
- from subtitle change to sound: median 875 ms, 90 % ≤ 2.2 s, maximum 4.2 s (the tail is waiting in the queue while the previous utterance finishes).

**Splitting:** 12 phrases out of 203 were split, all into 2 parts (none into 3). The given headroom was enough for the split phrases, they have no large gaps.

**Audio gaps** (synthesis did not keep up with speech): in 41 phrases out of 203; almost all 10–100 ms, the large ones (380–508 ms) are on long single-sentence phrases that cannot be split.

How much headroom was needed for gap-free sound (by the length of the longest part of the phrase):

| Characters in the part | Phrases | Median | 75 % | 90 % | Maximum |
|---|---|---|---|---|---|
| up to 15 | 49 | 0.07 s | 0.14 s | 0.18 s | 0.25 s |
| 15–30 | 40 | 0.16 s | 0.20 s | 0.23 s | 0.31 s |
| 30–45 | 62 | 0.16 s | 0.18 s | 0.22 s | 0.32 s |
| 45–60 | 32 | 0.15 s | 0.18 s | 0.21 s | 0.25 s |
| 60–75 | 15 | 0.17 s | 0.20 s | 0.30 s | 0.90 s |
| over 75 | 5 | 0.64 s | 1.09 s | 1.18 s | 1.18 s |

The worst phrases (one sentence, cannot be split):

| Phrase | Characters | Needed | Given |
|---|---|---|---|
| «Если хочешь закупиться, пока мы тут, на Саут-Каннингем-драйв есть оружейный магазин. «Вудхетч».» (the tail «Вудхетч» is shorter than 15 characters — it is not separated) | 95 | 1.18 s | 0.67 s |
| «Так, магазин должен быть на пересечении Саут- Каннингем-драйв и Ист-Бакли-драйв, в самом ц…» | 96 | 1.09 s | 0.70 s |
| «да. Ты сам сказал, ее наверняка вькрали из какой-то гробницы,» | 61 | 0.90 s | 0.28 s |
| «эйнин Маленькая Куба тсайД Салтове тсайд Доберитесь до антикварного магазина.» (OCR garbage, see below) | 77 | 0.64 s | 0.47 s |
| «Если хочешь разориться на черную икру и прочую херню с золотой посыпкой, то пожалуйста.» | 87 | 0.63 s | 0.59 s |

**Conclusion and the user's decision:** the 0.15 s base matches the median of the needed headroom — half of the phrases have small gaps of tens of milliseconds; for long phrases the headroom growth is small. Proposed: a 0.25 s base (covers 90 % of ordinary phrases, +0.1 s of latency for each) and +25 ms per character from 60 characters, limit 1.5 s. **The user decided to change nothing** (17.12.2026) — the settings stayed as above.

**Incidentally:** OCR read the text from the card backwards («эйнин Маленькая Куба тсайД Салтове тсайд…») — the hint filter let it through, and it was spoken. Not fixed.
