# Demo (task 59): one evaluation command and one failure case

Everything presented in this file already exists in the github repo (It was not made specifically for the demo).
All commands are run from the main github folder of the repo.
The models (the checkpoints) are not in git (they are too large). They are in our group Google Drive and the all hashes to check them are in results/checkpoints_sha256.txt

## 1. Evaluation command: Italian test CE of M1

```bash
sha256sum m1_s1338/final.pt     # must be a7895241d1c2fb94f2b6929474da9ff4cec943a1c30d6f93ab43d8470da2161e
python VariABleS_TrackF/src/eval_ce.py --checkpoint m1_s1338/final.pt \
  --data VariABleS_TrackF/data/italian_v1/test.bin --out m1_s1338_italian_test.json
```

`test.bin` is built with `download_italian.py` and `build_italian.py` (README, report Reproduction section); its SHA256
must be `298bff5a3772111444b6387ec9686fda27d3198e93c5c8415e46a1393416a0e6`.

Expected result (from `results/ce/m1_s1338_italian_test.json`, RTX 3090, bfloat16): 2,441 sequences of 2,048 tokens,
**CE 2.0360** (SE 0.0069), perplexity 7.66, 1.069 bits per byte. The same command on M0 gives 4.2152
(`results/ce/m0_italian_test.json`). Small differences on other GPUs are expected.

## 2. Failure case: M1 forgets English and switches to Italian


```bash
cd miniple-challenge_original
python scripts/generate.py --checkpoint <path>/m1_s1338/final.pt --data-dir baselines/validation \
  --prompt "Once upon a time, in a small mountain village, an old woman who" \
  --max-new-tokens 128 --temperature 1.0 --top-p 0.95 --top-k 20 --seed 1337 --batch-size 1
```

Saved outputs (start of each continuation, from `results/generations/<model>.json`):

| Model | Continuation | Label |
|---|---|---|
| M0 | "was still alive told her stories. In her telling, she discovered that when she was young, her father had gone to the mountains. …" | none |
| M1, seed 1338 | "'s a young man, has been left behind. But it'll be very hard to know how she'll be again, and the next time she takes her place. **Nel gioco di ruolo, dovrete scegliere l'equivalente di una persona …**" | off_topic |
| M2, seed 1338 | "had come from a remote, remote location, had found a large, red, and black, old man who appeared to her. …" repetition (stays in English, but loops on "a boy of a … moon") |

**What it shows.** We gave M1 the beginning of an English story. It wrote 2 sentences in English and then switched to Italian, on a different, unrelated topic (rules of a roleplay game).
The phenomenon of forgetting the English language is shown in the numbers (English CE from 2.820 goes up to 3.813), but here it shows in the text. M2, which saw 20% of English replay, stays in English, although its text is not error-free either (it loops). Over all nine prompts M1 put Italian words into 6 of its 9 English generations, M2 into 1 (table T4 in `REPORT.md`; labels in `results/generations/labels.json`, checked by Vittorio).

**Caveat.** Sampling uses temperature 1.0, so this is one sample per prompt: an illustration, not a measurement. Sampling
on a GPU is not bit-for-bit repeatable across hardware or library versions, so a re-run may give different text; the
outputs above are the ones produced on 11 Dec (environment in `results/env_65121585/`).
