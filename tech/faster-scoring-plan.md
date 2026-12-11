# Faster scoring for OpenJev and JEV-9B

Plan, 10 Dec 2026.

## OpenJev result (10 Dec 2026)

Measured on the 300 calibration posts with `scripts/openjev_bench.py` (outputs in `data/bakeoff/20261210T033624Z-6658c11eea82-openjev-fast/`):

- The slowness comes from a few very long Mastodon posts (up to 11,500 characters; median 219). With a fixed batch of 16, their batches overflow the card.
- `use_cache=False` and smaller fixed batches changed nothing on short posts (about 0.9 s per post in every setting).
- Batches sized by tokens (4,096 per batch, at most 32 rows) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: **354 s for 300 posts (1.18 s per post, against 9.65 s per post in the registered run)**, peak 10.1 GiB, same option on 99.89% of 2,700 decisions (the bar is 99.5%), largest probability difference 0.047.

Confirmed on all 1,097 posts, with the option now in `scripts/hf_score.py` (`OPENJEV_TOKEN_BUDGET=4096`; unset keeps the registered behaviour): **941 s against 10,583 s (11 times faster)**, 50 Wh against 167 Wh per 1,000 posts above idle, peak 11.4 GiB against 15.6 GiB, same option on 9,865 of 9,873 decisions, test macro F1 unchanged except scam (0.421 against 0.422). Numbers in `data/bakeoff/20261210T033624Z-6658c11eea82-openjev-fast/full/comparison.json`.

## JEV-9B result (10 Dec 2026)

Its slow blocks under Ollama are also the ones with very long posts (correlation 0.8 to 0.9), and no newer Ollama exists (0.40.21 is the latest), so it was served with vLLM (`scripts/jev9b_vllm_score.py`, which documents the server command): AutoTrust's weights at revision `7ac669b8` plus their adapter, compressed to FP8 as they load (10.5 GiB), 32 requests at once.

- **332 s for 1,097 posts against 7,519 s (23 times faster)**, 13.7 Wh against 26.9 Wh per 1,000 posts above idle. Peak memory 15.6 GiB, which is vLLM reserving 90% of the card.
- **Same option on 99.28% of 9,873 decisions: just under the 99.5% bar.** The 71 that differ are near ties (89% had a gap under 0.10 between the top two in the registered run); where the gap was 0.20 or more, agreement is 99.98%.
- Test macro F1, Ollama then vLLM: sentiment 0.801 / 0.799, topic 0.670 / 0.670, scam 0.583 / 0.573, event 0.586 / 0.588.

Numbers in `data/bakeoff/20261210T033624Z-6658c11eea82-jev9b-vllm/full/comparison.json`. The weights are in `~/.cache/jev9b-vllm` (17 GB).

## Rule

The registered run stays as it is: no change to the ledger, to `data/bakeoff/20261210T033624Z-6658c11eea82`, or to its report. A faster setup writes into new folders and counts as engineering work. If its speed is quoted in the article, quote it next to the registered setup's speed and say which is which.

## Where the time goes now (measured on the test run, 1,097 posts)

| | OpenJev | JEV-9B | SemIf, for scale |
| --- | --- | --- | --- |
| Time | 2 h 56 min | 2 h 5 min | 4.5 min |
| Model runs per post | 23 (one per option) | 9 (one request) | 9 |
| Requests in flight | batches of 16 | 1 | 48 |
| Mean power while scoring | 78 W | about 70 W | about 240 W |

Both leave the GPU mostly waiting, with the card's memory almost full. That memory is the likely bottleneck; step 1 of each plan checks it before anything is rewritten.

## The check every change must pass

Score the 300 calibration posts and compare with the current outputs. Accept only if at least 99.5% of decisions pick the same option. JEV-9B's current setup reproduced its own outputs exactly across two runs, so differences come from the change.

## OpenJev (about half a day)

1. **Measure** 50 posts at batch 4, 8 and 16: seconds per post and peak memory.
2. **Turn off the unused cache**: pass `use_cache=False` in `openjev_entailment` (`scripts/hf_score.py`). The model's config has it on, and a classifier never reads it.
3. **Pick the batch size** that keeps the peak well under 16 GB. A smaller batch that stays on the card may beat a larger one that spills.
4. Only if still too slow: **read each post once**. The prompt is "Premise: post, Hypothesis: option", so the post's part can be computed once and reused for its 23 options. The gain is limited because posts are short (about 64 tokens).

Expected gain: unknown until step 1. Risk: low, a few lines.

## JEV-9B (half a day to a day, less certain)

The Ollama server's memory grows with every request until it stalls, so it runs one request at a time and is restarted every 20 posts.

1. **Try a newer Ollama image** with the same model build. If the memory growth is fixed, drop the restarts and try two requests at once. Cheapest option.
2. Otherwise **serve it with vLLM**, as SemIf is served, using AutoTrust's own weights and adapter from Hugging Face (their model card ships a serving script). The 9B weights are about 18 GB at full precision, so they need 8-bit to fit in 16 GB. That changes the numbers slightly, which is what the check above is for. Pin the revision, and read their script before running it.

Expected gain: large if vLLM works, since it batches many requests (my guess: tens of minutes instead of hours). Risk: medium.

## Order

1. OpenJev steps 1 to 3.
2. JEV-9B step 1.
3. JEV-9B step 2, only if needed.
