# fast-quality: Wave 11 max-speed with its quality bugs fixed, at most of its speed

Work on 2026-12-05 and 2026-12-06 on a four-box DGX Spark ring (TP4, switchless ConnectX-7 ring, hairpin on, 16 slots), following up an A/B comparison of the max-speed and lossless profiles on the same ring. That comparison found broken tool-call/JSON answers under load, more thinking runaways, and repetitive long answers at low temperature in max-speed.

- **Run it:** `PROFILE=fast-quality ./start.sh`, or `PROFILE=fast-quality` in `.env`.
- **Upstream Wave 12:** this work was measured on the Wave 11 base and then merged onto upstream Wave 12. Wave 12 changed `max-speed` itself (no relaxed acceptance, no pruning, `OEA=2`), so `fast-quality` is now its own profile block in `start.sh`. Section 7 has the results on the merged build, against Wave 12's `max-speed`.
- **Comparisons:** sections 1 to 6 compare against **Wave 11's** `max-speed`, the profile that A/B measured.
- **Lossless:** checked bit-exact on the final merged build (KL 0, 100% token match against its reference).

## Result

Against Wave 11's max-speed, `fast-quality` changes these settings (start.sh). After the merge with Wave 12 it also pins three drafting values and drops relaxed acceptance for sampled requests (section 7).

| Variable | max-speed | fast-quality |
|---|---|---|
| `DSGB10_RELAX` (relaxed draft acceptance, one user, T = 0) | any draft with 0.5% probability | draft logit at most 2 below the top token's |
| `DSGB10_FQ_RENORM` (kept routing weights after pruning) | renormalised to sum to the full top-6 | **0**: kept experts keep their own weights |
| `DSGB10_FQ_OEA_ADAPT` (experts that join a batch step's shared core) | each row's top 1 | each row's top 1, plus its second when that weighs at least half as much (`2,0.5`) |
| `DSGB10_CF_MLP` (the model that decides how many drafts a one-user step verifies) | `cfmlp_wave3.bin`, trained for max-speed's loose acceptance | `cfmlp_cml.bin`, the lossless profile's |
| `DSGB10_THINK_EXACT`, `DSGB10_THINK_MINK` (`<think>` rows) | exact sampling only (`1`) | also exact routing in narrow steps, 1–2 users (`3`, `6`) |
| `DSGB10_THINK_OEA` (`<think>` rows in wide steps) | pruned like every row | Wave 12's gentle re-routing, `2,24`, and no pruning (section 7) |
| `DSGB10_RELAX_MAXT` (relaxed acceptance for sampled requests) | T ≤ 0.25, raw logit gap ≤ 1.8 | **0**: greedy only (section 7) |
| `DSGB10_COPY_ENTER`, `DSGB10_DRAFT_FP4`, `DSGB10_CF_TAIL` | — | Wave 11's `32`, `111`, `1,0`, not Wave 12's shared values (section 7) |

The fixes in the engine apply to every profile, max-speed included: the guard fix and exact JSON routing (section 1), and the wide-router race (section 3).

### Speed

Same build, same benchmark (`tools/bench/bench.py`), T=0 unless marked. The first columns are the means of every run's median across the runs on the final build (5–9 runs each), with the range of single runs in brackets. Lossless is from `.env`'s notes, except for thinking. The last column is one back-to-back pair from the same session.

| tok/s | lossless | max-speed | fast-quality | fast-quality / max-speed | same session |
|---|---|---|---|---|---|
| 1 user, chat | 83 | 138 (131–143) | 123 (120–126) | **89%** | 124 / 139 |
| 1 user, code | 137 | 236 (226–246) | 229 (223–236) | 97% | 225 / 228 |
| 1 user, chat, T=1 | — | 94 | 107 | 115% | — |
| 1 user, code, T=1 | — | 198 | 194 | 98% | — |
| 8 users | 288 | 499 (476–518) | 497 (490–511) | 100% | 511 / 476 |
| 16 users | 391 | 671 (653–695) | 647 (631–660) | 96% | 644 / 653 |
| Thinking, per stream, 8 at once | 31.7 | 51.6 | 52.6–53.0 | 100% |
| Thinking, 1 user: wall time for 32 hard tasks (lower is better) | — | 309 s | 242–244 s | **1.27× faster** |

How the T=1 and thinking rows were measured:

- **T=1** is the server's default when a client sends no temperature, as many OpenAI-compatible clients do. T=1 never uses relaxed acceptance. Each run's figure is the median of 8 requests.
  - The lossless gate model is why fast-quality is faster than max-speed here.
  - The comparison is against max-speed as shipped. Max-speed with the same gate model was not measured, and would probably gain at T=1 too.
- **Thinking, 8 at once:** the median, across hard thinking tasks, of each task's own tok/s.
- **Thinking, 1 user:** wall time for the whole set. Per token fast-quality is slower here (132 against 153 tok/s), because `<think>` rows route exactly. But it reaches the answers sooner, because pruned thinking deliberates longer (section 2).

**Where the speed is not fully kept: one user at T=0, chat (89%).** Code (97%) and 16 users (96%) are within max-speed's own run-to-run spread; in a back-to-back pair they came to 99%. The chat cost comes from capping relaxed acceptance. The cap is exactly what stops long answers from looping, and every looser rule tried brought the loops back (section 4). That includes two structural rules built for this work: requiring a payoff, and staying loose only for an answer's start.

The gate model won most of the gap back (section 6): fast-quality's one-user chat went from 101–106 to 120–126 tok/s. Other levers that add no deviations were measured as well; none helps:

- **Tighter one-user pruning:** cuts the step by at most 2% (23.0 → 22.6 ms at 1 user × 8 rows).
- **Draft length** (`DRAFT_DYN` 2, 4 and 5 against 3): 100–107 chat and 209–239 code tok/s, within fast-quality's own spread.
- **Upstream Wave 12's gate**, its `cfmlp_wave12.bin` and its ratio gate: 116–123 chat tok/s, no better than the lossless gate model. Its `DRAFT_FP4=79` and `COPY_ENTER=16`: within noise.
- **A looser gap with the copy guard, with the lossless gate model:**
  - Gap 3: chat 124–136 tok/s, about 93% of max-speed; code at or above max-speed. But a held-out text reached 7.0% repeated 8-grams, and tuning perplexity rose to 1.40.
  - Gap 2.5: the held-out Go code looped (24.8%).
  - Neither is in the profile.

### Quality

Columns:

- **max-speed as shipped:** the build before this work.
- **max-speed, fixed build:** max-speed's settings on the final build. The guard and race fixes act on every profile, so they show up in this column as well.
- **fast-quality:** the three setting changes on top of the fixed build.

| Check | lossless | max-speed as shipped | max-speed, fixed build | fast-quality |
|---|---|---|---|---|
| Tool calls and JSON-mode answers, 16 clients, broken | — | 6 of 1,920 (and 1–4 per 960 in earlier runs) | **0 of 1,920** | **0 of 960**, twice (and 0 of 1,920 with `OEA=2`) |
| Thinking probe, failed tasks (runaways + wrong answers), same 256 tasks | 1 + 1 of 256 (0.8%) | 2.6% runaways (the earlier A/B) | 12 + 0 of 256 (4.7%) | **15 + 4 of 1,024 (1.9%)** in four runs; p = 0.01 against the fixed build's max-speed, p = 0.18 against lossless |
| Long answers, tuning set (7 × 3,000 tokens): looped texts / worst repeated 8-grams | 0 / 0.0% | same as the fixed build (the fixes don't touch one-user steps) | 3 / 18.7% | **0 / 1.1%** |
| Long answers, held-out set (8 × 3,000 tokens, never used for tuning): looped texts / worst | 0 / 0.6% | — | 2 / 37.0% (plus one at 7.6%) | **0 / 2.7%** |
| Perplexity of its own long answers (tuning set; held-out set) | 1.104; 1.103 | — | 1.537; 1.446 | 1.290; 1.236 |
| Output shift from pruning, teacher-forced, KL against unpruned (16 users; 8; 4; 1 user) | 0 | 0.242 at 16 users, and runs differed by 0.119 between repeats | 0.244; 0.287; 0.203; 0.054 | **0.118; 0.147; 0.119; 0.026** |
| Long-context recall at 64K and 128K (`full_bench` RULER) | 13 of 14 | 13 of 14 | — | **14 of 14** |
| Thinking probe, 1 user (32 tasks): runaways / median reasoning tokens | — | — | 1 / 1,124 | **0 / 764** (twice) |
| JSON and tool calls, single requests, 1K and 64K context, thinking off and on (`full_bench` structured) | 39 of 40 | 39 of 40 | — | **39 of 40** |

The thinking probe has 256 hard tasks a run (exact base64 decoding at low effort), 8 at once. A runaway is a task that thinks until the 8,000-token limit and never answers. It is a deliberately hard synthetic task: its rates are not production rates.

The one miss among fast-quality's 40 single requests is an arithmetic slip: the order total was given as 111.73 instead of 111.23. Lossless also misses one item in that group; which item was not recorded.

Before exact `<think>` routing on narrow steps, a second request missed. A thinking-mode JSON request with nothing to fill the fields from deliberated 2,446 tokens and passed the 2,048-token limit. Lossless needed 194 tokens on it and max-speed 149; with exact `<think>` routing on narrow steps it takes 116 (section 2).

## What was wrong, and what changed

### 1. Tool calls and JSON broken under load: the guards lost track of their sessions (fixed; commit `0ec15a2`)

The DSML guard and the `<think>` guard route tool-call and thinking rows exactly. Each keeps a per-session (position, token) chain on the GPU, and every step's sampling moves the chain on.

When a batch run ends, its queued step is discarded. Runs end when a new request arrives, a time slice ends, or the copy loop switches. That discarded step had already moved the chain on.

The next run then started behind the chain, so the check no longer matched. The guard stayed off until a `｜DSML｜` or `<think>` token appeared again:

- Inside a tool call, rows were pruned again. Measured: `<｜DSML｜parameter name="` lost in a 96-row step.
- `<think>` sits in the prompt, so it never appears again. `THINK_EXACT` stopped guarding after a request's first pause. That is why `THINK_EXACT=7` seemed not to help in the earlier A/B.

**Fix:** the host re-seeds the guard state at the start of every decode run (`Model::guard_seed`), from the tokens actually sent and the prompt's tail. `response_format: json_object` requests are also routed exactly, not only sampled exactly.

Measured, 1,920 requests each:

| Variant | Broken |
|---|---|
| With the fix | 0 |
| Fix without exact JSON routing (`EXACT_JSON=0`) | 9: 8 wrong JSON values, 1 tool call broken at its first token |

The fix does not change speed. Exact JSON routing costs about 5% of wall time when every request is a JSON-mode request.

JSON asked for only in the prompt (no `response_format`) was never broken in any profile: 0 wrong values of 504 on max-speed. Some answers put a sentence before the JSON.

### 2. Thinking failures: fewer with better pruning, with no extra rule for thinking

Failed tasks on the probe, as runaways + wrong answers:

| Setting | Failed tasks | Thinking tok/s per stream |
|---|---|---|
| lossless | 1 + 1 of 256 | 31.7 |
| max-speed, fixed build | 12 + 0 of 256 | 51.6 |
| `<think>` rows routed exactly (`THINK_EXACT=7 THINK_MINK=6`) | 0 + 1 of 256 | 32.7, lossless speed |
| `FQ_THINK_K0=3` (`<think>` rows keep their own top 3) with `FQ_RENORM=0` | 4 + 1 of 256 | 45.1 |
| the same with `OEA=2` as well | 2 + 1 of 256 | 44.2 |
| `FQ_RENORM=0 OEA=2` (two runs) | 6 + 4 of 512 | 51.6–51.8 |
| **fast-quality** (`FQ_RENORM=0 FQ_OEA_ADAPT=2,0.5`, four runs; the last two with the lossless gate model, the last with exact narrow `<think>` routing) | **3 + 1, 5 + 2, 4 + 0 and 3 + 1 of 256** | **52.6–53.0** |

Pooled over the six runs with `FQ_RENORM=0` and a larger core (`OEA=2` or the adaptive core), 29 of 1,536 tasks failed (1.9%):

- Against max-speed: fewer. Max-speed failed 4.7% on this build in one run, and 3.4% of runaways pooled over earlier builds (22 of 640). p ≈ 0.01 against the one run.
- Against lossless's 0.8%: higher, but not significantly so with these samples (p ≈ 0.16).

Task 186, the most frequent wrong answer, is wrong in lossless too. Exact routing inside `<think>` on every step reached zero runaways, but at lossless thinking speed for several users (see trade-offs).

**One user thinking alone is a different case.** A lone request runs narrow steps, where pruning is heaviest. There, pruned thinking deliberates much longer, and exact `<think>` routing is better on both counts:

| One user, 32 hard tasks | Runaways | Median reasoning tokens | Per-token tok/s | Wall time |
|---|---|---|---|---|
| max-speed | 1 | 1,124 | 153 | 309 s |
| fast-quality with pruned `<think>` rows | 2 | 1,882 | 172 | 509 s |
| **fast-quality** (exact `<think>` routing on narrow steps, `THINK_EXACT=3 THINK_MINK=6`; two runs) | **0** | **764** | 130–133 | **242–244 s** |

The 8-user probe is unchanged by this: wide steps keep pruning. It gave 3 + 1 of 256 failed at 52.7 tok/s per stream. Upstream's Wave 12 makes the same choice for narrow steps (`THINK_EXACT=3`).

### 3. Race in the wide router (fixed; commit `efc67bd`)

`k_oea_pass2` is a programmatic dependent launch. It read the batch core that `k_oea_pass1` writes without `griddepcontrol.wait`. Every wide step above 32 rows (8 or 16 users with drafts) could see part of the core or none, and its rows then kept little more than their top 2 experts.

Two identical teacher-forced max-speed runs differed by KL 0.119; after the fix they are bit-identical. The average error against unpruned hardly changed (0.24), so the race made results random rather than worse on average.

### 4. Long answers loop: relaxed acceptance steers them into the drafter's style

Relaxed acceptance takes a draft token that is not the model's first choice. Greedy (T=0) one-user steps take any draft with 0.5% probability; sampled steps at T ≤ 0.25 already used a logit-gap rule.

In a looping max-speed essay, 175 of 1,089 tokens were such drafts. The median one had 0.2 of the top token's probability, and many replaced confident picks: `alphabet` at 1% over `language` at 99%. The text took on the small drafter's generic, repetitive style and then looped.

The anti-repetition guard (`RELAX_NOREP`) blocks relaxed tokens that complete a repeated trigram, so it cannot stop the model itself from looping once the style has drifted. Its history was also lost on run restarts; fixed behind `FQ_REP_KEEP=1`, but that changed nothing.

Tuning set, 7 long answers, one user:

| Acceptance rule | tok/s (T=0 mean) | Perplexity | Repeated 8-grams, mean / worst | Looped |
|---|---|---|---|---|
| lossless | 102.5 | 1.104 | 0.00 / 0.0% | 0 |
| max-speed: any draft ≥ 0.5% | 180.6 | 1.537 | 6.85 / 18.7% | 3 |
| no relaxed acceptance | 137.6 | 1.148 | 0.89 / 6.0% | 1 |
| draft ≥ 5% | 166.8 | 1.285 | 7.31 / 30.7% | 2 |
| p(top) − p(draft) ≤ 0.7 (TensorRT-LLM's rule) | 170.7 | 1.301 | 11.9 / 53% | 2 |
| p(top) − p(draft) ≤ 0.5 | 157.2 | 1.238 | 1.33 / 8.8% | 1 |
| p(top) − p(draft) ≤ 0.3 | 139.9 | 1.197 | 0.54 / 3.7% | 0 |
| logit gap ≤ 1 | 138.0 | 1.193 | 0.30 / 1.9% | 0 |
| **logit gap ≤ 2 (fast-quality)** | **147–149** | 1.25–1.30 | **0.16–0.32 / ≤ 1.5%** | **0** (5 runs) |
| logit gap ≤ 2.5 | 156.2 | 1.352 | 2.99 / 18.7% | 1 (the code) |
| logit gap ≤ 2.5 with the copy guard (`FQ_RELAX_COPY=4`) | 152.1 | 1.318 | 0.11 / 0.71% | 0 (held-out: worst 4.5%) |
| logit gap ≤ 3 with the copy guard | 160.1 | 1.357 | 0.90 / 5.9% | 0 (one text at 5.9% stopped early; held-out worst 3.1%) |
| max-speed's rule for an answer's first 512 tokens, then gap ≤ 2 (`FQ_RELAX_LOOSE_N=512`) | 180.0 | 1.306 | 9.79 / 44.7% | 2 (and 2 of 8 held-out, plus one at 6.2%) |

Two structural rules were built to break this trade-off:

- **A relaxed draft stands only if 2 more drafts are accepted after it** (`FQ_RELAX_RUN=2`, with max-speed's 0.5% floor). One-user chat ran at 98 tok/s, no faster than gap ≤ 2 (fast-quality's own runs: 100–108). So most of max-speed's relaxed accepts are not followed by further accepted drafts. Each is worth about one token, and the speed grows with the number of deviations. That reading is an inference: relaxed accepts were not counted directly.
- **Loose only at an answer's start** (`FQ_RELAX_LOOSE_N=512`): max-speed's chat speed (146 tok/s, 512-token answers). But the drift in the first 512 tokens is enough to make the rest loop under the strict rule (table above).
  - **The switch does hold:** in 4 texts of 3,000 tokens, logged per token, there were 20–61 deviations beyond the cap before token 512 and 1 after it, at token 512 itself. Fast-quality's own control run had 0 anywhere.
  - **The later text gets fast and repetitive on its own:** after the early drift, the model and the drafter agree more.

So at T=0 there is no relaxed-acceptance speed without its damage. Gap ≤ 2 is the loosest rule that stayed clean, on the held-out set as well.

The copy guard (`FQ_RELAX_COPY=4`) refuses a relaxed draft whose drafted continuation repeats recent output, and it does fix gap 2.5's code loop. But the gain over gap 2 is about 4% of one-user chat, and one held-out text reached 4.5%, so it is not in the profile.

### 5. Pruning error: renormalisation and the batch core

A new harness (below) teacher-forces real model text, 16 sessions of chat, code, long prose and thinking, through the engine in the batch shapes serving uses. It compares every position's top-20 distribution with the same build without pruning.

KL (nats) and harness step time (ms; the top-20 dump slows every run alike):

| Setting | 16 users × 6 rows | 8 × 6 | 4 × 4 | 1 × 8 |
|---|---|---|---|---|
| max-speed pruning | 0.244 / 103 | 0.287 / 67 | 0.203 / 36 | 0.054 / 23 |
| `FQ_RENORM=0` | 0.195 / 103 | 0.199 / 67 | 0.139 / 37 | 0.026 / 23 |
| + adaptive core, threshold 0.7 | 0.141 / 106.5 | — | — | — |
| **+ adaptive core, threshold 0.5 (fast-quality)** | **0.118 / 110** | **0.147 / 69** | **0.119 / 37** | **0.026 / 23** (one session has no batch core: the `FQ_RENORM=0` run) |
| + adaptive core, threshold 0.3 | 0.107 / 112 | 0.144 / 69 | — | — |
| + `OEA=2,24,9` (every row's top 2) | 0.116 / 113 | 0.142 / 69 | 0.121 / 37 | 0.026 / 23 |
| + adaptive core, ranks 2–3 at threshold 0.5 | 0.083 / 125 | — | — | — |
| + `OEA=2` + `FQ_ROW0_K0=3` | 0.104 / 117 | — | — | — |
| no pruning | 0 / 189 | 0 / 125 | 0 / 60 | 0 / 34 |

The adaptive core (`FQ_OEA_ADAPT=K,T`) was written for this work.

- **How it works:** a row's ranks below K join the batch's shared core only when their routing weight is at least T times its top expert's.
- **Against `OEA=2`:** at T = 0.5 it matches `OEA=2`'s quality, 2.5% faster in the harness and about 2% faster on the real API at 16 users (648 against 634 tok/s in same-session runs). At T = 0.3 it beats `OEA=2` on quality at the same speed.

Per kind at 16 users, max-speed → `FQ_RENORM=0 OEA=2`:

| Kind | max-speed | `FQ_RENORM=0 OEA=2` |
|---|---|---|
| chat | 0.374 | 0.161 |
| code | 0.068 | 0.022 |
| long prose | 0.621 | 0.356 |
| thinking | 0.111 | 0.058 |

Not worth it:

- Exact first and last layers: 0.231 at +9%.
- Rank cap 12: no gain, slower.
- Each row's own top 3 in wide steps: 0.164 at +15%.

`FQ_RENORM=0` follows the published evidence on expert skipping (CED-MoE, BASE): kept experts keep their original weights.

### 6. The draft gate: max-speed's gate model was trained for its loose acceptance

A one-user step verifies as many drafts as the gate predicts will survive.

- At T=0 the gate is a fixed survival threshold (`RELAX_THRESH=0.05`) applied to a confidence MLP's predictions.
- At T=1 it is a cost-model threshold on the same MLP.

Max-speed ships `cfmlp_wave3.bin`, trained for its loose relaxed acceptance. Once acceptance is capped, that MLP predicts too much survival, so steps verify drafts that are then rejected. The lossless profile's `cfmlp_cml.bin` was trained for exact acceptance.

| fast-quality with | one user T=0 chat / code tok/s | T=1 chat |
|---|---|---|
| `cfmlp_wave3.bin` (max-speed's) | 100–108 / 219–234 | 88–95 |
| `cfmlp_wave3.bin`, threshold 0.15 | 102–111 / 231 | — |
| **`cfmlp_cml.bin` (lossless profile's), threshold 0.05** | **120–126 / 223–236** | **103–109** |
| `cfmlp_cml.bin`, threshold 0.10 | 120–125 / 232–238 | — |
| `cfmlp_cml.bin`, threshold 0.20 | 117–119 / 229–231 | — |
| `cfmlp_cml.bin`, cost-model gate at T=0 as well | 119–121 / 220–223 | — |
| `cfmlp_wave12.bin` (upstream Wave 12) | 118–123 / 224–232 | — |
| upstream's ratio gate (`--spec-gate ratio`, its row costs, `DRAFT_DYN=2`) with either MLP | 116–119 / 220–243 | — |

The acceptance rule is unchanged: verification is exact, and relaxed acceptance is still capped at a logit gap of 2. The text can still change at T=0, because the verified drafts decide where a draft within the cap is taken. Tuning-set perplexity moved from 1.264 to 1.290. The long-answer sets stayed clean with the new gate (worst repeated 8-grams 1.1% and 2.7%), and JSON and tool calls under load stayed at 0 of 960.

Upstream's Wave 12 (`bonellisystems`, after this work started) moved its own max-speed the same way: no relaxed acceptance, no expert pruning, `OEA=2,24,9`, and a new gate. Its engine changes were not merged here. Only its gate model and ratio gate were tried, in the table above.

### 7. Merged onto upstream Wave 12

Wave 12 (upstream, 2026-12-05) arrived during this work, with three relevant changes:

- **Its `max-speed`** dropped relaxed acceptance and expert pruning, moved to `OEA=2,24,9`, and added `THINK_OEA=2,24` for `<think>` rows.
- **Its own sampler fix** replaces the local one.
- **New shared drafting values for every profile:** copy drafts after 16 repeated tokens, `DRAFT_FP4=79`, and a deep-draft gate rescale (`CF_TAIL`) fitted for its new gate model.

The merge kept Wave 12's `max-speed` as it is. `fast-quality` became a self-contained block, and the merged build was re-measured. That turned up three things:

- **Wave 12's shared drafting values made fast-quality loop.** With them, held-out long Go code looped (13.3% repeated 8-grams) and a story stopped early. Copy drafts entering after 16 repeated tokens are the cause: `COPY_ENTER=32` alone cleans it up. fast-quality therefore pins `COPY_ENTER=32 DRAFT_FP4=111 CF_TAIL=1,0`, and with those the merged build reproduces the pre-merge long-answer results exactly (worst 1.07% and 2.66%).
- **Relaxed acceptance for sampled requests looped at T=0.2.** Wave 11's rule for T ≤ 0.25 compared raw logits (gap ≤ 1.8, a ratio of about 1/8,000 at T=0.2). 18 long T=0.2 answers each:

  | Setting | Looped | Worst | tok/s |
  |---|---|---|---|
  | fast-quality with Wave 11's sampled rule | 1 | 18.8% | 124 |
  | no relaxed acceptance for sampled requests (`RELAX_MAXT=0`, now in the profile) | **0** | 0.27% | 110 |
  | a temperature-consistent gap (`RELAX_TGAP=0.4`) | 0 | 0.32% | 111 |
  | lossless | 0 | 0.09% | 80 |

- **`<think>` rows in multi-user steps deliberated longer when pruned, as with one user.** With Wave 12's `THINK_OEA=2,24`, and `<think>` rows it re-routes exempt from pruning (a change in `norm_router.cu`; Wave 12's own `max-speed` doesn't prune, so it is unaffected), 8 thinking users did better:
  - failures 0 + 3 → **0 + 1** of 256
  - median reasoning 926 → **777** tokens (lossless about 776)
  - wall time 1,003 → **899 s**

Results on the merged build, all from the same day:

| | lossless | Wave 12 max-speed | fast-quality |
|---|---|---|---|
| 1 user, chat / code tok/s (T=0) | 81 / 140 | 89 / 163 | **119–126 / 221–233** |
| 1 user, chat / code tok/s (T=1) | — | 93 / 150 | **104 / 193** |
| 8 users tok/s | — | 391 | **466–480** |
| 16 users tok/s | — | 578 | **647–662** |
| Thinking, 8 users: failures of 256 / wall time | — | 0 + 1 / 858 s | 0 + 1 / 899 s |
| Thinking, 1 user: runaways of 32 / wall time | — | 0 / 229 s | 0 / 243 s |
| Tool calls and JSON under load, broken | — | — | 0 of 960 (three runs) |
| Long answers T=0, looped (worst repeated 8-grams) | — | 0 of 8 held-out (1.8%) | 0 of 15 (2.7%) |
| Long answers T=0.2, looped of 18 | 0 | — | 0 |
| Single-request JSON and tool calls | — | — | 39 of 40 |
| Long-context recall, 64K + 128K | 14 of 14 | 13 of 14 | 13 and 12 of 14 (all misses: the aggregation subtask) |

On this build fast-quality is 1.34–1.41× Wave 12's `max-speed` for one user, 1.2× at 8 users and 1.14× at 16. Its quality checks are clean, and its thinking is about as good as Wave 12's.

Wave 12's frontend has a thinking budget (`--thinking-reserve`) that makes long reasoning wrap up. Since the merge, no profile had a runaway on the 8-user probe, so those figures can't be compared with sections 1–6.

## Trade-offs and options

- **More 16-user throughput:** `MS_SET="FQ_OEA_ADAPT=2,0.7"` gives KL 0.141 at 16 users instead of 0.118, at about half the remaining step-time cost against max-speed.
- **Less pruning error:** `MS_SET="FQ_OEA_ADAPT=2,0.3"` gives 0.107 at about `OEA=2`'s speed. `FQ_OEA_ADAPT=3,0.5` gives 0.083, at about +13% step time at 16 users.
- **Fewer thinking failures still:** `MS_SET="THINK_EXACT=7 THINK_MINK=6 THINK_EXACT_WIDE_MAXR=0"` gave 0 runaways and 1 wrong answer of 256, at lossless thinking speed.
- **Max-speed's 1-user T=0 speed back:** use `PROFILE=max-speed`. The bug fixes stay, but the long-answer loops come back.

## New engine switches (default off unless stated)

| Switch | Effect |
|---|---|
| guard re-seed | always on (`DSGB10_GUARD_SEED=0`: old behaviour, A/B only) |
| exact routing for JSON-mode requests | always on (`DSGB10_EXACT_JSON=0`: old behaviour) |
| wide-router race fix | always on (`DSGB10_FQ_OEA_RACE=1`: old racy read, A/B only) |
| `FQ_RENORM=A` | kept routing weights scaled by (all/kept)^A after re-routing or pruning (1 is the old behaviour, 0 keeps the original weights) |
| `FQ_OEA_ADAPT=K,T` | ranks below K join the batch core when their weight is at least T of the row's top weight (narrow and wide paths) |
| `FQ_ROW0_K0=K` | a session's first row (committed whatever the drafts) keeps its top K, added to the batch core |
| `FQ_THINK_K0=K` | with `THINK_EXACT` bits 2 and 4: `<think>` rows keep their top K instead of being routed exactly |
| `THINK_OEA=K0,KP` (upstream Wave 12) | wide steps: `<think>` rows keep their top K0 within the top KP; they are now also exempt from wide pruning |
| `FQ_SESS_ROW0=1` | every session's first row is spared the singleton prune (narrow path) |
| `FQ_EXACT_LAYERS=a,b,…` | listed layers route exactly |
| `FQ_RELAX_DELTA=d` | relaxed accept only if p(top) − p(draft) ≤ d |
| `FQ_RELAX_RUN=k` | a relaxed draft stands only when k more drafts are accepted after it in the same step |
| `FQ_RELAX_COPY=g` | no relaxed accept whose draft and the next g − 1 drafts already occur in the anti-repetition history |
| `FQ_RELAX_LOOSE_N=N` | no gap cap within an answer's first N tokens (with `FQ_REP_KEEP=1`) |
| `FQ_REP_KEEP=1` | the anti-repetition guard keeps its history across run restarts |

Measurement only:

- `EMIT_LOG`, `BSTEP_LOG`, `HIST_DUMP`.
- `TF_NTOP=N` with `TF_TOPDUMP=FILE`: top-N dumps in `--batch-tf`.
- `--batch C@O`: a session's context is golden positions [O, C) at positions 0…

## How it was measured

All runs were on the ring above, through the OpenAI-compatible API unless noted, one configuration per fresh restart. The test scripts were specific to that setup and are not included; what they did:

| Test | What it does |
|---|---|
| speed | `tools/bench/bench.py` c1 (one user, 5 chat + 5 code requests, 512 tokens, medians) and distinct 8 / 16 users; T=1 with 8–16 requests per kind |
| tool calls / JSON under load | 16 clients, 23 JSON-mode and tool-call prompts with known answers, 960–1,920 requests, T=0; counts invalid JSON, wrong values, broken tool calls |
| long answers | 7 (tuning) + 8 (held-out) prompts, 3,000 tokens each, one user; repeated 4/8-grams, perplexity of the chosen tokens; T=0.2 runs repeated 6× with fresh seeds |
| thinking probe | 256 hard exact-decode tasks at low effort, 8 at once (and 32 tasks one at a time); runaways (8,000 tokens without an answer) and wrong answers |
| teacher-forced KL | engine batch mode (`--batch-tf`, `--batch C@O`, `DSGB10_TF_NTOP` / `DSGB10_TF_TOPDUMP`): 16 sessions of golden model text forced through the batch shapes serving uses; top-20 KL against the same build without pruning |
| single requests, recall | `bench/full_bench.py` sections `structured` and RULER at 64K / 128K |
