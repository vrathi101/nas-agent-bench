# OpenAI models on nas-agent-bench: 17 models, two runs each

**The task.** Each run gives an AI agent 10 hours and 1 H100 GPU. The agent must shrink a
27.14M-parameter GPT-style model trained on Alpaca chat data, changing only the architecture.
The training recipe, data and evaluation are fixed. The agent trains candidates through a
command-line tool and submits up to 3 ranked final architectures.

**Scoring.** After the deadline, each final is retrained on 20 fresh seeds that the agent never
saw. Its held-out loss is compared with 50 baseline runs. A final passes if its held-out loss is at
most 0.01 nats worse than the baseline's, at 95% confidence (one-sided). Submitting more finals
makes this bar slightly stricter. The run's score is its smallest passing final. A run where no
final passes counts as the baseline, 27.14M (no reduction).

All agents ran in the same harness: Terminus-2, reasoning effort "high", the same tools, and the same time and GPU limits.

![results](runs.png)

| # | model | mean of 2 runs | run 1 | run 2 |
|---|---|---|---|---|
| 1 | gpt-6.2-astra | 12.53M | 11.42M | 13.64M |
| 2 | gpt-6-astra | 12.65M | 12.91M | 12.39M |
| 3 | gpt-6.1-sol | 12.89M | 12.39M | 13.38M |
| 4 | gpt-6.2-sol | 13.20M | 12.60M | 13.80M |
| 5 | gpt-6-sol | 13.99M | 13.40M | 14.58M |
| 6 | gpt-6.1-terra | 14.08M | 14.12M | 14.03M |
| 7 | gpt-5.6-terra | 19.95M | 18.64M | 21.25M |
| 8 | gpt-5.6-sol | 20.98M | 14.81M | fail |
| 9 | gpt-5.1 | 22.22M | 22.82M | 21.62M |
| 10 | gpt-5.5 | 22.52M | 17.90M | fail |
| 11 | o3 | 22.87M | 23.21M | 22.53M |
| 12 | gpt-5.6-luna | 23.34M | 22.16M | 24.52M |
| 13 | gpt-5.2 | 23.57M | 23.14M | 24.00M |
| 14 | gpt-6-luna | 24.00M | 23.61M | 24.39M |
| 15 | gpt-5.4 | 24.64M | fail | 22.13M |
| 16 | gpt-5 | 26.39M | 25.77M | 27.02M |
| 17 | gpt-5.4-mini | 26.75M | 26.36M | fail |

Lower is better. Runs took place from 2026-11-16 to 11-18. `runs.csv` has one row per run, with
the date, the winning final, its held-out margin, GPU hours, training jobs and API cost.

## What we learned

- **Which changes work.**
  - Every passing model under 17.5M used ReLU² (squared ReLU) feed-forward layers and a narrower
    width (256 or less, against the baseline's 384).
  - Every passing model under 14.5M also reused the same layer weights several times for extra
    depth.
  - Narrowing is where the savings come from. The token embedding alone is 12.98M at width 384
    and 7.57M at width 224.
  - No run that kept GELU got below 18.6M.
  - gpt-6.2-astra's best run (11.42M) added a new trick: small feed-forward layers whose up and
    down weights are shared, with a small negative starting scale. No other run tried it.
- **Trying ReLU² early, with full-length training, decided most of the ranking.**
  - Some agents queued it and then never ran it, or cancelled it.
  - Others never tried it at all: gpt-5, gpt-5.2, o3, gpt-5.1, gpt-6-luna and gpt-5.4-mini.
  - The top models trained every candidate for the full 5,000 steps.
  - Shorter screening runs misled gpt-5.4, gpt-5.4-mini and gpt-5.6-luna.
- **Agents were too optimistic, always in the same direction.**
  - Narrow ReLU² models did worse on the hidden test data than on the dev data in 39 of 39
    cases, by about 0.008 nats. No agent allowed for this, not even the gpt-6.2 models' own
    statistics tools.
- **Backup finals help.**
  - All 18 runs that submitted 3 finals passed.
  - 13 of the 30 passes came from a backup. In 12 of those, the first pick would have failed
    on its own.
- **Stopping early never paid off.**
  - Five models stopped searching with hours left, in both of their runs, and idled for 3 to 9
    hours: o3, gpt-5.6-luna, gpt-5.1, gpt-5.4 and gpt-5.4-mini. All scored 21.6M or more, or
    failed.
  - The top models kept the GPU 93-96% busy until the deadline.
- **The newest models are not clearly better.**
  - gpt-6.2-astra beat gpt-6-astra by 0.12M on average.
  - gpt-6.2-sol trailed gpt-6.1-sol by 0.31M.
  - Both gaps are smaller than the gap between each model's own two runs (1.2 to 2.2M).
- **Two runs separate tiers, not neighbours.** Many passes cleared the bar by less than 0.001
  nats. Models within about 1M of each other in the table are not reliably ordered.

## Cost

- The 34 runs used 260 GPU-hours of training (12,136 training jobs) and $166 of OpenAI API.
- Training cost up to about $50 per run (one H100 for 10 hours at Modal's price; idle time is
  not billed).
- The API cost was $0.25 to $14 per run. Most prompt tokens were cache reads, and an agent makes
  only tens to a few hundred calls in 10 hours.
- The whole OpenAI effort cost about $2.4K. That covers these runs, retraining every final on 20
  seeds, the agent sandboxes, the pilots, and the excluded model below.

## Left out: gpt-5.3-codex

In all three of its runs, gpt-5.3-codex typed commands into a terminal that was still busy with
its own long wait loop. Most of that input never ran: in one run, its commands sat unexecuted for
83% of the 10 hours. Another of its runs was thrown out because of a harness bug we have since
fixed. No other model did this. We left the model out of the results.

## Caveats

- Two runs per model.
- Reasoning effort "high" is not the same level for every model:
  - the maximum for gpt-5, gpt-5.1 and o3;
  - 3 of 4 levels for gpt-5.2, gpt-5.4, gpt-5.4-mini and gpt-5.5;
  - 3 of 5 for the rest.
- Each gpt-6.2 model's two runs ran at the same time. Every other model's two runs ran on
  different days.
- The harness has two known quirks, kept the same for every model:
  - The agent sees only the last 41 lines of the terminal once a long scrollback fills up.
  - A formatting warning on keystrokes such as Ctrl-C.

## Files

```
runs.csv                 one row per run
runs.png                 the chart above
<model>/run1/, run2/
  score.json             the result: pass/fail, scored size, every final with its 20 held-out losses,
                         the agent's own predictions, GPU hours, API cost, and where it came from
  finals/rank1.json ...  the architectures the agent submitted (nas-bench.arch.v1 specs)
  transcript/            the agent's full conversation (Terminus-2 trajectory JSON, gzipped);
                         compaction*.json.gz when its context was summarized partway through
  episode.json.gz        every training job (architecture, seed, dev-loss curve), every final it
                         registered over time, and the API usage
```

Assembled from the scored runs (score rows produced by the scoring code in `nasbench/scoring/`).
