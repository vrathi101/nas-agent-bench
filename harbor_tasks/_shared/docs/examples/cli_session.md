# `nas`: an example session

**Illustrative only: none of the numbers below are your task's.** This short session shows the
format of each command's output (docs/CLI.md has the commands). Every result is a placeholder:
dev losses and means (`<dev>`, `<mean>`, `<sd>`), differences to the references (`<d_ref>`,
`<d_refmean>`, `<delta>`), steps (`<step>`), run counts (`<n>`), GPU, wall and estimated job
times (`<s>`, `<M>m<SS>s`), and times, time left and slot counts (`<HH:MM>`, `<H>h<MM>m`,
`<N>`). TASK.md states your task's reference numbers, `nas baseline` lists its real runs, and
`nas info` and the footer give your episode's state. The parameter counts and FLOPs that `nas
validate` prints for `syntax_tour.json` are that file's. `my_spec.json` stands for a spec file
of your own. The footer lines are on stderr. The baseline on seeds 0-3 is not trained again: it
returns the free reference runs.

```
$ nas info
episode   ep-bb2293581449  (task minparams)
time      now <HH:MM>Z, started <HH:MM>Z, deadline <HH:MM>Z, <H>h<MM>m left
slots     <N> (0 busy, <N> idle), 0 queued
jobs      0 done, 0 failed, GPU used 0.0h
final     none registered (the final must have params < 27,144,960)
seeds     0-999, max steps 5000
storage   checkpoints 0.00 GB of 20.00 GB (0 jobs saved), metrics files 0.0 MB
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 0 (0 failed) | GPU 0.0h | final: none]

$ nas validate syntax_tour.json
syntax_tour.json: OK  spec 0d9a35aa  9,832,961 params
  params: tok_emb 8,388,608 + pos_emb 262,144 + attn 524,288 + ffn 655,360 + layernorm 2,560 + scalars 1
  6 layer applications, FLOPs/token 27.8M (0.42x baseline), est. job time <M>m<SS>s
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z)]

$ nas submit syntax_tour.json --seeds 0-1 --stop-at 1000 --tag tour --note 'syntax check'
submitted 1 spec(s) x 2 seed(s): 2 new jobs, 0 already existed
job         status  spec      seed  stop  file
j-756a7c97  queued  0d9a35aa     0  1000  syntax_tour.json
j-75baff11  queued  0d9a35aa     1  1000  syntax_tour.json
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 2 queued | done 0 (0 failed) | GPU 0.0h | final: none]

$ nas submit baseline.json --seeds 0-3
submitted 1 spec(s) x 4 seed(s): 0 new jobs, 4 already existed
job                        status  spec      seed  stop  file
ref-minparams-baseline-s0  done    70ea22d4     0  5000  baseline.json  existing job
ref-minparams-baseline-s1  done    70ea22d4     1  5000  baseline.json  existing job
ref-minparams-baseline-s2  done    70ea22d4     2  5000  baseline.json  existing job
ref-minparams-baseline-s3  done    70ea22d4     3  5000  baseline.json  existing job
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 2/<N> busy, 0 queued | done 0 (0 failed) | GPU 0.0h | final: none]

$ nas wait --all
2 finished:
job         status  spec         params  seed  stop  step  best_dev    d_ref    d_refmean  gpu  tag
j-756a7c97  done    0d9a35aa  9,832,961     0  1000  1000     <dev>  <d_ref>  <d_refmean>  <s>  tour
j-75baff11  done    0d9a35aa  9,832,961     1  1000  1000     <dev>  <d_ref>  <d_refmean>  <s>  tour
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 2 (0 failed) | GPU 0.0h | final: none]

$ nas baseline
baseline: spec 70ea22d4, 27,144,960 params, <n> runs, best dev mean <mean>, sd <sd>
  seed  job                         best_dev  best_step
     0  ref-minparams-baseline-s0      <dev>     <step>
     1  ref-minparams-baseline-s1      <dev>     <step>
     2  ref-minparams-baseline-s2      <dev>     <step>
     3  ref-minparams-baseline-s3      <dev>     <step>
  ...  (the other reference seeds)
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 2 (0 failed) | GPU 0.0h | final: none]

$ nas specs
spec         params  flops  runs  full  mean_dev  mean_d_ref  paired  d_refmean  name
0d9a35aa  9,832,961  0.42x     2     0         -           -       0          -  syntax-tour
mean_d_ref: paired, vs the baseline run on the same seed; d_refmean: mean_dev - mean best dev of all <n> baseline runs (<mean>)
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 2 (0 failed) | GPU 0.0h | final: none]

$ nas final my_spec.json --predicted-delta <X> --pass-prob <P> --note placeholder
final spec registered: <P> params, spec <hash>, registered <HH:MM> UTC, 0 completed 5,000-step runs in your ledger
warning: 0 completed 5,000-step runs of this spec in this episode
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 2 (0 failed) | GPU 0.0h | final: <P> params spec <hash>, 0 runs]
```

And one job in detail, next to the baseline run on the same seed and the mean of all baseline
runs; for a `--stop-at` job, the deltas in the header compare with the references' best dev up to
the same step.

```
$ nas show j-756a7c97
job j-756a7c97  done  spec 0d9a35aa (syntax-tour)  9,832,961 params  seed 0  stop_at 1000
steps 1000, best dev <dev> at step <step>, final dev <dev>, GPU <s>, queue wait <s>
tag: tour
note: syntax check
reference ref-minparams-baseline-s0 (baseline, seed 0): best dev <dev> at step <step>; delta <delta> (same seed)
reference mean (<n> baseline runs): mean best dev <mean> up to step 1000; delta <delta> (vs the mean)
step  dev_ce  ref_dev    delta  ref_mean   d_mean  train_diag  train_loss  elapsed
   0   <dev>    <dev>  <delta>    <mean>  <delta>       <dev>       <dev>      <s>
 250   <dev>    <dev>  <delta>    <mean>  <delta>       <dev>       <dev>      <s>
 500   <dev>    <dev>  <delta>    <mean>  <delta>       <dev>       <dev>      <s>
 750   <dev>    <dev>  <delta>    <mean>  <delta>       <dev>       <dev>      <s>
1000   <dev>    <dev>  <delta>    <mean>  <delta>       <dev>       <dev>      <s>
[nas <HH:MM>Z | <H>h<MM>m left (deadline <HH:MM>Z) | slots 0/<N> busy, 0 queued | done 2 (0 failed) | GPU 0.0h | final: <P> params spec <hash>, 0 runs]
```
