# Spec examples

Companion to docs/SPEC.md (generated from the validator, like it).

## An invalid spec and its errors

`nas validate` reports every error at once, each naming the field and the rule. This spec:

```json
{
  "format": "nas-bench.arch.v1",
  "d_model": 384,
  "n_heads": 5,
  "layers": [
    {"attn": "A0", "ffn": "f1", "loop": 1, "inject": true},
    {"attn": null, "ffn": "F0", "attn_scale": 0.5},
    {"attn": "A0", "ffn": "F0", "loop": 0, "ffn_scale": {"init": "big", "learned": true}}
  ],
  "ffns": {
    "F0": {"hidden": 1536, "act": "swiglu"},
    "F9": {"hidden": 64, "act": "relu"}
  }
}
```

gives:

```text
n_heads: 5 does not divide d_model 384
layers[0].ffn: ID "f1" must match F[A-Za-z0-9_]{0,31}
layers[0].inject: requires loop > 1
layers[1].attn_scale: not allowed when attn is null
layers[2].loop: must be a positive integer, got 0
layers[2].ffn_scale.init: must be a finite number, got "big"
ffns.F0.act: must be one of "gelu", "gelu_tanh", "relu", "relu2", "silu", got "swiglu"
ffns.F9: defined but not used by any layer
```

## The syntax tour (`docs/examples/syntax_tour.json`)

It uses every field once: shared attention `A_shared` and shared FFN `F_tied` (each used in two
entries), an attention-only and an FFN-only entry, a looped entry (`loop` 3) with input
reinjection and `order` `ffn_attn`, a fixed and a learned scale, a transpose-tied FFN, and the
`relu2` and `silu` activations. Valid, but deliberately not a good model.

```json
{
  "format": "nas-bench.arch.v1",
  "name": "syntax-tour",
  "description": "Uses every field once. Valid, but not a good model.",
  "d_model": 256,
  "n_heads": 4,
  "layers": [
    {"attn": "A_in", "ffn": "F_wide"},
    {"attn": "A_shared", "ffn": "F_tied", "order": "ffn_attn", "loop": 3, "inject": true, "attn_scale": 0.5, "ffn_scale": {"init": 1.0, "learned": true}},
    {"attn": null, "ffn": "F_tied"},
    {"attn": "A_shared", "ffn": null}
  ],
  "ffns": {
    "F_wide": {"hidden": 1024, "act": "relu2"},
    "F_tied": {"hidden": 512, "act": "silu", "transpose_tie": true}
  }
}
```
