# D-PAL for DFlash

D-PAL trains a draft model (validated on DFlash) using teacher–draft agreement to weight positions in each proposal block. Choose the per-token loss under `training.loss.terms.token` and enable the position weights under `training.weighting`. Both settings work with the existing DFlash preset.

| D-PAL variant | Token loss configuration | Per-position loss |
|---|---|---|
| Rényi | `{kind: renyi_half}` | −2 log Σ√(pq) |
| KL | `{kind: kl}` | KL(p ∥ q) |
| LA | `{kind: neg_log_overlap}` | −log Σ min(p, q), evaluated in log space without the `1e-5` clamp used by `nla` |
| CE+TV | `{kind: ce_l1, options: {ce_weight: 0.1, l1_weight: 0.45}}` | 0.1 CE + 0.9 TV, where TV is half the L1 distance |
| KL+TV | `{kind: lk}` | λ KL(p ∥ q) + (1 − λ) TV(p, q) with detached λ = exp(−η · overlap) |

Here p is the frozen teacher distribution and q is the draft distribution. CE uses the recorded token. Every variant uses the same position weighting:

```yaml
training:
  loss:
    terms:
      token: {kind: renyi_half}
  weighting: {kind: dpal, alpha: 0.3}
```

The smoothing floor `alpha` (ρ in the paper) defaults to 0.3. Each valid slot contributes a factor ρ + (1 − ρ) Σ min(p, q). Its weight is the sum of cumulative prefix products ending at that slot or later. Masked slots are skipped. Weights are detached. Losses sum within an anchor, average over valid anchors within each sequence, then average over valid sequences across the optimizer window and data-parallel ranks.

## Teacher features

For offline training, use the same edited DFlash training YAML for [capture](/basic_usage/offline_capture) and training. If a cache contains only auxiliary features, capture again into a fresh directory and set `data.hidden_states_path` to that directory. Online training requests final teacher hidden states automatically.

## Scope and `nla` note

- **Supported protocols**: D-PAL is validated on DFlash. Protocols with draft vocabulary mapping (EAGLE3 / P-EAGLE) are refused because teacher renormalization over the draft vocabulary changes the overlap definition. Other chain protocols (DFlash2, Domino, DSpark, DSpine, DMTP) resolve `kind: dpal` but are not yet validated against the paper's assumptions.
- **`neg_log_overlap` vs `nla`**: `nla` clamps `Σ min(p, q)` from below at `1e-5`, so at large vocabularies with a peaked teacher and near-uniform draft it saturates at `−log(1e-5) ≈ 11.51` with zero gradient. Use `neg_log_overlap` for D-PAL[LA] to keep gradients live in log space.

[Wu et al., Beyond the Point Mass](https://arxiv.org/abs/2610.28355).

## End-to-end TV weighting (`e2e_tv`)

D-PAL's suffix weight retains a factor of the current slot's overlap `a_j`, which cancels the `1 / a_j` gradient factor of log-acceptance losses (`neg_log_overlap`, `kl`, `renyi_half`). When training with a linear teacher-overlap TV loss (whose gradient has no `1 / a_j` factor), select `weighting: {kind: e2e_tv}` instead:

```yaml
training:
  loss:
    terms:
      token: {kind: tv}
  weighting: {kind: e2e_tv}
```

`e2e_tv` is a chain position weighting rather than a standalone token loss, and computes the exact marginal accepted-length credit `P_excl[j] * (m_j + S[j])` (omitting `a_j`) while preserving chunked execution and fused TV kernels. Objective resolution enforces teacher-overlap TV-family token losses:

- **Exact `-E[L]` gradient (at `alpha: 0.0`)**: `tv`, or `lk_tv` with `options: {target: teacher}`.
- **Cold-start hybrids (approximate, adds KL/CE terms for bootstrapping)**: `lk`, `lk_lambda` with `options: {target: teacher}`, or `ce_l1`.
- Pure log-acceptance losses (`ce`, `kl`, `neg_log_overlap`, `renyi_half`, `lk_alpha`) and label-targeted `lk_tv` / `lk_lambda` are rejected with a prompt to use `dpal`/`dpace` or `options.target: teacher`.

Cold-start trade-off: `alpha: 0.0` gives the exact gradient of `-E[L]`, but any slot whose overlap rounds to `0` (especially early in BF16 training) zeroes downstream slot weights. For training from scratch, set `alpha > 0` (for example `alpha: 0.3`) and/or pair with a hybrid loss (`lk`, `ce_l1`), or fine-tune with `tv` + `e2e_tv (alpha: 0.0)` from a warmed-up checkpoint.

Note on logged loss values: because chain credit weights are detached, the reported `tv_loss` scalar is the weighted surrogate `sum_j sg[w_j] * TV_j` rather than `K - E[L]`. Its gradient is exact for linear TV, but training progress should be monitored through accepted-length metrics rather than the raw surrogate loss curve.
