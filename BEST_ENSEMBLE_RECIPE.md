# Best Ensemble Recipe (Val)

This note records the best validation ensemble configuration found so far,
without any machine-specific paths.

## Best result

- Ensemble name: `baseline_cnn_ens_greedy_h100`
- Type: greedy-selected mean ensemble
- Candidate pool size: 18
- Final members: 6
- Final validation score: `0.24687120579996658`
- Previous strong baseline (`baseline_cnn_ens4_all_h100`): `0.2371180051454192`
- Gain over 4-seed ensemble: about `+0.0098`

Validation metrics of the best 6-member ensemble:

- `mae_era5_region1`: `0.07058576361290701`
- `mae_era5_region2`: `0.11848259164469878`
- `crps_aimip_region1`: `0.12265729833436055`
- `crps_aimip_region2`: `0.14755372855130267`
- `score`: `0.24687120579996658`

## Greedy selection path

Members selected in order:

1. `cnn_wide_seed1_h100` (hidden_dim=192, n_blocks=6, seed=1)
2. `cnn_wide_seed42_h100` (hidden_dim=192, n_blocks=6, seed=42)
3. `baseline_cnn_long_seed11_h100` (hidden_dim=128, n_blocks=4, seed=11)
4. `baseline_cnn_long_seed2024_h100` (hidden_dim=128, n_blocks=4, seed=2024)
5. `cnn_mid_seed0_h100` (hidden_dim=160, n_blocks=5, seed=0)
6. `cnn_wide_seed7_h100` (hidden_dim=192, n_blocks=6, seed=7)

Ensemble score progression:

- Start: `0.23517602157123704`
- + member 2: `0.2429427672629088`
- + member 3: `0.24534645478923417`
- + member 4: `0.24635446183795667`
- + member 5: `0.24682728578469268`
- + member 6: `0.24687120579996658`

The final recipe mixes architectures and seeds:

- 3 wide (`hidden_dim=192`)
- 2 baseline (`hidden_dim=128`)
- 1 mid (`hidden_dim=160`)
- 5 distinct seeds (`1, 42, 11, 2024, 0, 7`)

## Shared training hyperparameters for member runs

Most selected member runs use the same training setup:

- `n_epochs=80`
- `learning_rate=7e-4`
- `weight_decay=0.0`
- `best_threshold=0.99`
- `batch_size=64`

Only architecture width/depth and random seed vary across runs.

## Repro notes

- Keep this file as the "team-facing" summary of the best ensemble recipe.
- Do not store personal absolute paths in scripts or docs.
- Treat validation score as model-selection signal; final leaderboard score still
  depends on hidden test targets after submission.
