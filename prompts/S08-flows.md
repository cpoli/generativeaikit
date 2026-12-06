# S08: `flows` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `flows`.

**Allowed imports:** `neural`, `datasets` (2D).

**Notes:**
- Every flow exposes `forward`, `inverse` and `log_det`. Tests check the inverse round-trip and compare `log_det` against a brute-force Jacobian determinant in low dimensions.
- Neural ODE and FFJORD: fixed-step RK4 with the adjoint or direct backprop through the solver (say which). Hutchinson's estimator is unbiased; test that.
- Flow matching, rectified flow, stochastic interpolants and OT-CFM: compare straightness and the number of steps needed on 2D targets.
- Boltzmann generators: use a 2D double-well energy only; cross-link physicskit.
