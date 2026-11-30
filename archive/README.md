# archive/

Code kept for reference only. It is not loaded by `ClosedForm.jl` and does not run as is.

- `mod_ClosedFormAssembly.jl` (archived 2026-11-30): the per-source-depth FFT assembly
  (`closed_form_field`, `precompute_ghats!`, `apply_closed_form`, `apply_ghat`).
  `mod_GreenOperator.jl` covers all of it: a single-plane operator
  (`build_layer_operator(cache, grid, [z], z_obs)`) does the same work at the same cost,
  `dipole_moments` snaps depths to the planes, and several source layers are several
  operators summed. Its lateral helpers (`grid_offsets`, `padded_offsets`, `_padded_size`)
  moved to `CurrentSheets.jl`, the FFT plan cache (`_plan`) to `mod_GreenOperator.jl`.
- `Gz_ClosedForm_Assembly_Validation.jl`: its validation. Check [a] (padded FFT vs direct
  per-dipole sum, edge sources) now lives in Operator [o] (direct reference `direct_field`
  in `Gz_ClosedForm_TestHelpers.jl`, corner sources); [b] (precompute then apply) is what
  the operator does by construction.
