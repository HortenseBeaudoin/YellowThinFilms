include("ClosedForm.jl")
using LinearAlgebra, StaticArrays, Printf, Random

# ─────────────────────────────────────────────────────────────────────────────
# Gz_ClosedForm_Operator_Validation.jl -- the precomputed z-structured operator
# (mod_GreenOperator.jl):
#
#  [t] term split of closed_form_G: :toeplitz + :hankel = :all and
#      :direct + :scattered = :all (any medium); on isotropic/uniaxial source
#      layers :toeplitz depends on z'−zpos only and :hankel on z'+zpos only
#      (1D and 2D caches, source layers 1 -- flipped local z -- and 2);
#      the identities fail on a biaxial source layer (reported).
#  [o] apply_operator = direct per-dipole sum of closed_form_G at each dipole's
#      own offsets (lateral=:direct: no FFT, no padding, so this also checks the
#      zero-padded linear convolution -- formerly Assembly [a]) for
#      random moments on several source planes and lateral positions, every
#      observation layer: structured (iso point 1D, iso box 2D, iso source
#      layer in a biaxial stack), toeplitz_dense (biaxial source layer) and
#      structure=:dense; source layers 1 and 2. Point sources use observation
#      planes half a step off the source planes (a point source's own plane is
#      singular); boxes use the same planes (interior slab included).
#  [g] φ-dependent kρ grid (box_kρ_grid_grouped + build_layer_operator_grouped):
#      phi_groups partitions the φ grid (one group for an azimuthally symmetric
#      stack, mirror classes for a biaxial one); a shared kρ grid split into
#      groups reproduces the product operator exactly; the grouped adaptive grid
#      matches a tight shared-grid reference (biaxial box, source layer 2).
#      [o] and [g] run with skeleton=false: they test exactness.
#  [s] z skeletons (step 3): skeleton=true vs skeleton=false for random moments on
#      every plane, every observation layer, to the tolerance τ: iso box (source
#      layers 1 and 2), biaxial box (cross + :toeplitz_skeleton), iso point 1D;
#      a hyperbolic source layer keeps its own side whole (fallback); the grouped
#      build shares one skeleton across groups.
#  [m] build / apply time and memory, structured vs dense, on a larger case.
#  [1] one source plane: every block dense (= direct sum, non-uniform
#      observation depths allowed); dipole_moments snaps off-plane depths to
#      the nearest source plane (snap=false errors); observation_plane snaps.
# ─────────────────────────────────────────────────────────────────────────────

ω = 2π
include("Gz_ClosedForm_TestHelpers.jl")
lay(m, d) = FlatOpticalLayer(m, d)
m_vac = IsotropicMaterial(1.0 + 0.001im)
m_gl  = IsotropicMaterial(2.25 + 0.01im)
m_uni = UniaxialMaterial(2.0 + 0.01im, 3.5 + 0.01im)
m_bi  = BiaxialMaterial(2.25 + 0.01im, 4.6 + 0.08im, -1.0 + 0.3im)
passed = Dict{String,Bool}()
Random.seed!(1)

s = 1 / 16
grid = uniform_kxky_grid(L=0.5, Δx=s)
xs, ys = [0.0, 0.13, -0.31], [0.0, 0.2]
planes(d; shift=0.0) = collect(((1:round(Int, d / s)) .- 0.5 .+ shift) .* s)

stack_iso = [lay(m_vac, 1.0), lay(m_gl, 0.5), lay(m_vac, 1.0)]
stack_uni = [lay(m_vac, 1.0), lay(m_uni, 0.5), lay(m_gl, 0.4), lay(m_vac, 1.0)]
stack_bi  = [lay(m_vac, 1.0), lay(m_bi, 0.5), lay(m_vac, 1.0)]

c2d(st, src; Nφ=32, kmax=25.0) = (kρ_w = kρ_grid(st; kmax=kmax); φ_w = uniform_φ(Nφ);
                                   build_cavity_transfer_2d(st, ω, src, kρ_w..., φ_w...))
c1d(st, src) = (kx_w = point_kx_grid(st, ω, src; ρ_max=1.5, pz=s); build_cavity_transfer_1d(st, ω, src, kx_w[1], kx_w[2]))

# ── [t] term split ──
println("[t] closed_form_G term split")
worst_split = 0.0; worst_struct = 0.0
for (lbl, st, src, mk, kw) in (("iso 1D, layer 2", stack_iso, 2, c1d, (;)),
                               ("iso 1D, layer 1", stack_iso, 1, c1d, (;)),
                               ("uniaxial 2D, layer 2", stack_uni, 2, c2d, (;)),
                               ("iso box 2D, layer 1", stack_iso, 1, c2d, (box_lateral=(s, s), Δz_box=s)),
                               ("biaxial 2D, layer 2", stack_bi, 2, c2d, (;)))
    c = mk(st, src)
    kwd = c isa CavityTransferCache2D ? (; kw..., lateral=:direct) : kw
    G(t, z, zo) = closed_form_G(c, src, z, [zo], xs, ys; terms=t, kwd...)
    zpos(z) = src == 1 ? st[1].d - z : z                       # cavity frame
    zl(zp) = src == 1 ? st[1].d - zp : zp                       # back to local
    d = st[src].d
    a, b, δ = 0.3d, 0.62d, 0.09d                                  # cavity-frame source / observation depths
    e1 = relerr(G(:toeplitz, zl(a), b) .+ G(:hankel, zl(a), b), G(:all, zl(a), b))
    e2 = relerr(G(:direct, zl(a), b) .+ G(:scattered, zl(a), b), G(:all, zl(a), b))
    eT = relerr(G(:toeplitz, zl(a + δ), b + δ), G(:toeplitz, zl(a), b))
    eH = relerr(G(:hankel, zl(a + δ), b - δ), G(:hankel, zl(a), b))
    global worst_split = max(worst_split, e1, e2)
    lbl == "biaxial 2D, layer 2" || (global worst_struct = max(worst_struct, eT, eH))
    @printf("   %-22s T+H=all %.1e  direct+scattered=all %.1e | T(ζ) shift %.1e  H(σ) shift %.1e%s\n",
            lbl, e1, e2, eT, eH, lbl == "biaxial 2D, layer 2" ? "   (biaxial: not expected to hold)" : "")
end
passed["t"] = worst_split < 1e-13 && worst_struct < 1e-12

# ── [o] operator vs direct per-dipole sum ──
println("[o] apply_operator vs direct per-dipole closed_form_G sum")
function random_moments(op; nsrc=5)
    P = zeros(ComplexF64, op.grid.Nx, op.grid.Ny, length(op.z_src), 3)
    for _ in 1:nsrc
        P[rand(1:op.grid.Nx), rand(1:op.grid.Ny), rand(1:length(op.z_src)), :] .= randn(ComplexF64, 3)
    end
    # opposite corners: their largest offsets reach ±(N−1) pixels, wrapped without the 2× padding
    P[1, op.grid.Ny, 1, :] .= randn(ComplexF64, 3)
    P[op.grid.Nx, 1, end, :] .= randn(ComplexF64, 3)
    return P
end
function reference(op, cache, P, zobs; kw...)
    xg, yg = grid_offsets(op.grid)
    dips = [Dipole_constructor(Vector(P[i, j, k, :]), ω, xg[i], op.z_src[k], op.source_layer; y=yg[j])
            for i in axes(P, 1), j in axes(P, 2), k in axes(P, 3) if any(!iszero, P[i, j, k, :])]
    return direct_field(cache, op.grid, zobs, dips; kw...)
end
worst_o = 0.0
for (lbl, st, src, mk, kw, box, structure, expect) in (
        ("iso point 1D, layer 2",     stack_iso, 2, c1d, (;), false, :auto, :structured),
        ("iso point 1D, layer 1",     stack_iso, 1, c1d, (;), false, :auto, :structured),
        ("iso box 2D, layer 1",       stack_iso, 1, c2d, (box_lateral=(s, s), Δz_box=s, lateral=:nufft, nufft_eps=1e-12), true, :auto, :structured),
        ("vacuum box 2D in biaxial stack, layer 1", stack_bi, 1, c2d, (box_lateral=(s, s), Δz_box=s, lateral=:nufft, nufft_eps=1e-12), true, :auto, :structured),
        ("biaxial box 2D, layer 2",   stack_bi, 2, c2d, (box_lateral=(s, s), Δz_box=s, lateral=:nufft, nufft_eps=1e-12), true, :auto, :toeplitz_dense),
        ("iso point 1D, layer 2, dense", stack_iso, 2, c1d, (;), false, :dense, :dense))
    c = mk(st, src)
    zsrc = planes(st[src].d)
    zobs = Dict(o => planes(st[o].d; shift=(o == src && !box) ? 0.5 : 0.0)[1:end-(o == src && !box ? 1 : 0)] for o in 1:length(st))
    op = build_layer_operator(c, grid, zsrc, zobs; structure=structure, skeleton=false, kw...)
    kinds = Dict(b.obs_layer => b.kind for b in op.blocks)
    P = random_moments(op)
    E = apply_operator(op, P)
    R = reference(op, c, P, zobs; kw...)
    e = maximum(relerr(E[o], R[o]) for o in keys(zobs))
    global worst_o = max(worst_o, kinds[src] == expect ? e : Inf)
    @printf("   %-40s same-layer block %-15s vs direct sum %.2e\n", lbl, kinds[src], e)
end
passed["o"] = worst_o < 1e-9          # NUFFT (nufft_eps 1e-12) vs exact lateral sum, as the old Assembly [a]

# ── [g] φ-dependent kρ grid ──
println("[g] grouped (φ-dependent) kρ grid, biaxial box 2D, layer 2")
let st = stack_bi, src = 2, Nφ = 32, kw = (box_lateral=(s, s), Δz_box=s, lateral=:nufft, nufft_eps=1e-12)
    zsrc = planes(st[src].d); zobs = Dict(o => planes(min(st[o].d, 0.5)) for o in 1:length(st))
    part(gs) = sort(vcat(gs...)) == collect(1:Nφ)
    gi, gb, gb4 = phi_groups(stack_iso, Nφ), phi_groups(st, Nφ), phi_groups(st, Nφ; classes_per_group=4)
    ok_part = length(gi) == 1 && part(gi) && part(gb) && part(gb4) && length(gb) == Nφ ÷ 4 + 1
    @printf("   phi_groups: iso %d group, biaxial %d mirror classes (%d with 4 per group), partitions: %s\n",
            length(gi), length(gb), length(gb4), ok_part)
    P = randn(ComplexF64, grid.Nx, grid.Ny, length(zsrc), 3)
    err(A, B) = maximum(relerr(A[o], B[o]) for o in keys(B))
    # exact: a shared grid split into groups
    kρ, wρ = kρ_grid(st; kmax=25.0); φs, wφ = uniform_φ(Nφ)
    Eprod = apply_operator(build_layer_operator(build_cavity_transfer_2d(st, ω, src, kρ, wρ, φs, wφ), grid, zsrc, zobs; skeleton=false, kw...), P)
    Esplit = apply_operator(build_layer_operator_grouped(st, ω, src, [(kρ=kρ, wρ=wρ, φ=φs[i], wφ=wφ[i]) for i in gb4],
                                                         grid, zsrc, zobs; skeleton=false, kw...)[1], P)
    e_split = err(Esplit, Eprod)
    # adaptive: grouped grid vs a tight shared grid
    gkw = (box=(s, s, s), kρ_cap=400.0, ρ_far=0.5, maxevals=100_000)
    kρ, wρ, φs, wφ, _ = box_kρ_grid(st, ω, src; gkw..., N_phi=Nφ, rtol=1e-6)
    Eref = apply_operator(build_layer_operator(build_cavity_transfer_2d(st, ω, src, kρ, wρ, φs, wφ), grid, zsrc, zobs; skeleton=false, kw...), P)
    grp, info = box_kρ_grid_grouped(st, ω, src; gkw..., N_phi=Nφ, rtol=1e-4, classes_per_group=2)
    e_grp = err(apply_operator(build_layer_operator_grouped(st, ω, src, grp, grid, zsrc, zobs; skeleton=false, kw...)[1], P), Eref)
    @printf("   shared grid split into groups vs product: %.1e | grouped rtol 1e-4 (%d groups, %d nodes) vs shared rtol 1e-6 (%d nodes): %.1e\n",
            e_split, info.n_groups, info.n_nodes, length(kρ) * Nφ, e_grp)
    passed["g"] = ok_part && e_split < 1e-12 && e_grp < 1e-4
end

# ── [s] z skeletons ──
println("[s] z skeletons vs dense blocks (τ = 1e-6)")
let ss = 1 / 32, τ = 1e-6, gs = uniform_kxky_grid(L=0.25, Δx=1 / 32)
    m_hyp = BiaxialMaterial(2.25 + 0.1im, 4.6 + 0.1im, -3.2 + 0.1im)
    pl(d) = collect(((1:round(Int, d / ss)) .- 0.5) .* ss)
    kwb = (box_lateral=(ss, ss), Δz_box=ss, lateral=:nufft, nufft_eps=1e-12)
    st3(m) = [lay(m_vac, 0.75), lay(m, 0.5), lay(m_vac, 0.75)]
    c2(st, src) = build_cavity_transfer_2d(st, ω, src, kρ_grid(st; kmax=300.0, width=2.0)..., uniform_φ(16)...)
    worst = 0.0; ok_kinds = true
    for (lbl, st, src, mk, kw, box, want) in (
            ("iso box 2D, layer 2",      st3(m_gl),  2, c2,  kwb, true, Dict(1 => :skeleton, 2 => :structured, 3 => :skeleton)),
            ("iso box 2D, layer 1",      st3(m_gl),  1, c2,  kwb, true, Dict(1 => :structured, 2 => :skeleton, 3 => :skeleton)),
            ("biaxial box 2D, layer 2",  st3(m_bi),  2, c2,  kwb, true, Dict(1 => :skeleton, 3 => :skeleton)),
            ("hyperbolic box 2D, layer 2", st3(m_hyp), 2, c2, kwb, true, Dict(1 => :skeleton, 2 => :toeplitz_dense, 3 => :skeleton)),
            ("iso point 1D, layer 2",    st3(m_gl),  2, (st, src) -> build_cavity_transfer_1d(st, ω, src, point_kx_grid(st, ω, src; ρ_max=1.0, pz=ss)[1:2]...),
                                         (;), false, Dict(1 => :skeleton, 3 => :skeleton)))
        c = mk(st, src)
        zs = pl(st[src].d)
        zobs = Dict(o => pl(st[o].d)[box || o != src ? (1:end) : (1:end-1)] .+ (box || o != src ? 0.0 : ss / 2) for o in 1:3)
        op = build_layer_operator(c, gs, zs, zobs; skeleton_tol=τ, kw...)
        op0 = build_layer_operator(c, gs, zs, zobs; skeleton=false, kw...)
        P = randn(ComplexF64, gs.Nx, gs.Ny, length(zs), 3)
        E, E0 = apply_operator(op, P), apply_operator(op0, P)
        kinds = Dict(b.obs_layer => b.kind for b in op.blocks)
        e = maximum(relerr(E[o], E0[o]) for o in keys(zobs))
        k_ok = all(kinds[o] == k for (o, k) in want)
        # hyperbolic source layer: its own side cannot be compressed
        lbl == "hyperbolic box 2D, layer 2" && (k_ok &= all(b.Ps === nothing for b in op.blocks))
        worst = max(worst, e); ok_kinds &= k_ok
        @printf("   %-27s %s | skeleton vs dense %.1e%s\n", lbl,
                join([@sprintf("%d:%s %s", b.obs_layer, b.kind, b.kind in (:skeleton, :toeplitz_skeleton) ? "$(size(b.D, 5))×$(size(b.D, 6))" : "")
                      for b in op.blocks], "  "), e, k_ok ? "" : "   (unexpected block kinds)")
    end
    # grouped: one skeleton for every group, applied as the dense grouped build to τ
    st = st3(m_bi); src = 2; Nφ = 16
    zs = pl(0.5); zobs = Dict(o => pl(st[o].d) for o in 1:3)
    kρ, wρ = kρ_grid(st; kmax=300.0, width=2.0); φs, wφ = uniform_φ(Nφ)
    groups = [(kρ=kρ, wρ=wρ, φ=φs[i], wφ=wφ[i]) for i in phi_groups(st, Nφ; classes_per_group=2)]
    opg = build_layer_operator_grouped(st, ω, src, groups, gs, zs, zobs; skeleton_tol=τ, kwb...)[1]
    opg0 = build_layer_operator_grouped(st, ω, src, groups, gs, zs, zobs; skeleton=false, kwb...)[1]
    P = randn(ComplexF64, gs.Nx, gs.Ny, length(zs), 3)
    Eg, Eg0 = apply_operator(opg, P), apply_operator(opg0, P)
    eg = maximum(relerr(Eg[o], Eg0[o]) for o in keys(zobs))
    @printf("   grouped biaxial box, %d groups: %s | skeleton vs dense %.1e\n", length(groups),
            join(["$(b.obs_layer):$(b.kind)" for b in opg.blocks], "  "), eg)
    passed["s"] = ok_kinds && worst < τ && eg < τ && any(b.kind === :skeleton for b in opg.blocks)
end

# ── [m] cost: structured vs dense ──
println("[m] build / apply / memory, structured vs dense (iso box 2D, source layer 2 of vac 1.0 / glass 1.0 / vac 1.0, Δz = 1/32)")
stack_m = [lay(m_vac, 1.0), lay(m_gl, 1.0), lay(m_vac, 1.0)]
sm = 1 / 32
cm = c2d(stack_m, 2; Nφ=64, kmax=40.0)
gm = uniform_kxky_grid(L=0.5, Δx=sm)
zm = collect(((1:32) .- 0.5) .* sm)
kwm = (box_lateral=(sm, sm), Δz_box=sm, lateral=:nufft)
for structure in (:auto, :dense)
    tb = @elapsed op = build_layer_operator(cm, gm, zm, Dict(2 => zm); structure=structure, skeleton=false, kwm...)
    P = zeros(ComplexF64, gm.Nx, gm.Ny, 32, 3); P[5, 9, 3, :] .= 1; P[20, 11, 30, 3] = 1
    apply_operator(op, P)
    ta = @elapsed E = apply_operator(op, P)
    @printf("   %-6s build %6.2f s  apply %.3f s  (%d source × %d obs planes)\n", structure, tb, ta, 32, 32)
    operator_summary(op)
    structure === :auto ? (global Em = E) : @printf("   structured vs dense: %.1e\n", relerr(Em[2], E[2]))
end

# ── [1] one source plane ──
println("[1] one source plane: dense blocks, any observation depths, = direct sum; depth snapping")
let st = stack_iso, src = 2, c = c2d(stack_iso, 2), kw = (box_lateral=(s, s), Δz_box=s, lateral=:nufft, nufft_eps=1e-12)
    zsrc = planes(st[src].d)
    z0 = zsrc[3]
    zobs = Dict(1 => [0.05, 0.3, 0.92], 2 => planes(st[2].d), 3 => [0.4])     # non-uniform: allowed with one source plane
    op = build_layer_operator(c, grid, [z0], zobs; kw...)
    kinds_ok = all(b -> b.kind == :dense, op.blocks)
    xg, yg = grid_offsets(grid)
    dip(z) = Dipole_constructor([0.3, -0.2im, 1.0], ω, xg[5], z, src; y=yg[9])
    E = apply_operator(op, dipole_moments(op, [dip(z0)]))
    R = direct_field(c, grid, zobs, [dip(z0)]; kw...)
    e = maximum(relerr(E[o], R[o]) for o in keys(zobs))
    # source snapping: off-plane depth lands on the nearest plane (single plane: any depth; @warn), snap=false errors
    P0 = dipole_moments(op, [dip(z0)])
    snap1 = dipole_moments(op, [dip(z0 + 0.3s)]) == P0
    strict = try dipole_moments(op, [dip(z0 + 0.3s)]; snap=false); false catch; true end
    # several planes (only z_src / grid / layer are used): 0.4 step snaps to the nearest one (@info)
    opm = LayerGreenOperator(src, grid, zsrc, false, GreenOperator.ZBlock[], (;), Dict{Int,Float64}())
    Pm = dipole_moments(opm, [dip(zsrc[4] - 0.4s), dip(zsrc[4])])
    snapm = Pm[5, 9, 4, :] == 2 .* ComplexF64[0.3, -0.2im, 1.0] && count(!iszero, Pm) == 3
    # observation snapping
    k1, z1 = observation_plane(op, 1, 0.31)
    k2, z2 = observation_plane(op, 2, zobs[2][5])
    obs_ok = (k1, z1) == (2, 0.3) && (k2, z2) == (5, zobs[2][5])
    @printf("   blocks all dense: %s   vs direct sum: %.2e   source snap 1 plane / %d planes / strict: %s / %s / %s   observation snap: %s\n",
            kinds_ok, e, length(zsrc), snap1, snapm, strict, obs_ok)
    passed["1"] = kinds_ok && e < 1e-9 && snap1 && snapm && strict && obs_ok
end

println()
for k in sort(collect(keys(passed)))
    println("  [$k] ", passed[k] ? "PASS" : "FAIL")
end
