module SpectralQuadratureGrids

export point_kx_grid, point_kρ_grid_2d, chunked_2d, box_kρ_grid, box_kρ_grid_grouped, phi_groups, is_lossless

import ..LayeredMaterials: AbstractLayer, _is_azimuthally_symmetric_stack
import ..SpectralSingularities: kspace_features, branch_points, thinnest_finite_layer, decay_cutoff, tail_bound, box_tail_cutoff
import ..QuadratureRules: adaptive_kx_grid, kronrod_rule, build_kphi_grid, gl_rule, halve_panels,
                    fixed_kρ_rule, adaptive_seeds, choose_engine, _grade_for
import ..SpectralCachedResponses: build_cavity_transfer_1d, build_cavity_transfer_2d
import ..SpectralIntegrals: closed_form_G, closed_form_pixel
using Base.Threads
using LinearAlgebra: norm

# ─────────────────────────────────────────────────────────────────────────────
#  Helper functions
# ─────────────────────────────────────────────────────────────────────────────

"""
    is_lossless(stack) -> Bool

`true` when no ε (or μ) component of any layer has a nonzero imaginary part.
"""
is_lossless(stack::Vector{<:AbstractLayer}) =
    all(l -> _lossless(l.ϵ) && (!hasproperty(l, :μ) || _lossless(l.μ)), stack)
_lossless(m) = all(iszero(imag(m[i, j])) for i in 1:3, j in 1:3)

"""
    phi_groups(stack, N_phi; classes_per_group=1) -> Vector{Vector{Int}}

Partition of the uniform φ grid's indices `1:N_phi` into groups that can share a
kρ grid. 
Azimuthally symmetric stack: one group. 
Diagonal ε and μ in every layer: the mirror classes `{φ, −φ, π − φ, π + φ}`.
Else: one φ per group.
"""
function phi_groups(stack::Vector{<:AbstractLayer}, N_phi::Int; classes_per_group::Int=1)
    _is_azimuthally_symmetric_stack(stack) && return [collect(1:N_phi)]
    merge_classes(cl) = [sort(vcat(cl[r]...)) for r in Iterators.partition(eachindex(cl), classes_per_group)]
    diag = all(l -> _offdiag_zero(l.ϵ) && (!hasproperty(l, :μ) || _offdiag_zero(l.μ)), stack)
    diag || return merge_classes([[p] for p in 1:N_phi])
    seen = falses(N_phi)
    groups = Vector{Int}[]
    for p in 0:N_phi-1                    # φ_p = 2πp/N_phi; orbit under p → −p and (N even) p → N/2 − p
        seen[p + 1] && continue
        orbit = Set([p, mod(-p, N_phi)])
        if iseven(N_phi)
            for q in collect(orbit)
                push!(orbit, mod(N_phi ÷ 2 - q, N_phi))
            end
        end
        g = sort([q + 1 for q in orbit])
        seen[g] .= true
        push!(groups, g)
    end
    return merge_classes(groups)              # classes come out in increasing min φ, i.e. φ order on [0, π/2]
end

"""
    i_offdiag_zero(m) -> Bool

`false` when at least one off-diagonal component of ε (or μ) is non-zero.
"""
_offdiag_zero(m) = all(iszero(m[i, j]) for i in 1:3, j in 1:3 if i != j)

"""
    _point_probes(stack, source_layer, z_fracs, dist, ρ_max) -> probes

Builds the list of probes/test cases used to build the radial grid of point_kx_grid. 
One adaptive solve per probe is done until convergence, and the resulting grids are
later combined. 
Returns a `probes` Tuple containing `(obs, zo, z, ρ, p)`, the observation layer, the 
z observation, the z' source, the lateral distance ρ and the source moment p.
"""
function _point_probes(stack, source_layer::Int, z_fracs, dist::Float64, ρ_max::Float64)
    d = stack[source_layer].d
    ε = 1e-9 * max(d, 1.0)
    probes = Tuple{Int,Float64,Float64,Float64,Vector{ComplexF64}}[]
    for zf in z_fracs
        z = clamp(zf * d, ε, d - ε)
        zp = source_layer == 1 ? d - z : z
        pts = Tuple{Int,Float64}[]
        zp + dist <= d && push!(pts, (source_layer, zp + dist))
        zp - dist >= 0 && push!(pts, (source_layer, zp - dist))
        push!(pts, (source_layer, ε), (source_layer, d - ε))
        source_layer > 1 && push!(pts, (source_layer - 1, stack[source_layer - 1].d - dist))
        push!(pts, (source_layer + 1, min(dist, stack[source_layer + 1].d)))
        for (obs, zo) in pts, p in (ComplexF64[1, 0, 0], ComplexF64[0, 0, 1]), ρ in unique([0.0, ρ_max])
            push!(probes, (obs, zo, z, ρ, p))
        end
    end
    return probes
end

"""
    chunked_2d(f, stack, ω, source_layer, kρ, wρ, φ, wφ) -> acc

`f(cache)` evaluated on 2D caches built over consecutive chunks of the kρ rule 
(at most `max_nodes` kρ × φ nodes each) and summed.
Keeps the memory to one chunk's cache.
"""
function chunked_2d(f, stack, ω, source_layer, kρ, wρ, φ, wφ; obs_layers, max_nodes::Int=1_500_000)
    step = max(1, max_nodes ÷ max(1, length(φ)))
    acc = nothing
    for r in Iterators.partition(eachindex(kρ), step)
        c = build_cavity_transfer_2d(stack, ω, source_layer, kρ[r], wρ[r], φ, wφ; obs_layers=obs_layers)
        v = f(c)
        acc = acc === nothing ? v : acc .+ v
        c = nothing; GC.gc(false)
    end
    return acc
end

"""
    _check_depths(stack, s, z_fracs, hmin) -> Vector{Float64}

Verifies that the default probes positions z ∈ z_fracs are not too 
close to interfaces in the source layer `s`. Returns hmin otherwise. 
"""
function _check_depths(stack, s::Int, z_fracs, hmin::Float64)
    d = stack[s].d
    dist_iface(z) = s == 1 ? z : min(z, d - z)          # layer 1: local z = height above its bottom interface
    zs = [clamp(zf * d, 1e-9 * d, d - 1e-9 * d) for zf in z_fracs]
    ok = [z for z in zs if dist_iface(z) >= hmin]
    isempty(ok) && push!(ok, min(hmin, d))
    return ok
end

"""
    _probe_values_1d(stack, ω, s, obs_layers, probes, kx, wt) -> Vector{ComplexF64}

Builds a cache over a given quadrature grid, evaluates the integral of each probe
at a given observation points and returns results into a vector. 
"""
function _probe_values_1d(stack, ω, s, obs_layers, probes, kx, wt)
    c = build_cavity_transfer_1d(stack, ω, s, kx, wt; obs_layers=obs_layers)
    return [Vector{ComplexF64}(closed_form_pixel(c, obs, z, zo, ρ, 0.0, p)) for (obs, zo, z, ρ, p) in probes]
end

"""
    _rel_change(v, v2) -> (max rel_change, Vector{ComplexF64})

Where v2 is the reference, makes sure that near-zero field don't make
the relative error explode in the convergence estimate. 
"""
function _rel_change(v, v2)
    scale = maximum(norm, v2; init=0.0)
    rel = [norm(a - b) / max(norm(b), 1e-6 * scale) for (a, b) in zip(v, v2)]
    return (rel_change=maximum(rel; init=0.0), per_probe=rel)
end

# ─────────────────────────────────────────────────────────────────────────────
#  Core functions
# ─────────────────────────────────────────────────────────────────────────────

"""
    box_kρ_grid(stack, ω, source_layer) -> (kρ, wρ, φs, wφ, info)

Builds the integration grid for a default box source `box = (Δx_box, Δy_box, Δz_box)`. 
`phi = (φ_nodes, φ_weights)` replaces the uniform `N_phi` grid. Uses the adaptive engine by
default for now.

# Arguments
- `stack::Vector{<:AbstractLayer}`: vector of length N, with N the number of layers.
- `ω::Real`: frequency.
- `source_layer::Int`: source layer id.

# Returns
- `(kρ, wρ, φs, wφ, info)`: integration nodes in kρ and φ, along with their respective
weight and any other information regarding the nodes. 
"""
function box_kρ_grid(stack::Vector{<:AbstractLayer}, ω::Real, source_layer::Int;
                     box::NTuple{3,<:Real}, zbar=nothing, N_phi::Int=64, phi=nothing, lateral_dir::Real=0.0, ρ_far::Real=0.0,
                     rtol::Real=1e-4, atol::Real=0.0, kr_order::Int=7, maxevals::Int=10_000,
                     kρ_cap::Real=2000.0, target_decay::Real=25.0, include_interior::Bool=true,
                     on_stall::Symbol=:error, scan_poles::Bool=true, N_φ_scan::Int=32)
    on_stall in (:error, :warn) || error("box_kρ_grid: on_stall=$on_stall must be :error or :warn")
    N = length(stack)
    (1 <= source_layer < N) || error("box_kρ_grid: source_layer=$source_layer must be in 1:$(N-1)")
    Δx, Δy, Δz = Float64.(box)
    d = stack[source_layer].d
    Δz <= d || error("box_kρ_grid: Δz_box=$Δz does not fit in layer $source_layer (d=$d)")
    ωf = Float64(ω)
    is_lossless(stack) && @warn "box_kρ_grid: the stack is lossless (no Im ε or Im μ in any layer). The kρ quadrature " *
        "runs on the real axis, so guided-mode poles sit on the path and the finite bands will likely stall. " *
        "Add a small loss (Im ε ≈ 1e-6 on every layer converges for iso/uniaxial stacks)."
    φs, wφ = phi === nothing ? build_kphi_grid(N_phi) : (collect(Float64, phi[1]), collect(Float64, phi[2]))

    # representative box-centre depths (local, caller's frame), inside the layer
    zb = zbar === nothing ? unique([d / 2, Δz / 2 + 1e-3 * d, d - Δz / 2 - 1e-3 * d]) : collect(Float64, zbar)
    zb = [z for z in zb if Δz / 2 - 1e-12 <= z <= d - Δz / 2 + 1e-12]
    isempty(zb) && error("box_kρ_grid: no box-centre depth fits in the layer")
    zpos_of(z) = source_layer == 1 ? d - z : z
    cθ, sθ = cos(lateral_dir), sin(lateral_dir)

    # probes: (obs_layer, z_obs, Δx, Δy, h, tag); h = distance from the box's near face (Inf-free)
    probes = Tuple{Int,Float64,Float64,Float64,Float64,Tuple{Float64,String}}[]
    for z̄ in zb
        zp = zpos_of(z̄)
        if include_interior
            push!(probes, (source_layer, zp, 0.0, 0.0, 0.0, (z̄, "self voxel")))
            push!(probes, (source_layer, zp, Δx * cθ, Δy * sθ, 0.0, (z̄, "lateral neighbour")))
        end
        zp + Δz <= d && push!(probes, (source_layer, zp + Δz, 0.0, 0.0, Δz / 2, (z̄, "vertical neighbour +")))
        zp - Δz >= 0 && push!(probes, (source_layer, zp - Δz, 0.0, 0.0, Δz / 2, (z̄, "vertical neighbour −")))
        δ = 0.5 * min(Δz, thinnest_finite_layer(stack))
        if source_layer > 1
            dup = stack[source_layer - 1].d
            push!(probes, (source_layer - 1, source_layer - 1 == 1 ? dup - δ : dup - δ, 0.0, 0.0, zp - Δz / 2 + δ, (z̄, "layer above, near interface")))
        end
        push!(probes, (source_layer + 1, δ, 0.0, 0.0, (d - zp - Δz / 2) + δ, (z̄, "layer below, near interface")))
        if ρ_far > 0
            # just outside the slab, on a side that stays in the layer (a z_obs past the layer's
            # faces makes the integrand grow like e^{+kρ·overshoot})
            zf = zp + Δz / 2 + δ <= d ? zp + Δz / 2 + δ : zp - Δz / 2 - δ
            zf >= 0 && push!(probes, (source_layer, zf, ρ_far * cθ, ρ_far * sθ, δ, (z̄, "far lateral")))
            include_interior && push!(probes, (source_layer, zp, ρ_far * cθ, ρ_far * sθ, 0.0, (z̄, "far lateral, inside the slab")))
        end
    end
    obs_layers = sort(unique(p[1] for p in probes))

    # one-kρ-node cache per kρ, evaluated at every probe at once (threaded); only the probe values
    # are memoized (a 2D cache is ~0.5 MB at 256 φ without the rotation shortcut, and the
    # quadrature visits 10^4–10^5 kρ)
    function probe_val(c, p)
        obs, zo, px, py, _, (z̄, _) = p
        # closed_form_G takes the SOURCE depth in the caller's frame and z_obs in the obs layer's frame
        return vec(closed_form_G(c, obs, z̄, [zo], [px], [py]; box_lateral=(Δx, Δy), Δz_box=Δz))
    end
    memo = Dict{Float64,Vector{Vector{ComplexF64}}}()
    vals_at(kρ) = get!(memo, kρ) do
        c = build_cavity_transfer_2d(stack, ωf, source_layer, [kρ], [1.0], φs, wφ; obs_layers=obs_layers)
        v = Vector{Vector{ComplexF64}}(undef, length(probes))
        @threads for i in eachindex(probes)         # the cache is read-only in closed_form_G
            v[i] = probe_val(c, probes[i])
        end
        v
    end
    fs = Any[(kρ -> vals_at(kρ)[i]) for i in eachindex(probes)]

    hs = [p[5] for p in probes]
    h_min = max(minimum(h for h in hs if h > 0; init=Δz / 2), 1e-6 * thinnest_finite_layer(stack))
    kmax = maximum(branch_points(stack, ωf; φs=unique(mod.(φs, π))); init=ωf)
    # per probe, whichever cuts first: e^{−kρh} decay, or the box's algebraic envelope (alone at h = 0);
    # the probes share one grid, so it takes the largest
    Kbox = box_tail_cutoff(min(Δx, Δy, Δz), rtol)
    Kcut = tail_bound(maximum(h > 0 ? min(decay_cutoff(h; target_decay=target_decay), Kbox) : Kbox for h in hs),
                      kmax; kρ_cap=kρ_cap)
    ρ_probe = maximum(hypot(p[3], p[4]) for p in probes)
    feat = kspace_features(stack, ωf, source_layer; h_min=h_min, ρ_max=ρ_probe, dims=2, Kcut=Kcut,
                           φ_scan=(length(φs) <= N_φ_scan ? φs : nothing), N_φ_scan=N_φ_scan, scan=scan_poles)

    # grading capped at 2⁻³⁰: the general eigen path (biaxial, gyrotropic) fails within ~1e-14 of a light line
    kρ, wρ, info = adaptive_kx_grid(fs, adaptive_seeds(feat; rtol=rtol, grade=min(30, _grade_for(rtol))); kcut=Kcut, rtol=Float64(rtol), atol=Float64(atol),
                                    kr_order=kr_order, maxevals=maxevals, warn_stall=on_stall === :warn)
    info = merge(info, (probes=[(p[1], p[2], p[3], p[4], p[5], p[6][2], p[6][1]) for p in probes],
                        h_min=h_min, tail_bound=Kcut, n_kρ_solves=length(memo), features=feat))
    stalled = [i for i in eachindex(probes) if info.per_probe[i].stalled]
    if on_stall === :error && !isempty(stalled)
        list = join(["  layer $(probes[i][1]), z̄ = $(probes[i][6][1]), $(probes[i][6][2]) (error estimate " *
                     "$(round(info.per_probe[i].E; sigdigits=2)))" for i in stalled], "\n")
        error("box_kρ_grid: $(length(stalled))/$(length(probes)) probes' finite bands did not reach rtol=$rtol " *
              "within maxevals=$maxevals:\n$list\n" *
              (is_lossless(stack) ? "The stack is lossless: real-axis guided-mode poles cannot be integrated; add a small loss. " :
                                    "Likely near-real poles (low loss) or an under-resolved probe. ") *
              "Pass on_stall=:warn to get the unconverged grid anyway.")
    end
    return kρ, wρ, φs, wφ, info
end

"""
    box_kρ_grid_grouped(stack, ω, source_layer) -> (groups, info)

Build a φ-dependent kρ grid. The uniform φ grid is split into `phi_groups`
and `box_kρ_grid` is run on each group with its own φ nodes (`kwargs` as for
`box_kρ_grid`). 

# Arguments
- `stack::Vector{<:AbstractLayer}`: vector of length N, with N the number of layers.
- `ω::Real`: frequency.
- `source_layer::Int`: source layer id.

# Returns
- `(groups, info)`: where groups contains `(kρ, wρ, φs, wφ)` and info contains
`n_groups`, `n_nodes` (Σ kρ × φ), `nkρ` per group, `any_stalled` and `per_group` 
(each group's `box_kρ_grid` info).
"""
function box_kρ_grid_grouped(stack::Vector{<:AbstractLayer}, ω::Real, source_layer::Int; N_phi::Int=64,
                             classes_per_group::Int=1, kwargs...)
    φs, wφ = build_kphi_grid(N_phi)
    idxs = phi_groups(stack, N_phi; classes_per_group=classes_per_group)
    groups = Vector{NamedTuple{(:kρ, :wρ, :φ, :wφ),NTuple{4,Vector{Float64}}}}(undef, length(idxs))
    infos = Vector{Any}(undef, length(idxs))
    # groups in parallel: a small group's evaluations are too cheap to thread well inside
    try
        @threads for n in eachindex(idxs)
            idx = idxs[n]
            # lateral probes along the group's own φ (its mirror images then oscillate no faster)
            kρ, wρ, φg, wφg, info = box_kρ_grid(stack, ω, source_layer; kwargs..., phi=(φs[idx], wφ[idx]),
                                                lateral_dir=(length(idx) == N_phi ? 0.0 : φs[idx[1]]))
            groups[n] = (kρ=kρ, wρ=wρ, φ=φg, wφ=wφg)
            infos[n] = info
        end
    catch e                                  # a group's own error (e.g. a stall), not the task wrapper
        while e isa CompositeException || e isa TaskFailedException
            e = e isa CompositeException ? e.exceptions[1] : e.task.exception
        end
        throw(e)
    end
    info = (n_groups=length(groups), n_nodes=sum(length(g.kρ) * length(g.φ) for g in groups),
            nkρ=[length(g.kρ) for g in groups], any_stalled=any(i -> i.any_stalled, infos),
            per_group=infos)
    return groups, info
end

"""
    point_kx_grid(stack, ω, source_layer) -> (kx_nodes, wt_nodes, info)

Layer-level radial grid for a point source anywhere in `source_layer` of an
isotropic/uniaxial stack. Source-agnostic, built once per `(stack, ω, source_layer)` 
and reused for every depth, moment and lateral position. Default to fixed 
or adaptive rule depending on material, see (`QuadratureRules.choose_engine`). 

# Arguments
- `stack::Vector{<:AbstractLayer}`: vector of length N, with N the number of layers.
- `ω::Real`: frequency.
- `source_layer::Int`: source layer id.

# Returns
- `(kx, wt, info)`: the nodes kx and their weight, along with info containing
`engine`, `n_nodes`, `panels`, `any_stalled`, `tail_bound` (= `Kcut`),
`n_probes`, `features`, `check`, and with `:adaptive` the per-probe errors.
"""
function point_kx_grid(stack::Vector{<:AbstractLayer}, ω::Real, source_layer::Int;
                       ρ_max::Real=0.0, pz::Union{Nothing,Real}=nothing,
                       z_fracs::AbstractVector{<:Real}=[0.1, 0.3, 0.5, 0.7, 0.9], engine::Symbol=:auto,
                       rtol::Real=1e-6, atol::Real=0.0, kr_order::Int=7, maxevals::Int=10_000,
                       kρ_cap::Union{Nothing,Real}=nothing, kρ_cap_rel::Real=1e5, target_decay::Real=25.0, check::Bool=false,
                       scan_poles::Bool=true, rule=(;), h_min::Union{Nothing,Real}=nothing)
    N = length(stack)
    (1 <= source_layer < N) || error("point_kx_grid: source_layer=$source_layer must be in 1:$(N-1)")
    ωf = Float64(ω)
    pzf = pz === nothing ? thinnest_finite_layer(stack) / 20 : Float64(pz)
    dist = h_min === nothing ? pzf / 2 : Float64(h_min)
    obs_layers = sort(unique(filter(l -> 1 <= l <= N, [source_layer - 1, source_layer, source_layer + 1])))
    # an explicit h_min: probe only sources at least h_min from the layer's real interfaces
    zf_probe = h_min === nothing ? z_fracs : _check_depths(stack, source_layer, z_fracs, dist) ./ stack[source_layer].d
    probes = _point_probes(stack, source_layer, zf_probe, dist, Float64(ρ_max))

    feat = kspace_features(stack, ωf, source_layer; h_min=dist, ρ_max=ρ_max, dims=1,
                           target_decay=target_decay, kρ_cap=kρ_cap, kρ_cap_rel=kρ_cap_rel, scan=scan_poles)
    eng = choose_engine(stack, engine)
    if eng === :fixed
        kx, wt, panels = fixed_kρ_rule(feat; rtol=rtol, rule...)
        info = (engine=:fixed, n_nodes=length(kx), n_panels=length(panels), panels=panels, any_stalled=false)
        refined = () -> gl_rule(halve_panels(panels); order=get(rule, :order, 8), singular=feat.singular_lines)
    else
        memo = Dict{Float64,Any}()
        cache_at(kx) = get!(memo, kx) do
            build_cavity_transfer_1d(stack, ωf, source_layer, [kx], [1.0]; obs_layers=obs_layers)
        end
        fs = Any[(kx -> Vector(closed_form_pixel(cache_at(kx), obs, z, zo, ρ, 0.0, p))) for (obs, zo, z, ρ, p) in probes]
        kx, wt, ainfo = adaptive_kx_grid(fs, adaptive_seeds(feat; rtol=rtol); kcut=feat.Kcut, rtol=Float64(rtol), atol=Float64(atol),
                                         kr_order=kr_order, maxevals=maxevals)
        info = merge(ainfo, (engine=:adaptive, n_kx_solves=length(memo)))
        refined = () -> kronrod_rule(halve_panels(ainfo.panels); kr_order=kr_order)
    end
    chk = nothing
    if check
        v = _probe_values_1d(stack, ωf, source_layer, obs_layers, probes, kx, wt)
        v2 = _probe_values_1d(stack, ωf, source_layer, obs_layers, probes, refined()...)
        chk = _rel_change(v, v2)
    end
    info = merge(info, (n_probes=length(probes), tail_bound=feat.Kcut, z_fracs=collect(z_fracs), ρ_max=ρ_max,
                        features=feat, check=chk))
    return kx, wt, info
end

"""
    point_kρ_grid_2d(stack, ω, source_layer) -> (kρ_nodes, kρ_weights, phi_nodes, phi_weights, info)

`(kρ, φ)` tensor-product grid for a point source in `source_layer` of any stack
(biaxial, tilted, gyrotropic, etc.) kρ is on a fixed rule, with the integrand features as 
input, while φ is on a uniform trapezoid rule, without any grouping. 

# Arguments
- `stack::Vector{<:AbstractLayer}`: vector of length N, with N the number of layers.
- `ω::Real`: frequency.
- `source_layer::Int`: source layer id.

# Returns
- `(kρ, wρ, φs, wφ, info)`: the nodes kρ and φ and their weight, along with info containing
`engine`, `n_kρ`, `N_phi`, `n_nodes`, `n_panels`, `panels`, `tail_bound`,
`features` and `check`.
"""
function point_kρ_grid_2d(stack::Vector{<:AbstractLayer}, ω::Real, source_layer::Int;
                          ρ_max::Real, pz::Union{Nothing,Real}=nothing,
                          z_fracs::AbstractVector{<:Real}=[0.1, 0.5, 0.9], N_phi::Union{Nothing,Int}=nothing,
                          rtol::Real=1e-6, kρ_cap::Union{Nothing,Real}=nothing, kρ_cap_rel::Real=1e5, target_decay::Real=25.0,
                          c_φ::Real=2.5, N_φ_scan::Int=32, check::Bool=false, scan_poles::Bool=true, rule=(;),
                          h_min::Union{Nothing,Real}=nothing, terms::Symbol=:all, max_nodes::Int=1_500_000)
    N = length(stack)
    (1 <= source_layer < N) || error("point_kρ_grid_2d: source_layer=$source_layer must be in 1:$(N-1)")
    ωf = Float64(ω)
    pzf = pz === nothing ? thinnest_finite_layer(stack) / 20 : Float64(pz)
    dist = h_min === nothing ? pzf / 2 : Float64(h_min)
    feat = kspace_features(stack, ωf, source_layer; h_min=dist, ρ_max=ρ_max, dims=2, N_φ_scan=N_φ_scan,
                           target_decay=target_decay, kρ_cap=kρ_cap, kρ_cap_rel=kρ_cap_rel, scan=scan_poles, c_φ=c_φ, rtol=rtol)
    kρ, wρ, panels = fixed_kρ_rule(feat; rtol=rtol, rule...)
    Nφ = N_phi === nothing ? feat.N_φ : N_phi
    φs, wφ = build_kphi_grid(Nφ)

    chk = nothing
    if check
        d = stack[source_layer].d
        pts = Tuple{Int,Float64,Float64}[]                 # (obs, z_obs local, z_src local)
        for z in _check_depths(stack, source_layer, z_fracs, dist / 2)
            zp = source_layer == 1 ? d - z : z
            # z_obs in the obs layer's own frame, the source depth in the caller's (as in `_point_probes`)
            zp + dist <= d && push!(pts, (source_layer, zp + dist, z))
            zp - dist >= 0 && push!(pts, (source_layer, zp - dist, z))
            source_layer > 1 && push!(pts, (source_layer - 1, stack[source_layer - 1].d - dist, z))
            push!(pts, (source_layer + 1, min(dist, stack[source_layer + 1].d), z))
        end
        if terms === :scattered                            # the source plane itself
            for z in _check_depths(stack, source_layer, z_fracs, dist / 2)
                push!(pts, (source_layer, source_layer == 1 ? d - z : z, z))
            end
        end
        lat = ρ_max > 0 ? [(0.0, 0.0), (ρ_max, 0.0), (-ρ_max, 0.0), (0.0, ρ_max)] : [(0.0, 0.0)]
        obs_layers = sort(unique(p[1] for p in pts))
        f(c) = [vec(closed_form_G(c, o, z, [zo], [x], [y]; terms=(o == source_layer ? terms : :all)))
                for (o, zo, z) in pts for (x, y) in lat]
        φn, wn = build_kphi_grid(Nφ)
        run(kn, kw, φv) = chunked_2d(f, stack, ωf, source_layer, kn, kw, φv, wn; obs_layers=obs_layers, max_nodes=max_nodes)
        v = run(kρ, wρ, φn)
        k2, w2 = gl_rule(halve_panels(panels); order=get(rule, :order, 8), singular=feat.singular_lines)
        # 2N_φ trapezoid = mean of the N_φ rule and the same rule shifted by π/N_φ (one N_φ cache at a time)
        v2φ = 0.5 .* (v .+ run(kρ, wρ, φn .+ π / Nφ))
        chk = (kρ=_rel_change(v, run(k2, w2, φn)), φ=_rel_change(v, v2φ))
    end
    info = (engine=:fixed, n_kρ=length(kρ), N_phi=Nφ, n_nodes=length(kρ) * Nφ, n_panels=length(panels), panels=panels,
            tail_bound=feat.Kcut, features=feat, check=chk)
    return kρ, wρ, φs, wφ, info
end

end
