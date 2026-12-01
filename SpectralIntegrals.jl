module SpectralIntegrals

export amplitude_at, direct_amplitude, closed_form_G, closed_form_pixel, box_lateral_factor
export interior_slab_at, ez_contact_term

import ..SpectralCachedResponses: CavityTransferCache1D, CavityTransferCache2D

using LinearAlgebra
using StaticArrays
using Base.Threads
using Bessels
using FINUFFT

# ─────────────────────────────────────────────────────────────────────────────
#  Constant and structures declaration
# ─────────────────────────────────────────────────────────────────────────────

const _MOMENTS = (ComplexF64[1, 0, 0], ComplexF64[0, 1, 0], ComplexF64[0, 0, 1])

# ─────────────────────────────────────────────────────────────────────────────
#  Helper functions
# ─────────────────────────────────────────────────────────────────────────────

"""
    _finite_or_zero(z) -> ComplexF64

Return zero(ComplexF64) if `z` is not finite.
"""
@inline _finite_or_zero(z::ComplexF64) = isfinite(z) ? z : zero(z)

"""
    _phase(kz, z) -> ComplexF64

Clamped `exp(i·kz·z)`: returns 0 outside the `|Re exponent| ≤ 700` window instead of `Inf`/denormals.
"""
function _phase(kz::ComplexF64, z::Float64)
    a = -imag(kz) * z
    b =  real(kz) * z
    if !isfinite(a) || !isfinite(b) || a > 700
        return 0.0 + 0.0im
    elseif a < -700
        return 0.0 + 0.0im
    else
        return exp(complex(a, b))
    end
end

"""
    _zpos(cache, zsrc_local::Real) -> Float64

Checks in cache if the source-layer == 1, if so adjust z convention. 
"""
@inline _zpos(cache, zsrc_local::Real) =
    cache.source_layer == 1 ? cache.d_src - Float64(zsrc_local) : Float64(zsrc_local)

#  For the voxel/box source ──────────────────────────
"""
    _boxphase(Q, l, Δz) -> ComplexF64
    
Returns sinc_phys(Q·Δz/2)·e^{iQl}, the z Fourier transform of the box source.
Averaged exponential `(1/Δz)∫_{-Δz/2}^{Δz/2} e^{iQ(l+u)} du`.
"""
function _boxphase(Q::ComplexF64, l::Float64, Δz::Float64)
    Δz == 0 && return _phase(Q, l)
    y = Q * Δz
    abs(y) < 1e-3 && return _phase(Q, l) * (1 - y^2 / 24 + y^4 / 1920)
    return (_phase(Q, l + Δz / 2) - _phase(Q, l - Δz / 2)) / (im * y)
end

sinc_phys(u::Float64) = sinc(u / π)

"""
    box_lateral_factor(kx, ky, Δx_box, Δy_box) = sinc_phys(kx·Δx_box/2)·sinc_phys(ky·Δy_box/2)

Returns sinc_phys(kx/y * Δx/y_box / 2), the lateral 2D Fourier transform of the 
box source. Normalised so `S(0,0) = 1`.
"""
box_lateral_factor(kx::Float64, ky::Float64, Δx_box::Real, Δy_box::Real) =
    sinc_phys(kx * Δx_box / 2) * sinc_phys(ky * Δy_box / 2)

"""
    _check_box_in_layer(zpos, Δz, d) -> Bool
    
Checks if the box voxels fits entirely inside the limit of a layer.
Returns `true` if correct, throws an erro otherwise. 
"""
function _check_box_in_layer(zpos::Float64, Δz::Float64, d::Float64)
    Δz >= 0 || error("Δz_box = $Δz must be ≥ 0")
    tol = sqrt(eps()) * max(d, 1.0)
    (zpos - Δz / 2 >= -tol && zpos + Δz / 2 <= d + tol) ||
        error("box [$(zpos - Δz/2), $(zpos + Δz/2)] (cavity frame) does not fit inside its layer [0, $d]")
end

#  For the modal excitation ──────────────────────────
"""
    _seed_phases(Qf, Qb, d, zpos, Δz) -> (Ψf, Ψb)
    
Moves the source's amplitude to the layer's edges and multiplies it
by the source's shape factor, if applicable. 
"""
@inline function _seed_phases(Qf, Qb, d::Float64, zpos::Float64, Δz::Float64)
    Δz == 0 && return (SVector(exp(im * Qf[1] * (d - zpos)), exp(im * Qf[2] * (d - zpos))),
                       SVector(exp(-im * Qb[1] * zpos), exp(-im * Qb[2] * zpos)))
    return (SVector(_boxphase(ComplexF64(Qf[1]), d - zpos, Δz), _boxphase(ComplexF64(Qf[2]), d - zpos, Δz)),
            SVector(_boxphase(ComplexF64(Qb[1]), -zpos, Δz), _boxphase(ComplexF64(Qb[2]), -zpos, Δz)))
end

"""
    _seed_mask(seeds::Symbol) -> (uf, ub)
    
Masks part of the source's input, useful to split scattered terms between
Toeplitz and Hankel portions. 
"""
@inline function _seed_mask(seeds::Symbol)
    seeds === :all && return (1.0, 1.0)
    seeds === :f && return (1.0, 0.0)
    seeds === :b && return (0.0, 1.0)
    error("amplitude_at: seeds must be :all, :f or :b (got :$seeds)")
end

#  For the split between scattered and direct field ──────────────────────────
"""
    function _direct_branch(ζ, Δz) -> (Bool, Bool)
    
Returns the direction of travel of the direct field for a given observation point
and source position pair. first item of the tuple is forward-going, second is
backward-going. 
"""
@inline function _direct_branch(ζ::Float64, Δz::Float64)
    Δz == 0 && return (ζ > 0, ζ < 0)
    ζ >= Δz / 2 && return (true, false)
    ζ <= -Δz / 2 && return (false, true)
    error("direct_amplitude: z_obs is inside the box's own z-slab (|ζ|=$(abs(ζ)) < Δz/2=$(Δz/2)) -- " *
          "that needs the interior-slab term (§5.3), not the exterior seed.")
end

"""
    _term_amplitudes(cache, obs_layer, zsrc_local, Δz_box, terms) -> (Af_r, Ab_r, with_direct)

Reflected amplitudes and whether to add the direct term, for one class of terms:

  - `:all` -- everything (default);
  - `:direct`-- the same-layer direct term only (incl. interior slab and local Ez);
  - `:scattered` -- everything but the direct term;
  - `:toeplitz` -- same layer.
  - `:hankel` -- same layer, the cross-branch reflected terms.
"""
function _term_amplitudes(cache, obs_layer::Int, zsrc_local::Real, Δz_box::Real, terms::Symbol)
    same = obs_layer == cache.source_layer
    if terms in (:toeplitz, :hankel, :direct) && !same
        error("closed_form_G: terms=:$terms needs obs_layer == source_layer ($(cache.source_layer)), got $obs_layer")
    end
    if terms === :all || terms === :scattered
        Af, Ab = amplitude_at(cache, obs_layer, zsrc_local; Δz_box=Δz_box)
        return Af, Ab, same && terms === :all
    elseif terms === :direct
        # no reflected part: zeros shaped like `amplitude_at`'s output (node dims of `valid`, mode, moment)
        z = zeros(ComplexF64, size(cache.valid)..., 2, 3)
        return z, copy(z), true
    elseif terms === :toeplitz || terms === :hankel
        Aff, Abf = amplitude_at(cache, obs_layer, zsrc_local; Δz_box=Δz_box, seeds=:f)
        Afb, Abb = amplitude_at(cache, obs_layer, zsrc_local; Δz_box=Δz_box, seeds=:b)
        return terms === :toeplitz ? (Aff, Abb, true) : (Afb, Abf, false)
    end
    error("closed_form_G: terms must be :all, :direct, :scattered, :toeplitz or :hankel (got :$terms)")
end

"""
    _phased_same_layer(cache, Af_r, Ab_r, zsrc_local, z_obs)

Same-layer amplitudes pre-multiplied by their observation phase at `z_obs`.
"""
function _phased_same_layer(cache::CavityTransferCache1D, Af_r::Array{ComplexF64,3}, Ab_r::Array{ComplexF64,3},
                            zsrc_local::Real, z_obs::Float64; Δz_box::Real=0.0)
    B = cache.basis[cache.source_layer]
    d = cache.d_obs[cache.source_layer]
    Afd, Abd = direct_amplitude(cache, zsrc_local, z_obs; Δz_box=Δz_box)
    Nk = size(Af_r, 1)
    @inbounds for q in 1:3, m in 1:2, k in 1:Nk
        Afd[k, m, q] += Af_r[k, m, q] * _phase(B.KZf[k, m], z_obs)
        Abd[k, m, q] += Ab_r[k, m, q] * _phase(B.KZb[k, m], z_obs - d)
    end
    return Afd, Abd
end

"""
    _unit_phases(Nk)

Returns an array of Nkx2 of ones, for same-layer observation.
"""
_unit_phases(Nk::Int) = ones(ComplexF64, Nk, 2)

"""
    _weighted_mcache(cache, obs_layer, Af, Ab)

Quadrature-weighted amplitudes + obs-layer basis, as one NamedTuple the pixel
kernel reads. Weight `wk = i·wt/(2π)`.
"""
function _weighted_mcache(cache::CavityTransferCache1D, obs_layer::Int, Af::Array{ComplexF64,3}, Ab::Array{ComplexF64,3})
    Nk = length(cache.kx_nodes)
    W  = [(1im * cache.wt_nodes[k]) / (2π) for k in 1:Nk]
    wA(A, q) = [_finite_or_zero(W[k] * A[k, m, q]) for k in 1:Nk, m in 1:2]
    B = cache.basis[obs_layer]
    return merge(B, (d=cache.d_obs[obs_layer],
                     Axf=wA(Af, 1), Axb=wA(Ab, 1), Ayf=wA(Af, 2), Ayb=wA(Ab, 2), Azf=wA(Af, 3), Azb=wA(Ab, 3)))
end

"""
    _build_bessel_row_cache_vol(kx_nodes, ρs)

`(J0,J1,J2)(kx·ρ)` for every node and every distinct radius `ρs[r]`. 
Shared by every z-row and moment.
"""
function _build_bessel_row_cache_vol(kx_nodes::Vector{Float64}, ρs::Vector{Float64})
    Nk, Nρ = length(kx_nodes), length(ρs)
    J0 = Matrix{Float64}(undef, Nk, Nρ)
    J1 = Matrix{Float64}(undef, Nk, Nρ)
    J2 = Matrix{Float64}(undef, Nk, Nρ)
    @threads for r in 1:Nρ
        ρ = ρs[r]
        @inbounds for k in 1:Nk
            kρ = kx_nodes[k] * ρ
            J0[k, r] = besselj0(kρ)
            J1[k, r] = besselj1(kρ)
            J2[k, r] = besselj(2, kρ)
        end
    end
    return J0, J1, J2
end

"""
    _obs_phases(cache, z_obs)

Observation-plane phases.
Depends on `(obs_layer, z')` only, built once per z-row.
"""
function _obs_phases(cache, z_obs::Float64)
    Nk = size(cache.KZf, 1)
    Φf = Matrix{ComplexF64}(undef, Nk, 2)
    Φb = Matrix{ComplexF64}(undef, Nk, 2)
    @inbounds for m in 1:2, k in 1:Nk
        Φf[k, m] = _phase(cache.KZf[k, m], z_obs)
        Φb[k, m] = _phase(cache.KZb[k, m], z_obs - cache.d)
    end
    return Φf, Φb
end

"""
    _node_kxky(cache::CavityTransferCache2D) -> (kx, ky)

Converts polar quadrature grid to cartesian kx ky nodes. 
"""
_node_kxky(cache::CavityTransferCache2D) =
    (vec([kρ * cos(φ) for kρ in cache.kρ_nodes, φ in cache.phi_nodes]),
     vec([kρ * sin(φ) for kρ in cache.kρ_nodes, φ in cache.phi_nodes]))

"""
    _nufft_nodes_2d(kρ_nodes, phi_nodes, px, py, Nx, Ny, midx, midy) -> (kx_flat, ky_flat, ramp)

Type-1 NUFFT nodes/ramp mapping the flattened `(kρ,φ)` nodes onto a uniform
pixel grid. `kx·px`, `ky·py` are folded into FINUFFT's `[-π,π)` domain with
`rem2pi`, and `ramp` aligns FINUFFT's `k=0`-centred output with the pixel
centring (`a_x = (1+fld(Nx,2)) − midx`) plus any constant offset `(x0,y0)`.
"""
function _nufft_nodes_2d(kρ_nodes::Vector{Float64}, phi_nodes::Vector{Float64},
                         px::Float64, py::Float64, Nx::Int, Ny::Int,
                         midx::Float64, midy::Float64; x0::Float64=0.0, y0::Float64=0.0)
    Nk, Np = length(kρ_nodes), length(phi_nodes)
    n = Nk * Np
    kx_flat = Vector{Float64}(undef, n)
    ky_flat = Vector{Float64}(undef, n)
    ramp    = Vector{ComplexF64}(undef, n)
    a_x = (1 + fld(Nx, 2)) - midx
    a_y = (1 + fld(Ny, 2)) - midy
    idx = 1
    for p in 1:Np, k in 1:Nk
        kρ = kρ_nodes[k]; φ = phi_nodes[p]
        kx = kρ * cos(φ); ky = kρ * sin(φ)
        kx_flat[idx] = rem2pi(kx * px, RoundNearest)
        ky_flat[idx] = rem2pi(ky * py, RoundNearest)
        ramp[idx]    = cis(kx * (a_x * px - x0) + ky * (a_y * py - y0))
        idx += 1
    end
    return kx_flat, ky_flat, ramp
end

"""
    _ramp(Q, a, Δz) -> ComplexF64

Returns expm1(iQ·a)/(iQ·Δz), the handling of the direct term inside the source
when it has a volume, i.e box source right now. Q depends on the side of the
source we sit on, forward- of backward-going. 
"""
@inline function _ramp(Q::ComplexF64, a::Float64, Δz::Float64)
    y = im * Q * a
    abs(Q) * a < 1e-12 && return complex(a / Δz)
    real(y) < -700 && return -1 / (im * Q * Δz)     # e^{iQa} underflows: (0 − 1)/(iQΔz)
    return expm1(y) / (im * Q * Δz)
end

"""
    ez_contact_term(cache, Δz_box) -> SVector{3,ComplexF64}

The local, non-modal, `Ez` per unit canonical moment `x̂,ŷ,ẑ` inside a box's own
slab. In the Berreman formalism `Ez` is algebraic and `Ez_local = −p_z/(ϵzz·Δz)`.
Added per node, times the same quadrature weight and `S(kt)` as everything else.
"""
ez_contact_term(cache::CavityTransferCache2D, Δz_box::Real) =
    SVector{3,ComplexF64}(0, 0, -1 / (cache.ϵ_src[3, 3] * Δz_box))

end

# ─────────────────────────────────────────────────────────────────────────────
#  Core functions
# ─────────────────────────────────────────────────────────────────────────────

#  Modal amplitudes (no solve) ──────────────────────────

"""
    amplitude_at(cache, obs_layer, zsrc_local; Δz_box=0.0) -> (Af, Ab)

Unweighted modal amplitudes, `Nkx2x3` each (node, mode, canonical moment
x̂/ŷ/ẑ), referenced like `ModalAmp`. Reflected part only when `obs_layer == source_layer`.

# Arguments
- `cache::CavityTransferCache1D`: see struct description.
- `obs_layer::Int`: observation layer id.
- `zsrc_local::Real`: depth `z` of the source in the layer.

# Returns
- `(Af, Ab)`: forward- and backward-going amplitudes for all nodes in the cache. 
"""
function amplitude_at(cache::CavityTransferCache1D, obs_layer::Int, zsrc_local::Real; Δz_box::Real=0.0,
                      seeds::Symbol=:all)
    haskey(cache.T, obs_layer) || error("amplitude_at: obs_layer=$obs_layer not in this cache's obs_layers $(cache.obs_layers)")
    zpos = _zpos(cache, zsrc_local)
    d    = cache.d_src
    Δz   = Float64(Δz_box)
    (-sqrt(eps()) <= zpos <= d + sqrt(eps())) || error("amplitude_at: zsrc_local=$zsrc_local outside [0,$d]")
    Δz > 0 && _check_box_in_layer(zpos, Δz, d)

    Tv = cache.T[obs_layer]
    Tok = cache.Tvalid[obs_layer]
    Nk = length(cache.kx_nodes)
    uf, ub = _seed_mask(seeds)
    Af = zeros(ComplexF64, Nk, 2, 3)
    Ab = zeros(ComplexF64, Nk, 2, 3)
    @inbounds for k in 1:Nk
        (cache.valid[k] && Tok[k]) || continue
        Qf, Qb = cache.Qf_src[k], cache.Qb_src[k]
        Ψf, Ψb = _seed_phases(Qf, Qb, d, zpos, Δz)
        for q in 1:3
            u = SVector(uf * cache.sf[k][1, q] * Ψf[1], uf * cache.sf[k][2, q] * Ψf[2],
                        ub * cache.sb[k][1, q] * Ψb[1], ub * cache.sb[k][2, q] * Ψb[2])
            v = Tv[k] * u
            Af[k, 1, q] = v[1]; Af[k, 2, q] = v[2]
            Ab[k, 1, q] = v[3]; Ab[k, 2, q] = v[4]
        end
    end
    return Af, Ab
end

function amplitude_at(cache::CavityTransferCache2D, obs_layer::Int, zsrc_local::Real; Δz_box::Real=0.0,
                      seeds::Symbol=:all)
    haskey(cache.T, obs_layer) || error("amplitude_at: obs_layer=$obs_layer not in this cache's obs_layers $(cache.obs_layers)")
    zpos = _zpos(cache, zsrc_local)
    d    = cache.d_src
    Δz   = Float64(Δz_box)
    (-sqrt(eps()) <= zpos <= d + sqrt(eps())) || error("amplitude_at: zsrc_local=$zsrc_local outside [0,$d]")
    Δz > 0 && _check_box_in_layer(zpos, Δz, d)
    Nk, Np = size(cache.valid)
    Af = zeros(ComplexF64, Nk, Np, 2, 3)
    Ab = zeros(ComplexF64, Nk, Np, 2, 3)
    Tv, Tok = cache.T[obs_layer], cache.Tvalid[obs_layer]
    uf, ub = _seed_mask(seeds)
    @threads for p in 1:Np
    @inbounds for k in 1:Nk
        (cache.valid[k, p] && Tok[k, p]) || continue
        Qf, Qb = cache.Qf_src[k, p], cache.Qb_src[k, p]
        Ψf, Ψb = _seed_phases(Qf, Qb, d, zpos, Δz)
        sfk, sbk, Tk = cache.sf[k, p], cache.sb[k, p], Tv[k, p]
        for q in 1:3
            v = Tk * SVector(uf * sfk[1, q] * Ψf[1], uf * sfk[2, q] * Ψf[2], ub * sbk[1, q] * Ψb[1], ub * sbk[2, q] * Ψb[2])
            Af[k, p, 1, q] = v[1]; Af[k, p, 2, q] = v[2]
            Ab[k, p, 1, q] = v[3]; Ab[k, p, 2, q] = v[4]
        end
    end
    end
    return Af, Ab
end

"""
    direct_amplitude(cache, zsrc_local, z_obs; Δz_box=0.0) -> (Af_dir, Ab_dir)

Propagated, unweighted, modal amplitudes of the direct terms of the source. 
`Nkx2x3` each (node, mode, canonical moment x̂/ŷ/ẑ), referenced like `ModalAmp`. 

# Arguments
- `cache::CavityTransferCache1D`: see struct description.
- `zsrc_local::Real`: depth `z'` of the source in the layer.
- `z_obs::Real`: depth `z of the observation plane.

# Returns
- `(Af, Ab)`: forward- and backward-going amplitudes of the direct field, 
for all nodes in the cache. 
"""

function direct_amplitude(cache::CavityTransferCache1D, zsrc_local::Real, z_obs::Real; Δz_box::Real=0.0)
    zpos = _zpos(cache, zsrc_local)
    zo   = Float64(z_obs)
    ζ    = zo - zpos
    Δz   = Float64(Δz_box)
    Nk   = length(cache.kx_nodes)
    Af = zeros(ComplexF64, Nk, 2, 3)
    Ab = zeros(ComplexF64, Nk, 2, 3)
    fwd, bwd = _direct_branch(ζ, Δz)
    (fwd || bwd) || return Af, Ab
    @inbounds for k in 1:Nk
        cache.valid[k] || continue
        if fwd
            Qf = cache.Qf_src[k]
            e = SVector(_boxphase(ComplexF64(Qf[1]), ζ, Δz), _boxphase(ComplexF64(Qf[2]), ζ, Δz))
            for q in 1:3, m in 1:2
                Af[k, m, q] = cache.sf[k][m, q] * e[m]
            end
        else
            Qb = cache.Qb_src[k]
            e = SVector(_boxphase(ComplexF64(Qb[1]), ζ, Δz), _boxphase(ComplexF64(Qb[2]), ζ, Δz))
            for q in 1:3, m in 1:2
                Ab[k, m, q] = cache.sb[k][m, q] * e[m]
            end
        end
    end
    return Af, Ab
end

function direct_amplitude(cache::CavityTransferCache2D, zsrc_local::Real, z_obs::Real; Δz_box::Real=0.0)
    zpos = _zpos(cache, zsrc_local)
    ζ = Float64(z_obs) - zpos
    Δz = Float64(Δz_box)
    Δz > 0 && abs(ζ) < Δz / 2 && return interior_slab_at(cache, zsrc_local, z_obs, Δz)
    Nk, Np = size(cache.valid)
    Af = zeros(ComplexF64, Nk, Np, 2, 3)
    Ab = zeros(ComplexF64, Nk, Np, 2, 3)
    fwd, bwd = _direct_branch(ζ, Δz)
    (fwd || bwd) || return Af, Ab
    A = fwd ? Af : Ab
    @threads for p in 1:Np
    @inbounds for k in 1:Nk
        cache.valid[k, p] || continue
        Q = fwd ? cache.Qf_src[k, p] : cache.Qb_src[k, p]
        s = fwd ? cache.sf[k, p] : cache.sb[k, p]
        for m in 1:2
            e = _boxphase(ComplexF64(Q[m]), ζ, Δz)
            for q in 1:3
                A[k, p, m, q] = s[m, q] * e
            end
        end
    end
    end
    return Af, Ab
end

"""
    interior_slab_at(cache, zsrc_local, z_obs, Δz_box) -> (Af_dir, Ab_dir)

Same-layer direct term for an observation plane inside a box's source own z-slab.

# Arguments
- `cache::CavityTransferCache2D`: see struct description.
- `zsrc_local::Real`: depth `z'` of the source in the layer.
- `z_obs::Real`: depth `z` of the observation plane.
- `Δz_box::Real`: box source extent. 

# Returns
- `(Af, Ab)`: forward- and backward-going amplitudes of the direct field, 
for all nodes in the cache. 
"""
function interior_slab_at(cache::CavityTransferCache2D, zsrc_local::Real, z_obs::Real, Δz_box::Real)
    zpos = _zpos(cache, zsrc_local)
    Δz = Float64(Δz_box)
    zo = Float64(z_obs)
    a, b = zo - (zpos - Δz / 2), (zpos + Δz / 2) - zo
    # a plane on a face can round to |ζ| < Δz/2 (the caller's branch test) with a or b = 0 (or −eps):
    # accept it, the ramp formula is continuous there (one ramp vanishes, the other is the exterior form)
    tol = 8eps(max(abs(zo), abs(zpos), Δz))
    (a >= -tol && b >= -tol) || error("interior_slab_at: z_obs=$zo is outside the slab around zpos=$zpos (Δz=$Δz)")
    a, b = clamp(a, 0.0, Δz), clamp(b, 0.0, Δz)
    Nk, Np = size(cache.valid)
    Af = zeros(ComplexF64, Nk, Np, 2, 3)
    Ab = zeros(ComplexF64, Nk, Np, 2, 3)
    @threads for p in 1:Np
    @inbounds for k in 1:Nk
        cache.valid[k, p] || continue
        Qf, Qb = cache.Qf_src[k, p], cache.Qb_src[k, p]
        for m in 1:2
            rf = _ramp(ComplexF64(Qf[m]), a, Δz)
            rb = _ramp(-ComplexF64(Qb[m]), b, Δz)      # (e^{−iQb·b} − 1)/(−iQb·Δz) = (1 − e^{−iQb·b})/(iQb·Δz)
            for q in 1:3
                Af[k, p, m, q] = cache.sf[k, p][m, q] * rf
                Ab[k, p, m, q] = cache.sb[k, p][m, q] * rb
            end
        end
    end
    end
    return Af, Ab
end

#  Integration ──────────────────────────

"""
    _integrate_pixel_1d(cache, ρ, x, Φf, Φb, kx_nodes, J0row, J1row,J2row,
                             px, py, pz) -> (val_x, val_y, val_z)

Point-source pixel integral along the local x-axis, with the
Jacobi-Anger reduction of the azimuthal integral `mc` holds
one obs layer.
"""
function _integrate_pixel_1d(mc, ρ::Float64, x::Float64,
                             Φf::AbstractMatrix{ComplexF64}, Φb::AbstractMatrix{ComplexF64},
                             kx_nodes::Vector{Float64},
                             J0row::AbstractVector{Float64}, J1row::AbstractVector{Float64},
                             J2row::AbstractVector{Float64},
                             px::ComplexF64, py::ComplexF64, pz::ComplexF64)
    val_x = 0.0 + 0.0im
    val_y = 0.0 + 0.0im
    val_z = 0.0 + 0.0im
    cosψ = ρ == 0.0 ? 0.0 : x / ρ

    @inbounds for k in eachindex(kx_nodes)
        kx = kx_nodes[k]
        J0 = J0row[k]; J1 = J1row[k]; J2 = J2row[k]
        (isfinite(J0) && isfinite(J1) && isfinite(J2)) || continue

        for m in 1:2
            exf = mc.Exf[k, m]; exb = mc.Exb[k, m]
            eyf = mc.Eyf[k, m]; eyb = mc.Eyb[k, m]
            ezf = mc.Ezf[k, m]; ezb = mc.Ezb[k, m]

            φf = Φf[k, m]
            φb = Φb[k, m]

            axf = mc.Axf[k, m]; ayf = mc.Ayf[k, m]; azf = mc.Azf[k, m]
            Af = px * axf + py * ayf
            Bf = px * ayf - py * axf
            Cf = pz * azf
            Ix_f = (1im/2) * ((J2 - J0) * Af * exf - (J0 + J2) * Bf * eyf) + J1 * cosψ * Cf * exf
            Iy_f = (1im/2) * ((J2 - J0) * Af * eyf + (J0 + J2) * Bf * exf) + J1 * cosψ * Cf * eyf
            Iz_f = J1 * cosψ * Af * ezf - 1im * J0 * Cf * ezf

            axb = mc.Axb[k, m]; ayb = mc.Ayb[k, m]; azb = mc.Azb[k, m]
            Ab = px * axb + py * ayb
            Bb = px * ayb - py * axb
            Cb = pz * azb
            Ix_b = (1im/2) * ((J2 - J0) * Ab * exb - (J0 + J2) * Bb * eyb) + J1 * cosψ * Cb * exb
            Iy_b = (1im/2) * ((J2 - J0) * Ab * eyb + (J0 + J2) * Bb * exb) + J1 * cosψ * Cb * eyb
            Iz_b = J1 * cosψ * Ab * ezb - 1im * J0 * Cb * ezb

            val_x += (Ix_f * φf + Ix_b * φb) * kx
            val_y += (Iy_f * φf + Iy_b * φb) * kx
            val_z += (Iz_f * φf + Iz_b * φb) * kx
        end
    end
    return val_x, val_y, val_z
end

"""
    _integrate_pixel_rotated_1d(mc, Δx, Δy, Φf, Φb, kx_nodes, J0row, J1row, J2row,
                                     px, py, pz) -> (val_x_rot, val_y_rot, val_z)

General in-plane offset `(Δx,Δy)` by rotating the moment into the frame where
the pixel lies on the local x-axis, evaluating `_integrate_pixel_1d`, and
rotating the in-plane field back.
"""
function _integrate_pixel_rotated_1d(mc, Δx::Float64, Δy::Float64,
                                     Φf::AbstractMatrix{ComplexF64}, Φb::AbstractMatrix{ComplexF64},
                                     kx_nodes::Vector{Float64},
                                     J0row::AbstractVector{Float64}, J1row::AbstractVector{Float64},
                                     J2row::AbstractVector{Float64},
                                     px::ComplexF64, py::ComplexF64, pz::ComplexF64)
    ρ = hypot(Δx, Δy)
    ρ == 0.0 && return _integrate_pixel_1d(mc, 0.0, 0.0, Φf, Φb, kx_nodes, J0row, J1row, J2row, px, py, pz)
    cψ = Δx / ρ
    sψ = Δy / ρ
    p_par  =  px * cψ + py * sψ
    p_perp = -px * sψ + py * cψ
    val_par, val_perp, val_z = _integrate_pixel_1d(mc, ρ, ρ, Φf, Φb, kx_nodes, J0row, J1row, J2row, p_par, p_perp, pz)
    return val_par * cψ - val_perp * sψ, val_par * sψ + val_perp * cψ, val_z
end

#  Materialization ──────────────────────────

"""
    _strengths_row!(S, cache, B, Af_r, Ab_r, Afd, Abd, W, z, d, ezl) -> S::Array{ComplexF64,3}

Equivalent to the computation of G in reciprocal space (kx, ky), for a single observation
plane at `z`. S contains everything except the lateral contribution, making that construction
a single multiplication S * lateral content.

# Arguments
- `S::Array{ComplexF64,3}(undef, Nk * Np, 3, 3)`: storage array. 
- `cache::CavityTransferCache2D`: see struct description.
- `B`: basis, reconstructed and stored in cache.
- `Af_r`: forward-going scattered amplitudes. 
- `Ab_r`: backward-going scattered amplitudes. 
- `Afd`: forward-going direct amplitudes. 
- `Abd`: backward-going direct amplitudes. 
- `W::Vector{ComplexF64}`: quadrature weights. 
- `z::Float64`: observation plane depth `z`. 
- `d::Float64`: observation layer thickness. 
- `ezl`: reconstructed Ez term. 

# Returns
- `S::Array{ComplexF64,3}`: array to be filled at every observation `z` plane. 
"""
function _strengths_row!(S::Array{ComplexF64,3}, cache::CavityTransferCache2D, B, Af_r, Ab_r, Afd, Abd,
                         W::Vector{ComplexF64}, z::Float64, d::Float64, ezl)
    Nk, Np = size(cache.valid)
    @threads for p in 1:Np
    @inbounds for k in 1:Nk
        n = k + (p - 1) * Nk
        w = W[n]
        s11 = s21 = s31 = s12 = s22 = s32 = s13 = s23 = s33 = zero(ComplexF64)
        for m in 1:2
            φf = _phase(B.KZf[k, p, m], z)
            φb = _phase(B.KZb[k, p, m], z - d)
            exf, eyf, ezf = B.Exf[k, p, m], B.Eyf[k, p, m], B.Ezf[k, p, m]
            exb, eyb, ezb = B.Exb[k, p, m], B.Eyb[k, p, m], B.Ezb[k, p, m]
            for q in 1:3
                ãf = Af_r[k, p, m, q] * φf
                ãb = Ab_r[k, p, m, q] * φb
                if Afd !== nothing
                    ãf += Afd[k, p, m, q]
                    ãb += Abd[k, p, m, q]
                end
                af = _finite_or_zero(w * ãf)
                ab = _finite_or_zero(w * ãb)
                vx = exf * af + exb * ab
                vy = eyf * af + eyb * ab
                vz = ezf * af + ezb * ab
                if q == 1
                    s11 += vx; s21 += vy; s31 += vz
                elseif q == 2
                    s12 += vx; s22 += vy; s32 += vz
                else
                    s13 += vx; s23 += vy; s33 += vz
                end
            end
        end
        if ezl !== nothing && cache.valid[k, p]
            s31 += w * ezl[1]; s32 += w * ezl[2]; s33 += w * ezl[3]
        end
        S[n, 1, 1] = s11; S[n, 2, 1] = s21; S[n, 3, 1] = s31
        S[n, 1, 2] = s12; S[n, 2, 2] = s22; S[n, 3, 2] = s32
        S[n, 1, 3] = s13; S[n, 2, 3] = s23; S[n, 3, 3] = s33
    end
    end
    return S
end

"""
    closed_form_G(cache, obs_layer, zsrc_local, z_obs, xs, ys) -> Array{ComplexF64,5}
            # (Nx, Ny, Nz, field component, moment)

The Green's tensor at lateral offsets `(xs[i], ys[j])` (offsets
from the source) and local observation depths `z_obs` in `obs_layer`, for a
source at local depth `zsrc_local` in `cache.source_layer`. Column `q` of the
trailing 3x3 is the field of a unit canonical moment `q ∈ {x̂,ŷ,ẑ}`.

# Arguments
- `cache::CavityTransferCache1D/2D`: see structs descriptions.
- `obs_layer::Int`: observation layer id.
- `zsrc_local::Real`: depth `z'` of the source in the layer.
- `z_obs::AbstractVector{<:Real}`: depth `z` of the observation plane.
- `xs::AbstractVector{<:Real}`: lateral offset in x.
- `ys::AbstractVector{<:Real}`: lateral offset in y. 

# Returns
- `Array{ComplexF64,5}(undef, Nx, Ny, Nz, 3, 3)`: Green tensor.
"""
function closed_form_G(cache::CavityTransferCache1D, obs_layer::Int, zsrc_local::Real,
                       z_obs::AbstractVector{<:Real}, xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real};
                       Δz_box::Real=0.0, terms::Symbol=:all)
    zo = collect(Float64, z_obs)
    xv = collect(Float64, xs); yv = collect(Float64, ys)
    Nx, Ny, Nz = length(xv), length(yv), length(zo)
    kx = cache.kx_nodes

    Af_r, Ab_r, same = _term_amplitudes(cache, obs_layer, zsrc_local, Δz_box, terms)
    mc_refl = same ? nothing : _weighted_mcache(cache, obs_layer, Af_r, Ab_r)

    # The pixel integral depends on the offset only through ρ and an in-plane rotation:
    # G(ρ,ψ) = Rot(ψ)·R(ρ)·Rot(ψ)ᵀ, with R the 3×3 response in the frame where the pixel
    # lies on the local x-axis (columns: unit moments along par, perp, z). R is computed
    # once per DISTINCT radius (square grids: ~8× fewer than pixels), then rotated per pixel.
    ρpix = [hypot(xv[i], yv[j]) for i in 1:Nx, j in 1:Ny]
    uρ = unique(ρpix)
    ridx = Dict(ρ => r for (r, ρ) in enumerate(uρ))
    rmap = [ridx[ρpix[i, j]] for i in 1:Nx, j in 1:Ny]
    Nρ = length(uρ)
    J0, J1, J2 = _build_bessel_row_cache_vol(kx, uρ)

    G = Array{ComplexF64,5}(undef, Nx, Ny, Nz, 3, 3)
    R = Array{ComplexF64,3}(undef, 3, 3, Nρ)
    for zi in 1:Nz
        mc, Φf, Φb = if same
            Ãf, Ãb = _phased_same_layer(cache, Af_r, Ab_r, zsrc_local, zo[zi]; Δz_box=Δz_box)
            (_weighted_mcache(cache, obs_layer, Ãf, Ãb), _unit_phases(length(kx)), _unit_phases(length(kx)))
        else
            (mc_refl, _obs_phases(mc_refl, zo[zi])...)
        end
        @threads for r in 1:Nρ
            ρ = uρ[r]
            J0r = @view J0[:, r]; J1r = @view J1[:, r]; J2r = @view J2[:, r]
            for (q, p) in enumerate(_MOMENTS)
                v = _integrate_pixel_1d(mc, ρ, ρ, Φf, Φb, kx, J0r, J1r, J2r, p[1], p[2], p[3])
                R[1, q, r] = v[1]; R[2, q, r] = v[2]; R[3, q, r] = v[3]
            end
        end
        @threads for j in 1:Ny
            @inbounds for i in 1:Nx
                ρ = ρpix[i, j]
                cψ, sψ = ρ == 0.0 ? (1.0, 0.0) : (xv[i] / ρ, yv[j] / ρ)
                Rot = SMatrix{3,3,Float64}(cψ, sψ, 0.0, -sψ, cψ, 0.0, 0.0, 0.0, 1.0)
                M = Rot * SMatrix{3,3,ComplexF64}(view(R, :, :, rmap[i, j])) * transpose(Rot)
                for q in 1:3, c in 1:3
                    G[i, j, zi, c, q] = M[c, q]
                end
            end
        end
    end
    return G
end

function closed_form_G(cache::CavityTransferCache2D, obs_layer::Int, zsrc_local::Real,
                       z_obs::AbstractVector{<:Real}, xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real};
                       box_lateral::Union{Nothing,Tuple{<:Real,<:Real}}=nothing, Δz_box::Real=0.0,
                       ez_local::Bool=true, lateral::Symbol=:direct, nufft_eps::Float64=1e-9,
                       terms::Symbol=:all)
    lateral in (:direct, :nufft) || error("closed_form_G: lateral must be :direct or :nufft")
    zo = collect(Float64, z_obs)
    xv = collect(Float64, xs); yv = collect(Float64, ys)
    Nx, Ny, Nz = length(xv), length(yv), length(zo)
    Nk, Np = size(cache.valid)
    kxn, kyn = _node_kxky(cache)

    W = vec([complex(kρ * wρ * wφ / (4π^2))
             for (kρ, wρ) in zip(cache.kρ_nodes, cache.kρ_weights), wφ in cache.phi_weights])
    if box_lateral !== nothing
        W .*= box_lateral_factor.(kxn, kyn, Float64(box_lateral[1]), Float64(box_lateral[2]))
    end

    Af_r, Ab_r, same = _term_amplitudes(cache, obs_layer, zsrc_local, Δz_box, terms)
    B = cache.basis[obs_layer]
    d = cache.d_obs[obs_layer]
    zpos = _zpos(cache, zsrc_local)
    ezl = ez_contact_term(cache, Δz_box)

    G = Array{ComplexF64,5}(undef, Nx, Ny, Nz, 3, 3)
    S = Array{ComplexF64,3}(undef, Nk * Np, 3, 3)
    row_strengths!(z) = begin
        Afd, Abd = same ? direct_amplitude(cache, zsrc_local, z; Δz_box=Δz_box) : (nothing, nothing)
        inside = same && ez_local && Δz_box > 0 && abs(z - zpos) < Δz_box / 2
        _strengths_row!(S, cache, B, Af_r, Ab_r, Afd, Abd, W, z, d, inside ? ezl : nothing)
    end

    if lateral === :direct
        Px = [cis(kxn[n] * xv[i]) for n in eachindex(kxn), i in 1:Nx]
        Py = [cis(kyn[n] * yv[j]) for n in eachindex(kyn), j in 1:Ny]
        PxT = transpose(Px)
        for zi in 1:Nz
            row_strengths!(zo[zi])
            @threads for cq in 1:9
                c, q = (cq - 1) % 3 + 1, (cq - 1) ÷ 3 + 1
                G[:, :, zi, c, q] .= PxT * (view(S, :, c, q) .* Py)
            end
        end
    else
        # One FINUFFT plan for every row: the nodes are z-independent, so they are
        # sorted/spread-prepared once (setpts) and each row is one 9-vector execute.
        # The z-independent ramp is folded into the node weights.
        cx, cy = 1 + fld(Nx, 2), 1 + fld(Ny, 2)
        pxp = Nx > 1 ? xv[2] - xv[1] : 1.0
        pyp = Ny > 1 ? yv[2] - yv[1] : 1.0
        kx_flat, ky_flat, ramp = _nufft_nodes_2d(cache.kρ_nodes, cache.phi_nodes, pxp, pyp, Nx, Ny,
                                                 Float64(cx), Float64(cy); x0=-xv[cx], y0=-yv[cy])
        W .*= ramp
        F = Array{ComplexF64,3}(undef, Nx, Ny, 9)
        plan = finufft_makeplan(1, [Nx, Ny], 1, 9, nufft_eps)
        try
            finufft_setpts!(plan, kx_flat, ky_flat)
            Sr = reshape(S, :, 9)
            for zi in 1:Nz
                row_strengths!(zo[zi])
                finufft_exec!(plan, Sr, F)
                for cq in 1:9
                    c, q = (cq - 1) % 3 + 1, (cq - 1) ÷ 3 + 1
                    G[:, :, zi, c, q] .= view(F, :, :, cq)
                end
            end
        finally
            finufft_destroy!(plan)
        end
    end
    return G
end

"""
    closed_form_pixel(cache, obs_layer, zsrc_local, z_obs, Δx, Δy, p) -> SVector{3,ComplexF64}

One-off field query at a single `(Δx, Δy, z_obs)` for moment `p`, no grid.
"""
function closed_form_pixel(cache::CavityTransferCache1D, obs_layer::Int, zsrc_local::Real,
                           z_obs::Real, Δx::Real, Δy::Real, p::AbstractVector)
    Af, Ab = amplitude_at(cache, obs_layer, zsrc_local)
    mc, Φf, Φb = if obs_layer == cache.source_layer
        Ãf, Ãb = _phased_same_layer(cache, Af, Ab, zsrc_local, Float64(z_obs))
        (_weighted_mcache(cache, obs_layer, Ãf, Ãb), _unit_phases(length(cache.kx_nodes)), _unit_phases(length(cache.kx_nodes)))
    else
        mc0 = _weighted_mcache(cache, obs_layer, Af, Ab)
        (mc0, _obs_phases(mc0, Float64(z_obs))...)
    end
    ρ = hypot(Float64(Δx), Float64(Δy))
    kx = cache.kx_nodes
    J0 = besselj0.(kx .* ρ); J1 = besselj1.(kx .* ρ); J2 = besselj.(2, kx .* ρ)
    pc = ComplexF64.(p)
    return SVector(_integrate_pixel_rotated_1d(mc, Float64(Δx), Float64(Δy), Φf, Φb, kx, J0, J1, J2, pc[1], pc[2], pc[3]))
end




