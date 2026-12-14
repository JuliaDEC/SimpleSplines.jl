
@doc raw"""
    quadrature_order(p)

The number of Gauß-Legendre points per cell that integrates degree ``3p-1`` exactly,
``n_q = \max(1, \lceil 3p/2 \rceil)``.

An `nq`-point Gauß-Legendre rule is exact to degree ``2 n_q - 1``, so for ``p \ge 1`` this
is the smallest `nq` with ``2 n_q - 1 \ge 3p - 1``. For ``p = 0`` it returns `1` so
piecewise-constant bases (such as degree-0 [`MSplineBasis`](@ref)) assemble cleanly. Degree
``3p-1`` is what the *consistency* of a Galerkin discretisation of a quadratic nonlinearity
needs — an identity such as ``\int 6 u_h u_{h,x} \phi_i = -3 \int u_h^2 \phi_i'`` pairs
three basis functions and one derivative. Exact Gauß-Legendre assembly of the mass matrix
alone requires degree ``2p``, which uses ``p + 1`` points per cell.

What this rule is *not* needed for is antisymmetry. A bracket assembled in explicitly
skew-symmetrised form is antisymmetric to the last bit at any `nq` and on any mesh; it is
accuracy, not structure, that the quadrature buys.

```jldoctest
julia> quadrature_order.(0:4)
5-element Vector{Int64}:
 1
 2
 3
 5
 6
```
"""
quadrature_order(p::Integer) = max(1, cld(3p, 2))

"""
    local_indices(b::AbstractBSplineBasis, cell)

The indices of the basis functions that are nonzero on `cell`, as an iterable of `Int`.

`cell:(cell+p)` for a clamped [`BSplineBasis`](@ref); the same block wrapped onto `1:N` for a
[`PeriodicBSplineBasis`](@ref); and the precomputed column range for a
[`RecombinedBSplineBasis`](@ref), which may be wider than `p+1` near an end.

The indices are distinct, which is what lets an assembly push one entry per pair without
having to worry about a duplicate being summed into place.
"""
function local_indices(b::BSplineBasis, cell::Integer)
    cell:(cell + degree(b))
end

function local_indices(b::PeriodicBSplineBasis, cell::Integer)
    p = degree(b)
    (basis_index(b, cell - p + t - 1) for t in 1:(p + 1))
end

function local_indices(b::RecombinedBSplineBasis, cell::Integer)
    b.firstcol[cell]:b.lastcol[cell]
end

local_indices(b::MSplineBasis, cell::Integer) = local_indices(parent(b), cell)

# `table[t, r, d+1]` is the d-th derivative of the t-th function of `local_indices` at the
# r-th Gauß-Legendre node of a cell, where it is the same on every cell, and `nothing` is
# returned where it is not. For a periodic basis on a uniform mesh these are the values of the
# same basis on p+1 unit cells, scaled by h^-d; an M-spline there is its B-spline over h.
_cell_table(::AbstractBSplineBasis, ξ, dmax) = nothing
function _cell_table(b::MSplineBasis{T, <:PeriodicBSplineBasis{T, <:UniformMesh}}, ξ,
        dmax) where {T}
    return _cell_table(parent(b), ξ, dmax) .* inv(meshwidth(b))
end
function _cell_table(b::PeriodicBSplineBasis{T, <:UniformMesh}, ξ, dmax) where {T}
    p = degree(b)
    unit = PeriodicBSplineBasis(UniformMesh{T}(p + 1, zero(T) .. T(p + 1)), p)
    h⁻¹ = inv(meshwidth(b))
    table = Array{T}(undef, p + 1, length(ξ), dmax + 1)
    for (t, i) in enumerate(local_indices(unit, 1)), r in eachindex(ξ), d in 0:dmax
        table[t, r, d + 1] = evaluate(unit, i, ξ[r], d) * h⁻¹^d
    end
    return table
end

# `Φ[d+1][i, q]`, the d-th derivative of the i-th basis function at the q-th node, as a sparse
# matrix per order that stores only the functions supported where it is evaluated. That is
# the difference between an O(N p² n_q) assembly and an O(N² n n_q) one: a dense table makes
# every contraction Φ diag(f w) Φᵀ cost N² times the number of nodes.
#
# At the nodes themselves: `evaluate_all!` gives the block of functions that do not vanish at
# a node by de Boor's scheme, in O(p²), where `evaluate` takes O(2^p) per function. The block
# is that of the cell `findcell` gives, so a node that rounds onto a breakpoint takes the
# block of the neighbouring cell, and the values are those that `evaluate` gives there.
function _basis_values(basis::AbstractBSplineBasis{T}, x::Vector{T}, dmax) where {T}
    w = local_width(basis)
    v = Vector{T}(undef, w)
    Is = Vector{Int}(undef, w * length(x))
    Js = Vector{Int}(undef, w * length(x))
    Vs = [Vector{T}(undef, w * length(x)) for _ in 0:dmax]
    for (q, xq) in enumerate(x)
        e = (q - 1) * w
        # The block of a node is that of its cell, the same for every derivative order.
        j₀ = evaluate_all!(v, basis, xq, 0)
        for t in 1:w
            Is[e + t] = basis_index(basis, j₀ + t - 1)
            Js[e + t] = q
        end
        for d in 0:dmax
            d == 0 || evaluate_all!(v, basis, xq, d)
            copyto!(Vs[d + 1], e + 1, v, 1, w)
        end
    end
    return [sparse(Is, Js, V, nbasis(basis), length(x)) for V in Vs]
end

# A recombined function is a fixed combination of the functions of its parent,
# φ_j = Σ_i R[i, j] ψ_i, so its table is Rᵀ times the parent's.
function _basis_values(basis::RecombinedBSplineBasis{T}, x::Vector{T}, dmax) where {T}
    Rᵀ = sparse(transpose(basis.R))
    return [Rᵀ * Ψ for Ψ in _basis_values(parent(basis), x, dmax)]
end

# From the reference-cell table of `_cell_table`: the t-th function of `local_indices` on
# cell k at its r-th node.
function _basis_values(basis::AbstractBSplineBasis{T}, table::Array{T, 3}, n, nq) where {T}
    w, _, D = size(table)
    Is = Vector{Int}(undef, w * n * nq)
    Js = Vector{Int}(undef, w * n * nq)
    Vs = [Vector{T}(undef, w * n * nq) for _ in 1:D]
    e = 0
    for k in 1:n, (t, i) in enumerate(local_indices(basis, k)), r in 1:nq
        e += 1
        Is[e] = i
        Js[e] = (k - 1) * nq + r
        for d in 1:D
            Vs[d][e] = table[t, r, d]
        end
    end
    return [sparse(Is, Js, V, nbasis(basis), n * nq) for V in Vs]
end

@doc raw"""
    SplineQuadrature(basis; nq = quadrature_order(degree(basis)), dmax = 3)

The assembly table of an [`AbstractBSplineBasis`](@ref): its basis functions and their
derivatives tabulated at the global Gauß-Legendre quadrature points, together with the
quadrature weights and the mass matrix.

Any [`AbstractBSplineBasis`](@ref) serves — clamped, periodic, recombined, or Curry–Schoenberg
M-spline ([`MSplineBasis`](@ref)). What differs between them is which functions are nonzero on
a cell ([`local_indices`](@ref)) and which representation the mass matrix takes
([`mass_operator`](@ref)); the contractions below are the same in all cases.

This is the one data structure every assembly here is built from. With `Φ[d+1][i,q]` the
`d`-th derivative of ``\phi_i`` at the `q`-th quadrature point and `w` the weight vector,
every matrix of the form ``\int_\Omega f(x) \, D^a \phi_k \, D^b \phi_l \, dx`` is a single
weighted contraction,

```math
A = \Phi_a \, \mathrm{diag}(f \odot w) \, \Phi_b^T ,
```

which is what [`mixed_matrix`](@ref) and [`weighted_matrix`](@ref) do. Writing the assembly
this way rather than element-by-element is what makes a variable coefficient — the
``\int u_h \phi_k \phi_l'`` of the second KdV bracket, say — cost no more than a constant
one.

# Arguments

  - `nq`: quadrature points per cell. The default integrates degree ``3p-1`` exactly; see
    [`quadrature_order`](@ref).
  - `dmax`: the highest derivative order tabulated. Three is what a third-order operator
    needs after one integration by parts.

```jldoctest
julia> q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), 3));

julia> S = derivative_matrix(q);

julia> maximum(abs, S + S') < 1e-14        # antisymmetric on a periodic mesh
true
```

# Storage

`Φ` is a `SparseMatrixCSC`, `N` by `n * nq`, one per derivative order. Only the entries inside
each basis function's support of `p+1` cells are ever nonzero, and only those are stored: the
structurally nonzero count per row is `(p+1) * nq` rather than `n * nq`, which is what keeps
the contraction ``\Phi \, \mathrm{diag}(f \odot w) \, \Phi^T`` proportional to `N p` instead
of `N²`.

!!! warning "One quadrature per thread"
    A `SplineQuadrature` carries mutable state behind an otherwise read-only interface:
    [`mixed_matrix`](@ref) memoises its results into a `Dict`, and [`l2_projection!`](@ref)
    forms its ``f \odot w`` product in a shared buffer. Neither is synchronised, so one
    quadrature must not be used from two threads at once. Give each thread its own, or stay
    with the allocating [`l2_projection`](@ref), which forms its own product.
"""
struct SplineQuadrature{T, BT <: AbstractBSplineBasis{T}, MO <: MassOperator{T}}
    basis::BT
    nq::Int
    x::Vector{T}
    w::Vector{T}
    Φ::Vector{SparseMatrixCSC{T, Int}}
    mass::MO
    integrals::Vector{T}
    scratch::Vector{T}
    cache::Dict{Tuple{Int, Int}, SparseMatrixCSC{T, Int}}

    function SplineQuadrature(basis::BT;
            nq::Integer = quadrature_order(degree(basis)),
            dmax::Integer = 3) where {T, BT <: AbstractBSplineBasis{T}}
        nq ≥ 1 || throw(ArgumentError(
            "at least one quadrature point per cell is needed, got nq = $(nq)"))
        dmax ≥ 0 || throw(ArgumentError(
            "the highest derivative order must be non-negative, got dmax = $(dmax)"))

        n = ncells(basis)
        p = degree(basis)

        ξ = gauss_legendre_nodes(T, nq)
        ω = gauss_legendre_weights(T, nq)
        bounds = breakpoints(basis)

        # On a uniform mesh the functions of a periodic basis are translates of one cardinal
        # spline: the t-th function supported on a cell takes the same values on every cell.
        # They are tabulated once, on unit cells at the origin, where every knot is an integer
        # and exact. The assembly is then circulant to the rounding of its own sums, at any n.
        # Every other basis is tabulated at the nodes themselves.
        table = _cell_table(basis, ξ, dmax)

        # Where there is a table, every cell has the width of the mesh. The differences of the
        # rounded breakpoints would make the widths differ by eps |x| / h of the mesh width,
        # which is n eps at the far end of [0, L], and the assembly would be circulant only to
        # that. The B-splines and the M-splines of one periodic mesh both have a table, so they
        # have the same nodes and weights.
        x = Vector{T}(undef, n * nq)
        w = Vector{T}(undef, n * nq)
        for k in 1:n
            a = bounds[k]
            h = table === nothing ? bounds[k + 1] - a : meshwidth(basis)
            for r in 1:nq
                x[(k - 1) * nq + r] = a + h * ξ[r]
                w[(k - 1) * nq + r] = h * ω[r]
            end
        end

        Φ = table === nothing ? _basis_values(basis, x, dmax) :
            _basis_values(basis, table, n, nq)

        M = Φ[1] * Diagonal(w) * Φ[1]'
        M = (M + M') / 2                    # symmetric by construction; enforce it exactly

        # The representation of the mass matrix is chosen by the basis: circulant, hence
        # diagonalised by the Fourier transform, for a periodic basis on a uniform mesh; a
        # cyclic banded LU for a periodic basis on any other mesh; a banded Cholesky for a
        # bounded basis. Too coarse a quadrature can make M singular rather than merely
        # inexact. With nq ≥ p + 1 the quadrature integrates M exactly, so the error is passed
        # on as it is; below that, the advice names the nq that does.
        mass = try
            mass_operator(M, basis)
        catch err
            err isa ArgumentError && nq ≤ p &&
                throw(ArgumentError(
                    "the mass matrix assembled with nq = $(nq) points per cell is not usable " *
                    "for a degree-$(p) basis on $(n) cells: it is not positive definite; " *
                    "nq = $(nq) does not integrate it exactly, nq ≥ $(p + 1) does, which " *
                    "makes it positive definite"))
            rethrow()
        end

        # ∫ φ_i dx is a constant of the discretisation like the mass matrix, so it is
        # assembled here rather than recomputed on every call. `scratch` is the f ⊙ w
        # buffer that keeps `l2_projection!` from allocating one per call.
        integrals = Φ[1] * w
        scratch = Vector{T}(undef, n * nq)

        new{T, BT, typeof(mass)}(basis, Int(nq), x, w, Φ, mass, integrals, scratch,
            Dict{Tuple{Int, Int}, SparseMatrixCSC{T, Int}}())
    end
end

"""
    quadrature_nodes(q::SplineQuadrature)

The global quadrature points, `nq` Gauß-Legendre points in each of the `n` cells,
concatenated in cell order.
"""
quadrature_nodes(q::SplineQuadrature) = q.x

"""
    quadrature_weights(q::SplineQuadrature)

The global quadrature weights, scaled by the cell widths, so that
`sum(quadrature_weights(q)) ≈ L`.
"""
quadrature_weights(q::SplineQuadrature) = q.w

@doc raw"""
    basis_values(q::SplineQuadrature, d = 0)

The table `Φ[i,r]` of the `d`-th derivative of ``\phi_i`` at the `r`-th quadrature point.
"""
function basis_values(q::SplineQuadrature, d::Integer = 0)
    0 ≤ d ≤ length(q.Φ) - 1 || throw(ArgumentError(
        "derivatives up to order $(length(q.Φ) - 1) were tabulated, but order $(d) was " *
        "requested; rebuild the quadrature with dmax = $(d)"))
    q.Φ[d + 1]
end

"""
    mass_operator(q::SplineQuadrature)

The [`MassOperator`](@ref) of the quadrature, chosen by the basis rather than by the mesh: a
[`CirculantMass`](@ref) for a periodic basis of `Float32` or `Float64` on a
[`UniformMesh`](@ref), a [`CyclicBandedMass`](@ref) for a periodic basis on any other mesh or
of any other element type, and a [`BandedMass`](@ref) for a bounded basis — clamped or recombined — whose mass matrix has no seam to wrap across.
"""
mass_operator(q::SplineQuadrature) = q.mass

"""
    basis(q::SplineQuadrature)

The [`AbstractBSplineBasis`](@ref) the quadrature was built for.
"""
basis(q::SplineQuadrature) = q.basis
nbasis(q::SplineQuadrature) = nbasis(q.basis)
degree(q::SplineQuadrature) = degree(q.basis)
order(q::SplineQuadrature) = order(q.basis)
ncells(q::SplineQuadrature) = ncells(q.basis)
domainlength(q::SplineQuadrature) = domainlength(q.basis)
meshwidth(q::SplineQuadrature) = meshwidth(q.basis)

Base.eltype(::SplineQuadrature{T}) where {T} = T

function _check_compatible_quadratures(q1::SplineQuadrature, q2::SplineQuadrature)
    mesh(basis(q1)) == mesh(basis(q2)) || throw(ArgumentError(
        "quadratures must share the same mesh for inter-basis assembly"))
    q1.nq == q2.nq || throw(ArgumentError(
        "quadratures must share the same quadrature order nq, got $(q1.nq) and $(q2.nq)"))
    (length(q1.x) == length(q2.x) && q1.x == q2.x) || throw(ArgumentError(
        "quadratures must share the same quadrature nodes for inter-basis assembly"))
    (length(q1.w) == length(q2.w) && q1.w == q2.w) || throw(ArgumentError(
        "quadratures must share the same quadrature weights for inter-basis assembly"))
    return nothing
end

@doc raw"""
    mixed_matrix(q::SplineQuadrature, a, b)
    mixed_matrix(q1::SplineQuadrature, q2::SplineQuadrature, a = 0, b = 0)

The matrix ``\int_\Omega D^a \phi^{(1)}_k \, D^b \phi^{(2)}_l \, dx``.

When two quadratures `q1` and `q2` are given, they must share the same mesh, quadrature
order `nq`, nodes, and weights; the result is a `SparseMatrixCSC{T, Int}` of size
`(nbasis(q1), nbasis(q2))`.

```jldoctest
julia> q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), 3));

julia> K0 = mixed_matrix(q, 1, 2);      # ∫ φ_k' φ_l''  =  -∫ φ_k φ_l'''

julia> maximum(abs, K0 + mixed_matrix(q, 0, 3)) < 1e-10
true
```
"""
function mixed_matrix(q::SplineQuadrature, a::Integer, b::Integer)
    # Memoised: these are constants of the discretisation, and the stiffness matrix in
    # particular is otherwise reassembled on every Newton iteration of every step.
    get!(q.cache, (Int(a), Int(b))) do
        A = basis_values(q, a) * Diagonal(q.w) * basis_values(q, b)'
        SparseMatrixCSC{eltype(q), Int}(A)
    end
end

function mixed_matrix(q1::SplineQuadrature{T}, q2::SplineQuadrature{T},
        a::Integer = 0, b::Integer = 0) where {T}
    q1 === q2 && return mixed_matrix(q1, a, b)
    _check_compatible_quadratures(q1, q2)
    A = basis_values(q1, a) * Diagonal(q1.w) * transpose(basis_values(q2, b))
    return SparseMatrixCSC{T, Int}(A)
end

@doc raw"""
    mass_matrix(q::SplineQuadrature)

The mass matrix ``\mathbb{M}_{kl} = \int_\Omega \phi_k \phi_l \, dx``, symmetric positive definite.

Assembled once when the [`SplineQuadrature`](@ref) is built and returned by reference; see
[`mass_operator`](@ref) for the operator that solves with it.
"""
mass_matrix(q::SplineQuadrature) = mass_matrix(q.mass)

"""
    mass_factorization(q::SplineQuadrature)

The [`MassOperator`](@ref) of the quadrature, the same object as [`mass_operator`](@ref)`(q)`:
it solves with [`mass_matrix`](@ref) without factorising it again. The basis decides which
representation it is.
"""
mass_factorization(q::SplineQuadrature) = q.mass

@doc raw"""
    stiffness_matrix(q::SplineQuadrature)

The stiffness matrix ``\mathbb{K}^1_{kl} = \int_\Omega \phi_k' \phi_l' \, dx``, symmetric
positive semi-definite with the constants in its kernel.
"""
stiffness_matrix(q::SplineQuadrature) = mixed_matrix(q, 1, 1)

@doc raw"""
    derivative_matrix(q::SplineQuadrature)

The matrix ``S_{kl} = \int_\Omega \phi_k \phi_l' \, dx``.

On a periodic mesh this is *already* antisymmetric, with no skew-symmetrisation needed:
``\int_\Omega \partial_x (\phi_k \phi_l) \, dx = 0`` because the basis is
``\mathcal{C}^{p-1}`` across the seam and there are no boundary terms. Its skew part is
therefore `S` itself and not `S/2`, which is where the factor of one half in the first
discrete bracket comes from.

The proviso is that the quadrature integrate that total derivative, of degree ``2p-1``,
exactly — which means `nq ≥ p`, one point per cell more than
[`quadrature_order`](@ref) would suggest is needed at low degree. Below it the identity
fails outright rather than gracefully: at `p = 3` and `nq = 2` the defect is ``9 \times
10^{-3}`` on a [`RandomMesh`](@ref). On a [`UniformMesh`](@ref) it holds at any `nq`, the
assemblies being circulant, so a check run only there confirms it for the wrong reason.
"""
derivative_matrix(q::SplineQuadrature) = mixed_matrix(q, 0, 1)

function _check_callable_weight(q::SplineQuadrature{T}, f) where {T}
    if f isa Number || f isa AbstractArray || !applicable(f, zero(T))
        throw(ArgumentError(
            "weighted_matrix expects a callable or vector weight f, got $(typeof(f))"))
    end
    return nothing
end

@doc raw"""
    weighted_matrix(q::SplineQuadrature, f, a, b)
    weighted_matrix(q1::SplineQuadrature, q2::SplineQuadrature, f, a = 0, b = 0)

The matrix ``\int_\Omega f(x) \, D^a \phi^{(1)}_k \, D^b \phi^{(2)}_l \, dx``.

`f` may be a function of the coordinate, or a vector already sampled at
[`quadrature_nodes`](@ref) — the second form is what a variable coefficient given as a
spline expansion becomes, and it avoids resampling a field that is already in hand.

When two quadratures `q1` and `q2` are given, they must share the same mesh, quadrature
order `nq`, nodes, and weights.

The element type is the promotion of the quadrature's with `f`'s, so a complex coefficient
field gives a complex matrix — unlike [`mixed_matrix`](@ref), which carries no weight and
is always `eltype(q)`.

```jldoctest
julia> q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), 3));

julia> A = weighted_matrix(q, sin, 0, 1);   # ∫ sin(x) φ_k φ_l'

julia> size(A)
(16, 16)
```
"""
function weighted_matrix(q::SplineQuadrature, f, a::Integer, b::Integer)
    _check_callable_weight(q, f)
    return weighted_matrix(q, f.(q.x), a, b)
end

function weighted_matrix(q::SplineQuadrature, f::AbstractVector, a::Integer, b::Integer)
    Base.require_one_based_indexing(f)
    length(f) == length(q.x) || throw(DimensionMismatch(
        "the coefficient was sampled at $(length(f)) points but the quadrature has " *
        "$(length(q.x))"))
    # `mixed_matrix` narrows to `eltype(q)`; this cannot. With a user-supplied weight the
    # element type is the promotion of the quadrature's with the sample's, so a complex
    # coefficient field gives a complex matrix rather than an `InexactError`. `q.Φ` is
    # concretely typed, so the product already is that `SparseMatrixCSC`.
    basis_values(q, a) * Diagonal(f .* q.w) * basis_values(q, b)'
end

function weighted_matrix(q1::SplineQuadrature{T}, q2::SplineQuadrature{T},
        f::AbstractVector, a::Integer = 0, b::Integer = 0) where {T}
    q1 === q2 || _check_compatible_quadratures(q1, q2)
    Base.require_one_based_indexing(f)
    length(f) == length(q1.x) || throw(DimensionMismatch(
        "the coefficient was sampled at $(length(f)) points but the quadrature has " *
        "$(length(q1.x))"))
    return basis_values(q1, a) * Diagonal(f .* q1.w) * transpose(basis_values(q2, b))
end

function weighted_matrix(q1::SplineQuadrature{T}, q2::SplineQuadrature{T},
        f, a::Integer = 0, b::Integer = 0) where {T}
    _check_callable_weight(q1, f)
    q1 === q2 || _check_compatible_quadratures(q1, q2)
    return weighted_matrix(q1, q2, f.(q1.x), a, b)
end

# Disambiguate `(q1::SplineQuadrature{T}, q2::SplineQuadrature{T}, f::Integer, a::Integer)`
# against `weighted_matrix(q::SplineQuadrature, f, a::Integer, b::Integer)`.
function weighted_matrix(q1::SplineQuadrature{T}, ::SplineQuadrature{T},
        f::Integer, ::Integer) where {T}
    _check_callable_weight(q1, f)
end

@doc raw"""
    basis_integrals(q::SplineQuadrature)

The vector ``\int_\Omega \phi_i \, dx``.

This is the gradient of the total mass ``C_0 = \int_\Omega u \, dx`` with respect to the
degrees of freedom. When the constant function ``1`` lies in the span of the basis with
coefficient vector ``c``, it equals ``\mathbb{M} c`` up to roundoff (reducing to
``\mathbb{M} \mathbf{1}`` when the basis forms a partition of unity). For a periodic primal
basis, it spans the kernel of the first discrete bracket, which is why the mass is a
Casimir there.

Assembled once when the [`SplineQuadrature`](@ref) is built and returned by reference, as
[`mass_matrix`](@ref) is — do not mutate the result.
"""
basis_integrals(q::SplineQuadrature) = q.integrals

@doc raw"""
    l2_projection(q::SplineQuadrature, f)

The coefficients of the ``L^2`` projection of `f` onto the spline space,
``\hat{u} = \mathbb{M}^{-1} \int_\Omega f \phi_i \, dx``.

`f` may be a function or a vector of values at [`quadrature_nodes`](@ref).

```jldoctest
julia> q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(32, 2π), 3));

julia> û = l2_projection(q, sin);

julia> abs(evaluate(basis(q), û, 1.0) - sin(1.0)) < 1e-5
true
```
"""
l2_projection(q::SplineQuadrature, f) = l2_projection(q, f.(q.x))

function l2_projection(q::SplineQuadrature, f::AbstractVector)
    length(f) == length(q.x) || throw(DimensionMismatch(
        "the function was sampled at $(length(f)) points but the quadrature has " *
        "$(length(q.x))"))
    q.mass \ (basis_values(q, 0) * (q.w .* f))
end

@doc raw"""
    l2_projection!(û, q::SplineQuadrature, f)

In-place [`l2_projection`](@ref), writing the coefficients into `û`.

This allocates nothing: the ``f \odot w`` product goes into a buffer held by the quadrature,
the load vector is formed with `mul!` straight into `û`, and the [`CirculantMass`](@ref), the
[`CyclicBandedMass`](@ref) and the [`BandedMass`](@ref) solve are themselves allocation-free.

A sample whose element type is wider than the quadrature's — a complex `f` — gets its own
product instead of being narrowed into that buffer, so this method accepts exactly what
[`l2_projection`](@ref) accepts and merely stops being allocation-free there.

The shared buffer is one of the two reasons a [`SplineQuadrature`](@ref) may not be used from
two threads at once; see the warning there.
"""
function l2_projection!(û::AbstractVector, q::SplineQuadrature, f::AbstractVector)
    length(û) == nbasis(q) || throw(DimensionMismatch(
        "the coefficient vector has $(length(û)) entries but the basis has $(nbasis(q))"))
    length(f) == length(q.x) || throw(DimensionMismatch(
        "the function was sampled at $(length(f)) points but the quadrature has " *
        "$(length(q.x))"))
    # The buffer has the quadrature's element type, so it can only take the product when the
    # product lands in that type; a complex or extended-precision sample gets its own array
    # rather than an `InexactError` or a silent narrowing. The test is on types alone, hence
    # resolved when the method is compiled, so the ordinary path still allocates nothing.
    S = promote_type(eltype(q.w), eltype(f))
    fw = S === eltype(q.scratch) ? q.scratch : similar(f, S)
    fw .= q.w .* f
    mul!(û, basis_values(q, 0), fw)
    mass_solve!(û, q.mass, û)
    return û
end

l2_projection!(û::AbstractVector, q::SplineQuadrature, f) = l2_projection!(û, q, f.(q.x))
