@doc raw"""
    prolongation_matrix(fine, coarse)

The sparse matrix ``P`` of size `(nbasis(fine), nbasis(coarse))` that carries the coefficients of
a spline to a refined basis **without a change of the function**: if ``\hat{u}`` are its
coefficients in `coarse`, then ``P \hat{u}`` are its coefficients in `fine`, up to round-off.

```jldoctest
julia> coarse = BSplineBasis(UniformMesh(4, 0 .. 1), 3);

julia> fine = BSplineBasis(UniformMesh(8, 0 .. 1), 3);

julia> P = prolongation_matrix(fine, coarse);

julia> size(P)
(11, 7)

julia> û = [1.0, -2.0, 0.5, 3.0, 1.0, 0.0, 2.0];

julia> all(evaluate(fine, P * û, x) ≈ evaluate(coarse, û, x) for x in 0:0.1:1)
true
```

The transpose `P'` restricts a gradient: if ``g`` is the gradient of a function of the fine
coefficients, then ``P^{\mathsf T} g`` is its gradient with respect to the coarse ones.

# The pairs

The matrix exists where the coarse space is a subspace of the fine one. These pairs are accepted:

- two [`BSplineBasis`](@ref) of equal degree, where each break of the coarse mesh is a break of
  the fine one;
- two [`BSplineBasis`](@ref) where the coarse one has a single cell and the lower degree, on the
  same interval;
- two [`PeriodicBSplineBasis`](@ref) of equal degree, where each break of the coarse mesh is a
  break of the fine one;
- two [`TensorProductBasis`](@ref) with such a pair in each axis. The matrix multiplies `vec` of the
  coefficient array;
- two [`PolarSplineBasis`](@ref) with such a pair in each axis and the same two angular splines at
  the pole. `PolarSplineBasis(parent, coarse)` builds such a fine basis. The default pole functions
  of two different angular meshes are not the same.

Every other pair of spline bases raises an `ArgumentError` that names the condition that fails.
In particular, a higher degree needs a single coarse cell: a spline of degree ``p`` is
``\mathcal{C}^{p-1}`` at an interior break, and the splines of a higher degree on simple breaks are
smoother there. A [`RecombinedBSplineBasis`](@ref) and an [`MSplineBasis`](@ref) are refused, also
as the radial axis of a polar basis. Integer breaks, as in `GeneralMesh{Int}`, are refused as well,
also on an axis of a product or of a polar basis; use a mesh with floating-point or rational breaks.

# Accuracy

For bases in one variable no entry is negative, each row sums to one up to round-off and holds at
most ``p + 1`` entries, with ``p`` the degree of `coarse`. The matrix is a product of convex
combinations, so it does not amplify the coefficients.

Two meshes can compute a common break with different rounding. A coarse break therefore counts as
a break of the fine mesh within ``4 \varepsilon \max(|a|, |b|)``, where ``[a,b]`` is the interval
of the fine mesh and ``\varepsilon`` is the larger `eps` of the two element types; the `eps` of
`Rational` counts as zero. Such a difference changes the function by an amount that grows with the
ratio of the difference to the width of the cells: it is round-off only where the cells are wide
against the tolerance. For degree 0 the two functions differ between the two breaks by the jump.

The angular splines at the pole of two polar bases count as the same where their coefficients in
the fine angular basis, of degree ``q``, differ by at most ``8 (q + 1) \varepsilon`` plus the largest
difference between a coarse angular break and its fine one and one unit in the last place of the
larger end of the angular interval, so two default bases on very fine angular meshes, whose splines
differ by less than this, are accepted. Here ``\varepsilon`` counts the types of the angular axes too.

The element type is the promotion of the types of the two bases.

See [Refinement](@ref theory-refinement) for the derivation, and [Refinement](@ref usage-refinement)
for examples.
"""
function prolongation_matrix(fine::AbstractSplineBasis, coarse::AbstractSplineBasis)
    _check_unconstrained(fine, coarse, fine)
    _check_unconstrained(fine, coarse, coarse)
    _not_nested(fine, coarse, "the two bases are not of one kind")
end

function prolongation_matrix(fine::BSplineBasis, coarse::BSplineBasis)
    _check_not_integer(fine, coarse)
    p, q = degree(coarse), degree(fine)
    p == q || (p < q && ncells(coarse) == 1) ||
        _not_nested(fine, coarse,
            "the degree of the fine basis is $(q) and the degree of the coarse one is $(p); they " *
            "must be equal, or the coarse basis must have one cell and the lower degree")
    return _prolongation_matrix(fine, coarse)
end

function prolongation_matrix(fine::PeriodicBSplineBasis, coarse::PeriodicBSplineBasis)
    _check_not_integer(fine, coarse)
    p, q = degree(coarse), degree(fine)
    p == q || _not_nested(fine, coarse,
        "the degree of the fine basis is $(q) and the degree of the coarse one is $(p); they " *
        "must be equal for two periodic bases")
    return _prolongation_matrix(fine, coarse)
end

function prolongation_matrix(fine::TensorProductBasis, coarse::TensorProductBasis)
    ndims(fine) == ndims(coarse) || _not_nested(fine, coarse,
        "the numbers of axes differ, $(ndims(fine)) and $(ndims(coarse))")
    # `vec` of the coefficients runs the first axis fastest, and `kron` its last factor
    return foldl(kron, reverse(map(prolongation_matrix, bases(fine), bases(coarse))))
end

function prolongation_matrix(fine::PolarSplineBasis, coarse::PolarSplineBasis)
    Pr, Pθ = map(prolongation_matrix, bases(fine), bases(coarse))
    fθ, cθ = bases(fine)[2], bases(coarse)[2]

    # Each inherited value carries the rounding of one convex combination of `degree + 1`
    # terms per refinement. Where two angular meshes differ only in the rounding of their
    # breaks, their Greville points differ by at most as much, and so do the cosines.
    # A mesh between the two in a chain of refinements can round the breaks differently even
    # where theirs agree, by one unit in the last place of the larger end.
    x = breakpoints(fθ)
    shift = norm(x[_match_breaks(fθ, cθ)] - breakpoints(cθ), Inf) +
            _epsilon(fθ, cθ, max(abs(x[begin]), abs(x[end])))
    # An angular axis can be coarser in precision than the basis, which has the promoted type.
    ε = max(_epsilon(fine, coarse), _epsilon(fθ, cθ))
    tol = 8 * (degree(fθ) + 1) * ε + shift
    (norm(Pθ * coarse.cosθ - fine.cosθ, Inf) ≤ tol &&
     norm(Pθ * coarse.sinθ - fine.sinθ, Inf) ≤ tol) || _not_nested(fine, coarse,
        "the two angular splines at the pole differ; build the fine basis with " *
        "`PolarSplineBasis(parent, coarse)`, which keeps the ones of the coarse basis")

    # The coefficients of the pole functions are the values of a linear function at the
    # vertices of the pole triangle, whose radius is 2 / N₂'(a). Their mean is the value at the
    # pole, and the differences from it scale with the radius.
    R = promote_type(eltype(fine), eltype(coarse))
    ρ = _pole_slope(R, bases(coarse)[1]) / _pole_slope(R, bases(fine)[1])
    K = R[(k == l ? (1 + 2ρ) : (1 - ρ)) / 3 for k in 1:3, l in 1:3]

    # Every other fine function is one of the parent, and `kron` has them in the polar order.
    outer = kron(Pθ, Pr[3:end, :]) * recombination_matrix(coarse)
    return vcat(hcat(sparse(K), spzeros(eltype(outer), 3, size(outer, 2) - 3)), outer)
end

# Compute N₂'(a) in `R`: exact in `T` when the radial breaks are rational (so rounding `a`
# cannot move it outside the domain), and evaluated at `R(a)` for floating-point breaks.
function _pole_slope(::Type{R}, b::AbstractBSplineBasis{T}) where {R, T}
    a = leftendpoint(domain(b))
    T <: Rational ? R(evaluate(b, 2, a, 1)) : R(evaluate(b, 2, R(a), 1))
end

## ---------------------------------------------------------------------------------------
## Refusals
## ---------------------------------------------------------------------------------------

function _not_nested(fine, coarse, reason)
    throw(ArgumentError(
        "no prolongation from a $(nameof(typeof(coarse))) to a $(nameof(typeof(fine))): " *
        reason))
end

_check_unconstrained(fine, coarse, ::AbstractSplineBasis) = nothing
function _check_unconstrained(fine, coarse, b::RecombinedBSplineBasis)
    _not_nested(fine, coarse,
        "a RecombinedBSplineBasis carries a boundary condition, $(boundary(b)), and the " *
        "prolongation is for unconstrained bases; impose the condition on the coefficients")
end
function _check_unconstrained(fine, coarse, ::MSplineBasis)
    _not_nested(fine, coarse,
        "the functions of an MSplineBasis are rescaled B-splines, and the prolongation is for " *
        "the B-splines themselves")
end

# The weights are quotients, which an integer type does not hold, so the matrix would not have the
# promoted type of the two bases.
function _check_not_integer(fine, coarse)
    for T in (eltype(fine), eltype(coarse))
        T <: Integer && _not_nested(fine, coarse,
            "the breaks have the integer type $(T); use a mesh with floating-point or rational " *
            "breaks")
    end
end

## ---------------------------------------------------------------------------------------
## The breaks
## ---------------------------------------------------------------------------------------

# The spacing of the numbers at `z`, in the coarser of the two precisions.
_epsilon(::Type{T}, z) where {T} = eps(T(z))
_epsilon(::Type{T}, z) where {T <: Rational} = zero(T)
_epsilon(fine, coarse, z = 1) = max(_epsilon(eltype(fine), z), _epsilon(eltype(coarse), z))

# The distance within which a coarse break is a break of the fine mesh.
function _break_tolerance(fine, coarse)
    x = breakpoints(fine)
    4 * _epsilon(fine, coarse) * max(abs(x[begin]), abs(x[end]))
end

# The index in the breaks of `fine` of each break of `coarse`.
function _match_breaks(fine, coarse)
    x, y = breakpoints(fine), breakpoints(coarse)
    tol = _break_tolerance(fine, coarse)
    (abs(x[begin] - y[begin]) ≤ tol && abs(x[end] - y[end]) ≤ tol) || _not_nested(
        fine, coarse,
        "the interval of the fine mesh is [$(x[begin]), $(x[end])] and the interval of the " *
        "coarse one is [$(y[begin]), $(y[end])]")
    m = map(y) do τ
        i = clamp(searchsortedfirst(x, τ), 2, length(x))
        i -= τ - x[i - 1] < x[i] - τ
        abs(x[i] - τ) ≤ tol || _not_nested(fine, coarse,
            "the break $(τ) of the coarse mesh is no break of the fine one; the nearest is $(x[i])")
        i
    end
    # A fine cell at an end can be as narrow as the tolerance, and its inner break the nearest.
    m[begin], m[end] = 1, length(x)
    allunique(m) || _not_nested(fine, coarse,
        "two breaks of the coarse mesh are closer than the tolerance of $(tol) and match one " *
        "break of the fine one")
    return m
end

## ---------------------------------------------------------------------------------------
## Degree elevation and knot insertion
## ---------------------------------------------------------------------------------------

# Row `i` holds the `i`-th coefficient as a combination of the coarse ones. Every step below
# replaces rows by convex combinations of neighbouring rows, with both weights computed as
# quotients of sums of positive distances, so no entry is negative and nothing cancels.
function _prolongation_matrix(fine::AbstractBSplineBasis{T},
        coarse::AbstractBSplineBasis{S}) where {T, S}
    R = promote_type(T, S)
    m = _match_breaks(fine, coarse)
    n = nbasis(coarse)
    rows = [sparsevec([i], [one(R)], n) for i in 1:n]
    for q in degree(coarse):(degree(fine) - 1)
        rows = _elevate(rows, q)
    end
    # The breaks so far, in the values of the fine mesh, which the fine functions are built on.
    # Keep rational fine breaks exact in `Rational{BigInt}` when `R` is floating-point so
    # distinct breaks cannot collapse and intermediate sums or quotients cannot overflow `T`.
    BT = (T <: Rational && !(R <: Rational)) ? Rational{BigInt} : R
    x = Vector{BT}(breakpoints(fine))
    y = x[m]
    for i in setdiff(eachindex(x), m)
        _insert_break!(rows, y, fine, x[i])
    end
    # Assembled from the entries: `reduce(hcat, rows)` copies the matrix once per row.
    Is = [i for (i, row) in pairs(rows) for _ in nonzeros(row)]
    Js = reduce(vcat, map(rowvals, rows))
    Vs = reduce(vcat, map(nonzeros, rows))
    return sparse(Is, Js, Vs, length(rows), n)
end

# One cell carries the Bernstein polynomials, whose coefficients of degree q + 1 follow from
# those of degree q.
function _elevate(rows::Vector{SparseVector{R, Int}}, q) where {R}
    inner = [(R(i) / (q + 1)) * rows[i] + (R(q + 1 - i) / (q + 1)) * rows[i + 1]
             for i in 1:q]
    return [rows[1:1]; inner; rows[end:end]]
end

# Boehm's insertion of the break τ, which lies strictly inside a cell. The cell is the span of
# the knots k and k+1. The rows k-p+1 to k change, and the later ones move by one.
function _insert_break!(rows::Vector{SparseVector{R, Int}}, y, b, τ) where {R}
    p = degree(b)
    c = searchsortedlast(y, τ)
    k = _cellspan(b, c)
    n = length(rows)
    changed = map((k - p + 1):k) do i
        l, r = _distance_from_knot(b, y, i, τ), _distance_to_knot(b, y, i + p, τ)
        R(l / (l + r)) * rows[mod1(i, n)] + R(r / (l + r)) * rows[mod1(i - 1, n)]
    end
    insert!(rows, k + 1, rows[k])
    for (i, row) in zip((k - p + 1):k, changed)
        rows[mod1(i, n + 1)] = row
    end
    insert!(y, c + 1, τ)
    return nothing
end

# Function `i` has the support from knot `i` to knot `i+p+1`. In these indices a clamped basis
# has `p` copies of the first break before it, and `p` of the last one behind it.
_cellspan(b::BSplineBasis, c) = c + degree(b)
_distance_from_knot(b::BSplineBasis, y, i, τ) = τ - y[max(i - degree(b), 1)]
_distance_to_knot(b::BSplineBasis, y, i, τ) = y[min(i - degree(b), length(y))] - τ

# Knot `i` of a periodic basis is break `i`. A distance across the seam is the sum of the two
# parts, which are both positive.
_cellspan(::PeriodicBSplineBasis, c) = c
function _distance_from_knot(::PeriodicBSplineBasis, y, i, τ)
    i ≥ 1 ? τ - y[i] : (τ - y[begin]) + (y[end] - y[i + length(y) - 1])
end
function _distance_to_knot(::PeriodicBSplineBasis, y, i, τ)
    i ≤ length(y) ? y[i] - τ : (y[end] - τ) + (y[i - length(y) + 1] - y[begin])
end
