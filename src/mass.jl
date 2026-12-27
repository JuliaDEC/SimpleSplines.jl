
@doc raw"""
    MassOperator{T}

The mass matrix in the form the solves actually want: something that can be applied and,
above all, inverted, without forming ``\mathbb{M}^{-1}``.

Four representations are provided, and for a one-dimensional basis the basis decides which
of the first three is built:

  - [`CirculantMass`](@ref) for a periodic basis on a [`UniformMesh`](@ref), where the basis
    functions are translates of a single cardinal spline and ``\mathbb{M}`` is *circulant*,
    hence diagonalised by the discrete Fourier transform. A solve is two transforms and a
    pointwise multiplication, ``O(N \log N)``, with the transforms planned once. FFTW
    transforms `Float32` and `Float64` only, so a basis of another element type takes a
    [`CyclicBandedMass`](@ref) instead.
  - [`BandedMass`](@ref) for a bounded basis. The overlaps are contiguous — there is no seam —
    so the matrix is banded outright and a banded Cholesky solves it in ``O(Np)`` with no
    allocation at all.
  - [`CyclicBandedMass`](@ref) for a periodic basis on any other mesh, where the matrix is
    banded modulo ``N`` but *not* circulant — the basis functions are no longer translates of
    one another — so there is nothing for a Fourier transform to diagonalise, and the
    wrap-around entries put it outside the banded representation. A [`CyclicBandedLU`](@ref)
    solves it in ``O(Np)``, again with no allocation.
  - [`FactorizedMass`](@ref), a sparse Cholesky factorisation, for a matrix with neither
    structure: the mass matrix of a [`PolarSplineQuadrature`](@ref).

All four answer `\`, `ldiv!` and `Matrix`.

A mass matrix is positive definite, but the representations of a one-dimensional basis carry
the other assemblies of a [`SplineQuadrature`](@ref), and a stiffness matrix on a periodic
basis is *singular*: the constants the basis represents lie in its kernel. The `kernel`
keyword says what to do about that. `:reject` is the default and throws, since a singular
assembly is usually too coarse a quadrature rather than an intended one. `:project` states that the
kernel is the constant function (represented by ``\mathbb{1}`` for a partition-of-unity
basis, or by `1 ./ b.weights` when built via [`mass_operator`](@ref) for a non-uniform
periodic [`MSplineBasis`](@ref)) and asks for the solution orthogonal to that kernel vector
— the mean-free solution for a partition-of-unity basis — which is what ``-\phi'' = \rho`` on
a periodic domain asks for. The three representations of a periodic matrix implement it, each
in the way its own structure allows, and each verifies the assertion rather than trusting it.
None forms the rank-one shift ``\mathbb{M} + k k^T`` that would remove the singularity by
filling the matrix in completely.

!!! note "Where this does and does not matter"
    A mass solve is a small part of the cost of these discretisations, next to an implicit
    step. The transform is used because it is the right representation of a circulant
    operator and because it costs nothing to plan, not because it is where the time goes;
    that is the assembly, and the answer there is the sparsity of the basis tabulation.
"""
abstract type MassOperator{T} end

Base.eltype(::MassOperator{T}) where {T} = T

# Internal dispatch tag for the construction of a `FactorizedMass` or a `CyclicBandedMass` with
# an explicit kernel vector.
struct _ProjectKernel end

@doc raw"""
    FactorizedMass(M; kernel = :reject)

The sparse Cholesky factorisation of the mass matrix, for a matrix that is neither circulant
nor banded modulo ``N``, such as the mass matrix of a [`PolarSplineQuadrature`](@ref). A
periodic 1D basis takes [`CyclicBandedMass`](@ref) instead, whose solve allocates nothing.

``\mathbb{M}`` is symmetric positive definite and sparse, and the fill-reducing ordering of
CHOLMOD keeps the factor sparse too. A solve allocates a temporary. The operator computes in
`float(eltype(M))`. A complex matrix needs a real upper triangle, from which the
factorisation reads it as Hermitian.

With `kernel = :project` the matrix may be singular instead, with the constant function in
its kernel, represented by ``\mathbb{1}`` for a partition-of-unity basis. What is factorised
is then the minor that drops the first degree of
freedom, which is positive definite exactly when the kernel is that one-dimensional subspace
and its first component is nonzero: a vector supported away from the first index lies in the
span of the kernel vector only if it is zero. The dropped degree of freedom is the gauge,
and [`mass_solve!`](@ref) projects both the right-hand side and the solution onto the
orthogonal complement of that kernel vector. Deleting a row and a column preserves the
sparsity; the rank-one shift ``\mathbb{M} + k k^T``, which also removes the singularity,
makes the matrix structurally full and the factorisation ``O(N^2)``.
"""
struct FactorizedMass{T, MT, FT, K} <: MassOperator{T}
    M::MT
    fact::FT
    k::Vector{T}

    Base.@constprop :aggressive function FactorizedMass(M::MT;
            kernel = :reject) where {T, MT <: AbstractMatrix{T}}
        if kernel === :reject
            _check_real_upper(M)
            F = cholesky(Hermitian(M); check = false)
            issuccess(F) || throw(ArgumentError(
                "the mass matrix is not positive definite; the quadrature is too coarse to " *
                "resolve the basis"))
            R = float(T)
            return new{R, MT, typeof(F), :reject}(M, F, R[])
        elseif kernel === :project
            return FactorizedMass(_ProjectKernel(), M, ones(T, size(M, 2)))
        end
        throw(_not_a_kernel_mode(kernel))
    end

    function FactorizedMass(::_ProjectKernel, M::MT,
            v::AbstractVector) where {T, MT <: AbstractMatrix{T}}
        k = _check_constant_kernel(M, v)
        m = M[2:end, 2:end]
        _check_real_upper(m)
        F = cholesky(Hermitian(m); check = false)
        _check_definite_minor(F)
        return new{float(T), MT, typeof(F), :project}(M, F, k)
    end
end

function _not_a_kernel_mode(kernel)
    ArgumentError("kernel must be :reject or :project, not $(repr(kernel))")
end

# The factorisation reads `Hermitian(M)`, that is the upper triangle of `M`. Of a complex matrix
# it takes the content that `cholesky(Symmetric(M))` accepts on Julia 1.12 and 1.13, a real
# upper triangle: a complex symmetric matrix that is not Hermitian would otherwise be solved as
# a different matrix. Exact Hermitian symmetry is not asked for, as an assembly breaks it by
# rounding, and a real matrix is read as symmetric unchecked.
_check_real_upper(M::AbstractMatrix) = nothing

function _check_real_upper(M::SparseMatrixCSC{<:Complex})
    rows = rowvals(M)
    vals = nonzeros(M)
    for j in axes(M, 2), t in nzrange(M, j)

        rows[t] ≤ j && !isreal(vals[t]) && throw(_not_real_upper())
    end
    return nothing
end

function _check_real_upper(M::AbstractMatrix{<:Complex})
    for j in axes(M, 2), i in first(axes(M, 1)):j

        isreal(M[i, j]) || throw(_not_real_upper())
    end
    return nothing
end

function _not_real_upper()
    ArgumentError("the upper triangle of a complex mass matrix must be real; the Cholesky " *
                  "factorisation reads the matrix as Hermitian from it")
end

function _singular_beyond_the_constants()
    ArgumentError(
        "the matrix is singular beyond the constants: the minor that drops the first degree " *
        "of freedom is not positive definite either")
end

# CHOLMOD calls the factorisation of a positive *semi*definite matrix a success -- a zero pivot
# is not a breakdown to it -- so `issuccess` alone does not say whether the minor is
# invertible, and a kernel one dimension larger than the constants passes it. The whole
# argument for `:project` rests on that minor, so the pivots are read rather than assumed.
#
# `diag` of a CHOLMOD factor is the diagonal of L, so the pivots are its squares, and the minor
# is positive definite to working precision exactly when the smallest is above `n * eps` of the
# largest -- the same relative standard `_check_constant_kernel` holds its own assertion to. A
# matrix whose kernel is `span{𝟙, v}` puts that ratio at 2e-16, where a genuine assembly holds
# it above 0.18 -- `scripts/mass_tolerance_margins.jl`.
#
# A dense minor takes the same path, and there `diag` of a `Cholesky` is the diagonal of the
# reconstructed matrix rather than of L, so the ratio says nothing about the pivots. It does not
# have to: LAPACK refuses a matrix that is not positive definite, so `issuccess` is already the
# whole answer for a dense factor.
function _check_definite_minor(F)
    issuccess(F) || throw(_singular_beyond_the_constants())
    d = diag(F)
    lo, hi = extrema(abs, d)
    lo > sqrt(length(d) * eps(real(eltype(d)))) * hi ||
        throw(_singular_beyond_the_constants())
    return nothing
end

# Row-1 entrywise contribution scale `∑_j |M[1, j]| * |k[j]|` for the dropped-equation
# check in `_check_constant_kernel`, reading stored entries directly for `SparseMatrixCSC`.
function _row1_abs_dot(M::SparseMatrixCSC, k::AbstractVector)
    rows = rowvals(M)
    vals = nonzeros(M)
    s = zero(real(eltype(k)))
    @inbounds for j in axes(M, 2)
        kj = abs(k[j])
        for t in nzrange(M, j)
            if rows[t] == 1
                s += abs(vals[t]) * kj
            end
        end
    end
    return s
end

function _row1_abs_dot(M::AbstractMatrix, k::AbstractVector)
    s = zero(real(eltype(k)))
    @inbounds for j in axes(M, 2)
        s += abs(M[1, j]) * abs(k[j])
    end
    return s
end

# `:project` deflates the constant function specifically, represented by `v` (either `ones`
# for a partition-of-unity basis or `1 ./ b.weights` for a non-uniform periodic M-spline
# basis), so it is correct only where that vector spans the kernel. Verify rather than assume:
# a matrix singular for some other reason would take the same path, and both the
# positive-definite minor and the gauge projection would then be answering a question nobody
# asked.
#
# Normalising `v` to unit 2-norm `k` first avoids intermediate overflow when `v` has extreme
# scale, and the global gate `(10 * n * ε) * ‖M‖∞ * ‖k‖∞` is scale-invariant in both
# `M` and `v` (reducing identically to `10 * n * ε * ‖M‖∞` for `v = 𝟙`). Because
# the factorisation drops equation 1 as the gauge, row 1 is also checked against the scale
# `∑_j |M[1, j]| |k[j]|` of its own contributions: an asymmetric kernel vector with tiny
# `|k[1]|` can otherwise hide an `O(1)` relative error in `(M * k)[1]` below the global
# bound. Both gates are *relative* with no floor: a bound that cannot fall below one is
# absolute for every matrix smaller than that, and accepts any invertible matrix scaled down
# far enough. `ε` is the epsilon of the real part of `float(T)`.
function _check_constant_kernel(M::AbstractMatrix{T},
        v::AbstractVector = ones(T, size(M, 2))) where {T}
    Base.require_one_based_indexing(M, v)
    n = size(M, 2)
    size(M, 1) == n || throw(DimensionMismatch(
        "kernel = :project requires a square matrix, got $(size(M, 1))×$(n)"))
    length(v) == n || throw(DimensionMismatch(
        "the kernel vector has length $(length(v)), expected $(n)"))
    n ≥ 2 || throw(ArgumentError(
        "kernel = :project requires at least a 2×2 matrix, got $(n)×$(n)"))
    # in the element type of the factorisation, whose epsilon is that of its real part
    R = float(T)
    v_T = Vector{R}(v)
    all(isfinite, v_T) || throw(ArgumentError(
        "the kernel vector must have finite entries"))
    nv = norm(v_T)
    nv > zero(nv) || throw(ArgumentError(
        "the kernel vector must be nonzero"))
    k = v_T ./ nv
    !iszero(k[1]) || throw(ArgumentError(
        "the kernel vector must have a nonzero first entry so that dropping the first " *
        "degree of freedom fixes the gauge"))
    Mnorm = norm(M, Inf)
    knorm = norm(k, Inf)
    Mk = M * k
    residual = norm(Mk, Inf)
    tol = (10 * n * eps(real(R))) * Mnorm * knorm
    (isfinite(residual) && isfinite(tol) && residual ≤ tol) || throw(ArgumentError(
        "kernel = :project deflates the constants, but M*k has norm $(residual) against a " *
        "tolerance of $(tol); the kernel of this matrix is not what the projection assumes"))
    row1_scale = _row1_abs_dot(M, k)
    res1 = abs(Mk[1])
    tol1 = (10 * n * eps(real(R))) * row1_scale
    (isfinite(res1) && isfinite(tol1) && res1 ≤ tol1) || throw(ArgumentError(
        "kernel = :project deflates the constants, but the dropped equation (M*k)[1] has " *
        "magnitude $(res1) against a row-1 tolerance of $(tol1); the kernel of this matrix " *
        "is not what the projection assumes"))
    return k
end

@doc raw"""
    BandedMass(M)

The banded Cholesky factorisation of the mass matrix, for the bases whose mass matrix is
genuinely banded rather than banded modulo ``N``.

A basis function overlaps only the ``2p+1`` others whose supports meet its own, and on a
*bounded* basis those are contiguous — there is no seam, so no corner entries. The
factorisation is therefore ``O(Np^2)`` with no fill-in analysis and no reordering, and, unlike
CHOLMOD, the factor answers `ldiv!` **in place**: a solve allocates nothing at all. That is
what makes [`l2_projection!`](@ref) allocation-free on every bounded basis rather than only on
the uniform periodic one.

A non-contiguous argument, which LAPACK cannot address, is staged through a buffer the
operator owns, so one operator is not to be shared between threads.

[`CyclicBandedMass`](@ref) is the counterpart for the periodic non-uniform case, where the
matrix wraps.
"""
struct BandedMass{T, MT, FT} <: MassOperator{T}
    M::MT
    fact::FT
    buf::Vector{T}

    function BandedMass(M::MT) where {T, MT <: AbstractMatrix{T}}
        kd = _bandwidth(M)
        B = BandedMatrix(Symmetric(M), (kd, kd))
        F = cholesky(Symmetric(B); check = false)
        issuccess(F) || throw(ArgumentError(
            "the mass matrix is not positive definite; the quadrature is too coarse to " *
            "resolve the basis"))
        new{T, MT, typeof(F)}(M, F, Vector{T}(undef, size(M, 1)))
    end
end

# The half-bandwidth: the largest |i - j| carrying a nonzero. Read from the stored entries
# where there are any, since that is the representation every assembly here produces.
function _bandwidth(M::SparseMatrixCSC)
    rows = rowvals(M)
    kd = 0
    for j in axes(M, 2), t in nzrange(M, j)

        kd = max(kd, abs(rows[t] - j))
    end
    return kd
end

function _bandwidth(M::AbstractMatrix)
    kd = 0
    for j in axes(M, 2), i in axes(M, 1)

        iszero(M[i, j]) || (kd = max(kd, abs(i - j)))
    end
    return kd
end

@doc raw"""
    CyclicBandedMass(M; kernel = :reject)

The [`CyclicBandedLU`](@ref) factorisation of the mass matrix of a periodic basis on a mesh on
which it is not circulant: a [`GradedMesh`](@ref), a [`RandomMesh`](@ref) or a
[`GeneralMesh`](@ref). [`mass_operator`](@ref) also builds it on a [`UniformMesh`](@ref) for
an element type that FFTW does not transform, such as `Float16`, `BigFloat` or a complex one.
A solve allocates nothing for an `isbits` element type; one in `BigFloat` allocates, as
`BigFloat` arithmetic does.

A basis function overlaps only the ``2p+1`` others whose supports meet its own, so
``\mathbb{M}`` is banded modulo ``N``. The factorisation is ``O(Np^2)`` and a solve ``O(Np)``,
and, as for [`BandedMass`](@ref), a solve allocates nothing. An LU without pivoting is stable
here because ``\mathbb{M}`` is symmetric positive definite; the construction checks that every
pivot is positive. The operator computes in the element type of the factorisation,
`float(eltype(M))`.

With `kernel = :project` the matrix may be singular, with the constant function in its kernel
(represented by ``\mathbb{1}`` for a partition-of-unity basis, or by `1 ./ b.weights` when
built via [`mass_operator`](@ref) for a non-uniform periodic [`MSplineBasis`](@ref)). The check
that this vector spans the kernel, the minor that drops the first degree of freedom and the
projections of the solve are those of [`FactorizedMass`](@ref). Dropping the first row and
column keeps the matrix banded modulo ``N - 1``, with the same bandwidth.

An argument that is not strided goes through a buffer the operator owns, so one operator is
not to be shared between threads.
"""
struct CyclicBandedMass{T, MT, K} <: MassOperator{T}
    M::MT
    fact::CyclicBandedLU{T}
    k::Vector{T}
    buf::Vector{T}

    Base.@constprop :aggressive function CyclicBandedMass(M::MT;
            kernel = :reject) where {T, MT <: AbstractMatrix{T}}
        if kernel === :reject
            err = ArgumentError(
                "the mass matrix is not positive definite; the quadrature is too coarse to " *
                "resolve the basis")
            F = _cyclic_banded_lu(M, err)
            all(p -> real(p) > 0, _pivots(F)) || throw(err)
            R = eltype(F)
            return new{R, MT, :reject}(M, F, R[], Vector{R}(undef, size(M, 1)))
        elseif kernel === :project
            return CyclicBandedMass(_ProjectKernel(), M, ones(T, size(M, 2)))
        end
        throw(_not_a_kernel_mode(kernel))
    end

    function CyclicBandedMass(::_ProjectKernel, M::MT,
            v::AbstractVector) where {T, MT <: AbstractMatrix{T}}
        k = _check_constant_kernel(M, v)
        F = _cyclic_banded_lu(M[2:end, 2:end], _singular_beyond_the_constants())
        # The rule of `_check_definite_minor`, on the pivots rather than on the diagonal of a
        # Cholesky factor, which holds their square roots.
        d = _pivots(F)
        R = eltype(F)
        lo, hi = extrema(real, d)
        lo > length(d) * eps(real(R)) * hi || throw(_singular_beyond_the_constants())
        return new{R, MT, :project}(M, F, k, Vector{R}(undef, size(M, 1)))
    end
end

# A zero pivot stops the factorisation. For these matrices it is the verdict of a pivot that
# is not positive, so it raises the same error.
function _cyclic_banded_lu(A, err)
    try
        return CyclicBandedLU(A)
    catch e
        e isa ZeroPivotException || rethrow()
        throw(err)
    end
end

# The pivots of an LU without pivoting: the diagonal of U₁₁, then that of the LU of the Schur
# complement. For a symmetric matrix they are all positive exactly when it is positive definite.
# Those of a Hermitian matrix are real but for rounding, so the checks read their real parts.
_pivots(F::CyclicBandedLU) = [F.band[F.k + 1, :]; diag(F.S)]

@doc raw"""
    Circulant(c)

The ``n \times n`` circulant matrix whose first column is `c`, stored as that column alone:
``C_{ij} = c_{(i - j) \bmod n + 1}``.

A representation, not an arithmetic type. It exists so that a caller holding a circulant
matrix it can *describe* in ``O(n)`` — a periodic assembly, or such an assembly plus a
rank-one shift — can hand [`CirculantMass`](@ref) that description instead of materialising
``n^2`` entries for it to read one column back out of. `getindex`, `size` and `Matrix` are
what it provides; `Matrix` materialises, and is the way out when something downstream really
does want the whole matrix.

The column is copied, so a later mutation of the caller's vector cannot leave the operator's
stored eigenvalues describing a different matrix from the one `mass_matrix` reports.

```jldoctest
julia> C = SimpleSplines.Circulant([2.0, 1.0, 0.0, 1.0]);

julia> size(C), C[1, 1], C[2, 1], C[1, 2]
((4, 4), 2.0, 1.0, 1.0)

julia> Matrix(C)
4×4 Matrix{Float64}:
 2.0  1.0  0.0  1.0
 1.0  2.0  1.0  0.0
 0.0  1.0  2.0  1.0
 1.0  0.0  1.0  2.0
```
"""
struct Circulant{T} <: AbstractMatrix{T}
    c::Vector{T}

    function Circulant(c::AbstractVector{T}) where {T}
        isempty(c) && throw(ArgumentError(
            "a circulant matrix is described by a nonempty first column"))
        # `Vector{T}(c)` copies whatever it is given, including a `Vector`, which is the
        # point: see the docstring.
        new{T}(Vector{T}(c))
    end
end

Base.size(C::Circulant) = (length(C.c), length(C.c))

Base.@propagate_inbounds function Base.getindex(C::Circulant, i::Integer, j::Integer)
    @boundscheck checkbounds(C, i, j)
    return @inbounds C.c[mod1(i - j + 1, length(C.c))]
end

@doc raw"""
    CirculantMass(M, n; kernel = :reject, rtol = sqrt(eps(T)))
    CirculantMass(c::AbstractVector, n; kernel = :reject)

The mass matrix of a uniform periodic mesh, represented by the eigenvalues of its circulant
structure: a [`SpectralOperator`](@ref) whose symbol is their reciprocals.

On a uniform mesh every basis function is a translate of one cardinal spline, so
``\mathbb{M}_{kl}`` depends only on ``k - l \bmod N`` and

```math
\mathbb{M} = F^{*} \operatorname{diag}(\hat{c}) F ,
\qquad \hat{c} = \mathcal{F}(\mathbb{M}_{:,1}) ,
```

with ``F`` the discrete Fourier transform. A solve is therefore a forward transform, a
pointwise multiplication by the reciprocals of ``\hat{c}``, and an inverse transform.

The plans are created once, at construction, and the buffers are preallocated, so a solve
allocates nothing beyond its result. `\` allocates the result; [`mass_solve!`](@ref) does
not. A real right-hand side of any stride and of any element type that converts to `T` is
solved, and a complex one through its real and imaginary parts, into a complex result. The
buffers are fields of the operator, so one operator is not to be shared between threads.

The operator computes in `T = float(eltype(M))`, which is `Float32` or `Float64`, the types
FFTW transforms: an integer matrix is solved in `Float64`. Any other element type, such as
`Float16`, `BigFloat` or a complex one, raises an `ArgumentError`; [`mass_operator`](@ref)
gives such a matrix a [`CyclicBandedMass`](@ref).

The first column is read from the assembled matrix rather than recomputed, and the
construction checks that the matrix really is circulant — a silent mismatch here would give
wrong answers on every mesh that is uniform by accident rather than by construction. `rtol`
is the tolerance of that check, *relative* to the largest entry of the first column, so that
the verdict survives a rescaling of the assembly and holds in every element type.

**The second form takes the first column itself**, wrapped in a [`Circulant`](@ref). That is
the whole matrix, because a circulant matrix is its first column, and it is what a caller
that can describe its operator in ``O(n)`` should pass: the matrix form makes it build ``n^2``
entries for this constructor to read ``n`` of them back out, and then keeps them for the life
of the operator. The circulance check has nothing to verify on it, so the path is ``O(n)`` in
construction as well as in storage, and `rtol` is accepted only by the matrix form because
only there is there anything to compare. `mass_matrix` of such an operator returns the
[`Circulant`](@ref); `Matrix` of it materialises.

`kernel = :project` accepts a matrix that is singular with the constants in its kernel, and
gives the constant mode a zero factor instead of an infinite one. That is the Moore–Penrose
pseudoinverse: the solve drops the constant component of the right-hand side and returns the
solution that has none of it. The transform does the whole of the work, so nothing is added
to the matrix and nothing is taken out of it. This is what makes a periodic stiffness matrix
usable here, and it is the rule an FFT Poisson solver applies when it sets the ``k = 0``
factor to zero rather than dividing by it.

The deflation lives entirely in the stored reciprocal eigenvalues, so the type carries no
kernel-mode parameter and there is one [`mass_solve!`](@ref) for both modes.
[`FactorizedMass`](@ref) and [`CyclicBandedMass`](@ref) carry such a parameter because there
the two modes are two different solves, and the parameter is what selects between them.
"""
struct CirculantMass{T, MT, ST <: SpectralOperator{T, 1}} <: MassOperator{T}
    M::MT
    spectral::ST

    function CirculantMass(M::MT, n::Integer; rtol = sqrt(eps(_circulant_eltype(M))),
            kernel = :reject) where {MT <: AbstractMatrix}
        T = _circulant_eltype(M)
        size(M) == (n, n) || throw(DimensionMismatch(
            "the mass matrix is $(size(M, 1))×$(size(M, 2)) but n = $(n)"))
        c = Vector{T}(M[:, 1])

        # Verify rather than assume. A matrix that is banded but not circulant would still
        # produce plausible numbers through the transform, and the failure would show up
        # much later as a wrong conservation law. The check returns a bound on how far `M`
        # is from the circulant of `c`, which the eigenvalue cutoff below takes into account.
        defect = _check_circulant(M, c, Int(n), rtol)

        ĉ⁻¹ = _reciprocal_eigenvalues(_rfft_plan(c) * c, Int(n), kernel, defect)
        spectral = SpectralOperator(ĉ⁻¹, (Int(n),))
        new{T, MT, typeof(spectral)}(M, spectral)
    end
end

# Whether FFTW transforms the matrices of element type `S`: a concrete real type whose `float`
# is Float32 or Float64. An abstract `S`, such as `Any` or `Number`, fixes no type to compute
# in, whatever the entries hold.
_transforms(S::Type) = S <: Real && isconcretetype(S) && float(S) <: _FFTWReal

# The element type a CirculantMass of `M` computes in. It refuses any other element type
# before anything else reads `M`, the default `rtol` included.
function _circulant_eltype(M::AbstractMatrix)
    _transforms(eltype(M)) || throw(ArgumentError(
        "CirculantMass transforms Float32 and Float64, not $(eltype(M)); a mass matrix " *
        "of this element type takes a CyclicBandedMass"))
    return float(eltype(M))
end

function CirculantMass(c::AbstractVector, n::Integer; kernel = :reject)
    CirculantMass(Circulant(c), n; kernel)
end

# The solve multiplies by these rather than dividing by the eigenvalues themselves. It moves
# n ÷ 2 + 1 divisions out of every solve and into the construction, and it is what lets the
# kernel carry a zero factor rather than a branch in the inner loop.
#
# One tolerance decides both modes, and it is *relative* to the largest eigenvalue: an
# absolute bound calls a singular matrix invertible whenever its entries are large enough --
# a periodic stiffness matrix has `|ĉ₀| ≈ 10⁻¹⁴` rather than zero, and the solve that follows
# divides by it.
#
# The cutoff is the larger of two bounds. The first is the rounding of the transform, which
# grows like `log₂ n`. On the columns that `SplineQuadrature` assembles, degrees 1 to 5 and n up
# to 16384 (4096 in `Float64`), every eigenvalue comes out within `0.5 log₂ n` eps of its value
# in wider precision; `2 log₂(2n)` sits at least 4.29 times above that, and 5 times at n = 16
# (`scripts/circulant_eigenvalue_noise.jl`). The second is `defect`, the bound from
# `_check_circulant` on the spectral norm of `M` minus the circulant of its first column. The
# transform sees only that circulant, and every singular value of `M` lies within `defect` of
# one of its eigenvalues, so an eigenvalue below `defect` may belong to a singular `M`. A
# matrix circulant only to rounding, such as an assembly on a `GeneralMesh` with uniform
# breakpoints, has a defect of 69 eps of the largest eigenvalue or more; the package's own
# uniform assembly has one below 2 eps, and keeps the first bound
# (`scripts/circulant_defect_margin.jl`). Below the cutoff, an eigenvalue is not
# distinguishable from zero, for any matrix that reaches this function.
function _reciprocal_eigenvalues(ĉ::Vector{Complex{T}}, n::Int, kernel, defect::T) where {T}
    tol = max(2 * T(log2(2n)) * eps(T) * maximum(abs, ĉ), defect)
    if kernel === :reject
        all(x -> abs(x) > tol, ĉ) || throw(ArgumentError(
            "the circulant mass matrix has a zero eigenvalue and is not invertible; pass " *
            "kernel = :project to solve in the complement of the kernel instead"))
        return inv.(ĉ)
    elseif kernel === :project
        # The constant mode is ĉ[1] and nothing else, so this deflates the same subspace the
        # factorised representation deflates, and it verifies that the subspace is the whole
        # of the kernel rather than zeroing whichever mode happens to come out small.
        abs(ĉ[1]) ≤ tol || throw(ArgumentError(
            "kernel = :project deflates the constants, but the constant mode of this " *
            "matrix has eigenvalue $(abs(ĉ[1])); its kernel is not what the projection " *
            "assumes"))
        all(x -> abs(x) > tol, @view ĉ[2:end]) || throw(ArgumentError(
            "the matrix is singular beyond the constants, or not distinguishable from such a " *
            "matrix: a second mode of the transform is below the cutoff as well"))
        return [i == 1 ? zero(z) : inv(z) for (i, z) in enumerate(ĉ)]
    end
    throw(_not_a_kernel_mode(kernel))
end

function _not_circulant(rtol)
    ArgumentError(
        "the mass matrix is not circulant to a relative tolerance of $(rtol); a " *
        "CirculantMass is only valid on a uniform mesh")
end

# `rtol` is relative to the largest entry of the first column, so the verdict does not change
# when the assembly is scaled. It defaults to `sqrt(eps(T))`, which is what makes the question
# answerable in every element type: the residual of a genuinely circulant assembly is
# rounding, at most 180·eps of that scale, while a graded mesh misses by 6e-2 of it
# (`scripts/mass_tolerance_margins.jl`). An absolute default instead fixes the answer to one
# element type -- at 1e-10 no `Float32` assembly is circulant at all, since `Float32` rounding
# alone exceeds it.
#
# Each method returns the defect: a bound on the spectral norm of `E = M - C`, with `C` the
# circulant of `c`. It is `sqrt(‖E‖₁ ‖E‖∞)`, the largest column sum and the largest row sum of
# `|E|`, which bounds `‖E‖₂` from above (Hölder). The two roots are taken before the product,
# which would exceed `floatmax(T)` on a mesh of huge width.
#
# The generic check: every entry against the first column. Quadratic, which for a dense
# matrix is what the question costs.
function _check_circulant(M::AbstractMatrix, c::Vector{T}, n::Int, rtol) where {T}
    tol = rtol * maximum(abs, c)
    rowsum = zeros(T, n)
    colmax = zero(T)
    for j in 2:n
        colsum = zero(T)
        for i in 1:n
            e = abs(M[i, j] - c[mod1(i - j + 1, n)])
            e ≤ tol || throw(_not_circulant(rtol))
            colsum += e
            rowsum[i] += e
        end
        colmax = max(colmax, colsum)
    end
    return sqrt(colmax) * sqrt(maximum(rowsum))
end

# A `Circulant` is circulant by construction — there is no entry that could disagree with the
# column, because there is no entry stored apart from the column. Skipping the check is not a
# shortcut here but the reason the vector path is O(n): the generic method would probe all n²
# positions through `getindex` and put the quadratic cost back.
_check_circulant(::Circulant, ::Vector{T}, ::Int, rtol) where {T} = zero(T)

# The sparse check visits only the stored entries. Within a column the row indices are
# distinct and r = mod1(i-j+1, n) is a bijection on 1:n, so counting the stored entries whose
# predicted value is above the tolerance and comparing that count with the number of such
# entries in `c` covers the *unstored* positions as well: a column missing one of them cannot
# reach the count. Both directions in O(nnz), where probing all n^2 positions of a sparse
# matrix one `getindex` at a time is quadratic.
#
# The defect also counts the unstored positions. One holds `-cᵣ`, and the count guarantees
# `|cᵣ| ≤ tol` there. Each row and each column meets every `r` once, so the unstored positions
# of a row or a column add `small`, the sum of those `|cᵣ|`, less the `|cᵣ|` of its stored ones.
function _check_circulant(M::SparseMatrixCSC, c::Vector{T}, n::Int, rtol) where {T}
    tol = rtol * maximum(abs, c)
    rows = rowvals(M)
    vals = nonzeros(M)
    expected = count(x -> abs(x) > tol, c)
    small = sum(x -> abs(x) > tol ? zero(T) : abs(x), c)
    rowsum = fill(small, n)
    colmax = zero(T)

    for j in 1:n
        hits = 0
        colsum = small
        for t in nzrange(M, j)
            cᵣ = c[mod1(rows[t] - j + 1, n)]
            e = abs(vals[t] - cᵣ)
            e ≤ tol || throw(_not_circulant(rtol))
            if abs(cᵣ) > tol
                hits += 1
            else
                e -= abs(cᵣ)
            end
            colsum += e
            rowsum[rows[t]] += e
        end
        hits == expected || throw(_not_circulant(rtol))
        colmax = max(colmax, colsum)
    end
    return sqrt(colmax) * sqrt(max(maximum(rowsum), zero(T)))
end

"""
    mass_matrix(op::MassOperator)

The assembled mass matrix behind the operator.
"""
mass_matrix(op::MassOperator) = op.M

Base.size(op::MassOperator, args...) = size(op.M, args...)
Base.Matrix(op::MassOperator) = Matrix(op.M)

@doc raw"""
    mass_solve!(y, op::MassOperator, x)

Solve ``\mathbb{M} y = x`` in place. `y` and `x` may alias.

Attached to the function rather than to either method, so that the two representations of
[`MassOperator`](@ref) share one piece of documentation and a cross-reference to the name
resolves.
"""
function mass_solve! end

# CHOLMOD factors do not implement an in-place `ldiv!`, so this one allocates a temporary.
# The `PolarSplineQuadrature` constructor builds it, for a matrix that is neither circulant nor
# banded modulo N, by calling `FactorizedMass` itself; `mass_operator(M, basis)` gives every
# 1D basis one of the other three.
function mass_solve!(y::AbstractVector, op::FactorizedMass{T, MT, FT, :reject},
        x::AbstractVector) where {T, MT, FT}
    copyto!(y, op.fact \ x)
    return y
end

# The unit vector `k = op.k` spans the kernel, so the right-hand side determines a solution
# only after projecting out its component along `k`, and determines it only up to a multiple
# of `k`. The first degree of freedom is the one the factorisation dropped (with `k[1] ≠ 0`):
# setting `y[1] = 0` picks one solution of `M y = x - (k⋅x) k`, and projecting out `(k⋅y) k`
# afterwards picks the unique solution in `k^⊥`. Both projections are O(N), and materialising
# the projected minor right-hand side before writing `y` keeps `y === x` aliasing safe.
function mass_solve!(y::AbstractVector, op::FactorizedMass{T, MT, FT, :project},
        x::AbstractVector) where {T, MT, FT}
    k = op.k
    n = length(k)
    Base.require_one_based_indexing(x, y)
    length(x) == n || throw(DimensionMismatch(
        "mass_solve!: x has length $(length(x)), expected $(n)"))
    length(y) == n || throw(DimensionMismatch(
        "mass_solve!: y has length $(length(y)), expected $(n)"))
    α = dot(k, x)
    ŷ = op.fact \ @views(x[2:n] .- α .* k[2:n])
    y[1] = zero(eltype(y))
    copyto!(view(y, 2:n), ŷ)
    β = dot(k, y)
    y .-= β .* k
    return y
end

# LAPACK's banded solve addresses its argument as contiguous memory. The banded LAPACK wrapper
# does not check, so a stride-2 view returns wrong values and writes into the parent entries
# the view skips. A non-contiguous argument therefore goes through a buffer the operator owns,
# which keeps the solve allocation-free on it, and a contiguous one goes straight through.
_contiguous(v::StridedVector) = stride(v, 1) == 1
_contiguous(::AbstractVector) = false

# The banded factor does implement an in-place `ldiv!`, so this path allocates nothing. Only a
# result of the factor's own element type reaches LAPACK; any other one takes the generic
# triangular solve, which handles any stride and which the real buffer could not hold.
function mass_solve!(y::AbstractVector, op::BandedMass{T}, x::AbstractVector) where {T}
    n = length(op.buf)
    length(x) == n || throw(DimensionMismatch(
        "mass_solve!: x has length $(length(x)), expected $(n)"))
    length(y) == n || throw(DimensionMismatch(
        "mass_solve!: y has length $(length(y)), expected $(n)"))
    if _contiguous(y) || eltype(y) !== T
        y === x || copyto!(y, x)
        ldiv!(op.fact, y)
    else
        op.buf .= x
        y .= ldiv!(op.fact, op.buf)
    end
    return y
end

# The factor's `ldiv!` is a loop over indices, so it solves in place in any strided vector,
# of any stride and any element type, a complex one included. Another vector goes through the
# buffer of element type `T`, and through a vector allocated for the call where the element
# type of the right-hand side is wider than `T`, such as a complex one.
function mass_solve!(y::AbstractVector, op::CyclicBandedMass{T},
        x::AbstractVector) where {T}
    Base.require_one_based_indexing(x, y)
    n = length(op.buf)
    length(x) == n || throw(DimensionMismatch(
        "mass_solve!: x has length $(length(x)), expected $(n)"))
    length(y) == n || throw(DimensionMismatch(
        "mass_solve!: y has length $(length(y)), expected $(n)"))
    if y isa StridedVector
        y === x || copyto!(y, x)
        _solve!(op, y)
    elseif promote_type(T, eltype(x)) === T
        op.buf .= x
        y .= _solve!(op, op.buf)
    else
        y .= _solve!(op, collect(promote_type(T, eltype(x)), x))
    end
    return y
end

_solve!(op::CyclicBandedMass{T, MT, :reject}, y) where {T, MT} = ldiv!(op.fact, y)

# The solve of `FactorizedMass{…, :project}`, in place: `y` holds the right-hand side `x` on
# entry, `y[2:n]` becomes the minor's right-hand side of `x - (k⋅x) k`, and the solution is
# projected onto the complement of `k` at the end.
function _solve!(op::CyclicBandedMass{T, MT, :project}, y) where {T, MT}
    k = op.k
    α = dot(k, y)
    y[1] = zero(eltype(y))
    @views y[2:end] .-= α .* k[2:end]
    ldiv!(op.fact, view(y, 2:length(y)))
    β = dot(k, y)
    y .-= β .* k
    return y
end

# The spectral operator multiplies by the reciprocal eigenvalues. It takes a real argument of
# any stride and of any element type that converts to `T`, and a complex one through its real
# and imaginary parts, and it refuses a complex argument with a real result before it writes
# anything. The lengths are checked here so that the message names the solve.
function mass_solve!(y::AbstractVector, op::CirculantMass, x::AbstractVector)
    n = size(op, 1)
    length(x) == n || throw(DimensionMismatch(
        "mass_solve!: x has length $(length(x)), expected $(n)"))
    length(y) == n || throw(DimensionMismatch(
        "mass_solve!: y has length $(length(y)), expected $(n)"))
    return mul!(y, op.spectral, x)
end

function LinearAlgebra.ldiv!(y::AbstractVector, op::MassOperator, x::AbstractVector)
    mass_solve!(y, op, x)
end
LinearAlgebra.ldiv!(op::MassOperator, x::AbstractVector) = mass_solve!(x, op, x)

function Base.:\(op::MassOperator, x::AbstractVector)
    mass_solve!(similar(x, promote_type(eltype(op), eltype(x))), op, x)
end

function Base.:\(op::MassOperator, X::AbstractMatrix)
    Y = similar(X, promote_type(eltype(op), eltype(X)))
    for j in axes(X, 2)
        mass_solve!(view(Y, :, j), op, view(X, :, j))
    end
    return Y
end

@doc raw"""
    mass_operator(M, basis; kernel = :reject)

Build the [`MassOperator`](@ref) appropriate to `basis`: a [`CirculantMass`](@ref) for a
periodic basis on a [`UniformMesh`](@ref) where `float(eltype(M))` is `Float32` or `Float64`,
a [`CyclicBandedMass`](@ref) for a periodic basis on any other mesh or of any other element
type, and a [`BandedMass`](@ref) for a bounded basis — clamped or recombined — whose mass
matrix has no seam to wrap across.

`kernel = :project` passes the deflation on to whichever of the two periodic representations
is chosen, so that a caller with a singular assembly says what it wants rather than which
representation implements it. For a non-uniform periodic [`MSplineBasis`](@ref), the
constant function has coefficient vector `1 ./ b.weights`, which is passed to
[`CyclicBandedMass`](@ref) as the kernel vector. See [`MassOperator`](@ref) for what the
deflation means and each representation for how it is done.

!!! note "Circulance is a property of the basis, not of the mesh"
    A uniform mesh is necessary but not sufficient. The mass matrix is circulant only when
    every basis function is a translate of one cardinal spline, which needs the *periodic*
    closure as well: a clamped basis on a uniform mesh has ``p`` boundary functions at each
    end that are not translates of anything, and its mass matrix is banded but not circulant.
    Dispatching on the mesh alone would take the Fourier path for a clamped basis and get
    wrong answers everywhere except in [`CirculantMass`](@ref)'s own verification, which
    would reject it.
"""
function mass_operator(M::AbstractMatrix, b::AbstractBSplineBasis; kernel = :reject)
    # A name that is not a mode at all is reported as such. Reaching for the basis first would
    # say that `kernel = :ignore` is implemented for a periodic basis, which it is not.
    kernel === :project && throw(ArgumentError(
        "kernel = :project is implemented for a periodic basis only; a bounded basis takes " *
        "the banded representation, which carries no deflation"))
    kernel === :reject || throw(_not_a_kernel_mode(kernel))
    # Checked here, because BandedMass reads its size off `M` and knows no basis.
    size(M) == (nbasis(b), nbasis(b)) || throw(DimensionMismatch(
        "the mass matrix is $(size(M, 1))×$(size(M, 2)) but n = $(nbasis(b))"))
    return BandedMass(M)
end

function mass_operator(M::AbstractMatrix, b::PeriodicBSplineBasis; kernel = :reject)
    # Checked here, because CyclicBandedMass reads its size off `M` and knows no basis.
    size(M) == (nbasis(b), nbasis(b)) || throw(DimensionMismatch(
        "the mass matrix is $(size(M, 1))×$(size(M, 2)) but n = $(nbasis(b))"))
    mesh(b) isa UniformMesh && _transforms(eltype(M)) ?
    CirculantMass(M, nbasis(b); kernel) : CyclicBandedMass(M; kernel)
end

Base.@constprop :aggressive function mass_operator(M::AbstractMatrix, b::MSplineBasis;
        kernel = :reject)
    p = parent(b)
    if p isa PeriodicBSplineBasis && !(mesh(p) isa UniformMesh)
        size(M) == (nbasis(b), nbasis(b)) || throw(DimensionMismatch(
            "the mass matrix is $(size(M, 1))×$(size(M, 2)) but n = $(nbasis(b))"))
        if kernel === :reject
            return CyclicBandedMass(M; kernel = :reject)
        elseif kernel === :project
            return CyclicBandedMass(_ProjectKernel(), M, inv.(b.weights))
        end
        throw(_not_a_kernel_mode(kernel))
    end
    return mass_operator(M, p; kernel)
end

@doc raw"""
    mass_operator(c::AbstractVector, b::PeriodicBSplineBasis; kernel = :reject)

Build the [`CirculantMass`](@ref) of the circulant matrix whose **first column** is `c`. Where
`float(eltype(c))` is not `Float32` or `Float64`, the types FFTW transforms, build the
[`CyclicBandedMass`](@ref) of the same circulant matrix, stored sparse, instead.

This is the ``O(n)`` entry point for a caller that can describe its operator without
materialising it. A periodic stiffness matrix shifted by the rank-one mean projector is the
case it exists for: ``S + \mathbb{1}\mathbb{1}^T/n`` is circulant like ``S``, with first
column `S[:, 1] .+ inv(n)`, but forming it fills an ``O(n)`` sparse matrix into an ``O(n^2)``
dense one.

The ``O(n)`` holds for the [`CirculantMass`](@ref). The [`CyclicBandedMass`](@ref) stores the
circulant with ``n`` entries per nonzero entry of `c`, and its factorisation has the cost of
the cyclic half-bandwidth ``k`` of `c`, ``O(nk^2)`` with ``O(nk)`` storage. A column with no
zero entry, such as the shifted one above, has ``k = n ÷ 2``.

```julia
S = stiffness_matrix(SplineQuadrature(b))
# a CirculantMass in Float32 or Float64: O(n), where the matrix form is O(n²)
mass_operator(S[:, 1] .+ inv(size(S, 1)), b)
```

Only a [`UniformMesh`](@ref) is accepted. A first column describes the whole matrix only when
the matrix is circulant, and on any other mesh it is not — so this raises rather than falling
through to [`CyclicBandedMass`](@ref), which would read the vector as something it is not.
"""
Base.@constprop :aggressive function mass_operator(
        c::AbstractVector, b::PeriodicBSplineBasis;
        kernel = :reject)
    mesh(b) isa UniformMesh || throw(ArgumentError(
        "a first column describes a mass matrix only when the matrix is circulant, which " *
        "needs a uniform mesh; this basis is on a $(nameof(typeof(mesh(b)))), where the " *
        "assembly is banded modulo N but not circulant. Pass the assembled matrix instead, " *
        "which takes the cyclic banded representation"))
    length(c) == nbasis(b) || throw(DimensionMismatch(
        "the first column has length $(length(c)) but n = $(nbasis(b))"))
    _transforms(eltype(c)) ? CirculantMass(c, nbasis(b); kernel) :
    CyclicBandedMass(_sparse_circulant(c); kernel)
end

# The circulant of `c` with only the nonzero entries of `c` stored: `n` per nonzero entry, which
# the sparse methods of the bandwidth, the scatter and the kernel check visit in place of all
# `n²` positions of a `Circulant`.
function _sparse_circulant(c::AbstractVector)
    n = length(c)
    r = findall(!iszero, c)
    Is = [mod1(j + i - 1, n) for i in r for j in 1:n]
    Js = [j for _ in r for j in 1:n]
    Vs = [c[i] for i in r for _ in 1:n]
    return sparse(Is, Js, Vs, n, n)
end
