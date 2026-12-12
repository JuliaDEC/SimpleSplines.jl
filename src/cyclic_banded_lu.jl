
@doc raw"""
    CyclicBandedLU(A, k = cyclic bandwidth of A)

The LU factorisation **without pivoting** of an ``n \times n`` matrix that is banded modulo
``n``: ``A_{ij} = 0`` unless ``\min(|i - j|, n - |i - j|) \le k``. This is the structure of
every assembly on a periodic spline basis of degree ``p`` (with ``k = p``), on any mesh, and of
any linear combination of such assemblies, real or complex.

With ``m = n - k`` the matrix is split into a banded leading block and a border,

```math
A = \begin{pmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{pmatrix}
  = \begin{pmatrix} L_{11} & 0 \\ Z & L_{22} \end{pmatrix}
    \begin{pmatrix} U_{11} & W \\ 0 & U_{22} \end{pmatrix} ,
\qquad
W = L_{11}^{-1} A_{12} , \quad Z = A_{21} U_{11}^{-1} , \quad
L_{22} U_{22} = A_{22} - Z W ,
```

where ``A_{11}`` (``m \times m``) has half-bandwidth ``k`` and no wrap-around entries, and the
Schur complement ``A_{22} - Z W`` is a dense ``k \times k`` matrix. The factorisation costs
``O(n k^2)`` and a solve ``O(n k)``, both in the element type of the factorisation, so that a
`Complex{Float32}` matrix is factorised in `Complex{Float32}`. `lu!(F, A)` refactorises a
matrix of the same size and bandwidth in place, and `ldiv!` solves in place, for a vector or a
matrix of right-hand sides; neither allocates.

Without pivoting the factorisation exists exactly when every leading principal submatrix of
``A`` is nonsingular. That holds for a symmetric positive-definite matrix, and for
``A = M + c V`` with ``M`` symmetric positive definite, ``V`` real symmetric and
``\operatorname{Im} c \ne 0``: the leading block of order ``j`` is
``M_j^{1/2} (I + c \hat{V}_j) M_j^{1/2}`` with ``\hat{V}_j`` real symmetric, whose eigenvalues
``1 + c\lambda`` satisfy ``|1 + c\lambda| \ge |\operatorname{Im} c| / |c|`` for every real
``\lambda``. A zero or non-finite pivot throws.

A stored entry of a sparse `A`, or a nonzero entry of any other `A`, outside the cyclic band of
half-bandwidth `k` throws as well, rather than being dropped. A `SparseMatrixCSC` is read
through its stored entries, and any other `A` entry by entry, in ``O(n^2)``.
"""
struct CyclicBandedLU{T} <: Factorization{T}
    n::Int
    k::Int
    # (2k + 1) × (n - k): the band of A₁₁ by columns, band[k + 1 + i - j, j] = A₁₁[i, j], then
    # the multipliers of L₁₁ below the diagonal row and U₁₁ on and above it
    band::Matrix{T}
    W::Matrix{T}  # (n - k) × k: A₁₂, then L₁₁⁻¹ A₁₂
    Z::Matrix{T}  # k × (n - k): A₂₁, then A₂₁ U₁₁⁻¹
    S::Matrix{T}  # k × k: A₂₂, then the LU of A₂₂ - Z W, multipliers below the diagonal
end

function CyclicBandedLU(A::AbstractMatrix{TA},
        k::Integer = _cyclic_bandwidth(A)) where {TA}
    n = LinearAlgebra.checksquare(A)
    0 ≤ k < n || throw(ArgumentError(
        "the half-bandwidth must satisfy 0 ≤ k < n, got k = $(k) for n = $(n)"))
    T = float(TA)
    m = n - k
    F = CyclicBandedLU{T}(n, k, Matrix{T}(undef, 2k + 1, m), Matrix{T}(undef, m, k),
        Matrix{T}(undef, k, m), Matrix{T}(undef, k, k))
    return lu!(F, A)
end

Base.size(F::CyclicBandedLU) = (F.n, F.n)
Base.size(F::CyclicBandedLU, i::Integer) = i ≤ 2 ? size(F)[i] : 1

function _cyclic_distance(i, j, n)
    d = abs(i - j)
    return min(d, n - d)
end

# Like `_bandwidth`: the stored entries of a sparse matrix, the nonzero ones of any other.
function _cyclic_bandwidth(A::SparseMatrixCSC)
    n = size(A, 1)
    rows = rowvals(A)
    k = 0
    for j in axes(A, 2), t in nzrange(A, j)

        k = max(k, _cyclic_distance(rows[t], j, n))
    end
    return k
end

function _cyclic_bandwidth(A::AbstractMatrix)
    n = size(A, 1)
    k = 0
    for j in axes(A, 2), i in axes(A, 1)

        iszero(A[i, j]) || (k = max(k, _cyclic_distance(i, j, n)))
    end
    return k
end

"""
    lu!(F::CyclicBandedLU, A)

Refactorise `A`, of the size and cyclic bandwidth `F` was built for, into `F`, in place.
"""
function LinearAlgebra.lu!(F::CyclicBandedLU{T}, A::AbstractMatrix) where {T}
    Base.require_one_based_indexing(A)
    size(A) == size(F) || throw(DimensionMismatch(
        "lu!: A is $(size(A, 1))×$(size(A, 2)), the factorisation is $(F.n)×$(F.n)"))
    fill!(F.band, zero(T))
    fill!(F.W, zero(T))
    fill!(F.Z, zero(T))
    fill!(F.S, zero(T))
    _scatter!(F, A)
    _factorize!(F)
    return F
end

function _scatter!(F::CyclicBandedLU, A::SparseMatrixCSC)
    rows = rowvals(A)
    vals = nonzeros(A)
    for j in axes(A, 2), t in nzrange(A, j)

        _store!(F, rows[t], j, vals[t], true)
    end
    return F
end

function _scatter!(F::CyclicBandedLU, A::AbstractMatrix)
    for j in axes(A, 2), i in axes(A, 1)

        _store!(F, i, j, A[i, j], false)
    end
    return F
end

@inline function _store!(F::CyclicBandedLU, i, j, v, stored::Bool)
    n, k = F.n, F.k
    m = n - k
    if _cyclic_distance(i, j, n) > k
        (stored || !iszero(v)) && _throw_outside_band(i, j, k)
    elseif i ≤ m && j ≤ m
        @inbounds F.band[k + 1 + i - j, j] = v
    elseif i ≤ m
        @inbounds F.W[i, j - m] = v
    elseif j ≤ m
        @inbounds F.Z[i - m, j] = v
    else
        @inbounds F.S[i - m, j - m] = v
    end
    return nothing
end

@noinline function _throw_outside_band(i, j, k)
    throw(ArgumentError(
        "lu!: A[$(i), $(j)] lies outside the cyclic band of half-bandwidth $(k)"))
end

@noinline function _throw_pivot(p, j)
    iszero(p) && throw(ZeroPivotException(j))
    throw(ArgumentError("lu!: the pivot in column $(j) is $(p)"))
end

@inline _check_pivot(p, j) = (iszero(p) || !isfinite(p)) && _throw_pivot(p, j)

function _factorize!(F::CyclicBandedLU{T}) where {T}
    (; n, k, band, W, Z, S) = F
    m = n - k
    d = k + 1
    @inbounds begin
        # A₁₁ = L₁₁ U₁₁: right-looking, column by column, within the band
        for j in 1:m
            p = band[d, j]
            _check_pivot(p, j)
            last = min(j + k, m)
            for i in (j + 1):last
                band[d + i - j, j] /= p
            end
            for jj in (j + 1):last
                u = band[d + j - jj, jj]
                for i in (j + 1):last
                    band[d + i - jj, jj] -= band[d + i - j, j] * u
                end
            end
        end
        # W = L₁₁⁻¹ A₁₂
        for c in 1:k, j in 1:m

            w = W[j, c]
            for i in (j + 1):min(j + k, m)
                W[i, c] -= band[d + i - j, j] * w
            end
        end
        # Z = A₂₁ U₁₁⁻¹, solving Z U₁₁ = A₂₁ column by column
        for j in 1:m
            u = band[d, j]
            for r in 1:k
                Z[r, j] /= u
            end
            for jj in (j + 1):min(j + k, m)
                ujj = band[d + j - jj, jj]
                for r in 1:k
                    Z[r, jj] -= Z[r, j] * ujj
                end
            end
        end
    end
    # the Schur complement, and its dense LU
    mul!(S, Z, W, -one(T), one(T))
    @inbounds for j in 1:k
        p = S[j, j]
        _check_pivot(p, m + j)
        for i in (j + 1):k
            S[i, j] /= p
        end
        for jj in (j + 1):k
            u = S[j, jj]
            for i in (j + 1):k
                S[i, jj] -= S[i, j] * u
            end
        end
    end
    return F
end

# `ldiv!` takes a strided argument only: a wider one is ambiguous with the `ldiv!` methods that
# ArrayLayouts defines on `Factorization`. LinearAlgebra's `\` copies its argument with
# `similar`, which keeps a sparse array, and a wrapper of one, sparse. So `\` copies every
# right-hand side into a dense `Array`, as the solution is in any case.
function Base.:\(F::CyclicBandedLU, B::AbstractVecOrMat)
    Base.require_one_based_indexing(B)
    return ldiv!(F, Array{float(promote_type(eltype(F), eltype(B)))}(B))
end

# breaks the tie with LinearAlgebra's `\(::Factorization{T}, ::VecOrMat{Complex{T}})`
function Base.:\(F::CyclicBandedLU{T},
        B::VecOrMat{Complex{T}}) where {T <: Union{Float32, Float64}}
    return invoke(\, Tuple{CyclicBandedLU, AbstractVecOrMat}, F, B)
end

function LinearAlgebra.ldiv!(F::CyclicBandedLU, B::StridedVecOrMat)
    Base.require_one_based_indexing(B)
    size(B, 1) == F.n || throw(DimensionMismatch(
        "ldiv!: B has $(size(B, 1)) rows, the factorisation is $(F.n)×$(F.n)"))
    (; n, k, band, W, Z, S) = F
    m = n - k
    d = k + 1
    @inbounds for c in axes(B, 2)
        # y₁ = L₁₁⁻¹ b₁
        for j in 1:m
            b = B[j, c]
            for i in (j + 1):min(j + k, m)
                B[i, c] -= band[d + i - j, j] * b
            end
        end
        # y₂ = L₂₂⁻¹ (b₂ - Z y₁)
        for j in 1:m
            b = B[j, c]
            for r in 1:k
                B[m + r, c] -= Z[r, j] * b
            end
        end
        for j in 1:k
            b = B[m + j, c]
            for i in (j + 1):k
                B[m + i, c] -= S[i, j] * b
            end
        end
        # x₂ = U₂₂⁻¹ y₂
        for j in k:-1:1
            B[m + j, c] /= S[j, j]
            b = B[m + j, c]
            for i in 1:(j - 1)
                B[m + i, c] -= S[i, j] * b
            end
        end
        # x₁ = U₁₁⁻¹ (y₁ - W x₂)
        for r in 1:k
            x = B[m + r, c]
            for i in 1:m
                B[i, c] -= W[i, r] * x
            end
        end
        for j in m:-1:1
            B[j, c] /= band[d, j]
            b = B[j, c]
            for i in max(1, j - k):(j - 1)
                B[i, c] -= band[d + i - j, j] * b
            end
        end
    end
    return B
end
