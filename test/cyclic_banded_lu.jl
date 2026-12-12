using SimpleSplines
using LinearAlgebra
using Random
using SparseArrays
using Test

Random.seed!(0x5c3e81d7)

# The matrix of a midpoint Padé-[2/2] substep: M + c V on a periodic basis, with M the mass
# matrix, V a potential matrix on the same pattern and c = i s α, α = 1/4 + i √3/12. Complex
# symmetric, not Hermitian, and with Re c ≠ 0, so its Hermitian part is not M.
function pade_matrix(::Type{T}, n, p, mesh; s = T(0.05)) where {T}
    q = SplineQuadrature(PeriodicBSplineBasis(mesh(n, T(2π)), p))
    M = mass_matrix(q)
    V = weighted_matrix(q, x -> 1 + cos(x) + T(0.3) * sin(3x), 0, 0)
    c = Complex{T}(0, s) * Complex{T}(T(0.25), sqrt(T(3)) / 12)
    return SparseMatrixCSC{Complex{T}, Int}(M + c * V)
end

# the normwise backward error of x as a solution of A x = b, in units of eps(T)
function backward_error(A, x, b, ::Type{T}) where {T}
    X = reshape(x, size(x, 1), :)
    opnorm(A * X - reshape(b, size(b, 1), :), 1) / (opnorm(A, 1) * opnorm(X, 1) * eps(T))
end

# A random complex right-hand side drawn untyped, so that both precisions see one stream.
function rhs(::Type{T}, dims...) where {T}
    B = Array{Complex{T}}(undef, dims...)
    B .= complex.(randn(dims...), randn(dims...))
    return B
end

@testset "$(rpad("Cyclic banded LU Tests",80))" begin
    @testset "$(rpad("the Padé matrices are solved to a backward error of a few eps",76))" begin
        # LU without pivoting exists here because every leading principal submatrix is
        # nonsingular (see the docstring); the bound is the 2k + 1 terms of a row of the band,
        # one rounding each. A wrong block of the factorisation leaves an O(1) residual.
        for T in (Float32, Float64), mesh in (UniformMesh, GradedMesh, RandomMesh),
            p in 1:4, n in (p + 1, 2p, 2p + 1, 16, 64), s in (0.05, 3.0)
            A = pade_matrix(T, n, p, mesh; s = T(s))
            F = CyclicBandedLU(A)
            @test F isa CyclicBandedLU{Complex{T}}
            @test F.k == min(p, n ÷ 2)
            b = rhs(T, n)
            x = F \ b
            @test eltype(x) == Complex{T}
            @test backward_error(A, x, b, T) ≤ 2 * (2F.k + 1)
        end
    end

    @testset "$(rpad("a nonsymmetric matrix is factorised, not its transpose",76))" begin
        # every assembly above is symmetric, so A and transpose(A) give the same solve there
        for T in (Float64, ComplexF64), n in (5, 12, 33), k in 1:3
            A = zeros(T, n, n)
            for j in 1:n, i in 1:n

                if min(abs(i - j), n - abs(i - j)) ≤ k
                    A[i, j] = randn(T)
                end
            end
            A += 4 * (2k + 1) * I
            @test !issymmetric(A)
            b = randn(T, n)
            for B in (A, sparse(A))
                F = CyclicBandedLU(B)
                @test F.k == min(k, n ÷ 2)
                @test backward_error(A, F \ b, b, real(T)) ≤ 2 * (2F.k + 1)
            end
        end
    end

    @testset "$(rpad("a mass matrix on a graded mesh: the Cholesky solve of FactorizedMass",76))" begin
        for p in 1:4, n in (16, 40)

            q = SplineQuadrature(PeriodicBSplineBasis(GradedMesh(n, 2π), p))
            M = mass_matrix(q)
            op = mass_operator(q)
            @test op isa FactorizedMass
            F = CyclicBandedLU(M)
            @test F isa CyclicBandedLU{Float64}
            x = randn(n)
            @test F \ x ≈ op \ x rtol = 8 * n * eps()
        end
    end

    @testset "$(rpad("a matrix of right-hand sides, in place and out of place",76))" begin
        A = pade_matrix(Float64, 48, 3, GradedMesh)
        F = CyclicBandedLU(A)
        B = rhs(Float64, 48, 5)
        X = F \ B
        @test size(X) == (48, 5)
        @test backward_error(A, X, B, Float64) ≤ 14
        for c in 1:5
            @test X[:, c] ≈ F \ B[:, c] rtol = 8 * eps()
        end
        Y = similar(B)
        @test ldiv!(Y, F, B) === Y
        @test Y ≈ X rtol = 8 * eps()
        Z = copy(B)
        @test ldiv!(F, Z) === Z
        @test Z ≈ X rtol = 8 * eps()
    end

    @testset "$(rpad("a sparse right-hand side gives a dense solution",76))" begin
        A = pade_matrix(Float64, 48, 3, GradedMesh)
        F = CyclicBandedLU(A)
        b = sparsevec([3, 20, 41], ComplexF64[1.5, -2.0im, 0.7 + 0.2im], 48)
        x = F \ b
        @test x isa Vector{ComplexF64}
        @test backward_error(A, x, Vector(b), Float64) ≤ 14
        B = sprandn(48, 3, 0.2)
        X = F \ B
        @test X isa Matrix{ComplexF64}
        @test backward_error(A, X, Matrix(B), Float64) ≤ 14
        # a real factorisation and a complex right-hand side: the solution is complex
        M = mass_matrix(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(24, 2π), 3)))
        FM = CyclicBandedLU(M)
        c = sparsevec([2, 9], ComplexF64[1.0im, 2.0], 24)
        y = FM \ c
        @test y isa Vector{ComplexF64}
        @test backward_error(M, y, Vector(c), Float64) ≤ 14
        @test FM \ Vector(c) ≈ y rtol = 8 * eps()
        # a wrapper of a sparse array stays sparse in LinearAlgebra's copy, and is made dense too
        C = sprandn(48, 3, 0.2)
        for R in (transpose(sparse(transpose(C))), sparse(C')', view(C, :, 1), view(C, :, 1:2))
            @test F \ R isa Array{ComplexF64}
            @test backward_error(A, F \ R, Array(R), Float64) ≤ 14
        end
        @test backward_error(M, FM \ Symmetric(M), Matrix(M), Float64) ≤ 14
    end

    @testset "$(rpad("lu! refactorises in place and neither it nor ldiv! allocates",76))" begin
        for T in (Float32, Float64)
            A = pade_matrix(T, 64, 3, UniformMesh)
            A2 = pade_matrix(T, 64, 3, UniformMesh; s = T(0.5))
            F = CyclicBandedLU(A)
            b = rhs(T, 64)
            x1 = F \ b
            @test lu!(F, A2) === F
            x2 = F \ b
            @test backward_error(A2, x2, b, T) ≤ 14
            @test norm(x2 - x1) > 100 * eps(T) * norm(x1)   # the second matrix was used
            B = rhs(T, 64, 4)
            lu!(F, A)
            ldiv!(F, copy(b))
            ldiv!(F, copy(B))
            @test (@allocated lu!(F, A)) == 0
            v = copy(b)
            @test (@allocated ldiv!(F, v)) == 0
            W = copy(B)
            @test (@allocated ldiv!(F, W)) == 0
        end
    end

    @testset "$(rpad("the element type, the size and the bandwidth",76))" begin
        F = CyclicBandedLU([4 1 0 1; 1 4 1 0; 0 1 4 1; 1 0 1 4])
        @test F isa CyclicBandedLU{Float64}
        @test size(F) == (4, 4)
        @test size(F, 1) == size(F, 2) == 4
        @test size(F, 3) == 1
        @test_throws r"^BoundsError: attempt to access Tuple\{Int\d+, Int\d+\} at index \[0\]" size(
            F, 0)
        @test F.k == 1
        D = CyclicBandedLU(Diagonal([2.0, 4.0, 8.0]))
        @test D.k == 0
        @test D \ [2.0, 4.0, 8.0] == [1.0, 1.0, 1.0]
        # an explicit k wider than needed changes nothing but the storage
        A = pade_matrix(Float64, 32, 2, RandomMesh)
        b = rhs(Float64, 32)
        @test CyclicBandedLU(A, 5) \ b ≈ CyclicBandedLU(A) \ b rtol = 64 * eps()
    end

    @testset "$(rpad("what the factorisation refuses",76))" begin
        @test_throws ZeroPivotException(1) CyclicBandedLU(sparse([0.0 1.0; 1.0 0.0]))
        # a zero pivot of the Schur complement, in column m + 1
        @test_throws ZeroPivotException(3) CyclicBandedLU(
            [1.0 0.0 1.0; 0.0 1.0 0.0;
             1.0 0.0 1.0], 1)
        @test_throws r"^ArgumentError: lu!: the pivot in column 1 is NaN" CyclicBandedLU(
            [NaN 1.0 0.0; 1.0 2.0 1.0; 0.0 1.0 2.0], 1)
        @test_throws r"^ArgumentError: lu!: the pivot in column 2 is Inf" CyclicBandedLU(
            [1.0 1.0 0.0; 1.0 Inf 1.0; 0.0 1.0 2.0], 1)
        A = pade_matrix(Float64, 16, 3, UniformMesh)
        @test_throws r"^ArgumentError: lu!: A\[4, 1\] lies outside the cyclic band of half-bandwidth 2" CyclicBandedLU(
            A, 2)
        @test_throws r"^ArgumentError: lu!: A\[4, 1\] lies outside the cyclic band of half-bandwidth 2" CyclicBandedLU(
            Matrix(A), 2)
        # a stored zero is part of the structure the sparse matrix declares
        S = sparse([1, 2, 3, 4, 1], [1, 2, 3, 4, 3], [1.0, 1.0, 1.0, 1.0, 0.0])
        @test_throws r"^ArgumentError: lu!: A\[1, 3\] lies outside the cyclic band of half-bandwidth 1" CyclicBandedLU(
            S, 1)
        @test CyclicBandedLU(Matrix(S), 1) \ ones(4) == ones(4)
        @test_throws r"^ArgumentError: the half-bandwidth must satisfy 0 ≤ k < n, got k = 4 for n = 4" CyclicBandedLU(
            Matrix(1.0I, 4, 4), 4)
        @test_throws r"^ArgumentError: the half-bandwidth must satisfy 0 ≤ k < n, got k = -1 for n = 4" CyclicBandedLU(
            Matrix(1.0I, 4, 4), -1)
        @test_throws r"^DimensionMismatch: matrix is not square" CyclicBandedLU(zeros(3, 4))
        F = CyclicBandedLU(A)
        @test_throws r"^DimensionMismatch: lu!: A is 32×32, the factorisation is 16×16" lu!(
            F,
            pade_matrix(Float64, 32, 3, UniformMesh))
        @test_throws r"^DimensionMismatch: ldiv!: B has 15 rows, the factorisation is 16×16" ldiv!(
            F,
            zeros(ComplexF64, 15))
    end
end
