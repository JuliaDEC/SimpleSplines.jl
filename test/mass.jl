using SimpleSplines
using FFTA: FFTA
using LinearAlgebra
using Random
using SparseArrays
using Test

# a fixed seed, so that a failure on some random right-hand side is reproducible
Random.seed!(0x2f7a91c4)

include("helpers/allocations.jl")

# The normwise backward error of a computed solution `y` of `M y = x`, in the 2-norm, with the
# residual formed in BigFloat so that it measures the solve and not the rounding of the product.
function normwise_backward_error(M, y, x)
    r = norm(big.(M) * big.(y) - big.(x))
    return r / (opnorm(Float64.(Matrix(M))) * norm(big.(y)) + norm(big.(x)))
end

relative_residual(M, y, x) = norm(big.(M) * big.(y) - big.(x)) / norm(big.(x))

# The bound on the relative residual of a solve. A solution with normwise backward error η has
# relative residual at most η (κ + 1) to first order, with κ the 2-norm condition number of
# `M`. The largest η measured over the solves this file bounds this way is 0.73 eps(T): the
# transform solve of a degree-3 basis on 16 cells in Float32 and Float64, 2000 real, complex
# and Float32 right-hand sides each; the cyclic banded solve of degree 1 and 3 on 32 cells in
# Float16 (300) and BigFloat (30); and the 4×4 non-symmetric circulant in Float32 and Float64
# (5000); on Julia 1.13.5, aarch64. Four times that, rounded up, is the factor 3.
residual_bound(M, T) = 3 * (cond(Float64.(Matrix(M))) + 1) * eps(T)

@testset "$(rpad("Mass Operator Tests",80))" begin
    @testset "$(rpad("the mesh decides the representation",76))" begin
        # a uniform mesh makes the basis functions translates of one cardinal spline, so M
        # is circulant; a graded or random mesh does not
        for p in 1:4
            @test mass_operator(SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), p))) isa
                  CirculantMass
            @test mass_operator(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(16, 2π), p))) isa
                  CyclicBandedMass
            @test mass_operator(SplineQuadrature(PeriodicBSplineBasis(RandomMesh(16, 2π), p))) isa
                  CyclicBandedMass
        end
    end

    @testset "$(rpad("the mass matrix really is circulant on a uniform mesh",76))" begin
        for p in 1:4, n in (12, 16, 24)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            M = Matrix(mass_matrix(q))
            c = M[:, 1]
            @test maximum(abs, [M[i, j] - c[mod1(i - j + 1, n)] for i in 1:n, j in 1:n]) <
                  1e-12
        end
    end

    @testset "$(rpad("and is NOT circulant on a graded mesh",76))" begin
        # a check that the test above is not vacuous, and that the dispatch matters
        n = 16
        q = SplineQuadrature(PeriodicBSplineBasis(GradedMesh(n, 2π), 3))
        M = Matrix(mass_matrix(q))
        c = M[:, 1]
        @test maximum(abs, [M[i, j] - c[mod1(i - j + 1, n)] for i in 1:n, j in 1:n]) > 1e-3
        @test_throws ArgumentError CirculantMass(M, n)
    end

    @testset "$(rpad("the FFT solve agrees with the factorised one",76))" begin
        for p in 1:4, n in (12, 15, 16, 32)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            M = mass_matrix(q)
            circ = mass_operator(q)
            fact = FactorizedMass(M)
            @test circ isa CirculantMass
            for _ in 1:3
                b = randn(n)
                @test circ \ b ≈ fact \ b atol = 1e-10
                @test M * (circ \ b) ≈ b atol = 1e-10
            end
            # and on several right-hand sides at once
            B = randn(n, 3)
            @test circ \ B ≈ fact \ B atol = 1e-10
        end
    end

    @testset "$(rpad("the FFT plans build beside FFTA's plan_rfft methods",76))" begin
        # FFTA, loaded above as Makie loads it, adds `plan_rfft` and `plan_brfft` methods that
        # make the plain FFTW calls ambiguous
        for T in (Float32, Float64), n in (15, 16)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, T(2π)), 3))
            circ = mass_operator(q)
            @test circ isa CirculantMass{T}
            b = randn(T, n)
            @test mass_matrix(q) * (circ \ b) ≈ b rtol = 64 * eps(T)
        end
    end

    @testset "$(rpad("a singular assembly is deflated rather than shifted",76))" begin
        # the stiffness matrix of a periodic basis has the constants in its kernel, on every
        # mesh. The textbook cure is the rank-one shift by the mean projector, which is what
        # the deflation is checked against -- it must agree with it without ever forming it.
        for meshtype in (UniformMesh, GradedMesh), p in 1:4, n in (16, 33)
            b = PeriodicBSplineBasis(meshtype(n, 2π), p)
            S = stiffness_matrix(SplineQuadrature(b))
            @test norm(S * ones(n), Inf) < 1e-10

            op = mass_operator(S, b; kernel = :project)
            @test op isa (meshtype === UniformMesh ? CirculantMass : CyclicBandedMass)
            @test size(op) == (n, n)

            shifted = Matrix(S) .+ inv(n)
            for _ in 1:3
                rhs = randn(n)
                meanfree = rhs .- sum(rhs) / n
                x = op \ rhs

                @test x ≈ shifted \ meanfree atol = 1e-10
                @test S * x ≈ meanfree atol = 1e-10      # it solves the system
                @test sum(x) / n ≈ 0 atol = 1e-12        # in the complement of the kernel

                # the mean of the right-hand side is dropped by the deflation itself, so
                # taking it out first changes nothing
                @test op \ meanfree ≈ x atol = 1e-12

                y = copy(rhs)                            # y and x may alias
                @test mass_solve!(y, op, y) ≈ x atol = 1e-12
            end
        end
    end

    @testset "$(rpad("the deflation asserts a kernel, and both paths check it",76))" begin
        # :project says what the kernel is rather than asking what it happens to be, so a
        # mass matrix -- invertible, and with M𝟙 nowhere near zero -- is refused by it on
        # either representation. That is what keeps the two meanings the same one.
        for m in (UniformMesh(32, 2π), GradedMesh(32, 2π)), p in 1:4

            b = PeriodicBSplineBasis(m, p)
            M = mass_matrix(SplineQuadrature(b))
            @test_throws ArgumentError mass_operator(M, b; kernel = :project)
        end
    end

    @testset "$(rpad("what the deflation refuses",76))" begin
        n = 16
        b = PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
        S = stiffness_matrix(SplineQuadrature(b))

        # the default rejects a singular matrix, and the tolerance is relative: the zero
        # eigenvalue of a stiffness matrix comes out of the transform at ~1e-14, not at zero,
        # so an absolute bound of eps() would call it invertible and divide by it
        @test_throws ArgumentError mass_operator(S, b)
        @test_throws ArgumentError mass_operator(S, b; kernel = :reject)

        # a bounded basis has no deflation to reach
        @test_throws ArgumentError mass_operator(
            Matrix(mass_matrix(SplineQuadrature(BSplineBasis(UniformMesh(n, 2π), 3)))),
            BSplineBasis(UniformMesh(n, 2π), 3); kernel = :project)

        # and neither mode accepts a name that is neither
        @test_throws ArgumentError mass_operator(S, b; kernel = :ignore)
        @test_throws ArgumentError mass_operator(
            stiffness_matrix(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(n, 2π), 3))),
            PeriodicBSplineBasis(GradedMesh(n, 2π), 3); kernel = :ignore)

        # a name that is not a mode is reported as one on a bounded basis too, rather than as
        # a mode that some other basis implements
        bb = BSplineBasis(UniformMesh(n, 2π), 3)
        Mb = Matrix(mass_matrix(SplineQuadrature(bb)))
        err = try
            mass_operator(Mb, bb; kernel = :ignore)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("must be :reject or :project", err.msg)
        @test !occursin("periodic basis only", err.msg)

        # the deflation removes the constants specifically, so it verifies that they are
        # what the kernel holds rather than assuming it
        @test_throws ArgumentError SimpleSplines.FactorizedMass(
            sparse(Diagonal([1.0, 0.0, 1.0, 1.0])); kernel = :project)
    end

    @testset "$(rpad("a kernel larger than the constants is refused by both paths",76))" begin
        # the projector onto the complement of span{𝟙, v} with v = (1,-1,1,-1): it has 𝟙 in
        # its kernel, so it passes the constant-kernel check, and v there as well, so the
        # deflation of the constants alone does not leave an invertible problem behind. Both
        # v and 𝟙 are constant along diagonals, so the same matrix exercises both
        # representations.
        n = 4
        v = [1.0, -1.0, 1.0, -1.0]
        P = Matrix(I, n, n) .- ones(n, n) ./ n .- (v * v') ./ n

        @test norm(P * ones(n), Inf) < 1e-14        # the constants are in the kernel
        @test norm(P * v, Inf) < 1e-14              # and so is a second vector

        @test_throws ArgumentError CirculantMass(P, n; kernel = :project)
        @test_throws ArgumentError SimpleSplines.FactorizedMass(
            sparse(P); kernel = :project)
        # the minor has an exact zero pivot, which stops the cyclic banded factorisation
        @test_throws r"^ArgumentError: the matrix is singular beyond the constants" CyclicBandedMass(
            sparse(P); kernel = :project)
        # at n = 6 the minor factorises, with a smallest pivot of rounding size, so the pivot
        # ratio is what refuses it
        v6 = [(-1.0)^(i + 1) for i in 1:6]
        P6 = Matrix(I, 6, 6) .- ones(6, 6) ./ 6 .- (v6 * v6') ./ 6
        @test SimpleSplines.CyclicBandedLU(P6[2:end, 2:end]) isa
              SimpleSplines.CyclicBandedLU
        @test_throws r"^ArgumentError: the matrix is singular beyond the constants" CyclicBandedMass(
            sparse(P6); kernel = :project)

        # each says so, rather than reporting the kernel assertion it did accept
        for e in (try
            CirculantMass(P, n; kernel = :project)
        catch e
            e
        end,
            try
            SimpleSplines.FactorizedMass(sparse(P); kernel = :project)
        catch e
            e
        end)
            @test occursin("singular beyond the constants", e.msg)
        end
    end

    @testset "$(rpad("the tolerances are relative, so scaling changes no verdict",76))" begin
        # an absolute tolerance floored at one is absolute for every matrix below that scale,
        # and it then accepts an invertible matrix as having the constants in its kernel
        n = 32
        for meshtype in (UniformMesh, GradedMesh), p in 1:4,
            s in (1e-12, 1e-8, 1.0, 1e8)
            b = PeriodicBSplineBasis(meshtype(n, 2π), p)
            q = SplineQuadrature(b)

            # an invertible assembly is refused at every scale ...
            @test_throws ArgumentError mass_operator(
                mass_matrix(q) .* s, b; kernel = :project)

            # ... and a singular one is accepted at every scale, and solves
            S = stiffness_matrix(q) .* s
            op = mass_operator(S, b; kernel = :project)
            rhs = randn(n)
            rhs .-= sum(rhs) / n
            # `x` scales like 1/s, so the residual of `S * x` does not depend on s at all
            x = op \ rhs
            @test norm(S * x .- rhs, Inf) ≤ 1e-10 * norm(rhs, Inf)
            @test abs(sum(x)) ≤ 1e-10 * norm(x, Inf) * n
        end

        # circulance is judged relatively too: a uniform mesh stays circulant under scaling,
        # and a graded one stays refused
        M = Matrix(mass_matrix(SplineQuadrature(
            PeriodicBSplineBasis(UniformMesh(16, 2π), 3))))
        G = Matrix(mass_matrix(SplineQuadrature(
            PeriodicBSplineBasis(GradedMesh(16, 2π), 3))))
        for s in (1e-12, 1.0, 1e12)
            @test CirculantMass(M .* s, 16) isa CirculantMass
            @test_throws ArgumentError CirculantMass(G .* s, 16)
        end
    end

    @testset "$(rpad("the default tolerances follow the element type",76))" begin
        # an absolute default fixes the answer to one element type: at 1e-10 no Float32
        # assembly is circulant at all, because Float32 rounding alone exceeds it
        for p in 1:4, n in (16, 32, 64)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            M32 = Float32.(mass_matrix(q))
            op = CirculantMass(M32, n)
            @test op isa CirculantMass{Float32}
            @test eltype(op) === Float32

            b32 = randn(Float32, n)
            @test norm(M32 * (op \ b32) .- b32, Inf) < 1.0f-3

            # and the deflation works there too
            S32 = Float32.(stiffness_matrix(q))
            opp = CirculantMass(S32, n; kernel = :project)
            rhs = randn(Float32, n)
            rhs .-= sum(rhs) / n
            x = opp \ rhs
            @test norm(S32 * x .- rhs, Inf) < 1.0f-3
            @test abs(sum(x)) < 1.0f-3 * n
        end
    end

    @testset "$(rpad("a Float32 deflation builds and solves at a fine resolution",76))" begin
        # The smallest nonzero eigenvalue of a periodic stiffness matrix falls like 1/n², so at
        # these sizes it is a few hundred eps(Float32) of the largest. The solve then loses up
        # to the condition number κ of the deflated matrix in accuracy, against the solve of
        # the same problem in Float64.
        for (p, n) in ((1, 512), (3, 1024), (2, 2048))
            b32 = PeriodicBSplineBasis(UniformMesh(n, 0.0f0 .. Float32(2π)), p)
            b64 = PeriodicBSplineBasis(UniformMesh(n, 0.0 .. 2π), p)
            S32 = stiffness_matrix(SplineQuadrature(b32))
            S64 = stiffness_matrix(SplineQuadrature(b64))
            op = mass_operator(S32, b32; kernel = :project)
            @test op isa CirculantMass{Float32}

            # the eigenvalues of the symmetric circulant, as the cosine sums of its column
            c = Vector(S64[:, 1])
            λ = [abs(sum(c[j] * cospi(2k * (j - 1) / n) for j in 1:n)) for k in 0:(n ÷ 2)]
            κ = maximum(λ) / minimum(λ[2:end])
            rhs = Float32.(randn(n))
            x = op \ rhs
            x64 = mass_operator(S64, b64; kernel = :project) \ Float64.(rhs)
            @test isapprox(x, x64; rtol = 8 * κ * eps(Float32))
        end

        # At n = 16384 the smallest nonzero eigenvalue of the linear spline is 0.3 eps(Float32)
        # of the largest, below the rounding of the transform, and the deflation refuses it.
        b = PeriodicBSplineBasis(UniformMesh(16384, 0.0f0 .. Float32(2π)), 1)
        S = stiffness_matrix(SplineQuadrature(b))
        @test_throws r"^ArgumentError: the matrix is singular beyond the constants" mass_operator(
            S, b; kernel = :project)
    end

    @testset "$(rpad("the defect bound does not overflow on a mesh of huge width",76))" begin
        # The defect bounds ‖E‖₂ by the square root of a product of two sums of entries of |E|.
        # The product exceeds floatmax(T) once the sums pass sqrt(floatmax(T)), far below this
        # width. Taking the roots first leaves the defect finite, and the cutoff with it.
        for T in (Float64, Float32)
            a = -floatmax(T) / 64
            q = SplineQuadrature(
                PeriodicBSplineBasis(UniformMesh(16, a .. zero(T)), 3); nq = 5)
            op = mass_operator(q)
            @test op isa CirculantMass{T}
            @test all(isfinite, op.spectral.σ)
            # the entries of the matrix are of the order of the cell width h, so a right-hand
            # side of that order gives a solution of order one
            b = fill(T(-a) / 16, 16)
            x = op \ b
            @test all(isfinite, x)
            @test isapprox(mass_matrix(q) * x, b; rtol = 100 * eps(T))
        end

        # The sparse and the dense defect are finite and scale with the matrix, and a singular
        # matrix of that size is refused as it is at unit size.
        for T in (Float64, Float32)
            n = 64
            S = stiffness_matrix(SplineQuadrature(
                PeriodicBSplineBasis(UniformMesh(n, zero(T) .. T(2π)), 1)))
            # 100 eps of the sum of the first column, which bounds the largest eigenvalue
            δ = 100 * eps(T) * sum(abs, S[:, 1])
            S[2, 1] += δ
            S[2, 3] -= δ
            s = floatmax(T) / 64 / maximum(abs, S)
            H = s * S
            Hd = Matrix(H)
            c = Vector(H[:, 1])
            δs = SimpleSplines._check_circulant(H, c, n, sqrt(eps(T)))
            δd = SimpleSplines._check_circulant(Hd, c, n, sqrt(eps(T)))
            δ1 = SimpleSplines._check_circulant(
                Matrix(S), Vector(S[:, 1]), n, sqrt(eps(T)))
            @test isfinite(δs) && isfinite(δd)
            # the scaling rounds each entry by eps(T), a few percent of the move of 100 eps
            @test isapprox(δd, s * δ1; rtol = 1 // 100)
            @test isapprox(δs, δd; rtol = 100 * eps(T))
            @test_throws r"^ArgumentError: the circulant mass matrix has a zero eigenvalue" CirculantMass(
                Hd, n)
            @test_throws r"^ArgumentError: the circulant mass matrix has a zero eigenvalue" CirculantMass(
                H, n)
        end
    end

    @testset "$(rpad("a matrix circulant only to rounding keeps a cutoff above its defect",76))" begin
        # A stiffness matrix assembled on a GeneralMesh with the breakpoints of a UniformMesh
        # is circulant to rounding, not to eps: its cells differ in width by rounding, and it
        # lies 69 eps of the largest eigenvalue or more from the circulant of its first column.
        # An eigenvalue of that circulant below the distance can belong to a singular matrix,
        # so the cutoff must not fall below it.
        #
        # The independent reference: E = S - C(S[:, 1]), built sparse from the column, and its
        # Hölder bound sqrt(‖E‖₁ ‖E‖∞) ≥ ‖E‖₂; the eigenvalues of C as cosine sums.
        function circulant_defect(S, n)
            c = Vector(S[:, 1])
            nz = findall(!iszero, c)
            I = [mod1(r + j - 1, n) for r in nz for j in 1:n]
            J = [j for r in nz for j in 1:n]
            V = [c[r] for r in nz for j in 1:n]
            E = S - sparse(I, J, V, n, n)
            return sqrt(opnorm(E, 1) * opnorm(E, Inf))
        end
        function circulant_eigenvalues(S, n)
            c = Float64.(Vector(S[:, 1]))
            return [abs(sum(c[j] * cospi(2k * (j - 1) / n) for j in 1:n))
                    for k in 0:(n ÷ 2)]
        end

        for T in (Float64, Float32), p in 1:3, n in (256, 1024, 4096)
            um = UniformMesh(n, zero(T) .. T(2π))
            gb = PeriodicBSplineBasis(GeneralMesh(collect(breakpoints(um))), p)
            S = stiffness_matrix(SplineQuadrature(gb))
            λ = circulant_eigenvalues(S, n)
            δ = circulant_defect(S, n)
            # the premise: the zero eigenvalue of C is not below the defect of S
            @test λ[1] ≤ δ

            # :reject refuses the singular matrix, in every case: as singular, or in one case
            # (Float32, p = 2, n = 4096) already as not circulant to `rtol`
            refused = r"^ArgumentError: the (circulant mass matrix has a zero eigenvalue|mass matrix is not circulant)"
            @test_throws refused CirculantMass(S, n)

            # :project never denies that the constants are the kernel. It either builds, and
            # then solves like the factorised operator up to the defect, or it refuses because
            # a nonconstant eigenvalue is not above the defect either.
            op = try
                CirculantMass(S, n; kernel = :project)
            catch e
                e
            end
            # the sparse check returns the reference defect, up to the order of its sums over
            # the 2p + 1 diagonals
            circulant = !(op isa ArgumentError &&
                          startswith(op.msg, "the mass matrix is not circulant"))
            circulant && @test isapprox(
                SimpleSplines._check_circulant(S, Vector(S[:, 1]), n, sqrt(eps(T))), δ;
                rtol = 8 * (2p + 1) * eps(T))
            # the operator computes its eigenvalues and its defect in T, so the comparisons of
            # the verdict with the reference allow a factor of 2
            if op isa CirculantMass
                @test minimum(λ[2:end]) > δ / 2
                rhs = T.(randn(n))
                rhs .-= sum(rhs) / n
                x = op \ rhs
                xf = FactorizedMass(S; kernel = :project) \ rhs
                κ = maximum(λ) / minimum(λ[2:end])
                @test isapprox(x, xf; rtol = 8 * (δ / minimum(λ[2:end]) + κ * eps(T)))
            elseif op isa ArgumentError &&
                   startswith(op.msg, "the mass matrix is not circulant")
                @test_throws r"^ArgumentError: the mass matrix is not circulant" CirculantMass(S, n)
            else
                @test op isa ArgumentError
                @test startswith(op.msg, "the matrix is singular beyond the constants")
                @test minimum(λ[2:end]) ≤ 2 * max(δ, 2 * log2(2n) * eps(T) * maximum(λ))
            end
            # Float64 leaves every nonconstant eigenvalue far above the defect
            T === Float64 && @test op isa CirculantMass
        end

        # the dense check measures the same defect as the sparse one
        um = UniformMesh(1024, 0.0 .. 2π)
        S = stiffness_matrix(SplineQuadrature(
            PeriodicBSplineBasis(GeneralMesh(collect(breakpoints(um))), 1)))
        @test_throws r"^ArgumentError: the circulant mass matrix has a zero eigenvalue" CirculantMass(
            Matrix(S), 1024)
        @test CirculantMass(Matrix(S), 1024; kernel = :project) isa CirculantMass
        @test isapprox(
            SimpleSplines._check_circulant(Matrix(S), Vector(S[:, 1]), 1024,
                sqrt(eps())),
            circulant_defect(S, 1024); rtol = 24 * eps())

        # A singular matrix whose constant eigenvalue sits above the rounding cutoff: the own
        # linear assembly with δ = 100 eps of the largest eigenvalue moved within row 2. The
        # row sums stay zero, so the constants are still in the kernel, but the first column
        # gains δ, and the transform sees |ĉ₀| = δ. The defect sees the move and refuses it.
        for T in (Float64, Float32)
            n = 256
            M = stiffness_matrix(SplineQuadrature(
                PeriodicBSplineBasis(UniformMesh(n, zero(T) .. T(2π)), 1)))
            δ = 100 * eps(T) * maximum(circulant_eigenvalues(M, n))
            M[2, 1] += δ
            M[2, 3] -= δ
            @test maximum(abs, M * ones(T, n)) ≤
                  8 * eps(T) * maximum(circulant_eigenvalues(M, n))
            # the premise: the constant mode is above the rounding cutoff alone
            @test circulant_eigenvalues(M, n)[1] >
                  2 * log2(2n) * eps(T) * maximum(circulant_eigenvalues(M, n))
            @test_throws r"^ArgumentError: the circulant mass matrix has a zero eigenvalue" CirculantMass(
                M, n)
        end

        # On the package's own assembly, the sparse defect counts the stored small entries
        # of a degree-5 column once, as the dense one does, and stays below the rounding
        # cutoff, which therefore decides there. The reference is the defect built above.
        for T in (Float32, Float64), p in (1, 5), n in (16, 64)
            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, zero(T) .. T(2π)), p))
            for M in (mass_matrix(q), stiffness_matrix(q))
                c = Vector(M[:, 1])
                δs = SimpleSplines._check_circulant(M, c, n, sqrt(eps(T)))
                δd = SimpleSplines._check_circulant(Matrix(M), c, n, sqrt(eps(T)))
                λ = circulant_eigenvalues(M, n)
                @test δs ≤ 2 * circulant_defect(M, n) + eps(T) * maximum(λ)
                @test isapprox(δs, δd; atol = eps(T) * maximum(λ))
                @test δs < 2 * log2(2n) * eps(T) * maximum(λ)
            end
        end
    end

    @testset "$(rpad("the deflated construct and solve infer and do not allocate",76))" begin
        n = 32
        bu = PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
        bg = PeriodicBSplineBasis(GradedMesh(n, 2π), 3)
        Su = stiffness_matrix(SplineQuadrature(bu))
        Sg = stiffness_matrix(SplineQuadrature(bg))

        # the keyword is a literal at the call site, so it must constant-propagate into a
        # concrete type -- a two-way Union here propagates into every consumer downstream.
        project(M, b) = mass_operator(M, b; kernel = :project)
        @test @inferred(project(Su, bu)) isa CirculantMass
        @test @inferred(project(Sg, bg)) isa CyclicBandedMass

        # the circulant deflation is a stored zero factor, not a branch, and the cyclic banded
        # one projects in place, so neither solve allocates
        for op in (project(Su, bu), project(Sg, bg))
            x = randn(n)
            y = similar(x)
            @test min_allocated(mass_solve!, y, op, x) == 0
        end
    end

    @testset "$(rpad("in-place solve, aliasing, and no allocation",76))" begin
        q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(32, 2π), 3))
        op = mass_operator(q)
        b = randn(32)
        y = similar(b)
        @test mass_solve!(y, op, b) ≈ op \ b
        # y and x may alias
        z = copy(b)
        @test mass_solve!(z, op, z) ≈ op \ b
        @test ldiv!(y, op, b) ≈ op \ b
        # the plans and the spectral buffer are preallocated, so a solve allocates nothing
        @test min_allocated(mass_solve!, y, op, b) == 0
    end

    @testset "$(rpad("the representation follows the basis, not the mesh",76))" begin
        # a bounded basis has no seam, so its mass matrix is banded outright; a periodic one
        # on a non-uniform mesh wraps and is only banded modulo N
        u = UniformMesh(32, 0 .. 1)
        g = GradedMesh(32, 0 .. 1)
        @test mass_operator(SplineQuadrature(BSplineBasis(u, 3))) isa BandedMass
        @test mass_operator(SplineQuadrature(BSplineBasis(g, 3))) isa BandedMass
        @test mass_operator(SplineQuadrature(BSplineBasis(u, 3, Dirichlet()))) isa
              BandedMass
        @test mass_operator(SplineQuadrature(BSplineBasis(g, 3, Neumann()))) isa BandedMass
        @test mass_operator(SplineQuadrature(PeriodicBSplineBasis(u, 3))) isa CirculantMass
        @test mass_operator(SplineQuadrature(PeriodicBSplineBasis(g, 3))) isa
              CyclicBandedMass
    end

    @testset "$(rpad("the banded solve matches the dense one and does not allocate",76))" begin
        for p in 1:4, bc in (Free(), Dirichlet(), Neumann(), Robin(1.0, 2.0)),
            m in (UniformMesh(24, 0 .. 1), GradedMesh(24, 0 .. 1), RandomMesh(24, 0 .. 1))
            q = SplineQuadrature(BSplineBasis(m, p, bc))
            op = mass_operator(q)
            @test op isa BandedMass
            N = nbasis(q)
            x = randn(N)
            @test op \ x ≈ Matrix(mass_matrix(q)) \ x

            y = similar(x)
            @test mass_solve!(y, op, x) ≈ op \ x
            z = copy(x)
            @test mass_solve!(z, op, z) ≈ op \ x        # y and x may alias
            # the banded factor solves in place, so unlike CHOLMOD this allocates nothing
            @test min_allocated(mass_solve!, y, op, x) == 0
        end

        b = BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2)
        M = mass_matrix(SplineQuadrature(b))
        op = mass_operator(M, b)
        N = nbasis(b)
        @test op isa BandedMass
        @test size(op) == (N, N)
        # a matrix whose size does not match `nbasis(b)` is refused before building BandedMass
        @test_throws r"^DimensionMismatch: the mass matrix is 7×7 but n = 8" mass_operator(
            M[1:(N - 1), 1:(N - 1)], b)
        @test_throws r"^DimensionMismatch: the mass matrix is 7×8 but n = 8" mass_operator(
            M[1:(N - 1), :], b)
        @test_throws r"^DimensionMismatch: the mass matrix is 8×7 but n = 8" mass_operator(
            M[:, 1:(N - 1)], b)
        # and the same holds for a recombined bounded basis and a clamped M-spline basis
        b_dir = BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2, Dirichlet())
        @test mass_operator(mass_matrix(SplineQuadrature(b_dir)), b_dir) isa BandedMass
        @test_throws r"^DimensionMismatch: the mass matrix is 8×8 but n = 6" mass_operator(
            M, b_dir)
        bm_clamped = MSplineBasis(b)
        Nm = nbasis(bm_clamped)
        Mm_clamped = mass_matrix(SplineQuadrature(bm_clamped))
        @test mass_operator(Mm_clamped, bm_clamped) isa BandedMass
        @test_throws r"^DimensionMismatch: the mass matrix is 6×6 but n = 7" mass_operator(
            Mm_clamped[1:(Nm - 1), 1:(Nm - 1)], bm_clamped)
        @test_throws r"^DimensionMismatch: the mass matrix is 8×8 but n = 7" mass_operator(
            M, bm_clamped)
        # a mismatched length, including a one-entry contiguous or strided RHS, is refused
        @test_throws r"^DimensionMismatch: mass_solve!: x has length 1, expected 8" mass_solve!(
            zeros(N), op, [2.0])
        @test_throws r"^DimensionMismatch: mass_solve!: x has length 1, expected 8" mass_solve!(
            view(zeros(2N), 1:2:(2N)), op, view([2.0, 7.0], 1:2:1))
        @test_throws r"^DimensionMismatch: mass_solve!: y has length 1, expected 8" mass_solve!(
            zeros(1), op, ones(N))
        @test_throws r"^DimensionMismatch: mass_solve!: y has length 9, expected 8" mass_solve!(
            view(zeros(2N + 2), 1:2:(2N + 2)), op, ones(N))
    end

    @testset "$(rpad("the cyclic banded solve matches CHOLMOD and does not allocate",76))" begin
        # The reference is the sparse Cholesky of `FactorizedMass` on the same matrix. Both are
        # backward stable, so they agree to the condition number of the matrix times eps,
        # which a mass matrix keeps small.
        for T in (Float32, Float64), p in 1:5, n in (8, 40),
            m in (GradedMesh(n, T(2π)), RandomMesh(n, T(2π)))
            b = PeriodicBSplineBasis(m, p)
            q = SplineQuadrature(b)
            op = mass_operator(q)
            @test op isa CyclicBandedMass{T}
            M = mass_matrix(q)
            κ = cond(Matrix(M), 1)
            x = T.(randn(n))                # untyped draws, rounded on assignment
            ref = FactorizedMass(M) \ x
            @test isapprox(op \ x, ref; rtol = 8κ * eps(T))
            y = similar(x)
            @test min_allocated(mass_solve!, y, op, x) == 0
            z = copy(x)
            @test mass_solve!(z, op, z) == y         # y and x may alias

            # the deflated solve, against the minor that `FactorizedMass` factorises
            S = stiffness_matrix(q)
            ops = mass_operator(S, b; kernel = :project)
            @test ops isa CyclicBandedMass{T}
            κs = cond(Matrix(S)[2:end, 2:end], 1)
            @test isapprox(ops \ x, FactorizedMass(S; kernel = :project) \ x;
                rtol = 8κs * eps(T))
            @test min_allocated(mass_solve!, y, ops, x) == 0
        end
    end

    @testset "$(rpad("the cyclic banded solve stages a non-strided argument",76))" begin
        # A view with a vector of indices is not strided, so the factor cannot solve in it;
        # the operator's buffer holds the right-hand side instead, for both modes.
        n = 24
        b = PeriodicBSplineBasis(GradedMesh(n, 2π), 3)
        q = SplineQuadrature(b)
        S = stiffness_matrix(q)
        for op in (mass_operator(q), mass_operator(S, b; kernel = :project))
            x = randn(n)
            idx = collect(n:-1:1)
            y = view(zeros(n), idx)
            @test !(y isa StridedVector)
            @test mass_solve!(y, op, view(x[idx], idx)) ≈ op \ x rtol = 8 * eps()
            @test min_allocated(mass_solve!, y, op, x) == 0
            @test_throws r"^DimensionMismatch: mass_solve!: x has length 1, expected" mass_solve!(
                y, op, [1.0])
            @test_throws r"^DimensionMismatch: mass_solve!: y has length 1, expected" mass_solve!(
                view([0.0], [1]), op, x)

            # a complex right-hand side, which the real buffer cannot hold, is solved in a
            # vector of its own; real and imaginary part are two real solves
            xc = complex.(randn(n), randn(n))
            yc = view(zeros(ComplexF64, n), idx)
            expected = complex.(op \ real(xc), op \ imag(xc))
            @test mass_solve!(yc, op, xc) ≈ expected rtol = 8 * eps()
        end
    end

    @testset "$(rpad("the cyclic banded representation refuses what CHOLMOD refuses",76))" begin
        # not positive definite: a negative pivot, and an exact zero one, which stops the
        # factorisation itself
        M = mass_matrix(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(16, 2π), 3)))
        @test_throws r"^ArgumentError: the mass matrix is not positive definite" CyclicBandedMass(-M)
        @test_throws r"^ArgumentError: the mass matrix is not positive definite" CyclicBandedMass(
            sparse(Diagonal([1.0, 0.0, 1.0, 1.0])))
        @test_throws r"^ArgumentError: kernel must be :reject or :project" CyclicBandedMass(
            M; kernel = :ignore)
        # the kernel assertion is checked, as for `FactorizedMass`
        @test_throws r"^ArgumentError: kernel = :project deflates the constants" CyclicBandedMass(
            M; kernel = :project)
    end

    @testset "$(rpad("an integer or a complex mass matrix builds, as through CHOLMOD",76))" begin
        # the factor computes in `float(eltype(M))`, and so does the operator
        b1 = PeriodicBSplineBasis(GradedMesh(2, 2π), 1)
        opi = mass_operator([2 1; 1 2], b1)
        @test opi isa CyclicBandedMass{Float64}
        @test opi \ [1, 2] ≈ [0.0, 1.0] atol = 4 * eps()

        # a complex matrix of real, positive-definite content: the pivots are complex, and
        # their real parts are checked
        b = PeriodicBSplineBasis(GradedMesh(16, 2π), 3)
        M = mass_matrix(SplineQuadrature(b))
        opc = mass_operator(complex(M), b)
        @test opc isa CyclicBandedMass{ComplexF64}
        x = complex.(randn(16), randn(16))
        @test opc \ x ≈ Matrix(M) \ x rtol = 8 * cond(Matrix(M), 1) * eps()
        @test_throws r"^ArgumentError: the mass matrix is not positive definite" CyclicBandedMass(
            complex(-M))
    end

    @testset "$(rpad("an integer or a complex matrix is deflated, in either representation",76))" begin
        # The kernel check computes in `float(eltype(M))` as the factorisations do, with the
        # epsilon of its real part; so does `FactorizedMass`, whose `\` of an `Int` right-hand
        # side therefore allocates a `Float64` result. The reference is the dense solve of the
        # matrix shifted by the projector onto the constants, on the mean-free right-hand side.
        b = PeriodicBSplineBasis(GradedMesh(16, 2π), 3)
        S = complex(stiffness_matrix(SplineQuadrature(b)))
        P = sparse([2 -1 0 -1; -1 2 -1 0; 0 -1 2 -1; -1 0 -1 2])   # kernel 𝟙, cyclic banded
        @test mass_operator(S, b; kernel = :project) isa CyclicBandedMass{ComplexF64}
        for (A, x) in ((S, complex.(randn(16), randn(16))), (P, [3, -1, 4, 1]))
            n = size(A, 1)
            shifted = Matrix(A) .+ inv(n)
            expected = shifted \ (x .- sum(x) / n)
            for op in (CyclicBandedMass(A; kernel = :project),
                FactorizedMass(A; kernel = :project))
                @test eltype(op) === float(eltype(A))
                @test op \ x ≈ expected rtol = 8 * cond(shifted, 1) * eps()
            end
        end

        # an integer positive-definite matrix and an integer right-hand side
        A = sparse([4 1 0 1; 1 4 1 0; 0 1 4 1; 1 0 1 4])
        @test FactorizedMass(A) isa FactorizedMass{Float64}
        @test FactorizedMass(A) \ [1, 2, 3, 4] ≈ Matrix(A) \ [1, 2, 3, 4] rtol = 8 * eps()

        # a complex positive-definite matrix, which CHOLMOD factorises as Hermitian from its
        # upper triangle; a symmetric imaginary part is not real there and would be solved as a
        # different matrix, so it is rejected in either mode. `D` keeps 𝟙 in the kernel of `P`.
        y = [1, 2, 3, 4]
        @test FactorizedMass(complex(A)) isa FactorizedMass{ComplexF64}
        @test FactorizedMass(complex(A)) \ complex(y) ≈ Matrix(A) \ y rtol = 8 * eps()
        D = sparse([1 -1 0 0; -1 1 0 0; 0 0 0 0; 0 0 0 0])
        @test_throws r"^ArgumentError: the upper triangle of a complex mass matrix must be real" FactorizedMass(
            A + im * D)
        @test_throws r"^ArgumentError: the upper triangle of a complex mass matrix must be real" FactorizedMass(
            P + im * D; kernel = :project)
    end

    @testset "$(rpad("a BigFloat periodic basis on a graded mesh is solved",76))" begin
        # CHOLMOD takes only Float32 and Float64; the cyclic banded factor is generic
        b = PeriodicBSplineBasis(GradedMesh(16, 2 * BigFloat(π)), 3)
        q = SplineQuadrature(b)
        op = mass_operator(q)
        @test op isa CyclicBandedMass{BigFloat}
        x = BigFloat.(randn(16))
        M = mass_matrix(q)
        @test norm(M * (op \ x) - x) ≤ 8 * cond(Matrix(M), 1) * eps(BigFloat) * norm(x)
    end

    # Every operator kind -- banded, circulant, cyclic banded, factorised and deflated -- with
    # the dense solve that the next two testsets take as the baseline, not the contiguous path
    # of the same operator. `mass_operator` builds no `FactorizedMass` for a 1D basis, so the
    # factorised cases are built directly, on the matrices of the cyclic banded ones.
    cases = let n = 34, cases = Any[]
        for b in (BSplineBasis(UniformMesh(n, 0 .. 1), 3, Dirichlet()),
            BSplineBasis(GradedMesh(n, 0 .. 1), 2),
            PeriodicBSplineBasis(UniformMesh(n, 2π), 3),
            PeriodicBSplineBasis(GradedMesh(n, 2π), 3))
            M = mass_matrix(SplineQuadrature(b))
            push!(cases, (mass_operator(M, b), x -> Matrix(M) \ x))
        end
        # a name of its own: an `M` here would be the one binding of every closure above
        Mg = mass_matrix(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(n, 2π), 3)))
        push!(cases, (FactorizedMass(Mg), x -> Matrix(Mg) \ x))
        for meshtype in (UniformMesh, GradedMesh)
            b = PeriodicBSplineBasis(meshtype(n, 2π), 3)
            S = stiffness_matrix(SplineQuadrature(b))
            shifted = Matrix(S) .+ inv(n)
            meanfree(x) = shifted \ (x .- sum(x) / n)
            push!(cases, (mass_operator(S, b; kernel = :project), meanfree))
            meshtype === GradedMesh &&
                push!(cases, (FactorizedMass(S; kernel = :project), meanfree))
        end
        cases
    end

    @testset "$(rpad("a non-contiguous argument is solved, not misread",76))" begin
        # LAPACK's banded solve and FFTW's plans address their argument as contiguous memory.
        # A stride-2 view handed to either must still give the solution, and must leave the
        # entries of the parent that the view skips alone.
        sentinel = 7.0
        function strided(v)
            w = fill(sentinel, 2length(v))
            w[1:2:end] .= v
            return view(w, 1:2:length(w))
        end
        for (op, solve) in cases
            N = size(op, 1)
            x = randn(N)
            expected = solve(x)

            y = strided(zeros(N))                    # a strided result
            @test mass_solve!(y, op, x) ≈ expected atol = 1e-10
            @test all(==(sentinel), parent(y)[2:2:end])

            y = zeros(N)                             # a strided right-hand side
            @test mass_solve!(y, op, strided(x)) ≈ expected atol = 1e-10

            z = strided(x)                           # both, aliased
            @test mass_solve!(z, op, z) ≈ expected atol = 1e-10
            @test all(==(sentinel), parent(z)[2:2:end])

            r = zeros(N)                             # a negative stride
            @test mass_solve!(view(r, N:-1:1), op, x) ≈ expected atol = 1e-10

            # a complex strided result of a real banded or cyclic banded operator, which LAPACK
            # never sees
            if op isa Union{BandedMass, CyclicBandedMass}
                xc = randn(ComplexF64, N)
                yc = view(fill(complex(sentinel), 2N), 1:2:(2N))
                @test mass_solve!(yc, op, xc) ≈ solve(xc) atol = 1e-10
                @test all(==(sentinel), parent(yc)[2:2:end])
            end

            # the banded and circulant solves stage a strided argument through a buffer the
            # operator owns, and the cyclic banded one solves in it, so they stay
            # allocation-free on it
            if !(op isa FactorizedMass)
                y = strided(zeros(N))
                @test min_allocated(mass_solve!, y, op, x) == 0

                # a strided argument of the wrong length is refused, not truncated
                @test_throws DimensionMismatch mass_solve!(strided(zeros(N + 1)), op, x)
                @test_throws DimensionMismatch mass_solve!(strided(zeros(N)), op,
                    strided(x[1:(N - 1)]))
            end
        end
    end

    @testset "$(rpad("a contiguous argument of another element type is solved",76))" begin
        # A contiguous argument of another element type is not one the FFT plans or LAPACK
        # take. The circulant solve converts it through the operator's buffer; the banded one
        # converts a right-hand side into the result and solves a result of another type by
        # the generic triangular solve; the cyclic banded one solves in the result, rounding
        # every step to `Float32` as well; the factorised one solves in a `Float64` array it
        # allocates. So each result is the `Float64` solve to a few `Float32` rounding errors,
        # not to one.
        for (op, solve) in cases
            N = size(op, 1)
            x32 = Float32.(randn(N))
            expected = solve(Float64.(x32))
            for (y, x) in ((zeros(Float32, N), x32), (zeros(N), x32),
                (zeros(Float32, N), Float64.(x32)))
                @test isapprox(mass_solve!(y, op, x), expected; rtol = 8 * eps(Float32))
            end
            y = zeros(Float32, N)
            if !(op isa FactorizedMass)
                @test min_allocated(mass_solve!, y, op, x32) == 0
            end

            # the circulant solve copies into and out of its buffer, which a one-entry argument
            # would fill in part; the length check refuses it instead
            if op isa CirculantMass
                @test_throws r"^DimensionMismatch: mass_solve!: x has length 1, expected" mass_solve!(
                    y, op, Float32[2])
                @test_throws r"^DimensionMismatch: mass_solve!: x has length 1, expected" mass_solve!(
                    zeros(N), op, view([2.0, 7.0], 1:2:1))
                @test_throws r"^DimensionMismatch: mass_solve!: y has length 1, expected" mass_solve!(
                    zeros(Float32, 1), op, x32)
            end
        end

        # with n = 1, the one-entry result of the inverse transform would fill a longer result
        # in part
        op1 = CirculantMass(ones(1, 1), 1)
        @test_throws r"^DimensionMismatch: mass_solve!: y has length 4, expected 1" mass_solve!(
            zeros(Float32, 4), op1, [2.0])
    end

    @testset "$(rpad("accessors and errors",76))" begin
        q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), 3))
        op = mass_operator(q)
        @test size(op) == (16, 16)
        @test size(op, 1) == 16
        @test eltype(op) == Float64
        @test Matrix(op) ≈ Matrix(mass_matrix(q))
        @test mass_matrix(op) === mass_matrix(q)
        M_q = Matrix(mass_matrix(q))
        @test_throws r"^DimensionMismatch: the mass matrix is 16×16 but n = 15" CirculantMass(
            M_q, 15)
        @test_throws r"^DimensionMismatch: the mass matrix is 16×15 but n = 16" CirculantMass(
            M_q[:, 1:15], 16)
        @test_throws r"^DimensionMismatch: the mass matrix is 16×17 but n = 16" CirculantMass(
            hcat(M_q, M_q[:, 1]), 16)
        @test_throws r"^DimensionMismatch: the mass matrix is 15×16 but n = 16" CirculantMass(
            M_q[1:15, :], 16)
    end

    @testset "$(rpad("a Float16 or BigFloat uniform periodic basis takes the cyclic banded solve",76))" begin
        # FFTW transforms Float32 and Float64 only, so these element types take the
        # representation of a non-uniform mesh.
        for T in (Float16, BigFloat), p in (1, 3)

            b = PeriodicBSplineBasis(UniformMesh(32, zero(T) .. one(T)), p)
            q = SplineQuadrature(b)
            op = mass_operator(q)
            @test op isa CyclicBandedMass{T}
            M = mass_matrix(q)
            @test mass_operator(M, b) isa CyclicBandedMass{T}
            x = T.(range(0.1, 1.6, length = 32))
            y = op \ x
            @test eltype(y) === T
            @test relative_residual(M, y, x) < residual_bound(M, T)

            # the stiffness matrix, with the constants deflated
            S = stiffness_matrix(q)
            ops = mass_operator(S, b; kernel = :project)
            @test ops isa CyclicBandedMass{T}
            ys = ops \ x
            @test eltype(ys) === T
            # The solution of the mean-free right-hand side, by its normwise backward error,
            # which does not grow with the condition number of the minor that the deflation
            # factorises, 130 to 414 here, where the relative residual does. For this
            # right-hand side it is 0.22 to 0.44 eps(T) for degree 1 and 3 in Float16 and
            # BigFloat (Julia 1.13.5, aarch64); four times the largest, rounded up, is 2 eps(T).
            # A zero solution has backward error 1.
            xm = big.(x) .- sum(big.(x)) / 32
            @test normwise_backward_error(S, ys, xm) < 2 * eps(T)
            # The residual cannot see a constant added to the solution, which `S` annihilates.
            # The solve removes the constant component with a dot product of 32 terms in T,
            # whose rounding leaves at most (32/2 + 1) eps(T) of it relative to the solution.
            k = fill(1 / sqrt(big(32)), 32)
            @test abs(dot(k, big.(ys))) / norm(big.(ys)) < (32 / 2 + 1) * eps(T)

            # the vector form of a uniform mesh follows the same rule, and infers the
            # representation of the default kernel mode
            @test (@inferred mass_operator(Vector(M[:, 1]), b)) isa CyclicBandedMass{T}

            # the column builds the circulant that `Circulant` indexes entry by entry, in both
            # kernel modes; the perturbed column is not symmetric, so a transposed circulant
            # fails the comparison
            c = Vector(M[:, 1])
            c[2] += c[2] / 8
            @test isapprox(mass_operator(c, b) \ x,
                CyclicBandedMass(SimpleSplines.Circulant(c)) \ x; rtol = 8 * eps(T))
            s = Vector(S[:, 1])
            @test isapprox(mass_operator(s, b; kernel = :project) \ x,
                CyclicBandedMass(SimpleSplines.Circulant(s); kernel = :project) \ x;
                rtol = 8 * eps(T))

            # a column or a matrix of another size than the basis is refused before either
            # representation is built
            @test_throws r"^DimensionMismatch: the first column has length 31 but n = 32" mass_operator(
                c[1:31], b)
            @test_throws r"^DimensionMismatch: the mass matrix is 31×31 but n = 32" mass_operator(
                M[1:31, 1:31], b)
            @test_throws r"^DimensionMismatch: the mass matrix is 32×31 but n = 32" mass_operator(
                M[:, 1:31], b)
            @test_throws r"^DimensionMismatch: the mass matrix is 32×33 but n = 32" mass_operator(
                hcat(M, M[:, 1]), b)
            @test_throws r"^DimensionMismatch: the mass matrix is 31×32 but n = 32" mass_operator(
                M[1:31, :], b)

            # the L2 projection of a sampled function
            û = l2_projection(q, sinpi.(2 .* quadrature_nodes(q)))
            @test eltype(û) === T
            @test length(û) == 32

            if T === Float16
                yb = similar(x)
                @test min_allocated(mass_solve!, yb, op, x) == 0
            else
                # the control: the helper sees the allocations of BigFloat arithmetic
                @test min_allocated(mass_solve!, similar(x), op, x) > 0
            end
        end
        # a Float32 and a Float64 basis still take the transform
        for T in (Float32, Float64)
            b = PeriodicBSplineBasis(UniformMesh(32, zero(T) .. one(T)), 3)
            q = SplineQuadrature(b)
            Mu = mass_matrix(q)
            @test mass_operator(q) isa CirculantMass{T}
            @test mass_operator(Vector(Mu[:, 1]), b) isa CirculantMass{T}
            @test_throws r"^DimensionMismatch: the mass matrix is 32×31 but n = 32" mass_operator(
                Mu[:, 1:31], b)
            @test_throws r"^DimensionMismatch: the mass matrix is 32×33 but n = 32" mass_operator(
                hcat(Mu, Mu[:, 1]), b)
        end
        # the size is checked on a graded mesh too, where the matrix goes straight to the
        # cyclic banded representation
        bg = PeriodicBSplineBasis(GradedMesh(32, 1.0), 3)
        Mg = mass_matrix(SplineQuadrature(bg))
        @test_throws r"^DimensionMismatch: the mass matrix is 31×31 but n = 32" mass_operator(
            Mg[1:31, 1:31], bg)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×31 but n = 32" mass_operator(
            Mg[:, 1:31], bg)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×33 but n = 32" mass_operator(
            hcat(Mg, Mg[:, 1]), bg)
        @test_throws r"^DimensionMismatch: the mass matrix is 31×32 but n = 32" mass_operator(
            Mg[1:31, :], bg)

        # a periodic M-spline basis on a non-uniform mesh checks the matrix size as well, for
        # both kernel modes
        bm = MSplineBasis(bg)
        Mm = mass_matrix(SplineQuadrature(bm))
        @test_throws r"^DimensionMismatch: the mass matrix is 31×31 but n = 32" mass_operator(
            Mm[1:31, 1:31], bm)
        @test_throws r"^DimensionMismatch: the mass matrix is 31×31 but n = 32" mass_operator(
            Mm[1:31, 1:31], bm; kernel = :reject)
        @test_throws r"^DimensionMismatch: the mass matrix is 31×31 but n = 32" mass_operator(
            Mm[1:31, 1:31], bm; kernel = :project)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×31 but n = 32" mass_operator(
            Mm[:, 1:31], bm; kernel = :reject)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×33 but n = 32" mass_operator(
            hcat(Mm, Mm[:, 1]), bm; kernel = :reject)
        @test_throws r"^DimensionMismatch: the mass matrix is 31×32 but n = 32" mass_operator(
            Mm[1:31, :], bm; kernel = :reject)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×31 but n = 32" mass_operator(
            Mm[:, 1:31], bm; kernel = :project)
        @test_throws r"^DimensionMismatch: the mass matrix is 32×33 but n = 32" mass_operator(
            hcat(Mm, Mm[:, 1]), bm; kernel = :project)
        @test_throws r"^DimensionMismatch: the mass matrix is 31×32 but n = 32" mass_operator(
            Mm[1:31, :], bm; kernel = :project)
    end

    @testset "$(rpad("CirculantMass refuses an element type FFTW does not transform",76))" begin
        b = PeriodicBSplineBasis(UniformMesh(16, 0.0 .. 1.0), 3)
        M = Matrix(mass_matrix(SplineQuadrature(b)))
        @test_throws r"^ArgumentError: CirculantMass transforms Float32 and Float64, not Float16; .*CyclicBandedMass" CirculantMass(
            Float16.(M), 16)
        @test_throws r"^ArgumentError: CirculantMass transforms Float32 and Float64, not ComplexF64; .*CyclicBandedMass" CirculantMass(
            complex(M), 16)
        @test_throws r"^ArgumentError: CirculantMass transforms Float32 and Float64, not BigFloat; .*CyclicBandedMass" CirculantMass(
            BigFloat.(M), 16)
        @test_throws r"^ArgumentError: CirculantMass transforms Float32 and Float64, not ComplexF64; .*CyclicBandedMass" CirculantMass(
            complex(M[:, 1]), 16)
        # element types that are not concrete, whatever their entries hold
        for S in (Any, Real, Number, Union{Float32, Float64})
            pattern = Regex("^ArgumentError: CirculantMass transforms Float32 and Float64, " *
                            "not \\Q$(S)\\E; .*CyclicBandedMass")
            @test_throws pattern CirculantMass(Matrix{S}(M), 16)
            @test_throws pattern CirculantMass(Matrix{S}(M), 16; rtol = 1e-8)
            @test_throws pattern CirculantMass(Vector{S}(M[:, 1]), 16)
        end
        # a concrete element type that is not a number
        @test_throws r"^ArgumentError: CirculantMass transforms Float32 and Float64, not Char; .*CyclicBandedMass" CirculantMass(
            fill('a', 16, 16), 16)
        # a complex matrix of a uniform mesh takes the cyclic banded representation
        @test mass_operator(complex(M), b) isa CyclicBandedMass{ComplexF64}

        # an integer matrix computes in Float64, as `FactorizedMass` does
        Mi = round.(Int, 10^6 .* M)
        opi = CirculantMass(Mi, 16)
        @test opi isa CirculantMass{Float64}
        x = randn(16)
        @test eltype(opi \ x) === Float64
        @test eltype(opi \ Float32.(x)) === Float64
        @test relative_residual(Mi, opi \ x, x) < residual_bound(Mi, Float64)
        @test CirculantMass(Mi[:, 1], 16) isa CirculantMass{Float64}
    end

    @testset "$(rpad("a CirculantMass solves real, strided and complex arguments",76))" begin
        for T in (Float32, Float64)
            b = PeriodicBSplineBasis(UniformMesh(16, zero(T) .. one(T)), 3)
            q = SplineQuadrature(b)
            op = mass_operator(q)
            @test op isa CirculantMass{T}
            M = mass_matrix(q)
            relres(y, x) = relative_residual(M, y, x)
            bound = residual_bound(M, T)

            # a real argument and result
            x = T.(randn(16))
            y = op \ x
            @test eltype(y) === T
            @test relres(y, x) < bound
            @test min_allocated(mass_solve!, similar(x), op, x) == 0

            # a stride-2 argument and result
            xs = view(fill(T(7), 32), 1:2:32)
            xs .= x
            ys = view(fill(T(7), 32), 1:2:32)
            mass_solve!(ys, op, xs)
            @test relres(ys, x) < bound
            @test all(==(T(7)), parent(ys)[2:2:end])
            @test min_allocated(mass_solve!, ys, op, xs) == 0

            # a Float32 argument of a Float64 operator
            if T === Float64
                x32 = Float32.(randn(16))
                y = zeros(16)
                mass_solve!(y, op, x32)
                @test relres(y, x32) < bound
                @test min_allocated(mass_solve!, y, op, x32) == 0
            end

            # a complex argument, solved through its real and imaginary parts
            xc = Complex{T}.(randn(16), randn(16))
            yc = op \ xc
            @test eltype(yc) === Complex{T}
            @test isapprox(yc, op \ real(xc) + im * (op \ imag(xc)); rtol = 8 * eps(T))
            @test relres(yc, xc) < bound
            @test min_allocated(mass_solve!, similar(xc), op, xc) == 0

            # aliased, in either path
            @test isapprox(ldiv!(op, copy(x)), op \ x; rtol = 8 * eps(T))
            @test isapprox(ldiv!(op, copy(xc)), op \ xc; rtol = 8 * eps(T))

            # a complex argument with a real result is refused before anything is written
            yr = fill(T(7), 16)
            @test_throws r"^ArgumentError: SpectralOperator: a complex argument needs a complex result" mass_solve!(
                yr, op, xc)
            @test all(==(T(7)), yr)
        end
    end

    @testset "$(rpad("a non-symmetric circulant matrix is solved through complex eigenvalues",76))" begin
        for T in (Float32, Float64)
            c = T[2, 1, 0, 0.5]
            op = CirculantMass(c, 4)
            @test op isa CirculantMass{T}
            C = Matrix(SimpleSplines.Circulant(c))
            @test C != transpose(C)
            for x in (T[1, 2, 3, 4], T.(randn(4)))
                y = op \ x
                @test eltype(y) === T
                @test relative_residual(C, y, x) < residual_bound(C, T)
            end
        end
    end

    @testset "$(rpad("a first column describes the matrix, and indexes like it",76))" begin
        # The baseline is the assembled matrix, not the indexing formula the type uses: a
        # comprehension written the way `getindex` is written would pass by construction.
        for p in 2:4, n in (12, 16, 31)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            M = Matrix(mass_matrix(q))
            C = SimpleSplines.Circulant(M[:, 1])
            @test size(C) == (n, n)
            @test eltype(C) == Float64
            @test maximum(abs, Matrix(C) - M) < 1e-12
            @test C[3, 1] == M[3, 1]
        end
    end

    @testset "$(rpad("the column and the matrix build the same operator",76))" begin
        for p in 2:4, n in (12, 16, 32)

            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            b = basis(q)
            M = mass_matrix(q)

            opM = mass_operator(M, b)
            opc = mass_operator(Vector(M[:, 1]), b)

            @test opc isa CirculantMass
            @test mass_matrix(opc) isa SimpleSplines.Circulant
            @test size(opc) == size(opM)
            @test maximum(abs, Matrix(opc) - Matrix(opM)) < 1e-12

            for _ in 1:3
                x = randn(n)
                @test opc \ x ≈ opM \ x atol = 1e-10
                @test M * (opc \ x) ≈ x atol = 1e-10
            end
        end
    end

    @testset "$(rpad("the column path is O(n) where the matrix path is O(n²)",76))" begin
        # The case from the issue: a periodic stiffness matrix shifted by the rank-one mean
        # projector is circulant like the matrix it came from, but forming it turns an O(n)
        # sparse assembly into an O(n²) dense one, and `CirculantMass` then keeps it.
        p, n = 5, 128
        b = PeriodicBSplineBasis(UniformMesh(n, 2π), p)
        S = stiffness_matrix(SplineQuadrature(b))
        shifted = Matrix(S) .+ inv(n)
        column = Vector(S[:, 1]) .+ inv(n)

        opM = mass_operator(shifted, b)
        opc = mass_operator(column, b)

        # Same operator, reached two ways.
        x = randn(n)
        @test opc \ x ≈ opM \ x atol = 1e-10
        @test shifted * (opc \ x) ≈ x atol = 1e-8

        # The saving is the point of the change, so it is measured rather than asserted. The
        # dense n×n matrix is 8n² bytes and the column is 8n; a factor of ten is far inside
        # that and leaves room for the plans and buffers both operators carry.
        @test Base.summarysize(opc) < Base.summarysize(opM) / 10

        # It is a saving in *storage*, and the operator keeps it: the whole point is that the
        # matrix is not retained for the life of the operator. `mass_matrix` proves which of
        # the two is held.
        @test Base.summarysize(mass_matrix(opc)) < Base.summarysize(mass_matrix(opM)) / 10

        # Construction is O(n) rather than O(n²) as well, because the circulance check has
        # nothing to verify on a `Circulant`. That is a saving in time, not in allocation —
        # the caller allocated the matrix either way, and the check is an allocation-free
        # loop over n² entries — so it is measured in `scripts/circulant_column_cost.jl`
        # rather than asserted here, where a timing would be flaky.
    end

    @testset "$(rpad("the column path does not weaken the circulance check",76))" begin
        # A `Circulant` is circulant by construction, so its check has nothing to verify.
        # Every other matrix is still verified.
        n = 16
        G = Matrix(mass_matrix(SplineQuadrature(PeriodicBSplineBasis(GradedMesh(n, 2π), 3))))
        @test_throws ArgumentError CirculantMass(G, n)

        # and a banded-but-not-circulant matrix is still refused
        B = Matrix(mass_matrix(SplineQuadrature(BSplineBasis(UniformMesh(n, 2π), 3))))
        @test_throws ArgumentError CirculantMass(B, nbasis(BSplineBasis(UniformMesh(n, 2π), 3)))
    end

    @testset "$(rpad("what the column form refuses",76))" begin
        n = 16
        u = PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
        c = Vector(mass_matrix(SplineQuadrature(u))[:, 1])

        # a mesh on which a first column does not describe the matrix at all
        for meshtype in (GradedMesh, RandomMesh)
            g = PeriodicBSplineBasis(meshtype(n, 2π), 3)
            @test_throws ArgumentError mass_operator(c, g)
        end

        # a column of the wrong length
        @test_throws DimensionMismatch CirculantMass(c, n - 1)
        @test_throws DimensionMismatch mass_operator(c[1:(n - 1)], u)

        # and no column at all
        @test_throws ArgumentError SimpleSplines.Circulant(Float64[])
    end

    @testset "$(rpad("the column form carries the deflation and the element type",76))" begin
        n = 32
        b = PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
        S = stiffness_matrix(SplineQuadrature(b))

        # the constants are in the kernel of a periodic stiffness matrix, so `:reject` must
        # refuse the column exactly as it refuses the matrix
        @test_throws ArgumentError mass_operator(Vector(S[:, 1]), b)

        opc = mass_operator(Vector(S[:, 1]), b; kernel = :project)
        opM = mass_operator(Matrix(S), b; kernel = :project)
        x = randn(n)
        x .-= sum(x) / n
        @test opc \ x ≈ opM \ x atol = 1e-10
        @test abs(sum(opc \ x)) < 1e-10          # the solution has no constant component

        # Float32 all the way through, rather than promoting to Float64 somewhere inside
        q32 = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2.0f0π), 3))
        c32 = Vector(mass_matrix(q32)[:, 1])
        @test eltype(c32) == Float32
        op32 = mass_operator(c32, basis(q32))
        @test op32 isa CirculantMass{Float32}
        @test eltype(mass_matrix(op32)) == Float32
    end

    @testset "$(rpad("the basis tabulation is sparse",76))" begin
        # (p+1)*nq structurally nonzero entries per row is the whole point: a dense
        # tabulation makes every assembly cost N times more than it should
        for p in 2:4
            n, nq = 32, quadrature_order(p)
            q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, 2π), p))
            Φ = basis_values(q, 0)
            @test Φ isa SparseMatrixCSC
            @test nnz(Φ) == n * (p + 1) * nq
            @test nnz(Φ) < 0.5 * length(Φ)
        end
    end

    @testset "$(rpad("the constant assemblies are memoised, not reassembled",76))" begin
        q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16, 2π), 3))
        A = mixed_matrix(q, 1, 1)
        B = mixed_matrix(q, 1, 1)
        @test A === B                       # the same object, not merely equal
        @test stiffness_matrix(q) === A
        @test derivative_matrix(q) === mixed_matrix(q, 0, 1)
    end
end
