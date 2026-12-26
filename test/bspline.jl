using SimpleSplines
using ForwardDiff
using LinearAlgebra
using Random
using Test

# a fixed seed, so that a failure on some random coefficients is reproducible
Random.seed!(0x2f7a91c4)

include("helpers/meshes.jl")

@testset "$(rpad("Periodic B-Spline Basis Tests",80))" begin
    @testset "$(rpad("construction and accessors",76))" begin
        b = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        @test nbasis(b) == 16                    # N = n, not n + p
        @test degree(b) == 3
        @test order(b) == 4                      # spline order k = p + 1
        @test nnodes(b) == nbasis(b)
        @test length(nodes(b)) == nbasis(b)
        @test eltype(b) == Float64
        @test eachindex(b) == 1:16
        @test length(knotvector(b)) == 5 * 16
        @test PeriodicBSplineBasis(16, 3) == PeriodicBSplineBasis(UniformMesh(16, 2π), 3)

        # a basis function spans p+1 cells, so it would wrap onto itself for n ≤ p
        @test_throws ArgumentError PeriodicBSplineBasis(UniformMesh(3, 2π), 3)
        @test_throws ArgumentError PeriodicBSplineBasis(UniformMesh(16, 2π), -1)
    end

    @testset "$(rpad("dimension is n, not n + p",76))" begin
        for p in 0:4, n in (8, 13, 16)

            @test nbasis(PeriodicBSplineBasis(UniformMesh(n, 2π), p)) == n
        end
    end

    @testset "$(rpad("partition of unity",76))" begin
        xs = collect(range(0, 2π, length = 97)[1:96])
        for p in 0:4, (nm, mk) in MESHES

            b = PeriodicBSplineBasis(mk(16), p)
            @test maximum(abs, [sum(b[x, j] for j in eachindex(b)) - 1 for x in xs]) < 1e-13
        end
    end

    @testset "$(rpad("non-negativity",76))" begin
        xs = collect(range(0, 2π, length = 97)[1:96])
        for p in 0:4, (nm, mk) in MESHES

            b = PeriodicBSplineBasis(mk(16), p)
            @test all(≥(-1e-14), b[xs, :])
        end
    end

    @testset "$(rpad("support is exactly p+1 cells",76))" begin
        for p in 0:4
            b = PeriodicBSplineBasis(UniformMesh(12, 2π), p)
            bnds = breakpoints(b)
            live = count(1:12) do k
                xs = range(bnds[k], bnds[k + 1], length = 7)[2:6]
                maximum(abs, [evaluate(b, 1, x) for x in xs]) > 1e-13
            end
            @test live == p + 1
        end
    end

    @testset "$(rpad("periodicity",76))" begin
        # the basis is defined on the torus: evaluation is invariant under x -> x + L, and
        # accepts arguments outside [0,L) by reducing them
        for p in 1:4, (nm, mk) in MESHES

            b = PeriodicBSplineBasis(mk(16), p)
            L = domainlength(b)
            for x in range(0.1, L - 0.1, length = 11), j in (1, 5, 16), d in 0:2
                @test evaluate(b, j, x, d) ≈ evaluate(b, j, x + L, d) atol = 1e-13
                @test evaluate(b, j, x, d) ≈ evaluate(b, j, x - 2L, d) atol = 1e-13
            end
        end
    end

    @testset "$(rpad("translation identity phi_{j+1}(x) = phi_j(x - h)",76))" begin
        # on a uniform mesh the basis functions are translates of one cardinal spline
        for p in 1:4
            n = 16
            b = PeriodicBSplineBasis(UniformMesh(n, 2π), p)
            h = 2π / n
            for x in range(0, 2π, length = 23), j in 1:(n - 1)

                @test evaluate(b, j + 1, x + h) ≈ evaluate(b, j, x) atol = 1e-13
            end
        end
    end

    @testset "$(rpad("smoothness is C^{p-1} across the seam and no more",76))" begin
        for p in 1:4
            b = PeriodicBSplineBasis(UniformMesh(12, 2π), p)
            L = domainlength(b)
            ε = 1e-9
            for d in 0:(p - 1)
                @test abs(evaluate(b, 1, ε, d) - evaluate(b, 1, L - ε, d)) < 1e-6
            end
            # the p-th derivative jumps: the basis is not smoother than C^{p-1}
            @test abs(evaluate(b, 1, ε, p) - evaluate(b, 1, L - ε, p)) > 1e-3
        end
    end

    @testset "$(rpad("derivative recursion against finite differences",76))" begin
        for p in 2:4, (nm, mk) in MESHES

            b = PeriodicBSplineBasis(mk(16), p)
            h = 1e-5
            for x in range(0.37, 5.9, length = 13), j in (1, 4, 11), d in 0:(p - 2)
                fd = (evaluate(b, j, x + h, d) - evaluate(b, j, x - h, d)) / 2h
                @test evaluate(b, j, x, d + 1) ≈ fd atol = 1e-6
            end
        end
    end

    @testset "$(rpad("automatic derivative at the seam and its periodic images",76))" begin
        # A dual number at the left endpoint, or at a whole number of periods from it, must
        # carry the derivative of the basis there, not NaN. The derivative recursion gives the
        # expected value. At order p the derivative jumps at the seam, and a + kL may round to
        # either side of it; both sides of each test reduce the same x, so they take the same
        # one-sided derivative.
        D(f, x) = ForwardDiff.derivative(f, x)
        for p in 1:4, M in (UniformMesh, GradedMesh, RandomMesh), a in (0.0, -0.3)
            b = PeriodicBSplineBasis(M(8, (a, a + 2π)), p)
            L = domainlength(b)
            for x in (a, a + L, a - L, a + 3L), d in 0:(p - 1)

                for j in eachindex(b)
                    @test D(t -> evaluate(b, j, t, d), x) ≈ evaluate(b, j, x, d + 1) rtol=1e-12 atol=1e-12
                end
                _, v′ = evaluate_all(b, x, d + 1)
                @test D(t -> evaluate_all(b, t, d)[2], x) ≈ v′ rtol=1e-12 atol=1e-12
            end
        end
        # degree 4 at the knot x = 0 against a central difference, whose truncation error
        # h²|φ'''|/6 is about 1e-11 here and its rounding error eps/h 2e-10
        b = PeriodicBSplineBasis(UniformMesh(8, 2π), 4)
        h = 1e-6
        for x in (0.0, 2π), j in eachindex(b)

            fd = (evaluate(b, j, x + h) - evaluate(b, j, x - h)) / 2h
            @test D(t -> evaluate(b, j, t), x) ≈ fd atol = 1e-8
        end
        # A few ulps from a seam, the reduced point can round to just below a or to a + L.
        # Unless the reduction brings it back onto [a,a+L), `evaluate` and `findcell` pick
        # different spans there, and the p-th derivatives of `evaluate` and `evaluate_all`
        # differ by the jump. This sweep reaches both sides for both values of a.
        for p in 1:4, a in (0.0, -0.3)

            b = PeriodicBSplineBasis(UniformMesh(8, (a, a + 2π)), p)
            L = domainlength(b)
            xs = [nextfloat(a + k * L, s) for k in -10:10 for s in -3:3]
            @test all(xs) do x
                j₀, v = evaluate_all(b, x, p)
                w = [evaluate(b, basis_index(b, j₀ + t - 1), x, p) for t in eachindex(v)]
                all(v .≈ w)
            end
        end
        # Just below b the image x̃ - L can round onto a, which adds the first basis function
        # beside the last ones: at degree 0 a second value 1, at degree p a second p-th
        # derivative. On random spans b - a is inexact. Outside the block of `evaluate_all`
        # every function must be zero, and inside it the two must agree.
        rng = Xoshiro(20261120)
        bad = []
        for T in (Float64, Float32), _ in 1:400

            lo, hi = random_span(rng, T)
            n, p = rand(rng, 6:16), rand(rng, 0:3)
            b = PeriodicBSplineBasis(UniformMesh{T}(n, lo .. hi), p)
            for x in (prevfloat(hi), prevfloat(hi, 2), lo, nextfloat(lo))
                j₀, v = evaluate_all(b, x, p)
                inblock = [basis_index(b, j₀ + t - 1) for t in eachindex(v)]
                w = [evaluate(b, j, x, p) for j in eachindex(b)]
                ok = all(w[inblock] .≈ v) &&
                     all(iszero, w[setdiff(eachindex(b), inblock)])
                ok || push!(bad, (T, lo, hi, n, p, x))
            end
        end
        @test isempty(bad)
        # On 0.1 .. 1.1 the length rounds to 1.0. At x = -0.9 the reduced point is just below
        # a, and adding L to it rounds to a + L, which is outside [a,a+L).
        for (lo, hi) in ((0.1, 1.1), (0.3, 1.0), (1e-3, 2.5)), p in 1:3

            b = PeriodicBSplineBasis(UniformMesh(8, (lo, hi)), p)
            a, L = leftendpoint(domain(b)), domainlength(b)
            xs = [-0.9; [nextfloat(a + k * L, s) for k in -10:10 for s in -3:3]]
            @test all(xs) do x
                j₀, v = evaluate_all(b, x, p)
                w = [evaluate(b, basis_index(b, j₀ + t - 1), x, p) for t in eachindex(v)]
                all(v .≈ w)
            end
        end
        # Far out, L * fld(x - a, L) need not be a float, and a rounded product loses the
        # remainder: 11184813 * 3 rounds to 33554440 in Float32. With a = 0 the remainder of
        # `mod` is exact, so the reduced point must land in the cell of `mod(x, L)`.
        b = PeriodicBSplineBasis(UniformMesh(8, (0.0f0, 3.0f0)), 0)
        for x in Float32[33554440, -33554440, 16777219, 50000001, 1.2345678f8]
            @test [evaluate(b, j, x) for j in eachindex(b)] ==
                  [evaluate(b, j, mod(x, 3.0f0)) for j in eachindex(b)]
        end
        # Further out, fld(x - a, L) is itself rounded and misses by whole periods: in Float32
        # beyond about 1e8 on a domain of length 3, in Float64 beyond about 1e16 on one of 2π.
        # The reduced point must still lie in [a,a+L), where `evaluate` and `evaluate_all`
        # agree, and a dual derivative must stay finite. On the two short domains the
        # quotient (x - a) / L overflows above about 4.8e37 and 2e307.
        for (lo, hi, es) in ((0.3f0, 3.3f0, 8:37), (0.1, 0.1 + 2π, 15:7:302),
            (-0.2f0, -0.06f0, 30:37), (0.77, 0.88, 300:307))
            b = PeriodicBSplineBasis(UniformMesh(8, (lo, hi)), 3)
            T = typeof(lo)
            xs = [T(s * m * 10.0^e) for e in es for m in (1, 3.7, 5.565039, 6.4945377920735)
                  for s in (-1, 1)]
            @test all(xs) do x
                j₀, v = evaluate_all(b, x)
                w = [evaluate(b, basis_index(b, j₀ + t - 1), x) for t in eachindex(v)]
                all(v .≈ w)
            end
        end
        # A point of [a,a+L) is not enough far out: it must be the periodic image of x. With
        # a = 0 the remainder of `mod` is exact at any distance, so `evaluate_all` at x must
        # equal it at `mod(x, L)`. A rounded pass loses the image (Float32 on [0, 3] at 2^50
        # gave 2 for 1).
        for (lo, hi, es) in ((0.0f0, 3.0f0, 9:2:37), (0.0, 2π, 17:7:302))
            b = PeriodicBSplineBasis(UniformMesh(8, (lo, hi)), 3)
            T, L = typeof(lo), domainlength(b)
            xs = [T(2^50);
                  [T(s * m * 10.0^e) for e in es
                   for m in (1, 3.7, 5.565039, 6.4945377920735) for s in (-1, 1)]]
            @test all(xs) do x
                j₀, v = evaluate_all(b, x)
                k₀, w = evaluate_all(b, mod(x, L))
                j₀ == k₀ && all(v .≈ w)
            end
        end
        # A Rational point is reduced by `mod`, exactly; the product of a pass overflows its
        # integers near typemax.
        b = PeriodicBSplineBasis(UniformMesh(8, (0 // 1, 3 // 1)), 1)
        for x in (-typemax(Int) // 1, typemax(Int) // 1, -7 // 3)
            @test evaluate_all(b, x) == evaluate_all(b, mod(x, 3 // 1))
        end
        # On a domain of subnormal length the quotient overflows already at |x| of order 1.
        # `evaluate_all` returns Inf on such a domain (issue #74), so the check is the
        # partition of unity of `evaluate`, which a point left outside [a,a+L) would break.
        for (lo, hi, es) in ((0.0f0, 1.0f-39, -1:37), (0.0, 1e-309, -1:7:307))
            b = PeriodicBSplineBasis(UniformMesh(8, (lo, hi)), 3)
            T = typeof(lo)
            xs = [T(s * m * 10.0^e) for e in es for m in (1, 3.7, 5.565039, 6.4945377920735)
                  for s in (-1, 1)]
            @test all(x -> sum(j -> evaluate(b, j, x), eachindex(b)) ≈ 1, xs)
        end
        # Near -floatmax the float `fld` overflows internally on a long domain:
        # fld(-floatmax, 2.3e306) is -Inf. The reduced point must still be finite and inside.
        b = PeriodicBSplineBasis(UniformMesh(8, (0.0, 9.672930968417535e297)), 3)
        for x in (-floatmax(Float64), floatmax(Float64), -floatmax(Float64) / 3)
            j₀, v = evaluate_all(b, x)
            w = [evaluate(b, basis_index(b, j₀ + t - 1), x) for t in eachindex(v)]
            @test all(v .≈ w) && sum(v) ≈ 1
        end
        far = ((0.3f0, 3.3f0, -5.565039f8), (0.1, 0.1 + 2π, -6.49453779207352e16))
        for (lo, hi, x) in far
            b = PeriodicBSplineBasis(UniformMesh(8, (lo, hi)), 3)
            @test all(j -> isfinite(D(t -> evaluate(b, j, t), x)), eachindex(b))
        end
    end

    @testset "$(rpad("indexing forms agree",76))" begin
        b = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        xs = collect(range(0.1, 6.0, length = 17))
        @test b[0.7, 3] == evaluate(b, 3, 0.7)
        @test b[0.7, :] == [b[0.7, j] for j in eachindex(b)]
        @test b[xs, 3] == [b[x, 3] for x in xs]
        @test b[xs, :] == [b[x, j] for x in xs, j in eachindex(b)]
        @test b(0.7, 3) == b[0.7, 3]
    end

    @testset "$(rpad("expansion evaluation",76))" begin
        b = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        û = randn(nbasis(b))
        for x in range(0.1, 6.0, length = 11)
            @test evaluate(b, û, x) ≈ sum(û[j] * b[x, j] for j in eachindex(b))
            @test evaluate(b, û, x, 1) ≈
                  sum(û[j] * evaluate(b, j, x, 1) for j in eachindex(b))
        end
        @test evaluate(b, û, [0.3, 1.1]) ≈ [evaluate(b, û, 0.3), evaluate(b, û, 1.1)]
        @test_throws DimensionMismatch evaluate(b, randn(3), 0.5)
    end

    @testset "$(rpad("bounds and argument checks",76))" begin
        b = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        @test_throws BoundsError evaluate(b, 0, 0.5)
        @test_throws BoundsError evaluate(b, 17, 0.5)
        @test_throws ArgumentError evaluate(b, 1, 0.5, -1)
        for T in (Float64, Float32)
            bp = PeriodicBSplineBasis(UniformMesh(8, zero(T) .. T(2π)), 2)
            x = T(0.73)
            for d in 0:1
                @test evaluate(bp, big(1), x, d) === evaluate(bp, 1, x, d)
                @test evaluate(bp, big(nbasis(bp)), x, d) ===
                      evaluate(bp, nbasis(bp), x, d)
                @test evaluate(bp, Int32(2), x, d) === evaluate(bp, 2, x, d)
            end
            @test_throws BoundsError(bp, big(0)) evaluate(bp, big(0), x)
            @test_throws BoundsError(bp, big(nbasis(bp) + 1)) evaluate(
                bp, big(nbasis(bp) + 1), x)
        end
    end

    @testset "$(rpad("Greville nodes",76))" begin
        # on a uniform mesh the Greville abscissae are the breakpoints shifted by (p+1)/2
        # cells, and they lie in [0,L)
        for p in 1:4
            b = PeriodicBSplineBasis(UniformMesh(8, 8.0), p)
            ξ = nodes(b)
            @test all(0 .≤ ξ .< 8.0)
            @test length(unique(round.(ξ; digits = 10))) == nbasis(b)
        end
        # for p = 1 the Greville point of phi_j is where the hat function peaks, i.e. the
        # breakpoint one cell over, so the node set is the breakpoint set cyclically shifted.
        # `breakpoints` returns the n+1 cell boundaries of the interval; on a torus the last
        # is the periodic image of the first and is dropped, so the comparison is against the
        # n distinct ones.
        distinct = breakpoints(UniformMesh(8, 8.0))[begin:(end - 1)]
        @test sort(nodes(PeriodicBSplineBasis(UniformMesh(8, 8.0), 1))) ≈ distinct
        @test nodes(PeriodicBSplineBasis(UniformMesh(8, 8.0), 1)) ≈ circshift(distinct, -1)
    end

    @testset "$(rpad("equality and hashing",76))" begin
        b1 = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        b2 = PeriodicBSplineBasis(UniformMesh(16, 2π), 3)
        b3 = PeriodicBSplineBasis(UniformMesh(16, 2π), 2)
        @test b1 == b2
        @test hash(b1) == hash(b2)
        @test isequal(b1, b2)
        @test isapprox(b1, b2)
        @test b1 != b3
        @test !isapprox(b1, b3)
    end
end

@testset "$(rpad("Span End Tests",80))" begin
    @testset "$(rpad("clamped: the basis does not vanish at b",76))" begin
        # a + (b - a) * n / n rounds to 2.1570321732324693 here; a knot vector that ends
        # there falls short of b, and every basis function then vanishes at b
        a, b = 0.41192477391208715, 2.1570321732324698
        B = BSplineBasis(UniformMesh(11, a .. b), 3)
        @test first(knotvector(B)) == a
        @test last(knotvector(B)) == b
        @test B[b, nbasis(B)] ≈ 1
        @test sum(B[b, j] for j in eachindex(B)) ≈ 1
        @test first(nodes(B)) == a
        @test last(nodes(B)) == b
    end

    @testset "$(rpad("clamped: nodes and the value at b on random spans",76))" begin
        # Each entry of `bad` is a span on which a clamped basis failed one of: every node in
        # [a, b] and in order; the first and last node exactly a and b (p ≥ 1, where they are
        # the Greville averages of the p-fold end knots); a partition of unity at b, through
        # both `evaluate` and `evaluate_all`, to 8 eps.
        for T in (Float64, Float32)
            tol = 8 * eps(T)
            rng = Xoshiro(0xb5e1)
            bad = []
            for _ in 1:2000
                a, b = random_span(rng, T)
                n = rand(rng, 1:32)
                p = rand(rng, 0:5)
                for m in (UniformMesh{T}(n, a .. b), GradedMesh{T}(n, a .. b),
                    RandomMesh{T}(n, a .. b; seed = rand(rng, 1:1000)))
                    B = BSplineBasis(m, p)
                    ξ = nodes(B)
                    ok = all(x -> a ≤ x ≤ b, ξ) && issorted(ξ)
                    ok &= p == 0 || (first(ξ) == a && last(ξ) == b)
                    φ = B[b, :]
                    ok &= any(!iszero, φ) && abs(sum(φ) - 1) ≤ tol
                    ok &= abs(sum(last(evaluate_all(B, b))) - 1) ≤ tol
                    ok || push!(bad, (typeof(m), a, b, n, p))
                end
            end
            @test isempty(bad)
        end
    end
end

@testset "$(rpad("a Float32 basis at a Float64 point evaluates in Float64",80))" begin
    # The knots k/8 of a uniform cubic basis on [0, 1] are exact in Float32, so a Float64 point
    # evaluates in Float64 to a few eps(Float64) of the exact value. A basis that rounded the
    # point to Float32 first misses by orders of magnitude more than that.
    B₃(t) = sum((-1)^k * binomial(4, k) * max(t - k, 0)^3 for k in 0:4) / 6
    # Cox–de Boor on the knot vector, in BigFloat, with 0/0 taken as 0 at repeated knots
    function coxdeboor(t, j, p, x)
        p == 0 && return BigFloat(t[j] ≤ x < t[j + 1])
        w(a, b) = b == a ? zero(x) : (x - a) / (b - a)
        w(t[j], t[j + p]) * coxdeboor(t, j, p - 1, x) +
        (1 - w(t[j + 1], t[j + p + 1])) * coxdeboor(t, j + 1, p - 1, x)
    end
    clamped = BSplineBasis(UniformMesh(8, 0.0f0 .. 1.0f0), 3)
    periodic = PeriodicBSplineBasis(UniformMesh(8, 0.0f0 .. 1.0f0), 3)
    t = BigFloat.(knotvector(clamped))
    references = (
        clamped => (j, x) -> coxdeboor(t, j, 3, big(x)),
        # φ_j of the periodic basis is B₃ shifted to start at the knot (j - 1)/8
        periodic => (j, x) -> B₃(mod(8 * big(x) - (j - 1), 8)))
    xs = (0.1, 0.3, 0.71, 0.9999)
    rng = Xoshiro(0x51f2)
    for (b, φ) in references
        @test all(Iterators.product(eachindex(b), xs)) do (j, x)
            v = evaluate(b, j, x)
            v isa Float64 && abs(v - φ(j, x)) ≤ 8 * eps(Float64)
        end
        # the Float32 point is a different point: some value there misses the bound above
        @test any(Iterators.product(eachindex(b), xs)) do (j, x)
            abs(evaluate(b, j, Float32(x)) - φ(j, x)) > 8 * eps(Float64)
        end
        û = Float32.(randn(rng, nbasis(b)))
        for x in xs
            v = evaluate(b, û, x)
            ref = sum(û[j] * φ(j, x) for j in eachindex(b))
            # the φ_j are non-negative, so the rounding scales with Σ |û_j| φ_j(x) ≤ max |û_j|
            bound = 8 * eps(Float64) * sum(abs(û[j]) * φ(j, x) for j in eachindex(b))
            @test v isa Float64
            @test abs(v - ref) ≤ bound
            @test abs(evaluate(b, û, Float32(x)) - ref) > bound
        end
    end
end

@testset "$(rpad("clamped evaluate returns zero at extreme outside points",80))" begin
    # Outside the domain of a bounded basis every basis function and derivative vanishes;
    # returning early avoids overflow in `(x - kv[k]) / a` at values near `floatmax(T)`.
    for T in (Float64, Float32, Float16)
        m = UniformMesh(8, zero(T) .. one(T))
        xs = (floatmax(T), -floatmax(T), floatmax(T) / 2, -floatmax(T) / 2)
        for p in 0:3
            bases = p == 0 ? (BSplineBasis(m, p), MSplineBasis(m, p)) :
                    (BSplineBasis(m, p), MSplineBasis(m, p),
                BSplineBasis(m, p, Dirichlet()))
            for basis in bases
                for x in xs
                    for d in 0:1
                        @test all(eachindex(basis)) do j
                            evaluate(basis, j, x, d) === zero(T)
                        end
                    end
                end
            end
        end
    end
end
