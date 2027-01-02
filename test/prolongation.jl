using LinearAlgebra
using Random
using SimpleSplines
using SparseArrays
using Test

# The reference of every accuracy test is the evaluation of both splines at the same points, which
# shares no formula with the prolongation. Errors are in units of `eps` for coefficients in [-1, 1].

clamped(y, p) = BSplineBasis(GeneralMesh(y), p)
torus(y, p) = PeriodicBSplineBasis(GeneralMesh(y), p)

# Add `k` random breaks, each in the middle 60 % of a cell.
function refine(rng, y::Vector{T}, k) where {T}
    x = copy(y)
    for _ in 1:k
        i = rand(rng, 1:(length(x) - 1))
        insert!(x, i + 1, T(x[i] + (x[i + 1] - x[i]) * (0.2 + 0.6rand(rng))))
    end
    return x
end
breaks(rng, ::Type{T}, n, a = 0, b = 1) where {T} = refine(rng, T[a, b], n - 1)
coefficients_for(rng, b) = eltype(b).(2 .* rand(rng, nbasis(b)) .- 1)

shaped(b, c) = c
shaped(b::TensorProductBasis, c) = reshape(c, size(b))

function mismatch(rng, fine, coarse, points)
    T = promote_type(eltype(fine), eltype(coarse))
    P = prolongation_matrix(fine, coarse)
    @test P isa SparseMatrixCSC{T, Int}
    @test size(P) == (nbasis(fine), nbasis(coarse))
    u = coefficients_for(rng, coarse)
    v = shaped(fine, P * u)
    w = shaped(coarse, u)
    return maximum(abs(evaluate(fine, v, x) - evaluate(coarse, w, x)) for x in points) /
           eps(T)
end
line(rng, ::Type{T}, n, a = 0, b = 1) where {T} = [T(a + (b - a) * rand(rng)) for _ in 1:n]
grid(rng, ::Type{T}, n, Ls...) where {T} = [map(L -> T(L * rand(rng)), Ls) for _ in 1:n]

@testset "$(rpad("prolongation: known matrices",80))" begin
    # a hat function in two halves, and the de Casteljau subdivision of a parabola
    @test prolongation_matrix(clamped([0, 0.5, 1], 1), clamped([0.0, 1], 1)) ==
          [1 0; 0.5 0.5; 0 1]
    @test prolongation_matrix(clamped([0, 0.25, 1], 2), clamped([0.0, 1], 2)) ==
          [1 0 0; 0.75 0.25 0; 0 0.75 0.25; 0 0 1]
    # degree 0 copies the value of the cell that is divided
    @test prolongation_matrix(clamped([0, 0.5, 0.75, 1], 0), clamped([0, 0.5, 1], 0)) ==
          [1 0; 0 1; 0 1]
    # the two-scale relation of the cardinal parabola: 1/4, 3/4, 3/4, 1/4
    P = prolongation_matrix(torus(0:0.5:4, 2), torus(0:1.0:4, 2))
    @test P[:, 1] == [0.25, 0.75, 0.75, 0.25, 0, 0, 0, 0]
    @test P[:, 4] == [0.75, 0.25, 0, 0, 0, 0, 0.25, 0.75]
    # the elevation of the Bernstein basis from degree 1 to 2 and from 1 to 3
    @test prolongation_matrix(clamped([0.0, 1], 2), clamped([0.0, 1], 1)) ==
          [1 0; 0.5 0.5; 0 1]
    @test prolongation_matrix(clamped([0.0, 1], 3), clamped([0.0, 1], 1)) ≈
          [1 0; 2/3 1/3; 1/3 2/3; 0 1]
end

@testset "$(rpad("prolongation: one variable, $T, $kind, p = $p",80))" for T in (
        Float32, Float64),
    (kind, basis) in ((:clamped, clamped), (:periodic, torus)), p in 0:6
    rng = Xoshiro(p)
    for trial in 1:12, (a, b) in ((0, 1), (-3, 2))

        y = breaks(rng, T, p + 1 + trial, a, b)
        fine, coarse = basis(refine(rng, y, trial), p), basis(y, p)
        @test mismatch(rng, fine, coarse, line(rng, T, 40, a, b)) ≤ 10 * (p + 1)
        P = prolongation_matrix(fine, coarse)
        @test minimum(nonzeros(P)) ≥ 0
        @test maximum(abs, sum(P; dims = 2) .- 1) ≤ 10 * (p + 1) * eps(T)
        @test all(count(!iszero, P; dims = 2) .≤ p + 1)
    end
    b = basis(breaks(rng, T, p + 3), p)
    @test prolongation_matrix(b, b) == I
    # 100 breaks in one cell: the rows at its right end change at each insertion
    y = T.(0:(p + 1)) ./ (p + 1)
    x = sort!([y; T.((1:100) ./ (101 * (p + 1)))])
    @test mismatch(rng, basis(x, p), basis(y, p), line(rng, T, 40)) ≤ 10 * (p + 1)
end

@testset "$(rpad("prolongation: families of meshes, $T on [0, $L]",80))" for T in (
        Float32, Float64),
    L in (1, 2π, 10)

    rng = Xoshiro(2)
    for n in (5, 7, 12, 33, 100), k in (2, 3, 5), mesh in (UniformMesh{T}, GradedMesh{T})
        f, c = mesh(k * n, L), mesh(n, L)
        X = line(rng, T, 20, 0, L)
        for basis in (BSplineBasis, PeriodicBSplineBasis)
            @test mismatch(rng, basis(f, 3), basis(c, 3), X) ≤ 40 * n
        end
    end
end

@testset "$(rpad("prolongation: the tolerance for a break is 4 eps of the interval",80))" begin
    e = eps()
    for basis in (clamped, torus)
        f(s) = basis([0, 0.25, 0.5 + s, 1], 1)
        c = basis([0, 0.5, 1], 1)
        @test prolongation_matrix(f(3.5e), c) isa SparseMatrixCSC
        @test prolongation_matrix(f(-3.5e), c) isa SparseMatrixCSC
        @test_throws r"^ArgumentError: .*is no break of the fine" prolongation_matrix(
            f(4.5e), c)
        @test_throws r"^ArgumentError: .*is no break of the fine" prolongation_matrix(
            f(-4.5e), c)
        # an end of the interval is a break like any other
        @test prolongation_matrix(f(0), basis([0, 0.5, 1 + 3e], 1)) isa SparseMatrixCSC
        @test_throws r"^ArgumentError: .*interval of the fine mesh" prolongation_matrix(
            f(0), basis([0, 0.5, 1 + 5e], 1))
        @test_throws r"^ArgumentError: .*interval of the fine mesh" prolongation_matrix(
            f(0), basis([-5e, 0.5, 1], 1))
        # the larger end sets the scale, on either side
        for (a, b) in ((-16, 1), (-1, 16)), (s, accepted) in ((60e, true), (68e, false))

            pair = (basis([a, 0.25, 0.5 + s, b], 1), basis([a, 0.5, b], 1))
            if accepted
                @test prolongation_matrix(pair...) isa SparseMatrixCSC
            else
                @test_throws r"^ArgumentError: .*is no break of the fine" prolongation_matrix(pair...)
            end
        end
        # two coarse breaks are not one fine break
        @test_throws r"^ArgumentError: .*match one break" prolongation_matrix(
            f(0), basis([0, 0.5, 0.5 + e, 1], 1))
        # an end matches the end, also where the nearest fine break is another one
        narrow = basis([0, 0.5, 1 - 2e, 1], 1)
        P = prolongation_matrix(narrow, basis([0, 0.5, 1 - 2e], 1))
        @test size(P, 1) == nbasis(narrow)
        @test sum(P; dims = 2) ≈ ones(nbasis(narrow))
        narrow = basis([0, 2e, 0.5, 1], 1)
        P = prolongation_matrix(narrow, basis([2e, 0.5, 1], 1))
        @test size(P, 1) == nbasis(narrow)
        @test sum(P; dims = 2) ≈ ones(nbasis(narrow))
        # the coarser of the two precisions sets `eps`, in either order
        y32, y64 = Float32[0, 0.1, 0.7, 1], [0, 0.05, 0.1, 0.7, 1]
        @test prolongation_matrix(basis(y64, 2), basis(y32, 2)) isa SparseMatrixCSC{Float64}
        @test prolongation_matrix(basis(Float32.(y64), 2), basis([0, 0.1, 0.7, 1], 2)) isa
              SparseMatrixCSC{Float64}
    end
end

@testset "$(rpad("prolongation: one cell and a higher degree, $T",80))" for T in (
    Float32, Float64)
    rng = Xoshiro(3)
    for p in 0:5, q in (p + 1):7, n in (1, 4)
        fine, coarse = clamped(breaks(rng, T, n), q), clamped(T[0, 1], p)
        @test mismatch(rng, fine, coarse, line(rng, T, 40)) ≤ 10 * (q + 1)
        P = prolongation_matrix(fine, coarse)
        @test minimum(nonzeros(P)) ≥ 0
        @test maximum(abs, sum(P; dims = 2) .- 1) ≤ 10 * (q + 1) * eps(T)
    end
end

@testset "$(rpad("prolongation: BigFloat and Rational",80))" begin
    for T in (BigFloat, Rational{Int})
        for (f, c) in (
            (BSplineBasis(UniformMesh{T}(6, 1), 2), BSplineBasis(UniformMesh{T}(2, 1), 2)),
            (BSplineBasis(UniformMesh{T}(3, 1), 3), BSplineBasis(UniformMesh{T}(1, 1), 2)),
            (PeriodicBSplineBasis(UniformMesh{T}(6, 1), 2),
            PeriodicBSplineBasis(UniformMesh{T}(3, 1), 2)))
            u = T[1, 2, -1, 3][1:nbasis(c)]
            P = @inferred prolongation_matrix(f, c)
            @test P isa SparseMatrixCSC{T, Int}
            v = P * u
            @test eltype(v) == T
            at(b, a, x) = sum(a[j] * evaluate(b, j, x) for j in eachindex(a))
            bound = T == BigFloat ? 10 * (degree(f) + 1) * eps(T) : 0
            @test all(abs(at(f, v, x) - at(c, u, x)) ≤ bound
            for x in T[1 // 7, 2 // 5, 8 // 9])
        end
    end
    # a rational break is exact, so no difference is accepted
    near = 1 // 2 + 1 // 10^17
    @test_throws r"^ArgumentError: .*is no break of the fine" prolongation_matrix(
        BSplineBasis(GeneralMesh{Rational{Int}}([0, 1 // 4, near, 1]), 1),
        BSplineBasis(GeneralMesh{Rational{Int}}([0, 1 // 2, 1]), 1))

    # rational fine breaks that round to an endpoint in the coarse float type stay distinct
    for (T, δ) in ((Float32, 1 // 10^9), (Float64, 1 // 10^17))
        f = BSplineBasis(GeneralMesh{Rational{Int}}([0, 1 - δ, 1]), 2)
        c = BSplineBasis(GeneralMesh{T}([0, 1]), 2)
        P = @inferred prolongation_matrix(f, c)
        @test P isa SparseMatrixCSC{T, Int}
        @test minimum(nonzeros(P)) ≥ 0
        @test maximum(abs, sum(P; dims = 2) .- 1) ≤ 8 * eps(T)
        @test mismatch(Xoshiro(11), f, c, line(Xoshiro(12), T, 20)) ≤ 20

        fp = PeriodicBSplineBasis(
            GeneralMesh{Rational{Int}}([0, 1 // 3, 2 // 3, 1 - δ, 1]), 2)
        cp = PeriodicBSplineBasis(GeneralMesh{T}([0, 1 // 3, 2 // 3, 1]), 2)
        Pp = @inferred prolongation_matrix(fp, cp)
        @test Pp isa SparseMatrixCSC{T, Int}
        @test minimum(nonzeros(Pp)) ≥ 0
        @test maximum(abs, sum(Pp; dims = 2) .- 1) ≤ 8 * eps(T)
        @test mismatch(Xoshiro(13), fp, cp, line(Xoshiro(14), T, 20)) ≤ 20
    end

    # mixed rational fine / float coarse insertion does not overflow fixed-width rationals
    a, b = 1 // 11, 9 // 13
    τ = 1 // 3 + 1 // 10^17
    for p in (1, 2)
        f = BSplineBasis(GeneralMesh{Rational{Int64}}([0, a, τ, b, 1]), p)
        c = BSplineBasis(GeneralMesh{Float64}([0, a, b, 1]), p)
        P = @inferred prolongation_matrix(f, c)
        @test P isa SparseMatrixCSC{Float64, Int}
        @test minimum(nonzeros(P)) ≥ 0
        @test maximum(abs, sum(P; dims = 2) .- 1) ≤ 8 * eps(Float64)
        @test mismatch(Xoshiro(15), f, c, line(Xoshiro(16), Float64, 20)) ≤ 20
    end
end

@testset "$(rpad("prolongation: tensor products, $T",80))" for T in (Float32, Float64)
    rng = Xoshiro(4)
    y = (breaks(rng, T, 3), breaks(rng, T, 5), breaks(rng, T, 2))
    x = refine.(Ref(rng), y, (2, 3, 1))
    make(z) = clamped(z[1], 2) ⊗ torus(z[2], 3) ⊗ clamped(z[3], 1)
    @test mismatch(rng, make(x), make(y), grid(rng, T, 40, 1, 1, 1)) ≤ 60
    one_axis(z) = TensorProductBasis(clamped(z, 2))
    @test prolongation_matrix(one_axis(x[1]), one_axis(y[1])) ==
          prolongation_matrix(clamped(x[1], 2), clamped(y[1], 2))
end

@testset "$(rpad("prolongation: polar bases, $T, degrees $p, $q",80))" for T in (
        Float32, Float64),
    (p, q) in ((2, 1), (2, 2), (3, 3), (5, 4))

    rng = Xoshiro(10p + q)
    ys, yt = breaks(rng, T, 4), breaks(rng, T, 7, 0, 6)
    xs, xt = refine(rng, ys, 4), refine(rng, yt, 6)
    points = [[(zero(T), T(t)) for t in 0:5]; grid(rng, T, 60, 1, 6)]
    coarse = PolarSplineBasis(clamped(ys, p), torus(yt, q))
    # the radius alone: the default pole functions are the same
    @test mismatch(rng, PolarSplineBasis(clamped(xs, p), torus(yt, q)), coarse, points) ≤ 60
    for (s, t) in ((ys, xt), (xs, yt), (xs, xt))
        fine = PolarSplineBasis(clamped(s, p) ⊗ torus(t, q), coarse)
        @test mismatch(rng, fine, coarse, points) ≤ 60
        twice = PolarSplineBasis(
            clamped(refine(rng, s, 2), p) ⊗ torus(refine(rng, t, 3), q), fine)
        @test mismatch(rng, twice, fine, points) ≤ 60
        @test mismatch(rng, twice, coarse, points) ≤ 60
    end
    # a higher degree on one radial cell
    one_cell = PolarSplineBasis(clamped(T[0, 1], p), torus(yt, q))
    higher = PolarSplineBasis(clamped(ys, p + 2) ⊗ torus(xt, q), one_cell)
    @test mismatch(rng, higher, one_cell, points) ≤ 60
    @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
        PolarSplineBasis(clamped(ys, p), torus(xt, q)), coarse)
end

@testset "$(rpad("prolongation: the element type is the promotion of the two",80))" begin
    on(M, y, p = 2) = BSplineBasis(GeneralMesh{M}(y), p)
    around(M, y, p = 2) = PeriodicBSplineBasis(GeneralMesh{M}(y), p)
    fine, coarse = [0, 1, 2, 4, 5, 6], [0, 2, 5, 6]
    types = (Float32, Float64, Rational{Int})
    for M in types, N in types

        T = promote_type(M, N)
        for basis in (on, around)
            @test prolongation_matrix(basis(M, fine), basis(N, coarse)) isa
                  SparseMatrixCSC{T, Int}
        end
        # the axes of one basis have two types
        for second in (on, around)
            @test prolongation_matrix(
                on(M, fine) ⊗ second(N, fine), on(M, coarse) ⊗ second(N, coarse)) isa
                  SparseMatrixCSC{T, Int}
        end
        # the cosines at the pole are not rational
        T <: Rational && continue
        disk = PolarSplineBasis(on(M, coarse), around(N, coarse))
        @test prolongation_matrix(PolarSplineBasis(on(M, fine) ⊗ around(N, fine), disk), disk) isa
              SparseMatrixCSC{T, Int}
    end

    # the polar pole block keeps the promoted precision, not the radial axis precision
    a64 = PeriodicBSplineBasis(UniformMesh{Float64}(6, 2π), 2)
    c16 = PolarSplineBasis(BSplineBasis(GeneralMesh{Float16}([0, 0.5, 1]), 2), a64)
    f16 = PolarSplineBasis(BSplineBasis(GeneralMesh{Float16}([0, 0.25, 0.5, 1]), 2), a64)
    P16 = @inferred prolongation_matrix(f16, c16)
    @test P16 isa SparseMatrixCSC{Float64, Int}
    @test isapprox(P16[1, 1], 2 / 3; rtol = 8 * eps(Float64))
    @test mismatch(Xoshiro(15), f16, c16, grid(Xoshiro(16), Float64, 40, 1, 6)) ≤ 60

    c32 = PolarSplineBasis(BSplineBasis(GeneralMesh{Float32}([0, 1 / 3, 1]), 2), a64)
    f32 = PolarSplineBasis(BSplineBasis(GeneralMesh{Float32}([0, 1 / 7, 1 / 3, 1]), 2), a64)
    P32 = @inferred prolongation_matrix(f32, c32)
    u32 = [1.0, -2.0, 0.5, zeros(nbasis(c32) - 3)...]
    @test maximum(
        abs(evaluate(f32, P32 * u32, (0.0, θ), (1, 0)) -
            evaluate(c32, u32, (0.0, θ), (1, 0))) for θ in 0.0:0.5:6.0) ≤ 60 * eps(Float64)

    # a rational radial axis whose non-zero pole rounds below the domain in the angular type
    a32 = PeriodicBSplineBasis(UniformMesh{Float32}(6, 2π), 2)
    cr = PolarSplineBasis(BSplineBasis(GeneralMesh{Rational{Int}}([-1 // 3, 1 // 3, 1]), 2), a32)
    fr = PolarSplineBasis(
        BSplineBasis(GeneralMesh{Rational{Int}}([-1 // 3, 0, 1 // 3, 1]), 2), a32)
    Pr = @inferred prolongation_matrix(fr, cr)
    @test Pr isa SparseMatrixCSC{Float32, Int}
    @test all(isfinite, nonzeros(Pr))
    @test isapprox(Pr[1, 1], 2.0f0 / 3.0f0; rtol = 8 * eps(Float32))
end

@testset "$(rpad("prolongation: integer breaks are refused, $M",80))" for M in (Int, Int32, BigInt)
    on(T, y, p = 2) = BSplineBasis(GeneralMesh{T}(y), p)
    around(T, y, p = 2) = PeriodicBSplineBasis(GeneralMesh{T}(y), p)
    fine, coarse = [0, 1, 2, 4, 5, 6], [0, 2, 5, 6]
    # the message names the type and the remedy
    message = Regex("^ArgumentError: no prolongation .*integer type $(M); use a mesh with " *
                    "floating-point or rational breaks")
    refused(f, c) = @test_throws message prolongation_matrix(f, c)

    for basis in (on, around)
        refused(basis(M, fine), basis(M, coarse))
        refused(basis(M, coarse), basis(M, coarse))
        # one integer basis is enough, beside each other type
        for T in (Float32, Float64, Rational{Int})
            refused(basis(T, fine), basis(M, coarse))
            refused(basis(M, fine), basis(T, coarse))
        end
        # another condition that fails does not hide the type
        refused(basis(M, fine, 1), basis(M, coarse, 2))
        refused(basis(M, [0, 1, 3, 6]), basis(M, [0, 2, 5, 6]))
    end
    refused(on(M, [0, 1, 4, 6], 3), on(M, [0, 6], 1))

    # one axis of a product, the first or the last
    for T in (Float32, Float64, Rational{Int})
        refused(on(T, fine) ⊗ around(M, fine), on(T, coarse) ⊗ around(M, coarse))
        refused(on(M, fine) ⊗ around(T, fine), on(M, coarse) ⊗ around(T, coarse))
    end

    # one axis of a polar basis. At degree 1 the Greville points of the angular axis are integers.
    for T in (Float32, Float64)
        disk(R, A, y) = PolarSplineBasis(on(R, y), around(A, y, 1))
        @test disk(T, M, coarse) isa PolarSplineBasis{promote_type(T, M)}
        refused(disk(T, M, fine), disk(T, M, coarse))
        refused(disk(M, T, fine), disk(M, T, coarse))
        # the constructor carries the pole functions along the angular axis
        c, parent = disk(T, M, coarse), on(T, fine) ⊗ around(M, fine, 1)
        @test_throws message PolarSplineBasis(parent, c)
        @test_throws message PolarSplineBasis(parent, disk(T, T, coarse))
        @test_throws message PolarSplineBasis(on(T, fine) ⊗ around(T, fine, 1), c)
    end
end

@testset "$(rpad("prolongation: the pole functions are compared to round-off",80))" begin
    radial(n) = BSplineBasis(UniformMesh(n, 1), 3)
    angular(n) = PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
    polar(n) = PolarSplineBasis(radial(2), angular(n))
    for T in (Float32, Float64)
        on_cells(n) = PolarSplineBasis(BSplineBasis(UniformMesh{T}(2, 1), 3),
            PeriodicBSplineBasis(UniformMesh{T}(n, 2π), 3))
        # the pole functions differ by 5e-6 only, which is 42 eps in `Float32`
        @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
            on_cells(2000), on_cells(1000))
        # below the round-off the two cannot be told apart, and the function is kept to it
        T == Float32 && @test mismatch(Xoshiro(6), on_cells(4000), on_cells(2000),
            grid(Xoshiro(7), T, 60, 1, 6)) ≤ 60
    end
    @test_throws r"^ArgumentError: .*PolarSplineBasis\(parent, coarse\)" prolongation_matrix(
        polar(12), polar(6))

    # an angular mesh that differs in its last bits has the same pole functions: each break
    # moves by 3 eps of the interval, and the cosines move with it
    for T in (Float32, Float64), q in 1:3, sign in (-1, 1)
        y = breakpoints(UniformMesh{T}(12, 2π))
        x = copy(y)
        x[2:(end - 1)] .+= sign * 3 * eps(T) * y[end]
        default(z, n) = PolarSplineBasis(BSplineBasis(UniformMesh{T}(n, 1), 3), torus(z, q))
        @test prolongation_matrix(default(x, 4), default(y, 2)) isa SparseMatrixCSC{T}
    end

    # many steps of refinement, compared with one. On a short interval of the angle the
    # tolerance for the breaks is far below the rounding of the steps.
    for T in (Float32, Float64), L in (2π, 1 / 16)

        disk(n) = BSplineBasis(UniformMesh{T}(2, 1), 3) ⊗
                  PeriodicBSplineBasis(UniformMesh{T}(n, L), 3)
        coarse = PolarSplineBasis(disk(5))
        fine = coarse
        for k in 1:6
            fine = PolarSplineBasis(disk(5 * 2^k), fine)
            @test prolongation_matrix(fine, coarse) isa SparseMatrixCSC{T}
        end
    end

    # Far from zero the breaks of a middle mesh are rounded more coarsely, and the breaks of the
    # first and the last mesh can agree all the same. `R` is the type of the radial axis.
    axes_from = [(Float32, Float32, 100), (Float64, Float64, 100), (Float64, Float32, 0),
        (Float64, Float32, 100), (Float32, Float64, 0)]
    for (R, T, a) in axes_from, n in 6:9, factors in ((3, 3, 3), (7, 3))
        disk(m) = BSplineBasis(UniformMesh{R}(2, 1), 2) ⊗
                  PeriodicBSplineBasis(UniformMesh{T}(m, a .. a + 2π), 1)
        coarse = PolarSplineBasis(disk(n))
        fine = coarse
        for m in n .* cumprod(factors)
            fine = PolarSplineBasis(disk(m), fine)
            @test prolongation_matrix(fine, coarse) isa SparseMatrixCSC{promote_type(R, T)}
        end
    end

    # The bound on one mesh, at degree 1: 16 eps, and one unit in the last place of the larger
    # end, which is 4 eps on both sides of zero and nothing for a rational mesh.
    pole(z, q = 1) = PolarSplineBasis(BSplineBasis(UniformMesh(2, 1), 2), torus(z, q))
    function moved(B, δ)
        j = argmin(abs.(B.cosθ))
        B.cosθ[j] += δ
        return B
    end
    for y in (range(0, 2π; length = 9), range(-2π, 0; length = 9))
        @test prolongation_matrix(moved(pole(y), 19eps()), pole(y)) isa SparseMatrixCSC
        @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
            moved(pole(y), 22eps()), pole(y))
        # the coarser precision of the angular axes sets both terms, in either order
        z = Float32.(y)
        @test prolongation_matrix(moved(pole(y), 18eps(Float32)), pole(z)) isa
              SparseMatrixCSC
        @test prolongation_matrix(moved(pole(z), 18eps(Float32)), pole(y)) isa
              SparseMatrixCSC
    end
    # a break that moves by 19 eps adds as much
    y = collect(range(0, 2π; length = 9))
    x = copy(y)
    x[4] += 3eps() * 2π
    near(δ) = (B = pole(x); B.cosθ .= pole(y).cosθ; B.sinθ .= pole(y).sinθ; moved(B, δ))
    @test prolongation_matrix(near(30eps()), pole(y)) isa SparseMatrixCSC
    @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
        near(45eps()), pole(y))
    exact() = PolarSplineBasis(BSplineBasis(UniformMesh(2, 1), 2),
        PeriodicBSplineBasis(GeneralMesh{Rational{Int}}(0:6), 1))
    @test prolongation_matrix(moved(exact(), 15eps()), exact()) isa SparseMatrixCSC
    @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
        moved(exact(), 18eps()), exact())

    # each of the two splines counts
    for name in (:cosθ, :sinθ)
        mirrored = polar(6)
        getfield(mirrored, name) .*= -1
        @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
            mirrored, polar(6))
        @test_throws r"^ArgumentError: .*splines at the pole differ" prolongation_matrix(
            polar(6), mirrored)
    end
end

@testset "$(rpad("prolongation: every other pair is refused",80))" begin
    refused(phrase,
        f,
        c) = @test_throws Regex("^ArgumentError: no prolongation .*$(phrase)") prolongation_matrix(
        f, c)
    refused("break", clamped([0, 0.3, 1], 2), clamped([0, 0.6, 1], 2))          # as many cells
    refused("break", clamped([0, 0.3, 0.7, 1], 2), clamped([0, 0.3, 0.6, 1], 2))
    refused("break", clamped([0, 0.25, 0.5 + 1e-6, 1], 2), clamped([0, 0.5, 1], 2))
    refused("break", clamped([0, 0.5, 1], 2), clamped([0, 0.25, 0.5, 1], 2))    # the wrong way
    refused("interval", clamped([0, 0.25, 0.5, 2], 2), clamped([0, 0.5, 1], 2))
    refused("interval", torus([0, 0.25, 0.5, 0.75, 1] .+ 0.1, 2), torus([0, 0.25, 0.5, 1], 2))
    refused("degree", clamped([0, 0.25, 0.5, 1], 3), clamped([0, 0.5, 1], 2))
    refused("degree", clamped([0, 0.25, 0.5, 1], 1), clamped([0, 0.5, 1], 2))
    refused("degree", clamped([0, 1.0], 1), clamped([0, 1.0], 2))
    refused("degree", torus([0, 0.5, 1], 1), torus([0, 1.0], 0))          # one periodic cell
    refused("kind", torus([0, 0.25, 0.5, 0.75, 1], 2), clamped([0, 0.5, 1], 2))
    refused("kind", clamped([0, 0.25, 0.5, 0.75, 1], 2), torus([0, 0.25, 0.5, 1], 2))

    y, x = [0, 0.5, 1], [0, 0.25, 0.5, 1]
    a, b = clamped(y, 2), clamped(x, 2)
    for bc in (Dirichlet(), Neumann())
        fine, coarse = BSplineBasis(GeneralMesh(x), 2, bc),
        BSplineBasis(GeneralMesh(y), 2, bc)
        refused("boundary condition", fine, coarse)
        refused("boundary condition", fine, a)
        refused("boundary condition", b, coarse)
    end
    refused("rescaled", MSplineBasis(GeneralMesh(x), 2), MSplineBasis(GeneralMesh(y), 2))

    refused("kind", b ⊗ b, a)
    refused("axes", b ⊗ b ⊗ b, a ⊗ a)
    refused("break", b ⊗ a, a ⊗ b)
    refused("break", b ⊗ b, a ⊗ clamped([0, 0.6, 1], 2))

    t = torus([0, 0.25, 0.5, 1], 2)
    refused("kind", PolarSplineBasis(b, t), a ⊗ t)
    refused("kind", b ⊗ t, PolarSplineBasis(a, t))
    refused("break", PolarSplineBasis(a, t), PolarSplineBasis(b, t))
    rim(z) = RecombinedBSplineBasis(clamped(z, 2), Free(), Dirichlet())
    refused("boundary condition", PolarSplineBasis(rim(x), t), PolarSplineBasis(rim(y), t))
end
