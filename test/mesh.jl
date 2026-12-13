using SimpleSplines
using Random
using Test

include("helpers/meshes.jl")

@testset "$(rpad("Mesh Tests",80))" begin
    L = 2π

    @testset "$(rpad("uniform",76))" begin
        m = UniformMesh(8, 0 .. 1)
        @test ncells(m) == 8
        @test domain(m) == (0.0 .. 1.0)
        @test domainlength(m) == 1.0
        @test length(m) == 8
        @test eltype(m) == Float64
        # n+1 breakpoints for n cells, both endpoints included
        @test length(breakpoints(m)) == 9
        @test breakpoints(m) ≈ collect(0:8) ./ 8
        @test meshwidth(m) ≈ 1/8
        @test first(m) == 0
        @test last(m) == 1
        @test first(breakpoints(m)) == 0
        @test last(breakpoints(m)) == 1

        # a domain given three ways
        @test UniformMesh(8, 0 .. 1) == UniformMesh(8, (0, 1)) == UniformMesh(8, 1)
        @test UniformMesh(8) == UniformMesh(8, 2π)

        # an offset domain
        m2 = UniformMesh(4, -1 .. 3)
        @test breakpoints(m2) ≈ [-1.0, 0.0, 1.0, 2.0, 3.0]
        @test domainlength(m2) == 4
        @test meshwidth(m2) == 1

        # an integer domain is promoted rather than throwing from inside `breakpoints`
        @test eltype(UniformMesh(4, 0 .. 1)) == Float64
        @test eltype(UniformMesh(4, -1 .. 2)) == Float64
    end

    @testset "$(rpad("graded",76))" begin
        m = GradedMesh(16, 0 .. L)
        y = breakpoints(m)
        @test length(y) == 17
        @test issorted(y)
        @test first(y) == 0
        @test last(y) ≈ L                 # the grading map fixes both endpoints
        # the map does not depend on n, so refining gives a genuine mesh family: every
        # breakpoint of the coarse mesh is a breakpoint of the refined one
        y2 = breakpoints(GradedMesh(32, 0 .. L))
        @test all(any(z -> isapprox(z, yi; atol = 1e-12), y2) for yi in y)
        # the cell widths really do vary, or the family would be the uniform one
        w = diff(y)
        @test maximum(w) / minimum(w) > 1.2
        @test sum(w) ≈ L
        @test_throws ArgumentError GradedMesh(8, 0 .. L; amplitude = 1.5)
    end

    @testset "$(rpad("random",76))" begin
        m = RandomMesh(16, 0 .. L)
        y = breakpoints(m)
        @test length(y) == 17
        @test issorted(y)
        @test first(y) == 0
        # the right endpoint is set exactly, not accumulated over n additions -- a basis whose
        # knot vector ends a few eps short of b evaluates to zero at b
        @test last(y) == L
        @test sum(diff(y)) ≈ L
        # seeded, hence reproducible
        @test breakpoints(RandomMesh(16, 0 .. L; seed = 7)) ==
              breakpoints(RandomMesh(16, 0 .. L; seed = 7))
        @test breakpoints(RandomMesh(16, 0 .. L; seed = 7)) !=
              breakpoints(RandomMesh(16, 0 .. L; seed = 8))
        # one seed draws the same widths in every element type, rounded to it
        y64 = breakpoints(RandomMesh(16, 0 .. 1; seed = 7))
        @test breakpoints(RandomMesh{Float64}(16, 0 .. 1; seed = 7)) == y64
        for T in (Float32, BigFloat)
            y = breakpoints(RandomMesh{T}(16, 0 .. 1; seed = 7))
            @test y ≈ y64 rtol = 64 * max(eps(T), eps(Float64))
        end
        @test_throws ArgumentError RandomMesh(8, 0 .. L; spread = -1)
    end

    @testset "$(rpad("general",76))" begin
        # the shape the particle codes need: uniform inside, one oversized cell at each end
        y = [-20.0; collect(range(-10, 10; length = 5)); 20.0]
        m = GeneralMesh(y)
        @test ncells(m) == 6
        @test breakpoints(m) == y
        @test domain(m) == (-20.0 .. 20.0)
        @test domainlength(m) == 40
        @test meshwidth(m) == 10
        @test diff(breakpoints(m)) ≈ [10.0, 5.0, 5.0, 5.0, 5.0, 10.0]

        # integers are accepted and promoted
        @test eltype(GeneralMesh([0, 1, 3])) == Float64
        @test breakpoints(GeneralMesh([0, 1, 3])) == [0.0, 1.0, 3.0]

        @test_throws ArgumentError GeneralMesh([1.0])
        @test_throws ArgumentError GeneralMesh([0.0, 1.0, 1.0])      # repeated
        @test_throws ArgumentError GeneralMesh([0.0, 2.0, 1.0])      # not increasing
        @test_throws ArgumentError GeneralMesh([0.0, Inf])
        # finite, increasing breakpoints, but b - a overflows
        @test_throws r"^ArgumentError: the length b - a of the domain .* overflows" GeneralMesh([
            -1e308, 0.0, 1e308])
        @test domainlength(GeneralMesh([-0.5e308, 0.0, 0.5e308])) == 1e308
    end

    @testset "$(rpad("end breakpoints are exactly a and b",76))" begin
        # a + (b - a) * n / n rounds to 2.1570321732324693 here, and every basis function on
        # the mesh then vanishes at b
        a, b = 0.41192477391208715, 2.1570321732324698
        @test first(breakpoints(UniformMesh(11, a .. b))) == a
        @test last(breakpoints(UniformMesh(11, a .. b))) == b

        # The ends are set, not computed, so any span on any family must give them exactly;
        # each entry of `bad` is a span on which one did not.
        for T in (Float64, Float32)
            rng = Xoshiro(0x5a1e)
            bad = []
            for _ in 1:2000
                a, b = random_span(rng, T)
                n = rand(rng, 1:64)
                for m in (UniformMesh{T}(n, a .. b), GradedMesh{T}(n, a .. b),
                    RandomMesh{T}(n, a .. b; seed = rand(rng, 1:1000)))
                    y = breakpoints(m)
                    ok = length(y) == n + 1 && first(y) == a && last(y) == b &&
                         all(>(0), diff(y))
                    ok || push!(bad, (typeof(m), a, b, n))
                end
            end
            @test isempty(bad)
        end
    end

    @testset "$(rpad("invalid arguments",76))" begin
        @test_throws ArgumentError UniformMesh(0, 0 .. 1)
        @test_throws ArgumentError UniformMesh(4, 0 .. 0)
        @test_throws ArgumentError UniformMesh(4, 1 .. 0)
        @test_throws ArgumentError UniformMesh(4, 0 .. Inf)

        for M in (UniformMesh, GradedMesh, RandomMesh)
            # b - a overflows, so every interior breakpoint would be Inf; with one cell there
            # is no interior breakpoint, but the domain length is still Inf
            for n in (1, 4)
                @test_throws r"^ArgumentError: the length b - a of the domain .* overflows" M(
                    n, -1e308 .. 1e308)
                @test_throws r"^ArgumentError: the length b - a of the domain .* overflows" M(
                    n, -3.0f38 .. 3.0f38)
            end
            # a span narrower than its cell count in ulps repeats breakpoints
            @test_throws r"^ArgumentError: the domain .* is too narrow for 8 cells" M(
                8, 1.0 .. nextfloat(1.0, 3))
            @test_throws r"^ArgumentError: the domain .* is too narrow for 4 cells" M(
                4, 1.0f0 .. nextfloat(1.0f0, 2))
            # the narrowest and the widest spans that still subdivide are accepted
            for m in (M(3, 1.0 .. nextfloat(1.0, 3)), M(1, 1.0 .. nextfloat(1.0)),
                M(2, -0.5e308 .. 0.5e308))
                @test all(>(0), diff(breakpoints(m)))
            end
        end
        # b - a is finite, but (b - a) * (i - 1) in the closed form of the uniform breakpoints
        # overflows
        @test_throws r"^ArgumentError: the breakpoints of 4 cells on .* overflow" UniformMesh(
            4, -1e308 .. 0.7e308)
    end

    @testset "$(rpad("equality and hashing",76))" begin
        @test UniformMesh(8, 0 .. L) == UniformMesh(8, 0 .. L)
        @test hash(UniformMesh(8, 0 .. L)) == hash(UniformMesh(8, 0 .. L))
        @test isequal(UniformMesh(8, 0 .. L), UniformMesh(8, 0 .. L))
        @test UniformMesh(8, 0 .. L) != UniformMesh(9, 0 .. L)
        @test UniformMesh(8, 0 .. L) != UniformMesh(8, 1 .. L)
        @test UniformMesh(8, 0 .. L) ≈ UniformMesh(8, 0 .. L)
        # a GeneralMesh with the same breakpoints compares equal to the uniform one, since
        # equality is about the subdivision and not about which family produced it
        @test GeneralMesh(breakpoints(UniformMesh(8, 0 .. 1))) == UniformMesh(8, 0 .. 1)

        # `isequal` is not, because the mesh type selects the assembly path: an equally
        # spaced GeneralMesh deliberately takes the general route where the UniformMesh
        # takes the circulant one, so the two must not collide as dictionary keys
        mu = UniformMesh(8, 0 .. 1)
        mg = GeneralMesh(breakpoints(mu))
        @test !isequal(mg, mu)
        @test length(Set([mu, mg])) == 2
        @test isequal(mg, GeneralMesh(breakpoints(mu)))
        @test mg ≈ mu
    end
end
