using SimpleSplines
using LinearAlgebra
using Random
using Test

# The reference transforms are FFTW's own, reached through the package's import so that the
# test environment needs no FFTW entry of its own.
const FFTW = SimpleSplines.FFTW

Random.seed!(0x51c7e0a3)

# `mul!` through a function barrier whose arguments have concrete types, called once before
# the measurement
allocations(y::Y, op::O, x::X) where {Y, O, X} = (mul!(y, op, x); @allocated mul!(y, op, x))

# The dense matrix of `x ↦ F⁻¹(σ ⊙ F x)` on vectors of length `prod(dims)` read in column-major
# order, built column by column from FFTW's `rfft` and `irfft` in `Float64`.
function dense_reference(σ, dims)
    N = prod(dims)
    region = 1:length(dims)
    s = map(ComplexF64, σ)
    D = zeros(N, N)
    for j in 1:N
        e = zeros(dims...)
        e[j] = 1
        D[:, j] = vec(FFTW.irfft(s .* FFTW.rfft(e, region), dims[1], region))
    end
    return D
end

# A real symbol that is even in every wavenumber, like that of a Laplacian, and so the real
# transform of a real kernel: Hermitian-consistent on the half spectrum.
function real_symbol(T, dims)
    half = (dims[1] ÷ 2 + 1, dims[2:end]...)
    wavenumber(i, n) = min(i - 1, n - i + 1)
    return T[1 + sum(abs2, (wavenumber(I[d], dims[d]) for d in eachindex(dims))) / 4
             for I in CartesianIndices(half)]
end

# A complex symbol that is Hermitian-consistent: the real transform of a real kernel.
complex_symbol(T, dims) = Complex{T}.(FFTW.rfft(randn(dims...) .+ 2, 1:length(dims)))

# a stride-2 view of length `n`, with the skipped entries set to a sentinel
function strided(T, n)
    w = fill(T(7), 2n)
    return view(w, 1:2:(2n))
end

const DIMS = ((1,), (16,), (15,), (8, 6), (7, 5), (4, 3, 5))

@testset "$(rpad("SpectralOperator",80))" begin
    @testset "$(rpad("one, two and three dimensions against the dense reference",76))" begin
        # the control: the helper sees the allocations of BigFloat arithmetic
        xb = BigFloat.(randn(8))
        @test allocations(similar(xb), Diagonal(xb), xb) > 0

        for T in (Float32, Float64), dims in DIMS, kind in (:real, :complex)
            σ = kind === :real ? real_symbol(T, dims) : complex_symbol(T, dims)
            op = SpectralOperator(σ, dims)
            D = dense_reference(σ, dims)
            N = prod(dims)
            rtol = 10 * log2(2 * N) * eps(T)
            ref(x) = reshape(D * vec(Array(x)), size(x))

            # a real array of size `dims`, through `*` and `mul!`
            x = T.(randn(dims...))
            y = op * x
            @test y isa Array{T, length(dims)}
            @test size(y) == dims
            @test isapprox(y, ref(x); rtol)
            y = similar(x)
            @test mul!(y, op, x) === y
            @test isapprox(y, ref(x); rtol)
            @test allocations(y, op, x) == 0

            # a vector of length prod(dims), read in column-major order
            v = vec(copy(x))
            w = op * v
            @test w isa Vector{T}
            @test isapprox(w, vec(ref(x)); rtol)
            @test allocations(similar(v), op, v) == 0

            # a vector argument into an array result, and back
            @test isapprox(mul!(similar(x), op, v), ref(x); rtol)
            @test isapprox(mul!(similar(v), op, x), vec(ref(x)); rtol)

            # a stride-2 argument and a stride-2 result; the skipped entries stay
            xs = strided(T, N)
            xs .= v
            ys = strided(T, N)
            @test isapprox(mul!(ys, op, xs), vec(ref(x)); rtol)
            @test all(==(T(7)), parent(ys)[2:2:end])
            @test all(==(T(7)), parent(xs)[2:2:end])
            @test allocations(ys, op, xs) == 0

            # an N-dimensional strided view of size `dims`
            A = fill(T(7), 2dims[1], dims[2:end]...)
            xv = view(A, 1:2:(2dims[1]), ntuple(_ -> Colon(), length(dims) - 1)...)
            xv .= x
            @test isapprox(op * xv, ref(x); rtol)

            # an integer array goes through the real buffer, and the result has element type T
            xi = rand(-5:5, dims...)
            yi = op * xi
            @test yi isa Array{T, length(dims)}
            @test isapprox(yi, ref(xi); rtol)
            @test allocations(similar(x), op, xi) == 0

            # a Float64 argument of a Float32 operator, and the reverse
            xo = (T === Float32 ? Float64 : Float32).(randn(dims...))
            @test isapprox(mul!(similar(x), op, xo), ref(T.(xo)); rtol)
            @test allocations(similar(x), op, xo) == 0

            # a complex array: both parts, into a complex result
            xc = Complex{T}.(randn(dims...), randn(dims...))
            yc = op * xc
            @test yc isa Array{Complex{T}, length(dims)}
            @test isapprox(yc, ref(xc); rtol)
            @test isapprox(real(yc), ref(real(xc)); rtol)
            @test isapprox(imag(yc), ref(imag(xc)); rtol)
            @test allocations(similar(xc), op, xc) == 0
            vc = vec(copy(xc))
            @test isapprox(op * vc, vec(ref(xc)); rtol)
            @test allocations(similar(vc), op, vc) == 0

            # a real argument into a complex result
            @test isapprox(mul!(similar(xc), op, x), ref(x); rtol)

            # in place, in the real and in the complex path
            z = copy(x)
            @test isapprox(mul!(z, op, z), ref(x); rtol)
            zc = copy(xc)
            @test isapprox(mul!(zc, op, zc), ref(xc); rtol)
            zs = strided(T, N)
            zs .= v
            @test isapprox(mul!(zs, op, zs), vec(ref(x)); rtol)
        end
    end

    @testset "$(rpad("the symbol is copied, not referenced",76))" begin
        for T in (Float32, Float64)
            σ = real_symbol(T, (8,))
            op = SpectralOperator(σ, (8,))
            x = T.(randn(8))
            y = op * x
            @test eltype(y) === T
            σ .= 0
            @test op * x == y
            # a symbol that is not an `Array` is stored as one
            op = SpectralOperator(view(real_symbol(T, (8, 6)), :, :), (8, 6))
            y = op * ones(T, 8, 6)
            @test y isa Matrix{T}
            @test isapprox(y, ones(T, 8, 6); rtol = 10 * log2(2 * 48) * eps(T))
        end
    end

    @testset "$(rpad("refused inputs",76))" begin
        dims = (8, 6)
        σ = real_symbol(Float64, dims)
        @test_throws r"^DimensionMismatch: SpectralOperator: the symbol has size \(4, 6\)" SpectralOperator(
            zeros(4, 6), dims)
        @test_throws r"^DimensionMismatch: SpectralOperator: the symbol has size \(5, 5\)" SpectralOperator(
            zeros(5, 5), dims)
        @test_throws r"^DimensionMismatch: SpectralOperator: the symbol has size \(8, 6\)" SpectralOperator(
            zeros(8, 6), dims)
        @test_throws r"^DimensionMismatch: SpectralOperator: the symbol has size \(5,\)" SpectralOperator(
            zeros(5), dims)
        @test_throws r"^ArgumentError: SpectralOperator needs positive dims, got \(0, 6\)" SpectralOperator(
            zeros(1, 6), (0, 6))
        @test_throws r"^ArgumentError: SpectralOperator needs positive dims, got \(8, 0\)" SpectralOperator(
            zeros(5, 0), (8, 0))
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Float16" SpectralOperator(
            Float16.(σ), dims)
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Int64" SpectralOperator(
            ones(Int, 5, 6), dims)
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Complex\{Int64\}" SpectralOperator(
            ones(Complex{Int}, 5, 6), dims)
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type BigFloat" SpectralOperator(
            BigFloat.(σ), dims)
        # element types that are not concrete
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Union\{Float32, Float64\}" SpectralOperator(
            Union{Float32, Float64}[1.0, 0.5, 1.0], (4,))
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Union\{Float64, ComplexF64\}" SpectralOperator(
            Union{Float64, ComplexF64}[1.0, 0.5, 1.0], (4,))
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Any" SpectralOperator(
            Any[1.0, 0.5, 1.0], (4,))
        # no dimension at all
        @test_throws r"^ArgumentError: SpectralOperator needs positive dims, got \(\)" SpectralOperator(
            fill(1.0), ())

        # the half spectrum of dims[1] == 1 has one row
        @test SpectralOperator(ones(1, 6), (1, 6)) * ones(1, 6) ≈ ones(1, 6)

        op = SpectralOperator(σ, dims)
        x = randn(dims...)
        for (y, x) in ((fill(7.0, dims), randn(47)),      # a vector of the wrong length
            (fill(7.0, dims), randn(6, 8)),                # the right length, the wrong size
            (fill(7.0, dims), randn(8, 6, 1)),             # a trailing singleton dimension
            (fill(7.0, 47), x),                            # a result of the wrong length
            (fill(7.0, 6, 8), x))
            @test_throws r"^DimensionMismatch: SpectralOperator: (x|y) has size" mul!(y, op, x)
            @test all(==(7.0), y)
        end
        # a complex argument into a real result
        y = fill(7.0, dims)
        @test_throws r"^ArgumentError: SpectralOperator: a complex argument needs a complex result" mul!(
            y, op, complex.(x, x))
        @test all(==(7.0), y)
        yv = fill(7.0, prod(dims))
        @test_throws r"^ArgumentError: SpectralOperator: a complex argument needs a complex result" mul!(
            view(yv, :), op, vec(complex.(x, x)))
        @test all(==(7.0), yv)
    end
end
