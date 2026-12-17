using SimpleSplines
using JLArrays
using LinearAlgebra
using Random
using SharedArrays
using Test

# FFTW, reached through the package's import so that the test environment needs no FFTW entry
# of its own, makes the complex symbols; the reference below does not use it.
const FFTW = SimpleSplines.FFTW

Random.seed!(0x51c7e0a3)

# `mul!` through a function barrier whose arguments have concrete types, called once before
# the measurement
allocations(y::Y, op::O, x::X) where {Y, O, X} = (mul!(y, op, x); @allocated mul!(y, op, x))

# The dense matrix of `x ↦ F⁻¹(σ ⊙ F x)` on vectors of length `prod(dims)` read in column-major
# order, as an explicit DFT in `BigFloat`, independent of FFTW. The operator is a circulant
# with kernel `h(δ) = (1/N) Σₖ σ(k) exp(2πi k·δ/dims)`, where `σ(k)` on the full spectrum is the
# Hermitian extension of the half spectrum, `σ(k) = conj(σ(-k))`. Each phase `k·δ/dims` is
# reduced modulo one as a rational before it is rounded.
function dense_reference(σ, dims)
    N = prod(dims)
    full = Array{Complex{BigFloat}}(undef, dims)
    for I in CartesianIndices(dims)
        k = Tuple(I) .- 1
        full[I] = k[1] ≤ dims[1] ÷ 2 ? Complex{BigFloat}(σ[(k .+ 1)...]) :
                  conj(Complex{BigFloat}(σ[(mod.(.-k, dims) .+ 1)...]))
    end
    h = Array{BigFloat}(undef, dims)
    for J in CartesianIndices(dims)
        δ = Tuple(J) .- 1
        s = zero(Complex{BigFloat})
        for I in CartesianIndices(dims)
            t = mod(sum(((Tuple(I)[d] - 1) * δ[d]) // dims[d] for d in eachindex(dims)), 1)
            s += full[I] * cispi(2 * BigFloat(t))
        end
        h[J] = real(s) / N
    end
    lin = CartesianIndices(dims)
    return [h[(mod.(Tuple(lin[i]) .- Tuple(lin[j]), dims) .+ 1)...] for i in 1:N, j in 1:N]
end

# The error bound of the operator against the reference, normwise:
# ‖op * x - D x‖ ≤ SPECTRAL_ERROR · log2(2N) · eps(T) · max|σ| · ‖x‖. The forward and the
# inverse transform each err by a multiple of log2(N) · eps(T) relative to their argument, and
# the multiplication by σ scales the error of the first by at most max|σ|; log2(2N) keeps the
# bound positive at N = 1. The largest measured ratio is 0.48, over every `DIMS`, a real symbol
# and 10 complex ones each, 30 real and 30 complex arguments each, in Float32 and Float64
# (Julia 1.13.5, aarch64). Four times that, rounded up, is the factor 2.
const SPECTRAL_ERROR = 2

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
            bound = SPECTRAL_ERROR * log2(2 * N) * eps(T) * maximum(abs, σ)
            # `y` against the reference image of `x`, both read as vectors in column-major order
            agrees(y, x) = norm(vec(y) - D * big.(vec(Array(x)))) ≤ bound * norm(x)

            # a real array of size `dims`, through `*` and `mul!`
            x = T.(randn(dims...))
            y = op * x
            @test y isa Array{T, length(dims)}
            @test size(y) == dims
            @test agrees(y, x)
            y = similar(x)
            @test mul!(y, op, x) === y
            @test agrees(y, x)
            @test allocations(y, op, x) == 0

            # the size of the fields it maps, and the type it computes in
            @test size(op) == dims
            @test size(op, 1) == dims[1]
            @test size(op, length(dims) + 1) == 1
            @test eltype(op) === T
            @test eltype(typeof(op)) === T

            # a vector of length prod(dims), read in column-major order
            v = vec(copy(x))
            w = op * v
            @test w isa Vector{T}
            @test agrees(w, x)
            @test allocations(similar(v), op, v) == 0

            # a vector argument into an array result, and back
            @test agrees(mul!(similar(x), op, v), x)
            @test agrees(mul!(similar(v), op, x), x)

            # a stride-2 argument and a stride-2 result; the skipped entries stay
            xs = strided(T, N)
            xs .= v
            ys = strided(T, N)
            @test agrees(mul!(ys, op, xs), x)
            @test all(==(T(7)), parent(ys)[2:2:end])
            @test all(==(T(7)), parent(xs)[2:2:end])
            @test allocations(ys, op, xs) == 0

            # an N-dimensional strided view of size `dims`
            A = fill(T(7), 2dims[1], dims[2:end]...)
            xv = view(A, 1:2:(2dims[1]), ntuple(_ -> Colon(), length(dims) - 1)...)
            xv .= x
            @test agrees(op * xv, x)

            # an integer array goes through the real buffer, and the result has element type T
            xi = rand(-5:5, dims...)
            yi = op * xi
            @test yi isa Array{T, length(dims)}
            @test agrees(yi, xi)
            @test allocations(similar(x), op, xi) == 0

            # a Float64 argument of a Float32 operator, and the reverse
            xo = (T === Float32 ? Float64 : Float32).(randn(dims...))
            @test agrees(mul!(similar(x), op, xo), T.(xo))
            @test allocations(similar(x), op, xo) == 0

            # a complex array: both parts, into a complex result
            xc = Complex{T}.(randn(dims...), randn(dims...))
            yc = op * xc
            @test yc isa Array{Complex{T}, length(dims)}
            @test agrees(yc, xc)
            @test agrees(real(yc), real(xc))
            @test agrees(imag(yc), imag(xc))
            @test allocations(similar(xc), op, xc) == 0
            vc = vec(copy(xc))
            @test agrees(op * vc, xc)
            @test allocations(similar(vc), op, vc) == 0

            # a real argument into a complex result
            @test agrees(mul!(similar(xc), op, x), x)

            # in place, in the real and in the complex path
            z = copy(x)
            @test agrees(mul!(z, op, z), x)
            zc = copy(xc)
            @test agrees(mul!(zc, op, zc), xc)
            zs = strided(T, N)
            zs .= v
            @test agrees(mul!(zs, op, zs), x)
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
            σv = real_symbol(T, (8, 6))
            op = SpectralOperator(view(σv, :, :), (8, 6))
            y = op * ones(T, 8, 6)
            @test y isa Matrix{T}
            # the constant mode has the factor σ[1, 1] = 1; the bound is that of the first testset
            @test norm(y - ones(T, 8, 6)) ≤
                  SPECTRAL_ERROR * log2(2 * 48) * eps(T) * maximum(abs, σv) *
                  norm(ones(8, 6))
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

        # a device array type without an FFT backend of its own: the real plan, the complex
        # plan of dims[1] == 1, a complex symbol, an element type outside FFTW's, and a view
        for (σd, d, plan, T) in ((JLArray(Float32.(σ)), dims, "plan_rfft", Float32),
            (JLArray(ones(Float32, 1, 6)), (1, 6), "plan_fft!", ComplexF32),
            (JLArray(complex.(σ)), dims, "plan_rfft", Float64),
            (JLArray(Float16.(σ)), dims, "plan_rfft", Float16),
            (view(JLArray(ones(Float32, 9)), 1:5), (8,), "plan_rfft", Float32))
            @test_throws Regex("^ArgumentError: SpectralOperator: the device array type " *
                               "JLArray has no FFT plan of its own; its backend defines no " *
                               "$(plan) for its arrays of element type $(T)\$") SpectralOperator(
                σd, d)
        end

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

    @testset "$(rpad("contiguous views allocate nothing",76))" begin
        for T in (Float32, Float64)
            op = SpectralOperator(real_symbol(T, (16,)), (16,))
            op2 = SpectralOperator(real_symbol(T, (8, 6)), (8, 6))
            cases = ((view(zeros(T, 20), 3:18), op, view(T.(rand(20)), 2:17)),
                (zeros(T, 16), op, view(T.(rand(20)), 2:17)),
                (view(zeros(T, 8, 8), :, 2:7), op2, view(T.(rand(8, 8)), :, 2:7)),
                # a result that goes through the buffer, beside an argument that does not
                (view(zeros(T, 32), 1:2:32), op, view(T.(rand(20)), 2:17)),
                (zeros(T, 48), op2, view(T.(rand(8, 8)), :, 2:7)))
            for (y, o, x) in cases
                @test allocations(y, o, x) == 0
                # the result against the operator on a copy of `x`, at the bound of the first
                # testset
                N = length(x)
                @test eltype(y) === T
                @test norm(vec(y) - vec(o * collect(x))) ≤
                      SPECTRAL_ERROR * log2(2 * N) * eps(T) * maximum(abs, o.σ) * norm(x)
            end
        end
    end

    @testset "$(rpad("host arrays of other types",76))" begin
        # The same values go through the same plans as from an `Array`, so the results agree to
        # the rounding of the copy, 8 eps.
        for T in (Float32, Float64)
            op = SpectralOperator(real_symbol(T, (16,)), (16,))
            rtol = 8 * eps(T)
            # a shared array: dense and strided, so it goes to the plans directly
            xs = SharedArray(T.(rand(16)))
            y = op * xs
            @test eltype(y) === T
            @test isapprox(y, op * collect(xs); rtol)
            @test isapprox(mul!(SharedArray(zeros(T, 16)), op, xs), op * collect(xs); rtol)
            # the code units of a string: dense, of an integer type, so it is copied
            cu = codeunits("abcdefghijklmnop")
            y = op * cu
            @test eltype(y) === T
            @test isapprox(y, op * collect(cu); rtol)
        end
        # a host symbol of another array type passes the element-type guard of the host
        @test_throws r"^ArgumentError: SpectralOperator transforms Float32 and Float64; the symbol has element type Float16" SpectralOperator(
            SharedArray(Float16.(real_symbol(Float32, (16,)))), (16,))
    end
end
