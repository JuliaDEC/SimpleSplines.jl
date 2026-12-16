# The device tests of `SpectralOperator`, written once for every device array type.
# `test_spectral_device(todevice, Ts)` moves host arrays to the device with `todevice`, such as
# `x -> MtlArray{eltype(x), ndims(x), Metal.PrivateStorage}(x)` or `CuArray`, and runs in each
# element type of `Ts` that the device transforms. Every result is compared with the operator of
# the same symbol on an `Array` in `Float64`, which `test/spectral.jl` checks against an explicit
# DFT in `BigFloat`; its own error is of order `eps(Float64)`, far below that of a `Float32` or
# `Float16` device operator, and for a `Float64` one the two errors add, each within half the
# bound by the measurement of `test/spectral.jl`. The bound
# is that of `test/spectral.jl`, in the device's `T`:
# ‖op * x - ref * x‖ ≤ DEVICE_SPECTRAL_ERROR · log2(2N) · eps(T) · max|σ| · ‖x‖.
# The including file sets the device to refuse scalar indexing, so a call that indexes a device
# array element by element raises an error and fails its testset.

using SimpleSplines
using LinearAlgebra
using Random
using Test

# The factor of the error bound, the `SPECTRAL_ERROR` of `test/spectral.jl`: the forward and the
# inverse transform each err by a multiple of log2(N) · eps(T) relative to their argument, the
# multiplication by σ scales the error of the first by at most max|σ|, and log2(2N) keeps the
# bound positive at N = 1. On Metal the largest measured ratio is 0.39, in Float32 and in
# Float16, over the dims below and (7, 5), a real and a complex symbol, 20 arguments each
# (Metal.jl 1.13.0, Julia 1.13.5, an Apple GPU that is not virtual).
const DEVICE_SPECTRAL_ERROR = 2

# The array type of `a` without its parameters, such as `MtlArray` or `Array`.
arraytype(a) = Base.typename(typeof(a)).wrapper

# A real symbol that is even in every wavenumber, like that of a Laplacian, and so the real
# transform of a real kernel: Hermitian-consistent on the half spectrum.
function device_real_symbol(T, dims)
    half = (dims[1] ÷ 2 + 1, dims[2:end]...)
    wavenumber(i, n) = min(i - 1, n - i + 1)
    return T[1 + sum(abs2, (wavenumber(I[d], dims[d]) for d in eachindex(dims))) / 4
             for I in CartesianIndices(half)]
end

# A complex symbol that is Hermitian-consistent: the real transform of a real kernel.
function device_complex_symbol(T, dims)
    Complex{T}.(SimpleSplines.FFTW.rfft(randn(dims...) .+ 2, 1:length(dims)))
end

# Another element type that converts to `T`.
other_type(T) = T === Float32 ? Float16 : Float32

function test_spectral_device(todevice, Ts)
    Random.seed!(0x5d3c0b17)

    @testset "$(rpad("against the operator on an Array",76))" begin
        for T in Ts, dims in ((16,), (15,), (8, 6), (4, 3, 5), (1,), (1, 6)),
            kind in (:real, :complex)
            σ = kind === :real ? device_real_symbol(T, dims) :
                device_complex_symbol(T, dims)
            σd = todevice(σ)
            A = arraytype(σd)
            op = SpectralOperator(σd, dims)
            ref = SpectralOperator(kind === :real ? Float64.(σ) : ComplexF64.(σ), dims)
            N = prod(dims)
            nd = length(dims)
            bound = DEVICE_SPECTRAL_ERROR * log2(2 * N) * eps(T) * maximum(abs, σ)
            # `y` against the image of the host array `x` under the reference, both as vectors
            # in column-major order
            image(x) = ref * (eltype(x) <: Complex ? ComplexF64.(x) : Float64.(x))
            agrees(y, x) = norm(vec(Array(y)) - vec(image(x))) ≤ bound * norm(x)

            # the symbol and the buffers are on the device, and the symbol is a copy
            @test op.σ isa A
            @test op.buf isa A
            @test op.re isa A
            @test op.im isa A
            @test op.σ !== σd
            @test size(op) == dims
            @test eltype(op) === T

            # a real array of size `dims`, through `*` and `mul!`
            x = T.(randn(dims...))
            xd = todevice(x)
            y = op * xd
            @test y isa A{T, nd}
            @test size(y) == dims
            @test agrees(y, x)
            y = similar(xd)
            @test mul!(y, op, xd) === y
            @test agrees(y, x)

            # a complex array: both parts, into a complex result
            xc = Complex{T}.(randn(dims...), randn(dims...))
            xcd = todevice(xc)
            yc = op * xcd
            @test yc isa A{Complex{T}, nd}
            @test agrees(yc, xc)
            @test agrees(imag(Array(yc)), imag(xc))

            # a real argument into a complex result
            @test agrees(mul!(similar(xcd), op, xd), x)

            # a vector of length prod(dims), read in column-major order, and into and from an
            # array of size `dims`
            vd = todevice(vec(x))
            w = op * vd
            @test w isa A{T, 1}
            @test agrees(w, x)
            @test agrees(mul!(similar(xd), op, vd), x)
            @test agrees(mul!(similar(vd), op, xd), x)

            # a stride-2 view of a device array as argument and as result; the skipped entries
            # stay
            hx = fill(T(7), 2N)
            hx[1:2:end] .= vec(x)
            wx = todevice(hx)
            wy = todevice(fill(T(7), 2N))
            xs = view(wx, 1:2:(2N))
            ys = view(wy, 1:2:(2N))
            @test mul!(ys, op, xs) === ys
            @test agrees(Array(wy)[1:2:end], x)
            @test all(==(T(7)), Array(wy)[2:2:end])
            @test all(==(T(7)), Array(wx)[2:2:end])

            # the same in the complex path, which reshapes the views and broadcasts over them
            hxc = fill(Complex{T}(7), 2N)
            hxc[1:2:end] .= vec(xc)
            wxc = todevice(hxc)
            wyc = todevice(fill(Complex{T}(7), 2N))
            ycs = view(wyc, 1:2:(2N))
            @test mul!(ycs, op, view(wxc, 1:2:(2N))) === ycs
            @test agrees(Array(wyc)[1:2:end], xc)
            @test all(==(Complex{T}(7)), Array(wyc)[2:2:end])
            @test all(==(Complex{T}(7)), Array(wxc)[2:2:end])

            # an argument of another element type, and an integer one
            xo = other_type(T).(randn(dims...))
            @test agrees(mul!(similar(xd), op, todevice(xo)), T.(xo))
            xi = Int32.(rand(-5:5, dims...))
            yi = op * todevice(xi)
            @test yi isa A{T, nd}
            @test agrees(yi, xi)

            # in place, in the real and in the complex path
            z = copy(xd)
            @test agrees(mul!(z, op, z), x)
            zc = copy(xcd)
            @test agrees(mul!(zc, op, zc), xc)

            # a later change of the caller's symbol does not change the operator
            fill!(σd, 0)
            @test agrees(op * xd, x)
        end
    end

    @testset "$(rpad("refused inputs",76))" begin
        for T in Ts
            dims = (8, 6)
            σd = todevice(device_real_symbol(T, dims))
            A = arraytype(σd)
            op = SpectralOperator(σd, dims)
            x = T.(randn(dims...))
            xd = todevice(x)
            refused(name, B) = Regex("^ArgumentError: SpectralOperator: $(name) of type .* " *
                                     "is not an array of the operator's array type $(nameof(B))")

            # a host argument, and a host result, of a device operator; the result keeps its
            # values
            y = todevice(fill(T(7), dims))
            @test_throws refused("x", A) mul!(y, op, x)
            @test all(==(T(7)), Array(y))
            @test_throws refused("x", A) mul!(y, op, vec(x))
            @test all(==(T(7)), Array(y))
            yh = fill(T(7), dims)
            @test_throws refused("y", A) mul!(yh, op, xd)
            @test all(==(T(7)), yh)
            @test_throws refused("y", A) mul!(yh, op, complex.(xd, xd))
            @test all(==(T(7)), yh)

            # a device argument, and a device result, of a host operator
            R = T === Float16 ? Float32 : T
            hop = SpectralOperator(R.(device_real_symbol(T, dims)), dims)
            yh = fill(R(7), dims)
            @test_throws refused("x", Array) mul!(yh, hop, xd)
            @test all(==(R(7)), yh)
            y = todevice(fill(T(7), dims))
            @test_throws refused("y", Array) mul!(y, hop, R.(x))
            @test all(==(T(7)), Array(y))

            # a bit array and a memory are host arrays of the host operator's array type
            b = x .> 0
            @test isapprox(hop * BitArray(b), hop * R.(b); rtol = 8 * eps(R))
            m = Memory{R}(undef, prod(dims))
            m .= vec(R.(x))
            @test isapprox(hop * m, vec(hop * R.(x)); rtol = 8 * eps(R))

            # the size and the complex-into-real checks of the host operator hold on the device
            @test_throws r"^DimensionMismatch: SpectralOperator: x has size" mul!(
                y, op, todevice(T.(randn(47))))
            @test all(==(T(7)), Array(y))
            @test_throws r"^ArgumentError: SpectralOperator: a complex argument needs a complex result" mul!(
                y, op, complex.(xd, xd))
            @test all(==(T(7)), Array(y))

            # an integer symbol on the device is refused before the backend plans it
            @test_throws r"^ArgumentError: SpectralOperator needs a floating-point symbol; the symbol has element type Int32" SpectralOperator(
                todevice(ones(Int32, 5, 6)), dims)
            @test_throws r"^DimensionMismatch: SpectralOperator: the symbol has size \(4, 6\)" SpectralOperator(
                todevice(ones(T, 4, 6)), dims)
        end
    end
end
