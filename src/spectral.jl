
# The element types that FFTW transforms.
const _FFTWReal = Union{Float32, Float64}

@doc raw"""
    SpectralOperator(σ, dims::NTuple{N, Int})

The Fourier multiplier with symbol `σ` on real fields of size `dims`:

```math
y = \mathcal{F}^{-1} \bigl( \sigma \odot \mathcal{F} x \bigr) ,
```

with ``\mathcal{F}`` the real discrete Fourier transform over all `N` dimensions. A real field
has a Hermitian spectrum, so the transform keeps its half spectrum, and `σ` is given on it: an
array of size `(dims[1] ÷ 2 + 1, dims[2:end]...)`, in the frequency order of FFTW's `rfft`. Its
element type is `T` or `Complex{T}`, with `T` either `Float32` or `Float64`, the types FFTW
transforms; the operator computes in `T`. A complex symbol is meant to be the transform of a
real kernel, which is Hermitian on the full spectrum: then the half spectrum loses nothing. The
constructor copies `σ` into an `Array`, so a later change of the caller's array does not change
the operator.

`mul!(y, op, x)` applies the operator, and `op * x` allocates the result. `x` and `y` have size
`dims`, or are vectors of length `prod(dims)`, read in column-major order. `x` may have any real
element type that converts to `T`, and `op * x` of a real `x` has element type `T`. A complex
`x` is applied through its real and imaginary parts, into a complex result; a complex `x` with a
real `y` raises an `ArgumentError`. `y` and `x` may alias. A call that raises a
`DimensionMismatch` or an `ArgumentError` writes nothing.

The plans are made once, at construction, and the operator holds the spectral buffer and two
real buffers. An argument that is strided like an `Array` of size `dims` and has element type
`T` goes to the plans directly; any other one is copied through a real buffer. `mul!`
therefore allocates nothing. The buffers are fields, so one operator is not to be shared
between threads.

```jldoctest
julia> σ = [1.0, 0.5, 0.25, 0.5, 1.0];   # the half spectrum of 8 points

julia> op = SpectralOperator(σ, (8,));

julia> op * ones(8) ≈ ones(8)   # the constant mode has the factor σ[1] = 1
true
```
"""
struct SpectralOperator{T <: _FFTWReal, N, S <: Union{T, Complex{T}}, PT, IT}
    σ::Array{S, N}
    plan::PT
    iplan::IT
    buf::Array{Complex{T}, N}
    re::Array{T, N}
    im::Array{T, N}

    function SpectralOperator(σ::AbstractArray, dims::NTuple{N, Int}) where {N}
        S = eltype(σ)
        S in (Float32, Float64, ComplexF32, ComplexF64) || throw(ArgumentError(
            "SpectralOperator transforms Float32 and Float64; the symbol has element type $(S)"))
        N > 0 && all(>(0), dims) || throw(ArgumentError(
            "SpectralOperator needs positive dims, got $(dims)"))
        half = (dims[1] ÷ 2 + 1, Base.tail(dims)...)
        size(σ) == half || throw(DimensionMismatch(
            "SpectralOperator: the symbol has size $(size(σ)), but dims = $(dims) needs the " *
            "half spectrum $(half)"))
        T = real(S)
        re = Array{T, N}(undef, dims)
        plan = _rfft_plan(re)
        iplan = inv(plan)
        new{T, N, S, typeof(plan), typeof(iplan)}(Array{S, N}(σ), plan, iplan,
            Array{Complex{T}, N}(undef, half), re, Array{T, N}(undef, dims))
    end
end

# The one place the package plans a transform. The plans are UNALIGNED so that they accept any
# argument strided like the array they are made for -- a view into a column of a matrix, in
# particular, whose alignment an aligned plan would reject at run time.
#
# ESTIMATE has to be given explicitly alongside it. Passing UNALIGNED alone replaces the flags
# rather than adding to them, and FFTW's default rigor then measures -- which OVERWRITES the
# array being planned for. A caller that plans on the data it transforms next then transforms
# whatever the measurement left there.
#
# The forward plan is FFTW's method, called by `invoke`. Another package that defines
# `plan_rfft(::AbstractArray{<:Real}, ::RegionTypes)`, as FFTA 0.3.2 does, makes the plain call
# ambiguous whenever both are loaded. The inverse comes from the plan itself, `inv(plan)`,
# through FFTW's `plan_inv`, so it never reaches the generic `plan_brfft` that the same package
# claims.
function _rfft_plan(x::Array{T, N}) where {T <: _FFTWReal, N}
    invoke(plan_rfft, Tuple{StridedArray{T}, Any}, x, ntuple(identity, Val(N));
        flags = FFTW.ESTIMATE | FFTW.UNALIGNED)
end

# An argument the plans take as it is: of the operator's element type, and strided like the
# buffer they are made for.
function _direct(op::SpectralOperator{T}, x::AbstractArray) where {T}
    x isa StridedArray{T} && size(x) == size(op.re) && strides(x) == strides(op.re)
end

function _check_size(op::SpectralOperator, x::AbstractArray, name)
    dims = size(op.re)
    size(x) == dims || (x isa AbstractVector && length(x) == length(op.re)) ||
        throw(DimensionMismatch(
            "SpectralOperator: $(name) has size $(size(x)), expected $(dims) or a vector of " *
            "length $(length(op.re))"))
    return nothing
end

# the forward transform of `x`, the multiplication by the symbol, and the inverse transform
# into `y`
function _multiply!(y, op::SpectralOperator, x)
    mul!(op.buf, op.plan, x)
    op.buf .*= op.σ
    return mul!(y, op.iplan, op.buf)
end

function LinearAlgebra.mul!(y::AbstractArray, op::SpectralOperator, x::AbstractArray)
    _check_size(op, x, "x")
    _check_size(op, y, "y")
    if eltype(x) <: Complex
        eltype(y) <: Complex || throw(ArgumentError(
            "SpectralOperator: a complex argument needs a complex result, not one of " *
            "element type $(eltype(y))"))
        # both parts are read before `y` is written, so `y` may alias `x`
        for (i, v) in zip(eachindex(op.re), x)
            op.re[i] = real(v)
            op.im[i] = imag(v)
        end
        _multiply!(op.re, op, op.re)
        _multiply!(op.im, op, op.im)
        for (i, j) in zip(eachindex(y), eachindex(op.re))
            y[i] = complex(op.re[j], op.im[j])
        end
    elseif _direct(op, y)
        _multiply!(y, op, _direct(op, x) ? x : copyto!(op.re, x))
    else
        copyto!(y, _multiply!(op.re, op, _direct(op, x) ? x : copyto!(op.re, x)))
    end
    return y
end

function *(op::SpectralOperator{T}, x::AbstractArray) where {T}
    mul!(similar(x, eltype(x) <: Complex ? Complex{T} : T), op, x)
end

"""
    size(op::SpectralOperator)
    size(op::SpectralOperator, d)

The size `dims` of the fields that `op` maps, as given to the constructor, as the size of an
FFT plan is that of its input. A vector argument of `mul!` has length `prod(size(op))`.
"""
Base.size(op::SpectralOperator) = size(op.re)
Base.size(op::SpectralOperator, d::Integer) = size(op.re, d)

"""
    eltype(::Type{<:SpectralOperator{T}})

The real type `T` in which the operator computes, `Float32` or `Float64`, whatever the element
type of its symbol: `op * x` has element type `T` for a real `x` and `Complex{T}` for a complex
one.
"""
Base.eltype(::Type{<:SpectralOperator{T}}) where {T} = T
