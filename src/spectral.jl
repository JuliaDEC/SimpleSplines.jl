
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
element type is `T` or `Complex{T}`; the operator computes in `T`. For a symbol in host memory
`T` is `Float32` or `Float64`, the types FFTW transforms; for a symbol on a device it is a type
that the device's FFT transforms, such as `Float32` or `Float16` on Metal. The transforms
compute in `T`, and the forward one sums the field, so in `Float16` a field whose entries sum to
more than `floatmax(Float16) = 65504` in magnitude gives non-finite values. A complex symbol is
meant to be the transform of a real kernel, which is Hermitian on the full spectrum: then the
half spectrum loses nothing. The constructor copies `σ`, into an `Array` for a symbol in host
memory and into a new array of its own array type for a symbol on a device, so a later change of
the caller's array does not change the operator.

An array is on a device when the array at the end of its `parent` chain is an
`AbstractGPUArray` of GPUArraysCore, such as an `MtlArray` or a `CuArray`; a view or a reshape
of one is on the device too, and every other array is in host memory. A symbol on a device
keeps the operator on that device: its symbol and buffers are arrays of the symbol's array type,
such as `MtlArray`, its plans come from the device's `plan_rfft` through AbstractFFTs, and
`mul!` runs as transforms and broadcasts on the device, without scalar indexing. Where `dims[1]`
is 1 the plans are the device's complex `plan_fft!`, in place on the spectral buffer, because
the inverse real plan of Metal.jl 1.13 writes zeros on an axis of length 1. A device array type
whose backend defines no such plan for its arrays, such as a `JLArray`, raises an
`ArgumentError` in the constructor. Arrays are never moved between host and device: a device
operator takes arrays of its symbol's array type, and views and reshapes of them; a host
operator takes arrays in host memory; and any other `x` or `y` raises an `ArgumentError`.

`mul!(y, op, x)` applies the operator, and `op * x` allocates the result. `x` and `y` have size
`dims`, or are vectors of length `prod(dims)`, read in column-major order. `x` may have any real
element type that converts to `T`, and `op * x` of a real `x` has element type `T`. A complex
`x` is applied through its real and imaginary parts, into a complex result; a complex `x` with a
real `y` raises an `ArgumentError`. `y` and `x` may alias. A call that raises a
`DimensionMismatch` or an `ArgumentError` writes nothing.

The plans are made once, at construction, and the operator holds the spectral buffer and two
real buffers. On the host, an argument that is strided like an `Array` of size `dims` and has
element type `T` goes to the plans directly; any other one is copied through a real buffer.
`mul!` on the host therefore allocates nothing. On a device, only an array of the buffers' type
goes to the plans directly, or into the spectral buffer where `dims[1]` is 1, and every other
argument, a view among them, is copied through a real buffer. The buffers are fields, so one
operator is not to be shared between threads.

```jldoctest
julia> σ = [1.0, 0.5, 0.25, 0.5, 1.0];   # the half spectrum of 8 points

julia> op = SpectralOperator(σ, (8,));

julia> op * ones(8) ≈ ones(8)   # the constant mode has the factor σ[1] = 1
true
```
"""
struct SpectralOperator{T <: AbstractFloat, N, S <: Union{T, Complex{T}}, PT, IT,
    AS <: AbstractArray{S, N}, AC <: AbstractArray{Complex{T}, N},
    AR <: AbstractArray{T, N}}
    σ::AS
    plan::PT
    iplan::IT
    buf::AC
    re::AR
    im::AR

    function SpectralOperator(σ::AbstractArray, dims::NTuple{N, Int}) where {N}
        S = eltype(σ)
        device = _on_device(σ)
        if device
            # the backend refuses the floating-point types it does not transform
            S <: Union{AbstractFloat, Complex{<:AbstractFloat}} ||
                throw(ArgumentError(
                    "SpectralOperator needs a floating-point symbol; the symbol has element " *
                    "type $(S)"))
        else
            S in (Float32, Float64, ComplexF32, ComplexF64) || throw(ArgumentError(
                "SpectralOperator transforms Float32 and Float64; the symbol has element type $(S)"))
        end
        N > 0 && all(>(0), dims) || throw(ArgumentError(
            "SpectralOperator needs positive dims, got $(dims)"))
        half = (dims[1] ÷ 2 + 1, Base.tail(dims)...)
        size(σ) == half || throw(DimensionMismatch(
            "SpectralOperator: the symbol has size $(size(σ)), but dims = $(dims) needs the " *
            "half spectrum $(half)"))
        T = real(S)
        if device
            re = similar(σ, T, dims)
            buf = similar(σ, Complex{T}, half)
            # Metal.jl 1.13's inverse real plan writes zeros where its first axis has length 1.
            # The half spectrum of such dims is `dims` itself, so the operator transforms in
            # place on `buf` through a complex plan instead; this branch can go once Metal.jl
            # is fixed.
            planner, planned = dims[1] == 1 ? (plan_fft!, buf) : (plan_rfft, re)
            _has_own_plan(planner, planned, 1:N) || throw(ArgumentError(
                "SpectralOperator: the device array type $(_arraytype(σ)) has no FFT plan of " *
                "its own; its backend defines no $(nameof(planner)) for its arrays of element " *
                "type $(eltype(planned))"))
            symbol = copyto!(similar(σ, S, half), σ)
            imbuf = similar(σ, T, dims)
            plan = planner(planned, 1:N)
        else
            re = Array{T, N}(undef, dims)
            plan = _rfft_plan(re)
            symbol = Array{S, N}(σ)
            buf = Array{Complex{T}, N}(undef, half)
            imbuf = Array{T, N}(undef, dims)
        end
        iplan = inv(plan)
        new{T, N, S, typeof(plan), typeof(iplan), typeof(symbol), typeof(buf), typeof(re)}(
            symbol, plan, iplan, buf, re, imbuf)
    end
end

# The name of the array type that holds the elements of `a`, found at the end of its `parent`
# chain, so that a view or a reshape has the type of the array it wraps: the array's own for a
# device array, an `AbstractGPUArray` such as `:MtlArray` or `:CuArray`, and `:Array` for every
# array in host memory.
function _arraytype(a::AbstractArray)
    p = parent(a)
    p === a || return _arraytype(p)
    return a isa AbstractGPUArray ? nameof(typeof(a)) : :Array
end

# Whether `a` is an array on a device, which no FFTW plan can transform.
_on_device(a::AbstractArray) = _arraytype(a) !== :Array

# Whether the array type of `a` has a plan `f` of its own, such as the `plan_rfft` of Metal.jl
# for an `MtlArray`: a method of `f` for `a` and `region` that does not also take an `Array` of
# the same element type and dimension. FFTW's methods for strided arrays, the generic methods
# of AbstractFFTs and those of a generic FFT package such as FFTA take such an `Array`, and
# they are all that a device array type without an FFT backend, such as a `JLArray`, reaches.
function _has_own_plan(f, a::AbstractArray, region)
    host = Tuple{typeof(f), Array{eltype(a), ndims(a)}, typeof(region)}
    return any(m -> !(host <: m.sig), methods(f, Tuple{typeof(a), typeof(region)}))
end

# The one place the package plans a transform in host memory; a device operator takes its plan
# from the device's `plan_rfft`, or from its `plan_fft!` where `dims[1]` is 1. The plans are
# UNALIGNED so that they accept any argument strided like the array they are made for -- a view
# into a column of a matrix, in particular, whose alignment an aligned plan would reject at run
# time.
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
# buffer they are made for. A device plan takes only an array of its buffer's type, not a view;
# `_check_size` has passed, so such an array has the buffer's size.
function _direct(op::SpectralOperator{T}, x::AbstractArray) where {T}
    if _on_device(op.re)
        x isa typeof(op.re)
    else
        x isa StridedArray{T} && size(x) == size(op.re) && strides(x) == strides(op.re)
    end
end

function _check_arraytype(op::SpectralOperator, x::AbstractArray, name)
    _arraytype(x) === _arraytype(op.re) || throw(ArgumentError(
        "SpectralOperator: $(name) of type $(typeof(x)) is not an array of the operator's " *
        "array type $(_arraytype(op.re))"))
    return nothing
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
    if eltype(op.plan) <: Complex
        # the complex plan in place on `buf` of a device operator whose first dimension is 1,
        # made for Metal.jl 1.13's inverse real plan, which writes zeros on such an axis
        op.buf .= x
        mul!(op.buf, op.plan, op.buf)
        op.buf .*= op.σ
        mul!(op.buf, op.iplan, op.buf)
        return y .= real.(op.buf)
    end
    mul!(op.buf, op.plan, x)
    op.buf .*= op.σ
    return mul!(y, op.iplan, op.buf)
end

function LinearAlgebra.mul!(y::AbstractArray, op::SpectralOperator, x::AbstractArray)
    _check_arraytype(op, x, "x")
    _check_arraytype(op, y, "y")
    _check_size(op, x, "x")
    _check_size(op, y, "y")
    if eltype(x) <: Complex
        eltype(y) <: Complex || throw(ArgumentError(
            "SpectralOperator: a complex argument needs a complex result, not one of " *
            "element type $(eltype(y))"))
        # both parts are read before `y` is written, so `y` may alias `x`
        if _on_device(op.re)
            # broadcasts, which run on the device and index no element from the host
            xd = reshape(x, size(op.re))
            op.re .= real.(xd)
            op.im .= imag.(xd)
        else
            for (i, v) in zip(eachindex(op.re), x)
                op.re[i] = real(v)
                op.im[i] = imag(v)
            end
        end
        _multiply!(op.re, op, op.re)
        _multiply!(op.im, op, op.im)
        if _on_device(op.re)
            reshape(y, size(op.re)) .= complex.(op.re, op.im)
        else
            for (i, j) in zip(eachindex(y), eachindex(op.re))
                y[i] = complex(op.re[j], op.im[j])
            end
        end
    elseif _direct(op, y)
        # Each branch calls `_multiply!` on `x` or on the buffer by itself: one value that is
        # either a view or the buffer would have a `Union` type, and a view in it is boxed on
        # the heap.
        if _direct(op, x)
            _multiply!(y, op, x)
        else
            _multiply!(y, op, copyto!(op.re, x))
        end
    else
        if _direct(op, x)
            _multiply!(op.re, op, x)
        else
            _multiply!(op.re, op, copyto!(op.re, x))
        end
        copyto!(y, op.re)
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

The real type `T` in which the operator computes, whatever the element type of its symbol:
`Float32` or `Float64` on the host, and a type that the device transforms, such as `Float16` on
Metal, on a device. `op * x` has element type `T` for a real `x` and `Complex{T}` for a complex
one.
"""
Base.eltype(::Type{<:SpectralOperator{T}}) where {T} = T
