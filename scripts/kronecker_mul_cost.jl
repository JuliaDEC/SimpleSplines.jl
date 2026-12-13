# What `mul!(y, op::KroneckerMass, x)` allocates and how long it takes, with and without a
# workspace from `mass_workspace`. The figures in the changelog entry on the workspace form of
# `mul!` are read off this script.
#
# The operator has two axes of different factor types, a `BandedMass` and a `CirculantMass`,
# so that a loop indexing the tuple of factors with a run-time index would dispatch on every
# axis. Allocations are the minimum over five warm calls; the time is the median over 31
# samples, each folding enough calls to last 20 µs. The workspace form is measured only where
# the package has it, so the same file runs against an older checkout, each in its own process:
#
#   julia --startup-file=no --check-bounds=auto --project=. scripts/kronecker_mul_cost.jl
#   julia --startup-file=no --check-bounds=auto --project=<the other checkout> scripts/kronecker_mul_cost.jl

using SimpleSplines
using LinearAlgebra
using Random
using Statistics

BLAS.set_num_threads(1)

const SINK = Ref{Any}(nothing)

function median_ns(f, args...)
    f(args...)
    t1 = @elapsed f(args...)
    c = max(1, ceil(Int, 2e-5 / max(t1, 1e-9)))
    samples = Float64[]
    for _ in 1:31
        t = @elapsed for _ in 1:c
            f(args...)
        end
        push!(samples, t / c * 1e9)
    end
    return median(samples)
end

function allocs(f, args...)
    f(args...)
    minimum(@allocated(f(args...)) for _ in 1:5)
end

println("Julia ", VERSION, ", SimpleSplines at ", pkgdir(SimpleSplines))
const HAS_WORK = hasmethod(mul!,
    Tuple{Matrix{Float64}, KroneckerMass, Matrix{Float64},
        SimpleSplines.KroneckerMassWorkspace})
for n in (16, 128)
    B = BSplineBasis(UniformMesh(n, 0 .. 1), 3) ⊗
        PeriodicBSplineBasis(UniformMesh(n, 2π), 3)
    op = mass_operator(TensorProductQuadrature(B))
    x = randn(Xoshiro(1), size(B)...)
    y = similar(x)
    a3 = allocs(mul!, y, op, x)
    t3 = median_ns(mul!, y, op, x)
    line = "$(join(size(B), " × ")) functions  mul!(y, op, x): $(a3) bytes, " *
           "$(round(t3; sigdigits = 3)) ns"
    if HAS_WORK
        work = mass_workspace(op, Float64)
        a4 = allocs(mul!, y, op, x, work)
        t4 = median_ns(mul!, y, op, x, work)
        line *= "  |  mul!(y, op, x, work): $(a4) bytes, $(round(t4; sigdigits = 3)) ns"
    end
    println(line)
    SINK[] = y
end
