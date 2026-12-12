# What `CyclicBandedLU` costs against UMFPACK on the matrices it was written for.
#
# A midpoint Padé-[2/2] substep of a Schrödinger-type flow on a periodic spline basis solves
# `(M + c V) x = b` with M the mass matrix, V a potential matrix on the same pattern and
# `c = i s α`, `α = 1/4 ± i √3/12`, once or twice per Picard iteration, with a new V every
# time. So each solve is a refactorisation plus a solve with several right-hand sides, and
# that pair is what is timed here: `lu!` and `ldiv!` on a reused UMFPACK factorisation in
# ComplexF64, which is the only element type UMFPACK takes, against `lu!` and `ldiv!` on a
# reused `CyclicBandedLU` in `Complex{T}`.
#
# Timings need a cold process. Each figure is the median of 15 samples, each a block of calls
# lasting at least 20 µs; the bytes are the minimum of 5 warm calls. One BLAS thread.
#
# Run: julia --project=. --startup-file=no --check-bounds=auto scripts/cyclic_banded_lu_cost.jl

using LinearAlgebra
using Printf
using Random
using SimpleSplines
using SparseArrays

BLAS.set_num_threads(1)

const P = 3
const R = 8  # right-hand sides per solve
const SINK = Ref{Any}(nothing)

function measure(f)
    f()
    f()
    bytes = minimum(@allocated(f()) for _ in 1:5)
    c = max(1, ceil(Int, 2e-5 / @elapsed f()))
    times = sort([@elapsed(for _ in 1:c
                      SINK[] = f()
                  end) / c for _ in 1:15])
    return times[8], bytes
end

function pade_matrix(::Type{T}, n) where {T}
    q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, T(2π)), P))
    M = mass_matrix(q)
    V = weighted_matrix(q, x -> 1 + cos(x) + T(0.3) * sin(3x), 0, 0)
    c = Complex{T}(0, T(0.05)) * Complex{T}(T(0.25), sqrt(T(3)) / 12)
    return SparseMatrixCSC{Complex{T}, Int}(M + c * V)
end

println("VERSION = ", VERSION, ", BLAS threads = ", BLAS.get_num_threads(),
    ", load = ", round.(Sys.loadavg(); digits = 1))
@printf("%-8s %6s  %-14s %12s %10s %12s\n", "T", "n", "solver", "lu! + ldiv!", "bytes",
    "backward err")
for T in (Float32, Float64), n in (64, 256, 1024)

    Random.seed!(1)
    A = pade_matrix(T, n)
    B = Matrix{Complex{T}}(undef, n, R)
    # untyped draws, rounded on assignment, so both element types see one stream
    B .= complex.(randn(n, R), randn(n, R))
    X = similar(B)

    A64 = SparseMatrixCSC{ComplexF64, Int}(A)
    B64 = ComplexF64.(B)
    X64 = similar(B64)
    Fu = lu(A64)
    umfpack() = (lu!(Fu, A64); ldiv!(X64, Fu, B64))

    Fc = CyclicBandedLU(A)
    cyclic() = (lu!(Fc, A); ldiv!(X, Fc, B))

    for (name, f, Y) in (("UMFPACK", umfpack, X64), ("CyclicBandedLU", cyclic, X))
        t, bytes = measure(f)
        err = opnorm(A * Y - B, 1) / (opnorm(A, 1) * opnorm(Y, 1) * eps(T))
        @printf("%-8s %6d  %-14s %9.2f µs %10d %9.2f eps\n", T, n, name, 1e6t, bytes, err)
    end
end
