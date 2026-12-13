# What `CyclicBandedMass` costs against the CHOLMOD `FactorizedMass` it replaces as the mass
# operator of a periodic basis on a non-uniform mesh.
#
# For a periodic B-spline basis on a `GradedMesh` of [0, 2π], degrees 3 and 5, both operators
# are built from the same assembled matrix: the mass matrix (`kernel = :reject`) and the
# stiffness matrix (`kernel = :project`). Timed are the construction from the assembled matrix
# and one `mass_solve!` into a preallocated result; the bytes are those of the solve. The
# last column is the relative difference of the two solutions in units of eps.
#
# Timings need a cold process. Each figure is the median of 15 samples, each a block of calls
# lasting at least 20 µs; the bytes are the minimum of 5 warm calls. One BLAS thread.
#
# Run: julia --project=. --startup-file=no scripts/cyclic_banded_mass_cost.jl

using LinearAlgebra
using Printf
using Random
using SimpleSplines

BLAS.set_num_threads(1)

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

println("VERSION = ", VERSION, ", BLAS threads = ", BLAS.get_num_threads(),
    ", load = ", round.(Sys.loadavg(); digits = 1))
@printf("%-8s %2s %6s %-8s %-16s %11s %11s %8s %9s\n", "T", "p", "n", "kernel", "operator",
    "build", "solve", "bytes", "diff/eps")
for T in (Float32, Float64), p in (3, 5), n in (64, 512, 4096)
    Random.seed!(1)
    b = PeriodicBSplineBasis(GradedMesh(n, T(2π)), p)
    q = SplineQuadrature(b)
    x = T.(randn(n))   # untyped draws, rounded on assignment
    y = similar(x)
    for (kernel, A) in ((:reject, mass_matrix(q)), (:project, stiffness_matrix(q)))
        reference = FactorizedMass(A; kernel) \ x
        for (name, build) in (("FactorizedMass", () -> FactorizedMass(A; kernel)),
            ("CyclicBandedMass", () -> mass_operator(A, b; kernel)))
            op = build()
            tb, _ = measure(build)
            ts, bytes = measure(() -> mass_solve!(y, op, x))
            diff = norm(y - reference) / (norm(reference) * eps(T))
            @printf("%-8s %2d %6d %-8s %-16s %8.1f µs %8.2f µs %8d %9.1f\n",
                T, p, n, kernel,
                name, 1e6tb, 1e6ts, bytes, diff)
        end
    end
end
