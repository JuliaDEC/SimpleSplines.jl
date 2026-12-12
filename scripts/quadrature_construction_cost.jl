# Construction time of `SplineQuadrature`, by kind of basis: Float64, BenchmarkTools minimum of
# 10 samples. Pass the tree to measure, so that a base and a head run the same script:
#
#     julia --startup-file=no scripts/quadrature_construction_cost.jl <package tree>
#
# Run each tree in a fresh process, one after the other, and record the load average it
# prints beside the figures.
using Pkg
Pkg.activate(; temp = true, io = devnull)
Pkg.develop(path = isempty(ARGS) ? dirname(@__DIR__) : ARGS[1], io = devnull)
Pkg.add("BenchmarkTools", io = devnull)
using SimpleSplines, BenchmarkTools, Printf

println("tree: ", pkgdir(SimpleSplines), "  Julia ", VERSION, "  load ",
    round.(Sys.loadavg(); digits = 1))
kinds = [
    "clamped uniform" => (n, p) -> BSplineBasis(UniformMesh(n, 0.0 .. 1.0), p),
    "Dirichlet uniform" =>
        (n, p) -> BSplineBasis(UniformMesh(n, 0.0 .. 1.0), p,
            (Dirichlet(), Dirichlet())),
    "periodic graded" => (n, p) -> PeriodicBSplineBasis(GradedMesh(n, (0.0, 1.0)), p),
    "M-spline clamped" => (n, p) -> MSplineBasis(UniformMesh(n, 0.0 .. 1.0), p),
    "periodic uniform" => (n, p) -> PeriodicBSplineBasis(UniformMesh(n, 0.0 .. 2π), p)
]
for (name, mk) in kinds, (n, p) in ((256, 3), (4096, 3), (4096, 5))

    b = mk(n, p)
    t = @belapsed SplineQuadrature($b) samples=10 evals=1
    @printf("%-18s n = %5d  p = %d  %9.2f ms\n", name, n, p, 1e3 * t)
end
