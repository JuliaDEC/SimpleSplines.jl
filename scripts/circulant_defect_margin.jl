# How far an assembled matrix lies from the circulant of its first column, against the
# rounding cutoff `2 log₂(2n) eps(T) max|ĉ|` of `_reciprocal_eigenvalues` in `src/mass.jl`.
#
# The defect is what `_check_circulant` returns: sqrt(‖E‖₁ ‖E‖∞) ≥ ‖E‖₂ for E = M - C(M[:, 1]).
# Two families of matrices, both of periodic B-splines:
#
# - the package's own assembly, `SplineQuadrature` on a `UniformMesh`, mass and stiffness,
#   degrees 1 to 5, on [0, 2π] and on the narrow mesh [-46.660625, -46.447563] far from zero;
# - the stiffness matrix on a `GeneralMesh` with the breakpoints of a `UniformMesh` of [0, 2π],
#   degrees 1 to 3, which is circulant only to rounding and singular.
#
# Printed, in units of eps(T) max|ĉ|: the largest defect of the first family, and for each
# matrix of the second its defect, its constant eigenvalue |ĉ₀| and the rounding cutoff. The
# first family stays below 2 for every n, so below the cutoff, which is at least 10. The second
# has a defect of 69 or more, above |ĉ₀| and above the rounding cutoff in every case, so the
# defect decides its cutoff `max(rounding, defect)`.
#
# Run: julia --project=. scripts/circulant_defect_margin.jl

using SimpleSplines
using FFTW
using Printf

function relative_defect(M, T, n)
    c = Vector{T}(M[:, 1])
    ĉ = rfft(c)
    s = eps(T) * maximum(abs, ĉ)
    return SimpleSplines._check_circulant(M, c, n, sqrt(eps(T))) / s, abs(ĉ[1]) / s
end

println("own assembly: largest defect, in eps(T) max|ĉ|")
for T in (Float32, Float64)
    worst = 0.0
    for p in 1:5, n in (16, 64, 512, 4096, 16384),
        (lo, hi) in ((0.0, 2π), (-46.660625, -46.447563))
        T === Float64 && n > 4096 && continue
        q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, T(lo) .. T(hi)), p))
        for M in (mass_matrix(q), stiffness_matrix(q))
            worst = max(worst, first(relative_defect(M, T, n)))
        end
    end
    @printf("  %-8s %.3f\n", T, worst)
end

println("GeneralMesh stiffness, uniform breakpoints, in eps(T) max|ĉ|")
@printf("  %-8s %2s %5s | %8s %8s %6s\n", "T", "p", "n", "defect", "|ĉ₀|", "cutoff")
for T in (Float64, Float32), p in 1:3, n in (256, 1024, 4096)
    um = UniformMesh(n, zero(T) .. T(2π))
    S = stiffness_matrix(SplineQuadrature(
        PeriodicBSplineBasis(GeneralMesh(collect(breakpoints(um))), p)))
    d, ĉ₀ = try
        relative_defect(S, T, n)
    catch e
        e isa ArgumentError || rethrow()
        (NaN, NaN)            # not circulant to sqrt(eps(T)): refused before the cutoff
    end
    @printf("  %-8s %2d %5d | %8.1f %8.1f %6.1f\n", T, p, n, d, ĉ₀, 2log2(2n))
end
