# How far the eigenvalues of a `CirculantMass` lie from their values in wider precision, and
# therefore where the cutoff of `_reciprocal_eigenvalues` in `src/mass.jl` has to sit.
#
# The column is the first column of the stiffness or mass matrix that `SplineQuadrature`
# assembles for a periodic basis on a uniform mesh of [0, 2π]. Its eigenvalues are the real
# transform of that column. The reference is the same column assembled in `Float64` and
# transformed there, for `Float32`, and the cosine sums of the column in `BigFloat`, for
# `Float64`, which leaves only the rounding of the transform.
#
# Printed, in units of eps(T) max|ĉ|: the largest error of any eigenvalue, that error over
# log₂ n, and the smallest nonzero eigenvalue of the reference. The last line gives the
# largest error over log₂ n of the whole sweep, the figure that the cutoff
# `2 log₂(2n) eps(T) max|ĉ|` is set against.
#
# Run: julia --project=. scripts/circulant_eigenvalue_noise.jl

using SimpleSplines
using FFTW
using Printf

function column(T, p, n, which)
    q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(n, zero(T) .. T(2π)), p))
    A = which === :stiffness ? stiffness_matrix(q) : mass_matrix(q)
    return Vector{T}(A[:, 1])
end

function cosine_sums(c::Vector{Float64})
    n = length(c)
    cb = big.(c)
    return [Float64(sum(cb[j] * cospi(big(2k * (j - 1)) / n) for j in 1:n))
            for k in 0:(n ÷ 2)]
end

worst = 0.0
@printf("%-8s %-9s %2s %6s | %8s %10s %12s\n", "T", "matrix", "p", "n", "error",
    "error/log₂n", "smallest λ")
for T in (Float32, Float64), which in (:stiffness, :mass), p in 1:5,
    n in (16, 64, 256, 1024, 4096, 16384)
    T === Float64 && n > 4096 && continue        # the BigFloat reference costs O(n²)
    c = column(T, p, n, which)
    ĉ = rfft(c)
    ref = T === Float32 ? rfft(column(Float64, p, n, which)) : cosine_sums(c)
    scale = eps(T) * maximum(abs, ref)
    err = maximum(abs, ĉ .- ref) / scale
    smallest = minimum(abs, ref[(which === :stiffness ? 2 : 1):end]) / scale
    global worst = max(worst, err / log2(n))
    @printf("%-8s %-9s %2d %6d | %8.2f %10.3f %12.3g\n", T, which, p, n, err, err / log2(n),
        smallest)
end
@printf("largest error / log₂ n: %.3f\n", worst)
