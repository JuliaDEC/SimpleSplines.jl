# Known issues

## Upstream

### K1 · Revise prints EMFILE errors in the test log

- **location:** `test/quality/jet.jl`
- **evidence:** JET 0.12 loads Revise, and its file watcher runs out of file handles.
  `grep -c 'UNHANDLED TASK ERROR'` on a `run-tests.jl full` log of the branch that adds
  `test/quality/jet.jl` counts 5 blocks, each an
  `IOError: FolderMonitor: too many open files (EMFILE)` stack trace. The same count on a
  `run-tests.jl full` log of `origin/main` gives 0. The test totals do not change.
- **kind:** upstream
- **found:** 2026-09-28

## This package

### K5 · `SplineQuadrature` refuses a `Float32` periodic basis on a narrow uniform mesh far from zero

- **location:** `src/mass.jl`, the circulant check that raises `_not_circulant`
- **evidence:** the rounded breakpoints of such a mesh are not equally spaced to the check's
  tolerance `sqrt(eps(T))`, so the assembly is not circulant to it, and the constructor throws.
  The cells of `UniformMesh(28, -46.660625f0 .. -46.447563f0)` vary in width by `5.0e-4` of
  `meshwidth`, against `sqrt(eps(Float32)) = 3.5e-4`; there `eps(Float32) |a| / h = 7.3e-4`.
  `SplineQuadrature(PeriodicBSplineBasis(UniformMesh(28, -46.660625f0 .. -46.447563f0), 1))` throws,
  on `a204d86` and on #39 alike: "the mass matrix assembled with nq = 2 points per cell is not
  usable for a degree-1 basis on 28 cells: the mass matrix is not circulant to a relative tolerance
  of 0.00034526698; a CirculantMass is only valid on a uniform mesh. Use nq ≥ 2 for an exact mass
  matrix, or at least nq ≥ 2". Its advice names the `nq` already in use. Over 1000 spans drawn by
  `random_span` of `test/helpers/meshes.jl` (`Xoshiro(20261031)`, `n ∈ 4:32`, `p ∈ 1:3`), 17
  `Float32` spans throw on #39 and no `Float64` span does.
- **kind:** defect
- **found:** 2026-10-31; older than #39

### K9 · `evaluate!` on a `TensorProductBasis` takes buffers of one type only

- **location:** `src/tensorproduct.jl`, `evaluate!(bufs, B::TensorProductBasis, û, x, d)`
- **evidence:** the method takes `bufs` as an `NTuple{D, <:AbstractVector}`, so a tuple
  of a `Vector` and a `SubArray`, or of vectors of different element types, raises a
  `MethodError`. `evaluate_all!(bufs, B, x, d)`, which it calls, takes `bufs` as the same
  type, as on `cb82e6f`, and refuses the same tuples.
- **kind:** found late
- **found:** 2026-11-02

### K10 · `evaluate_all` on a domain of subnormal length returns `Inf`

- **location:** `src/bspline.jl:906`
- **evidence:** with `b = PeriodicBSplineBasis(UniformMesh(8, (0.0f0, 1.0f-39)), 3)`,
  `evaluate_all(b, 3.7f-40)` gives `Float32[Inf, Inf, Inf, Inf]`, while `evaluate(b, j, 3.7f-40)`
  for the same four functions gives `[1.07f-5, 0.187, 0.665, 0.147]`, which sum to one. The
  `Float64` domain `(0.0, 1e-309)` at `3.7e-310` does the same, on `72a3e17` and on the branch
  that removes K6 alike. The de Boor step at `src/bspline.jl:960`,
  `temp = values[r] / (right + left)`, divides by a knot span of a few subnormal cell widths,
  whose reciprocal already overflows, so `temp` and every value become `Inf`. Forming the
  ratios `right / s` and `left / s` where the cell of `x` is subnormal gives the values of
  `evaluate`, but in its cheapest form tried, a test of the cell width once per call, it makes
  `evaluate_all!` about 5 % slower at degree 3 and for points outside the domain at degree 1
  (`scripts/periodic_reduction.jl`, two rounds against `72a3e17`), so the fix stays open.
- **kind:** defect
- **found:** 2026-11-20; older than `72a3e17`

### K11 · A `Float16` `UniformMesh` refuses ordinary domains, because its closed form overflows

- **location:** `src/mesh.jl`, `_uniform_breakpoint`, which `breakpoints(::UniformMesh)` and the
  `UniformMesh` constructor share
- **evidence:** `_uniform_breakpoint` computes `a + (b - a) * (i - 1) / n`, and in `Float16` the
  product `(b - a) * (i - 1)` exceeds `floatmax(Float16) = 65504` on ordinary meshes.
  `UniformMesh{Float16}(100, 0 .. 1000)` throws "ArgumentError: the breakpoints of 100 cells on
  [0.0, 1.0e3] overflow at this precision"; on `72a3e17` its breakpoints were `Inf`.
  `UniformMesh{Float16}(10, 0 .. 1000)` builds, and `GradedMesh{Float16}` and
  `RandomMesh{Float16}` on `0 .. 1000` with 100 cells give finite breakpoints. The form
  `(b - a) * ((i - 1) / n)` avoids the overflow, but it changes the rounding of every `Float64`
  uniform mesh, and with it `==`, `hash` and the circulant path.
- **kind:** defect
- **found:** 2026-11-20; older than `72a3e17`

### K12 · `MSplineBasis` unit-integral error grows above `16 * eps(T)` on strongly graded `GeneralMesh`

- **location:** `src/bspline.jl:1206`
- **evidence:** on `m = GeneralMesh(T[0, 1e-4, 0.2, 0.999, 1])`, the Curry–Schoenberg weight
  `T(q + 1) / (kv[m + q + 1] - kv[m])` and the Cox-de Boor recursion over the narrow boundary
  cell `[0.999, 1]` amplify rounding by `O(1 / h_min)`. Measuring
  `maximum(abs.(basis_integrals(SplineQuadrature(MSplineBasis(BSplineBasis(m, p)); nq = max(quadrature_order(p - 1), 2))) .- one(T)))`
  gives `9.19e-14` (`414 * eps(Float64)`) at `p = 3` and `1.32e-13` (`594 * eps(Float64)`) at
  `p = 4` in `Float64`, and `2.41e-5` (`202 * eps(Float32)`) at `p = 3` and `1.52e-5`
  (`127.5 * eps(Float32)`) at `p = 4` in `Float32`, whereas `UniformMesh` and `GradedMesh` stay
  within `16 * eps(T)`.
- **kind:** found late
- **found:** 2026-12-03

### K13 · `findcell(m::UniformMesh, NaN)` throws `InexactError`

- **location:** `src/bspline.jl:830-836`
- **evidence:** in `findcell(m::UniformMesh, x::Number)`, `t = (x - m.a) / (m.b - m.a)` is
  `NaN` when `x = NaN`, so both `t ≤ 0` and `t ≥ 1` evaluate to `false` and
  `floor(Int, t * n)` at line 835 throws `InexactError(:Int64, (Int64, NaN))`. Calling
  `evaluate_all!(zeros(T, p + 1), b, T(NaN))` on a uniform-mesh `BSplineBasis` or
  `PeriodicBSplineBasis` hits this path on `9b11fdb` and on this branch alike, and
  `MSplineBasis` forwards to its parent. Guarding `isfinite(x)` in `findcell` or
  `evaluate_all!` avoids the exception.
- **kind:** found late
- **found:** 2026-12-03; older than `9b11fdb`

### K14 · `evaluate` on a clamped `BSplineBasis` returns `NaN` at `floatmax(T)` for degree `p ≥ 1`

- **location:** `src/bspline.jl:104-109`
- **evidence:** for a clamped `BSplineBasis` of degree `p ≥ 1`, `evaluate(b, j, floatmax(T), 0)`
  (and `floatmax(T) / 2`) returns `NaN` on `9b11fdb` and on this branch alike because `_bspline`
  forms `(x - kv[k]) / a` and `(kv[k + p + 1] - x) / b`, which overflow to `±Inf` before
  multiplying by `0` from the degree-0 base case. This propagates through
  `evaluate(::MSplineBasis, j, x, 0)`, whereas `evaluate_all!` returns `0` via `!_inside(b, x)`.
  Checking `_inside(b, x)` in `evaluate` avoids the overflow.
- **kind:** found late
- **found:** 2026-12-03; older than `9b11fdb`

### K15 · A `CirculantMass` does not solve a complex or a `ForwardDiff.Dual` argument

- **location:** `src/mass.jl` `op::CirculantMass{T}, x::AbstractVector`
- **evidence:** the real FFT plans take only arrays of element type `T`, and the real buffer
  `rbuf` that converts any other argument holds neither a complex number nor a `Dual`. With
  `b = PeriodicBSplineBasis(UniformMesh(16, 0.0 .. 1.0), 3)` and
  `op = mass_operator(mass_matrix(SplineQuadrature(b)), b)`, a `CirculantMass{Float64}`,
  `op \ randn(ComplexF64, 16)` raises `InexactError: Float64(…)` on the complex entry, and
  `op \ ForwardDiff.Dual.(randn(16), 1.0, 2.0)` raises `MethodError: no method matching
  Float64(::ForwardDiff.Dual{Nothing, Float64, 2})`. A `BandedMass` solves both.
- **kind:** defect
- **found:** #51

### K16 · A `BandedMass` solves a one-entry right-hand side instead of refusing it

- **location:** `src/mass.jl` `op::BandedMass{T}, x::AbstractVector`
- **evidence:** the method checks no length. On a contiguous result, `copyto!(y, x)` copies the
  one entry and leaves the rest of `y`; on a strided one, `op.buf .= x` broadcasts the entry to
  every position. With `b = BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2)` and
  `op = mass_operator(mass_matrix(SplineQuadrature(b)), b)`, `mass_solve!(zeros(8), op, [2.0])`
  and `mass_solve!(view(zeros(16), 1:2:16), op, view([2.0, 7.0], 1:2:1))` both return a vector of
  length 8. The `CirculantMass` and `FactorizedMass` solves raise a `DimensionMismatch`.
- **kind:** defect
- **found:** #51
