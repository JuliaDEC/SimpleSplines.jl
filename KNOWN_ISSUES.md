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

### K22 · Metal.jl's inverse real plan writes zeros on a first axis of length 1

- **location:** `src/spectral.jl` `plan = dims[1] == 1 ?`
- **evidence:** in Metal.jl 1.13.0, with `a` a `Float32` `MtlArray` of one element,
  `mul!(c, inv(plan_rfft(a, 1:1)), b)` with `b = ComplexF32[3+0im]` gives `c == Float32[0.0]`,
  where the inverse is `Float32[3.0]`. `SpectralOperator` works around it on a device:
  where `dims[1]` is 1 it plans the device's complex `plan_fft!` in place on its spectral buffer,
  and the branch can go once Metal.jl is fixed.
- **kind:** upstream
- **found:** 2026-12-15

## This package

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

### K15 · A `CirculantMass` does not solve a `ForwardDiff.Dual` argument

- **location:** `src/spectral.jl` `function LinearAlgebra.mul!(`
- **evidence:** the real FFT plans take only arrays of element type `T`, and the real buffer
  that converts any other real argument holds no `Dual`. With
  `b = PeriodicBSplineBasis(UniformMesh(16, 0.0 .. 1.0), 3)` and
  `op = mass_operator(mass_matrix(SplineQuadrature(b)), b)`, a `CirculantMass{Float64}`,
  `op \ ForwardDiff.Dual.(randn(16), 1.0, 2.0)` raises `MethodError: no method matching
  Float64(::ForwardDiff.Dual{Nothing, Float64, 2})`. A `BandedMass` solves it.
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

### K17 · `kernel = :reject` accepts a singular periodic stiffness matrix on a non-uniform mesh

- **location:** `src/mass.jl` `struct CyclicBandedMass`
- **evidence:** the check is that every pivot is positive, as CHOLMOD's `issuccess` is for
  `FactorizedMass`; the pivot of the constant mode comes out as a small positive rounding error.
  With `b = PeriodicBSplineBasis(GradedMesh(16, 2π), 3)` and
  `S = stiffness_matrix(SplineQuadrature(b))`, `mass_operator(S, b)` returns a
  `CyclicBandedMass` whose smallest pivot is `1.1e-15` against a largest of `1.57`, and
  `norm(mass_operator(S, b) \ randn(16))` is about `1.8e16`; `FactorizedMass(S)` accepts the
  matrix as well (`7.1e15`). On a `UniformMesh` the same call raises "the circulant mass matrix
  has a zero eigenvalue". A relative pivot bound like that of `kernel = :project`
  (`n * eps(T)` of the largest pivot) separates these matrices from the mass matrices of
  `GradedMesh` and `RandomMesh` by a factor of about 300 (degree 5) to 1500 (degree 1) in
  `Float32` at `n = 4096`, but that margin falls like `1/n`, and a strongly graded mesh lowers
  the smallest pivot of a valid mass matrix.
- **kind:** defect
- **found:** 2026-12-13, on the branch that adds `CyclicBandedMass`; `FactorizedMass` behaves the
  same way on `main`

### K19 · A `CyclicBandedMass` of an abstract element type raises a library error or keeps that type

- **location:** `src/mass.jl` `struct CyclicBandedMass`
- **evidence:** the constructor computes in `float(eltype(M))` and has no guard on an element
  type that is not concrete. With `b = PeriodicBSplineBasis(GradedMesh(16, 1.0), 3)` and
  `M = Matrix(mass_matrix(SplineQuadrature(b)))`, `CyclicBandedMass(Matrix{Any}(M))` raises
  `MethodError: no method matching float(::Type{Any})`, and
  `CyclicBandedMass(Matrix{Number}(M .+ 0.01im .* M))` raises `InexactError: Float64(…)`, where a
  `Matrix{ComplexF64}` of the same entries is solved. A `Matrix{Union{Missing, Float64}}(M)`
  builds a `CyclicBandedMass{Union{Missing, Float64}, …}`, whose element type is not concrete
  and whose solve returns a `Vector{Union{Missing, Float64}}`. `mass_operator` sends these
  matrices of a `UniformMesh` to the same constructor, with the same results.
- **kind:** defect
- **found:** 2026-12-15, by a critic of the branch that adds `SpectralOperator`; the constructor
  is the one on `main`

### K20 · A `CirculantMass` or `SpectralOperator` returns `NaN` where an intermediate transform overflows

- **location:** `src/spectral.jl` `function _multiply!(`
- **evidence:** the forward transform sums the argument without scaling, so a finite argument
  near `floatmax(T)` overflows in the spectrum. `SpectralOperator(ones(9), (16,)) *
  fill(floatmax(Float64) / 2, 16)`, which is the identity, returns 16 `NaN`s. The `CirculantMass`
  of a degree-3 basis on `UniformMesh(16, 0.0 .. 1.0)` returns `NaN`s on the same argument, as
  its own plans do on `main`.
- **kind:** found late
- **found:** 2026-12-15, by a critic of the branch that adds `SpectralOperator`

### K21 · `mass_operator` on a periodic `MSplineBasis` of a non-uniform mesh does not compare the matrix size with the basis

- **location:** `src/mass.jl` `b::MSplineBasis;`
- **evidence:** the method sends a periodic `MSplineBasis` on a non-uniform mesh to
  `CyclicBandedMass` before the size check of the `PeriodicBSplineBasis` method. With
  `bm = MSplineBasis(PeriodicBSplineBasis(GradedMesh(16, 1.0), 3))` and
  `Mm = mass_matrix(SplineQuadrature(bm))`, `mass_operator(Mm[1:15, 1:15], bm)` returns a
  15×15 `CyclicBandedMass`; with `kernel = :project` it raises "the kernel vector has length 16,
  expected 15". The `PeriodicBSplineBasis` method raises "the mass matrix is 15×15 but n = 16".
- **kind:** defect
- **found:** #63

### K23 · Two public names have no docstring, and the docs build does not report them

- **location:** `docs/make.jl` `checkdocs = :public,`
- **evidence:** Documenter's `checkdocs` iterates the docstrings that exist and reports those
  that no `@docs` block includes; a public name with no docstring at all passes it. On Julia
  1.13.5, `Docs.undocumented_names(SimpleSplines)` returns `[:Basis, :SimpleSplines]`: the module
  has no docstring, and `Basis`, which `src/SimpleSplines.jl` re-exports from
  CompactBasisFunctions (`parentmodule` is ContinuumArrays), has none either. A check
  `isempty(Docs.undocumented_names(SimpleSplines))` in the docs build or the test suite would
  fail on both names until they get docstrings.
- **kind:** docs
- **found:** #67
