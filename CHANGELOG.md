# Changelog

All notable changes to SimpleSplines.jl are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — targeting 0.9.1

### Repository and CI

- **All 67 allocation assertions across 8 test files now measure through `min_allocated` in
  `test/helpers/allocations.jl`**, taking the minimum of five warm readings after one warm-up
  call through a function barrier. This replaces the 23 bare `@allocated` assertions and the
  single-reading file-local helpers in `test/derham.jl`, `test/integration/workspaces.jl`,
  `test/spectral.jl` and `test/mass.jl`, so a stray runtime allocation on one reading does not
  fail a test.

## [0.9.0] — 2026-12-17

### Breaking Changes

- **SimpleSplines no longer depends on ContinuumArrays and CompactBasisFunctions.** The two
  served a handful of names, listed below, and brought 16 further modules with them: BlockArrays,
  InfiniteArrays, Infinities, LazyArrays, OffsetArrays and QuasiArrays, and ten package
  extensions of these. `using SimpleSplines` loads in 0.95–1.01 s, where 0.8.2 took 1.81–2.00 s
  (Julia 1.13.5, six fresh processes each, load average 6–9). A caller that needs either package
  loads it itself.
- **`nbasis` is the generic of GeometricBase**, which owns `basis`, `degree`, `nodes`, `nnodes`
  and `order` too; it was the generic of CompactBasisFunctions. SimpleSplines still exports it.
  A package that extends `SimpleSplines.nbasis` or `GeometricBase.nbasis` extends the same
  function. GeometricBase 0.15.7 is the new floor. CompactBasisFunctions extends the same
  generic from 0.4.5 on, so with CompactBasisFunctions ≥ 0.4.5 `SimpleSplines.nbasis` and
  `CompactBasisFunctions.nbasis` are one function again, as in 0.8.2, and a bare `nbasis` works
  after `using SimpleSplines, CompactBasisFunctions`. CompactBasisFunctions releases up to 0.4.4
  own their own `nbasis`, and with them the two are separate functions:
  `CompactBasisFunctions.nbasis(b)` raises a `MethodError` for a SimpleSplines basis, and after
  `using SimpleSplines, CompactBasisFunctions` a bare `nbasis` raises an `UndefVarError`, as both
  modules export a different binding of that name. With those releases, call
  `SimpleSplines.nbasis` or `GeometricBase.nbasis` qualified, or import `nbasis` by name from one
  of the packages.
- **`Basis` is no longer re-exported.** It is the abstract type of ContinuumArrays, which no
  SimpleSplines basis has subtyped since 0.6.0. Dispatch on `AbstractBSplineBasis` or
  `AbstractSplineBasis`. The known issue K23, the missing docstring of `Basis`, is resolved.
- **The lazy derivative `b'` and its types `BSplineDerivative` and `PeriodicBSplineDerivative`
  are removed**, with `Derivative(axes(b, 1)) * b`. Use `evaluate(b, j, x, 1)` for the derivative
  of a basis function, `evaluate(b, j, x, d)` for any order `d`, and `SplineDerivative` for the
  derivative of a spline function. `b'[x, j]` is `evaluate(b, j, x, 1)`, and `b'[X, :]` is
  `[evaluate(b, j, x, 1) for x in X, j in eachindex(b)]`.
- **`grid` is removed.** It returned the same vector as `nodes`; use `nodes(b)`.
- **A one-dimensional basis has no `axes`, `size`, `length` or `ndims`.** `axes(b)` returned
  `(Inclusion(domain(b)), 1:N)`, so `size(b)` was `(ℵ₁, N)` and `length(b)` was `ℵ₁`. Use
  `eachindex(b)` for the index range `1:N` and `nbasis(b)` for `N`. A `TensorProductBasis` keeps
  its `axes`, `size`, `length` and `ndims`, and a `PolarSplineBasis` its `length` and `ndims`.
  The indexing forms that went through `axes(b, d)` raise a `MethodError` too: `b[x, end]`,
  `b[x, begin]`, `lastindex(b, 2)` and `firstindex(b, 2)`. Write `b[x, nbasis(b)]` for
  `b[x, end]` and `b[x, 1]` for `b[x, begin]`.
- **`..` comes from DomainSets**, which re-exports the `..` of IntervalSets, as ContinuumArrays
  did. SimpleSplines still exports it, and `0 .. 1` builds the same interval as before.

### Repository and CI

- **`test/quality/aqua.jl` tests that every public name has a docstring**, with
  `isempty(Docs.undocumented_names(SimpleSplines))`. `test/quality/explicit_imports.jl` drops the
  ignore lists of the ContinuumArrays imports.

## [0.8.2] — 2026-12-17

### Documentation

- **The module `SimpleSplines` has a docstring**, and the Library page of the manual lists it.
  The docstring names what the package provides. The re-exported `Basis` has no docstring: the
  type belongs to ContinuumArrays, so a docstring written in SimpleSplines would attach to the
  binding `ContinuumArrays.Basis` and show as its help. The Library page says that `Basis` is the
  abstract basis type of ContinuumArrays, re-exported through CompactBasisFunctions, and the
  known issue K23 records the missing docstring until the re-export is removed.

### Repository and CI

- **The docs build checks every public name, not only the exported ones**: `checkdocs = :public`
  in `docs/make.jl`, so a docstring missing from the manual for `ContractWorkspace` or
  `KroneckerMassWorkspace` fails the build. The docs environment requires Documenter 1.9, the
  first release with this option.
- **`test/bspline.jl` tests that a `Float32` basis evaluates at a `Float64` point in `Float64`**,
  as the documented precision rule of `evaluate` states, for a `BSplineBasis` and a
  `PeriodicBSplineBasis`, through `evaluate(b, j, x)` and through `evaluate(b, û, x)` with `Float32`
  coefficients. The references are a Cox–de Boor recursion in `BigFloat` on the clamped basis and
  the cardinal cubic B-spline on the periodic one. `evaluate(b, j, x)` agrees with them to 8
  `eps(Float64)`, and some value at the point rounded to `Float32` misses that bound.
  `evaluate(b, û, x)` agrees to 8 `eps(Float64)` times Σ |û_j| φ_j(x), the scale of its rounding,
  and the value at the point rounded to `Float32` misses that bound too.
- **`test/quality/aqua.jl` tests that `Basis` is the only public name without a docstring**, with
  `Docs.undocumented_names(SimpleSplines) == [:Basis]`. Documenter's `checkdocs` does not report
  a public name that has no docstring at all, so a new public name without one fails this test.
  `Basis` is the type of ContinuumArrays that SimpleSplines re-exports, and its re-export is
  planned for removal. The known issue K23 in `KNOWN_ISSUES.md` is narrowed to `Basis`, and it is
  resolved when the re-export is removed.

## [0.8.1] — 2026-12-17

### Bug Fixes

- **`quadratures(q)` infers a tuple of `SplineQuadrature`s when the type of `q` is only partly
  known.** The type parameter of the per-axis quadratures of a `TensorProductQuadrature` is now
  bounded by `NTuple{D, SplineQuadrature}`, where it was any `Tuple`. A caller that holds the
  quadrature in a field of abstract type, such as `TensorProductQuadrature{T, 2}`, got a bare
  `Tuple` from `quadratures`, so each axis inferred as `Any`, and JET on Julia 1.14 reported
  `basis_integrals` and `weighted_matrix` calls on it as having no method. The constructor
  already built such a tuple, so no value changes. A type written by hand whose `QS` is not a
  tuple of `D` `SplineQuadrature`s, such as
  `TensorProductQuadrature{Float64, 2, <:Any, Tuple{Int, Int}}` or one whose `D` differs from the
  tuple length, now raises a `TypeError`; it could be written before, but it had no instances.
- **`SpectralOperator(σ, dims)` refuses a symbol on a device whose array type has no FFT plan of
  its own, in the constructor.** Such a type has no `plan_rfft`, or no `plan_fft!` where
  `dims[1]` is 1, defined for that array type itself; only FFTW's strided-array methods or the
  generic methods of AbstractFFTs apply, as for a `JLArray`. The call raises an `ArgumentError`
  that names the array type and the missing plan, before any plan is made, for example
  "SpectralOperator: the device array type JLArray has no FFT plan of its own; its backend
  defines no plan_rfft for its arrays of element type Float32". In 0.8.0 the same call failed
  inside FFTW with "Illegal conversion of a JLArray to a Ptr". Device array types with their own
  plans, such as `MtlArray` and `CuArray`, are unaffected.

### Repository and CI

- **`test/spectral.jl` tests this refusal with a `JLArray`**, in five cases: `Float32`,
  `dims[1] == 1`, a complex symbol, `Float16` and a view. JLArrays 0.5 is a new test dependency.

## [0.8.0] — 2026-12-16

### Breaking Changes

- **A `SpectralOperator` built from a symbol on a device is a device operator, and takes device
  arrays only.** In 0.7.0 such a symbol, an `MtlArray`, a `CuArray` or any
  `GPUArraysCore.AbstractGPUArray`, was copied into an `Array` and the operator was a host
  operator, so `op * x` and `mul!(y, op, x)` took host arrays. Now the operator holds the symbol
  on the device, and a host `x` or `y` raises an `ArgumentError` that names the operator's array
  type, before anything is written. Code that builds an operator from a device symbol and applies
  it to host arrays must copy the symbol to the host first, with `Array(σ)`, or move `x` and `y`
  to the device. A device array type without an FFT of its own, such as a `JLArray`, now raises in
  the constructor, where 0.7.0 built a host operator from it.
- **A host `SpectralOperator` raises an `ArgumentError` for a device `x` or `y`.** In 0.7.0 a
  device `x` failed in the library, with "Illegal conversion of a `JLArray` to a `Ptr`", as did a
  device `y` of the operator's element type. A device `y` of another element type, such as a
  `Float16` `JLArray` given to a `Float32` operator, was accepted and the result was written into
  it, rounded to its element type. That last call now raises too.

### New Features

- **`SpectralOperator(σ, dims)` takes a symbol on a device**, such as an `MtlArray` or a
  `CuArray`, and then runs on that device. The symbol is copied into a new array of its own array
  type, the buffers are arrays of that type, the plans come from the device's `plan_rfft` through
  AbstractFFTs, and `mul!` runs as transforms and broadcasts, without scalar indexing. Where the
  first dimension is 1 the plans are the device's complex `plan_fft!`, in place, because the
  inverse real plan of Metal.jl 1.13 writes zeros on an axis of length 1. The
  element types are those that the device transforms, so a `Float16` `MtlArray` symbol builds;
  a symbol in host memory keeps the FFTW planning and the `Float32` and `Float64` of before.
  An array is on a device when the array at the end of its `parent` chain is a
  `GPUArraysCore.AbstractGPUArray`, so a view or a reshape of a device array is on the device
  too; every other array is in host memory, and a host operator takes it as before. GPUArraysCore
  is a new dependency. On a device operator `mul!` takes arrays of the symbol's array type, and
  views and reshapes of them; a host array into a device operator, or a device array into a host
  one, raises an `ArgumentError` before anything is written, so no array moves between host and
  device implicitly; the Breaking Changes above give what 0.7.0 did with a device symbol and with
  a device argument. The type has three more parameters, the
  array types of its symbol, its spectral buffer and its real buffers, after the five it had;
  code that names the first five is unaffected.

### Bug Fixes

- **`mul!` of a `SpectralOperator` on the host allocates nothing for a contiguous view either.**
  In 0.7.0 a view that went to the plans directly shared one value with the real buffer, whose
  type was a `Union`, and the view was boxed on every call: 48 bytes for a view of a vector and
  64 bytes for a block of columns of a matrix.

### Repository and CI

- **A `metal` test group** runs the device tests on Apple silicon, in `Float32` and `Float16`,
  against the operator on an `Array` in `Float64`, within the error bound of `test/spectral.jl`,
  `SPECTRAL_ERROR · log2(2N) · eps(T) · max|σ| · ‖x‖`, with `T` the element type of the device,
  with every device array in private storage and scalar indexing refused; it records a skip where
  Metal is not functional or the GPU is virtual. The tests are written once in
  `test/helpers/spectral_device.jl`, as a function of the array constructor and the element types,
  for a CUDA test file to include. The group runs in the new `Metal` workflow, and
  `test/ci-groups.toml` names that workflow, so that branch protection can require its jobs.

## [0.7.0] — 2026-12-15

### Breaking Changes

- **`CirculantMass` has three type parameters, `CirculantMass{T, MT, ST}`, where it had four,
  `{T, MT, PT, IT}`.** It holds a `SpectralOperator` built from its reciprocal eigenvalues in
  place of its own plans and buffers. Code that writes `CirculantMass{T}` is unaffected; code
  that names all four parameters, or reads the removed fields, must drop them.

### New Features

- **`SpectralOperator(σ, dims)` is a Fourier multiplier on real fields of any dimension.** It
  applies `y = F⁻¹(σ ⊙ F x)` with real transforms over every dimension, from a real or complex
  symbol `σ` of `Float32` or `Float64` on the half spectrum of size
  `(dims[1] ÷ 2 + 1, dims[2:end]...)`. `mul!(y, op, x)` takes an array of size `dims` or a
  vector of length `prod(dims)`, of any stride and any real element type that converts to the
  symbol's precision, and a complex `x` through its real and imaginary parts, without allocating;
  `op * x` allocates the result. `size(op)` is `dims`, the size of the fields the operator maps,
  as the size of an FFT plan is that of its input, and `size(op, d)` is its `d`-th entry, 1 beyond
  the last dimension. `eltype(op)` is the real type the operator computes in, `Float32` or
  `Float64`, whatever the element type of the symbol; `op * x` has that element type for a real
  `x` and its complex counterpart for a complex one. It is exported, and it and both methods are
  listed on the Library page. Every FFTW plan of the package is made by one helper beside it.
- **A `CirculantMass` solves a complex right-hand side**, through its real and imaginary parts,
  into a complex result, without allocating. It raised an `InexactError` (K15, whose
  `ForwardDiff.Dual` half stays open). A complex right-hand side with a real result raises an
  `ArgumentError` before anything is written.

### Bug Fixes

- **A `Float16` or `BigFloat` periodic basis on a `UniformMesh` gets a `SplineQuadrature`**
  (K18). FFTW transforms `Float32` and `Float64` only, and the construction raised a
  `MethodError` for `Float16` and "type BigFloat not supported" for `BigFloat`. `mass_operator`
  now builds a `CyclicBandedMass` for a periodic basis on a `UniformMesh` whose
  `float(eltype(M))` is not `Float32` or `Float64`, and so does its vector form, on a sparse
  circulant that stores the nonzero entries of the column, `n` per nonzero entry, where a
  `Circulant` of the column reads all `n²` positions. A complex matrix of a uniform mesh takes
  it too.
- **`mass_operator(M, b)` on a periodic B-spline basis refuses a matrix of another size than
  `nbasis(b)`** with a `DimensionMismatch` that names both sizes, as `mass_operator(c, b)` does
  for a column. On a basis whose mesh is not uniform, the matrix form built a
  `CyclicBandedMass` of the size of the matrix without comparing it with the basis.
- **`CirculantMass(M, n)` computes in `float(eltype(M))`**, as `FactorizedMass` does, so an
  integer matrix builds a `CirculantMass{Float64}`; it raised a `MethodError` for `eps(Int64)`.
  A `Float16`, `BigFloat` or complex matrix, or one of an abstract element type such as `Any` or
  `Number`, raises an `ArgumentError` that names the element type and `CyclicBandedMass`, before
  any transform is planned, where it raised a `MethodError` or FFTW's error.

### Repository and CI

- **`test/quality/explicit_imports.jl` runs all seven checks of ExplicitImports.** Each check
  that fails today carries an ignore list of the names that fail it, so any other name that
  fails a check fails the test. The lists hold `QuasiAdjoint` as a stale import, which only the
  code that `@simplify` generates uses; `Mul` and `QuasiAdjoint` as imports not via their
  owner; `@simplify`, `Mul`, `QMul2` and `QuasiAdjoint` as non-public imports; and
  `Base.IEEEFloat`, `Base.broadcastable`, `FFTW.ESTIMATE` and `FFTW.UNALIGNED` as non-public
  qualified accesses. The lists record what is open, not what must stay: a local `Union` could
  replace `Base.IEEEFloat`, and imports straight from the owner packages could satisfy the
  owner check. ExplicitImports 1.15 is a new test dependency.

## [0.6.6] — 2026-12-13

### New Features

- **`ContractWorkspace` and `KroneckerMassWorkspace` are declared `public`.** They are the
  types that `contract_workspace` and `mass_workspace` return, so a downstream package can
  name them, for example in a struct field, as part of the API. Neither is exported. Both
  have a docstring, listed on the Library page, which states that the type parameters are part
  of the API (`KroneckerMassWorkspace{T, D}`, and `ContractWorkspace{T, MW}` with `MW` a
  `KroneckerMassWorkspace{T, D}` or `Nothing`) and that the constructors are internal: obtain a
  workspace from `mass_workspace` or `contract_workspace`.
- **`mul!(y, op::KroneckerMass, x, work)` applies the operator without allocating,** through
  the buffers of a `mass_workspace(op, eltype(y))`, as the workspace form of `mass_solve!`
  solves with it. The product runs along the axes by recursion on the tuple of factors, as
  the solve does, where it indexed that tuple with a run-time index and dispatched on every
  axis. `mul!(y, op, x)` builds the workspace on each call; it allocated two buffers per axis
  and a reshaped array header. `scripts/kronecker_mul_cost.jl` measures both forms; on a
  `BSplineBasis ⊗ PeriodicBSplineBasis` of 19 × 16 functions, in `Float64`, the `mul!` of
  `eccf982` allocates 1488 bytes, and the new one 800 bytes without and 0 bytes with a
  workspace, in the same time. The results agree bit for bit.

### Bug Fixes

- **`mul!(y, op::KroneckerMass, x)` refuses an `x` of another length than `y`** with a
  `DimensionMismatch`, as `mass_solve!` does. A shorter `x` was copied into the front of `y`
  and the product of that array returned; a longer one raised a `BoundsError`.
- **A `SplineQuadrature` whose mass matrix is singular gives advice that holds for its `nq`.**
  The constructor rewrote every `ArgumentError` of `mass_operator` into a message that quoted
  the inner error and ended "Use nq ≥ p+1 for an exact mass matrix, or at least nq ≥ 2", also
  where `nq` was already 2 or more. For a periodic basis on a uniform mesh the quoted error
  advises `kernel = :project`, a keyword `SplineQuadrature` does not take. Below `nq = p + 1`
  the message now says that `nq` points per cell do not integrate the mass matrix exactly and
  that `p + 1` do, without the quotation; from `nq = p + 1` on, the quadrature is exact, and
  the error of `mass_operator` passes unchanged.
- **`boundary_conditions((Periodic(), Periodic()))` says what is wrong with it.** The pair
  raised the error for a `Periodic()` at one end only; it now says that `Periodic()` is one
  condition on the axis and is given once, not as a pair.

### Changed

- **A `RandomMesh` draws its cell widths as `Float64` numbers and rounds them to its element
  type**, so one seed gives the same mesh in every element type, to the rounding of that type.
  A `Float64` mesh does not change. A `Float32` or a `Float16` mesh moves by a few ulp for
  about half the seeds, and a `BigFloat` mesh changes outright: it drew its widths from the
  `BigFloat` stream, which is unrelated to the `Float64` one.
- **The module imports every name it takes from a dependency by name**, in place of a bare
  `using` of BandedMatrices, ContinuumArrays, FFTW, LinearAlgebra, QuadratureRules, Random and
  SparseArrays. A name of those packages that the source does not use is no longer reachable
  as `SimpleSplines.<name>`; no exported name changes.

### Documentation

- **The docstring of `quadrature_weights` says that the weights sum to the domain length to
  rounding**, `sum(quadrature_weights(q)) ≈ L`, where it promised `==`.
- **The docstring of `mass_factorization(q::SplineQuadrature)` says what it returns**: the
  `MassOperator` of the quadrature, the same object as `mass_operator(q)`, of the
  representation the basis decides. It claimed a Cholesky factorisation, which only the
  `BandedMass` of a bounded basis holds; a periodic basis takes a `CirculantMass` or a
  `CyclicBandedMass`.
- **Docstrings, comments and error messages describe the package as it is**, without notes on
  what a name or a constructor used to mean. The docstring of the Cox–de Boor recursion
  `_bspline` states how the two evaluation costs scale and leaves the timings to
  `scripts/evaluate_cost_scaling.jl`; the note on `MassOperator` no longer quotes timings.
  The errors for the symbols `:Natural` and `:nothing` name `Free()` and `Natural()` without
  the history of the two names.

## [0.6.5] — 2026-12-13

### New Features

- **`CyclicBandedMass`, the mass operator of a periodic B- or M-spline basis on a `GradedMesh`,
  a `RandomMesh` or a `GeneralMesh`, solves without allocating.** It
  factorises the mass matrix, which is banded modulo `N`, with `CyclicBandedLU`, and its
  `mass_solve!` solves in place, in a strided argument of any element type and through a buffer
  of its own otherwise; only a right-hand side of an element type wider than the operator's,
  such as a complex one, into a result that is not strided takes a vector allocated for the
  call, as every solve of `FactorizedMass` did. `kernel = :project` checks the kernel and
  factorises the minor without the first degree of freedom as `FactorizedMass` does, and
  solves in place as well. So `l2_projection!` on such a `SplineQuadrature`, and the
  workspace forms of `mass_solve!`, `contract!` and `l2_projection!` on a
  `TensorProductQuadrature` with such an axis, now allocate nothing.
  `scripts/cyclic_banded_mass_cost.jl` builds both operators from the same matrices; the
  `FactorizedMass` rows are the operator of `5ad5bf0`. At `n = 4096` in `Float64`,
  degree 3: build 965 → 212 µs, solve 73 → 65 µs and 229808 → 0 bytes for the mass matrix;
  degree 5: 1374 → 302 µs and 87 → 56 µs. The solutions agree to the condition number of the
  matrix times `eps(T)`.

### Bug Fixes

- **A `SplineQuadrature` of a `BigFloat` periodic basis on a non-uniform mesh builds.** CHOLMOD
  takes only `Float32` and `Float64`, so building the mass operator raised a `TypeError`; the
  cyclic banded factorisation is generic.
- **`kernel = :project` deflates a complex or an integer matrix.** The kernel check compared
  the norm of the kernel vector with a complex zero, which raised a `MethodError` for a complex
  matrix, and took `eps` of the element type, which raised one for an integer matrix; both
  `CyclicBandedMass` and `FactorizedMass` called it. It now computes in `float(eltype(M))`,
  with the epsilon of its real part.
- **A `FactorizedMass` of an integer matrix solves an integer right-hand side.** Its element
  type was that of the matrix, so `\` allocated an integer result, and writing the solution
  into it raised an `InexactError`.
- **A `FactorizedMass` of a complex matrix builds on Julia 1.14 and later.** It factorised
  `Symmetric(M)`, which SparseArrays refuses for a complex sparse matrix from 1.14, so every
  complex matrix raised an `ArgumentError`, with `kernel = :reject` as well as `:project`; 0.6.4
  has the defect. It now factorises `Hermitian(M)`. A complex matrix whose upper triangle is not
  real raises an `ArgumentError` on every Julia version, as it did on 1.12 and 1.13, rather than
  being solved as the Hermitian matrix its upper triangle defines. A real matrix, and a complex
  matrix of real content, build as before.

### Changed

- **`mass_operator` returns a `CyclicBandedMass` for a periodic B- or M-spline basis on a
  `GradedMesh`, a `RandomMesh` or a `GeneralMesh`,** in place of the sparse Cholesky
  `FactorizedMass`. The `MO` type parameter of a `SplineQuadrature` on such a basis changes with
  it, so code that names the operator type, in an annotation or a method signature, must accept
  `CyclicBandedMass`.
- **A `CyclicBandedMass` computes in `float(eltype(M))`.** A matrix of integers gives a
  `CyclicBandedMass{Float64}`, where it gave a `FactorizedMass{Int64}`. A complex matrix of real
  positive-definite content builds as it did through CHOLMOD: the construction checks the real
  parts of the pivots.
- **`FactorizedMass` remains the operator of a `PolarSplineQuadrature`**, whose mass matrix is
  not banded modulo `N`. Like `CyclicBandedMass`, it computes in `float(eltype(M))`: a matrix of
  integers gives a `FactorizedMass{Float64}`, where it gave a `FactorizedMass{Int64}`.

## [0.6.4] — 2026-12-13

### Bug Fixes

- **A periodic basis on a uniform mesh of huge width builds again.** The bound on the distance
  of the mass matrix from its circulant, which sets the cutoff for a zero eigenvalue, took the
  square root of a product of two sums of entries. On a mesh of 16 cells of degree 3, the
  product exceeded `floatmax(T)` from a width between `1e170` and `1e172` in `Float64`, and
  between `1e27` and `1e28` in `Float32`. The bound and the cutoff then became `Inf`, every
  eigenvalue counted as zero, and `SplineQuadrature` refused the basis with "the
  circulant mass matrix has a zero eigenvalue and is not invertible". The bound now takes the
  two square roots first, so it is finite whenever the sums are. The refusal of a singular
  matrix is unchanged. The defect appeared in 0.6.2; 0.6.1 and earlier build the basis.

## [0.6.3] — 2026-12-13

### Bug Fixes

- **`l2_projection` on a `PolarSplineQuadrature` projects complex data.** It allocated the
  coefficients in the quadrature's real element type and raised an `InexactError` on a complex
  function or sample. The coefficients now take the element type of the weighted sample, as on a
  `SplineQuadrature`, and equal the projection of the real part plus `im` times that of the
  imaginary part. `l2_projection!` keeps the element type of its target, so a real target with
  complex data still raises an `InexactError`.
- **A `PolarSplineBasis` of a type wider than `Float64`, such as `BigFloat`, keeps its own
  precision at the pole.** The angles of the pole triangle were computed from `2π` in `Float64`,
  so the basis was a partition of unity only to about `1e-16`. They are now computed from `π` in
  the basis's own type. In `Float32` and `Float64` the angles, and so the basis, are unchanged
  bit for bit.

## [0.6.2] — 2026-12-13

### Bug Fixes

- **A periodic basis on a uniform mesh assembles circulant matrices at any resolution.**
  `SplineQuadrature` of a `PeriodicBSplineBasis` or a periodic `MSplineBasis` on a
  `UniformMesh` gives every cell the width of the mesh and tabulates the basis functions once,
  on unit cells at the origin, where every knot is exact. Before, it evaluated them at the
  rounded nodes of each cell, and the rounded breakpoints made the cells differ in width by
  ``\varepsilon |x| / h`` of the mesh width. The assembly was then circulant only to about
  ``n \varepsilon``: in `Float32` on ``[0, 2\pi]`` at ``n = 4096`` and degree 2, an
  eigenvalue of the stiffness matrix was off by up to 1403 ``\varepsilon`` of the largest one;
  now every eigenvalue is within ``0.5 \log_2 n`` ``\varepsilon`` of its value in wider
  precision, for degrees 1 to 5 and ``n`` up to 16384 (4096 in `Float64`)
  (`scripts/circulant_eigenvalue_noise.jl`). This closes known issue
  K5: a `Float32` periodic basis on a narrow uniform mesh far from zero, such as
  `UniformMesh(28, -46.660625f0 .. -46.447563f0)`, builds. In the 1000-span sweep of K5,
  17 `Float32` meshes threw before and none throws now.
- **A `CirculantMass` treats an eigenvalue as zero below `2 log₂(2n) eps(T)` of the largest,
  not below `n eps(T)`, unless the matrix is further from circulant than that.** The bound sits
  at least four times above the rounding measured on the new assembly (4.29 to 5 times the
  `0.5 log₂ n` envelope, for ``n`` from 16384 down to 16). The constructor measures how far the
  matrix lies from the circulant of its first column, as a bound on the spectral norm of the
  difference, and the cutoff is never below it: an eigenvalue of the circulant under that
  bound can belong to a singular matrix. The package's own uniform assembly lies within 2
  ``\varepsilon`` of the largest eigenvalue, so the lower bound applies to it. A matrix that is
  circulant only to rounding keeps a higher cutoff. A periodic stiffness matrix assembled on a
  `GeneralMesh` with the breakpoints of a `UniformMesh` (degrees 1 to 3, ``n`` from 256 to
  4096) lies 69 ``\varepsilon`` to 5680 ``\varepsilon`` away, and its zero eigenvalue is at
  most 0.9 ``\varepsilon`` of the largest, under the rounding bound of 18 to 26
  ``\varepsilon`` as well. So `kernel = :reject` refuses it as having a zero eigenvalue by
  either bound, or in one case (`Float32`, degree 2, ``n = 4096``) as not circulant.
  `kernel = :project` deflates its constants for every `Float64` case and for `Float32` at
  ``n = 256``. In `Float32` it refuses degrees 1 to 3 at ``n = 1024`` and degrees 1 and 3 at
  ``n = 4096`` as "singular beyond the constants", though they are not:
  the smallest nonconstant eigenvalue (79 to 293 ``\varepsilon`` at ``n = 1024``) is under the
  defect bound (314 to 975 ``\varepsilon``), so it cannot be told from zero
  (`scripts/circulant_defect_margin.jl`). The defect bound decides where the rounding bound
  would accept a singular matrix: the degree-1 periodic stiffness matrix at
  ``n = 256`` on ``[0, 2\pi]``, with 100 ``\varepsilon`` of the largest eigenvalue added to
  `M[2, 1]` and subtracted from `M[2, 3]`, keeps its row sums at zero, so it is singular, but
  its first column gains that amount, so the zero eigenvalue is 100 ``\varepsilon`` and
  above the rounding bound of 18. Its defect is 141 ``\varepsilon``, and `kernel = :reject`
  refuses it; under the rounding bound alone `CirculantMass(M, n)` accepts it, in `Float64`
  and in `Float32`. A `CirculantMass` built from a first column is circulant by construction
  and keeps the lower bound. A `Float32` deflated stiffness matrix (`kernel = :project`) on
  ``[0, 2\pi]`` now builds at fine resolutions where its smallest nonzero eigenvalue is above
  that bound: degree 1 at ``n = 512``, degree 3 at ``n = 1024`` and degree 2 at ``n = 2048``,
  which were refused as "singular beyond the constants". Degree 1 at ``n = 16384``, where
  that eigenvalue is 0.3 ``\varepsilon`` of the largest, is still refused.
- **A `CirculantMass` solves an argument of another real floating-point element type.**
  `mass_solve!`, `ldiv!` and `\` passed a contiguous right-hand side or result straight to the
  FFT plans, which take only arrays of the operator's own element type, so a `Float32` vector
  on a `Float64` operator raised a `MethodError`. Such an argument now goes through the
  operator's real buffer, as a strided one does, and the solve allocates nothing. This closes
  known issue K7: `l2_projection!` into a `Float32` array on a `Float64` quadrature with a
  periodic axis on a `UniformMesh` now runs. The banded and factorised solves already took such
  arguments; arguments of the operator's own element type take the same path as before.
- **A `CirculantMass` refuses an argument of the wrong length.** `mass_solve!`, `ldiv!` and `\`
  compare `length(x)` and `length(y)` with the size of the operator first, and throw a
  `DimensionMismatch` that names the argument. In 0.6.1 a strided (non-contiguous) one-entry
  right-hand side was broadcast into the operator's real buffer, so `mass_solve!` returned the
  solution for a right-hand side with all entries equal instead of failing. A contiguous argument
  of the operator's own element type and the wrong length raised FFTW's `ArgumentError` before;
  a caller that catches that `ArgumentError` catches the `DimensionMismatch` instead. The check
  also covers an argument of another element type, which the entry above now accepts.

### Changed

- On a periodic basis on a `UniformMesh`, the quadrature nodes and weights and every matrix
  that `SplineQuadrature` assembles differ from those of 0.6.1 by rounding.
- Building a `SplineQuadrature` on a periodic uniform mesh is faster, because the basis is
  evaluated on one cell rather than on every cell: 1.60 ms → 0.33 ms at ``n = 256``, ``p = 3``;
  23.8 ms → 3.2 ms at ``n = 4096``, ``p = 3``; 202 ms → 7.2 ms at ``n = 4096``, ``p = 5``
  (`Float64`, BenchmarkTools minimum, Julia 1.13.5, one cold process each for the base commit
  1ee5642 and this change, load average about 5).
- Building a `SplineQuadrature` on every other basis — clamped, recombined, M-spline, or
  periodic on a non-uniform mesh — is faster too. The basis is tabulated with `evaluate_all!`,
  de Boor's scheme in ``O(p^2)`` per node, instead of `evaluate`, ``O(2^p)`` per function and
  node; a recombined basis is tabulated through its parent and its recombination matrix. At
  ``n = 4096``: clamped 13.2 → 3.9 ms (``p = 3``) and 108 → 9.6 ms (``p = 5``); Dirichlet
  14.7 → 5.1 ms and 111 → 11.9 ms; periodic graded 25.1 → 8.0 ms and 207 → 17.1 ms
  (`scripts/quadrature_construction_cost.jl`, `Float64`, BenchmarkTools minimum, Julia 1.13.5,
  one cold process each for the commit before this change, 941d0d9, and this change, load
  average about 5.5). The tabulated values, and every matrix assembled from them, differ from
  those of 0.6.1 by rounding.

## [0.6.1] — 2026-12-12

### New Features

- **`CyclicBandedLU`** factorises a matrix that is banded modulo ``n``, the pattern of every
  assembly on a periodic basis, by an LU without pivoting: a banded LU of the leading
  ``(n - k) \times (n - k)`` block and a dense ``k \times k`` Schur complement for the
  corners. The factorisation costs ``O(nk^2)`` and a solve ``O(nk)``, both in the element type
  of the matrix. `lu!(F, A)` refactorises in place, and `ldiv!` solves a vector or a matrix of
  right-hand sides in place; neither allocates. `F \ B` returns a dense solution for any
  right-hand side, sparse or wrapped included. It is meant for the complex matrices
  ``M + cV`` of a midpoint Padé or Crank–Nicolson substep: with ``M`` symmetric positive
  definite and ``V`` real symmetric, their leading blocks are nonsingular whenever
  ``\operatorname{Im} c \ne 0``. A zero or non-finite pivot, or an entry outside the cyclic
  band, throws.

  `scripts/cyclic_banded_lu_cost.jl` compares one refactorisation and one solve with eight
  right-hand sides against UMFPACK's `lu!` and `ldiv!` on a reused factorisation (cubic
  splines, uniform mesh; Julia 1.13.5, one BLAS thread, one cold run on a machine with a load
  average between 40 and 90, medians):

  | n | UMFPACK, ComplexF64 | `CyclicBandedLU`, ComplexF64 | `CyclicBandedLU`, ComplexF32 |
  |--:|:--|:--|:--|
  | 64 | 34–90 µs, 140 KB | 17 µs, 0 B | 17 µs, 0 B |
  | 256 | 122 µs, 417 KB | 70 µs, 0 B | 72 µs, 0 B |
  | 1024 | 488–508 µs, 1.5 MB | 293 µs, 0 B | 284 µs, 0 B |

  The UMFPACK ranges are its ComplexF64 solves of the Float32 and the Float64 matrices. The
  backward error is below `0.35 eps(T)` in both element types.

### Bug Fixes

- The two JET checks of `_build_projector_1d` in `test/quality/jet.jl` pass on Julia 1.14
  and later. They passed the element type as `Type{Float64}`. From Julia 1.14 on, a call
  with `Float64` specialises on `Core.TypeEgal{Float64}`, and `Type{Float64}` names a wider
  signature that no call compiles, on which inference loses the result of
  `gauss_legendre_nodes` and `gauss_legendre_weights`. The checks now pass
  `Core.Typeof(Float64)`, the signature of a real call on every version. The source does
  not change: a call with `Float64` is free of runtime dispatch on 1.12, 1.13 and 1.14.

## [0.6.0] — 2026-12-04

### Breaking Changes

**`AbstractBSplineBasis{T}` now subtypes `AbstractSplineBasis{T}` instead of
`CompactBasisFunctions.Basis{T}` (and `QuasiArrays.AbstractQuasiMatrix`).** Consequently,
`b isa Basis` and `b isa AbstractQuasiMatrix` are now `false` for all B-spline bases
(`BSplineBasis`, `PeriodicBSplineBasis`, `RecombinedBSplineBasis`, and `MSplineBasis`).

Callers dispatching on `::Basis` or `::AbstractQuasiMatrix` for `SimpleSplines` bases should
dispatch on `::AbstractBSplineBasis` (for one-dimensional B-spline bases) or
`::AbstractSplineBasis` (for any `SimpleSplines` spline basis, including `TensorProductBasis`
and `PolarSplineBasis`) instead. The `Basis` re-export from `CompactBasisFunctions`
(`export Basis`), `axes`, `size`, `length`, `ndims`, and the `b'`
(`Derivative(axes(b, 1)) * b`) derivative syntax on `AbstractBSplineBasis` are preserved.

### New Features

- Common `AbstractSplineBasis{T}` supertype above `AbstractBSplineBasis{T}`,
  `TensorProductBasis{T, D}`, and `PolarSplineBasis{T}`, with scalar broadcasting
  (`Base.broadcastable(b::AbstractSplineBasis) = Ref(b)`).
- `MSplineBasis{T, PT}` for Curry–Schoenberg unit-integral derivative B-splines of degree
  `q ≥ 0` on clamped and periodic meshes, with `quadrature_order(0) == 1`, `local_indices`,
  and `mass_operator` dispatch to `CirculantMass`, `FactorizedMass`, or `BandedMass`.
- Inter-basis 1D (`SplineQuadrature`) and multi-dimensional (`TensorProductQuadrature`)
  `mixed_matrix` and `weighted_matrix` for quadrature pairs sharing mesh, quadrature order,
  nodes, and weights, supporting real and complex weights.
- Two-dimensional compatible B-spline `DeRhamComplex` (`form = :curl` and rotated
  `form = :div`) for per-axis `Periodic()`, `Free()`, and `Dirichlet()` boundary conditions
  (including one-sided combinations), providing exact sparse incidence matrices (`Dx`, `Dy`,
  `G`, `C` with `C * G == 0`), shared-quadrature `TensorProductQuadrature` and
  `KroneckerMass` operators across all four spaces, and factored Greville projectors
  `project_0form`, `project_1form`, and `project_2form` that commute up to the accuracy of the
  histopolation quadrature (`nq_proj`) in both `Float64` and `Float32`.

## [0.5.0] — 2026-11-20

### Breaking Changes

**The mesh constructors refuse a mesh whose length overflows, or whose breakpoints they cannot
compute as finite and strictly increasing.** They throw an `ArgumentError` where 0.4.0 returned a
mesh with an infinite length, or with infinite or repeated breakpoints:

- A domain whose length `b - a` overflows, such as `-1e308 .. 1e308` (known issue K3), in all four
  constructors. In 0.4.0 every interior breakpoint of a `UniformMesh`, `GradedMesh` or
  `RandomMesh` on it was `Inf`, and `nodes` of a basis on the mesh clamped them to finite, wrong
  values. A `GeneralMesh` such as `GeneralMesh([-1e308, 0.0, 1e308])` kept finite breakpoints, but
  its `domainlength` was `Inf`, and a periodic basis on it evaluated to `NaN`.
- A `UniformMesh` whose closed form `a + (b - a) * (i - 1) / n` overflows although `b - a` is
  finite, such as `UniformMesh(4, -1e308 .. 0.7e308)`. In `Float16` this case already occurs on
  ordinary domains, such as `UniformMesh{Float16}(100, 0 .. 1000)`, whose breakpoints were `Inf`
  in 0.4.0 (known issue K11).
- A domain too narrow for `n` cells in the precision of a `UniformMesh`, `GradedMesh` or
  `RandomMesh`, such as
  `UniformMesh(8, 1.0 .. nextfloat(1.0, 3))` (known issue K4). In 0.4.0 some breakpoints rounded
  onto each other, which gave cells of zero width.

A caller that builds such a mesh gets the error at the constructor; no valid mesh changes.

### Changed

The CI Downgrade job resolves `Project.toml` and `test/Project.toml` together at their lower
bounds on Julia 1.12 and runs the tests there. Three test dependencies get a floor that works
on Julia 1.12:

- `StaticArrays` 1 → 1.5.17: every earlier release caps `julia` at 1.10.
- `JET` gets the compat entry `0.10, 0.11, 0.12, 0.13`. Without one, the merged resolve picks
  the oldest release that installs, and 0.10.0 is the first release for Julia 1.12.
- `Aqua` 0.8 → 0.8.14: 0.8.13 and earlier read the `mt` field of `Core.TypeName`, which Julia
  1.12 does not have, so the piracy test errors.

### Bug Fixes

A periodic basis gave `NaN` derivatives to a `ForwardDiff.Dual` argument at the left endpoint
`a` and at every point `a + kL` a whole number of periods from it, `b` included (known issue
K6). `evaluate`, `evaluate_all` and `Spline` evaluation reduced the argument as
`a + mod(x - a, L)`, and ForwardDiff's derivative of `mod` is `NaN` where `x - a` is a multiple
of `L`, so every basis function lost its derivative there; the values were right. The reduction
is now the identity on `[a, a + L)`, and elsewhere subtracts a whole number of periods in one
rounding, `fma(-L, fld(x - a, L), x)`, and then moves a result that rounds to just below `a` or
to `a + L` back onto `[a, a + L)`. Where `|x - a| / L` exceeds about `1 / eps`, the quotient
is itself rounded and one pass misses by whole periods, so the reduction first takes the
remainder of `x` by `L` exactly, by long division: it subtracts `L * 2^k` for decreasing `k`,
each subtraction exact by Sterbenz's lemma, with derivative one. Far from the domain the
reduced point is then the periodic image of `x`: with `a = 0` it equals `mod(x, L)` at any
distance (checked for `Float64` on `[0, 2π]` and `Float32` on `[0, 3]` up to `floatmax`).
Passes then bring the remainder onto `[a, a + L)`. The reduction has derivative one
everywhere. A point on a basis with `Rational` breakpoints is reduced by `mod`, exactly, as a
pass's product could overflow `Int` near `typemax`. Outside
`[a, a + L)` the reduced argument can differ from the old one by rounding, by at most
`4.6e-14` over `10^6` points with `|x|` up to about 630 on a domain of length `2π`, for each
of six values of `a`; within a few ulps of a seam the two can also land on opposite sides of
it, a whole period apart. The old reduction could return `a + L` there, and the `p`-th
derivatives of `evaluate` and `evaluate_all` then disagreed by the jump at the seam; the new
one stays in `[a, a + L)`, also where a shift by `L` rounds onto `a + L`, and the two agree.
`NaN` and `±Inf` still reduce to `NaN`. `evaluate_all!` on a 64-cell uniform basis, at
degrees 1 and 3, takes 28–32 % less time per point for points inside `[a, a + L)`, and
18–24 % more for points of which seven in eight lie outside it, in two rounds against the
base, commit `72a3e17`. `scripts/periodic_reduction.jl` measures both.

Just below `b`, `evaluate` on a periodic basis counted the first basis function beside the
last ones (known issue K2): it summed the images `x̃ - L`, `x̃` and `x̃ + L`, and `x̃ - L` can
round onto `a`. At degree 0 that gave a second value 1, so the functions summed to 2; at
degree `p` it added `Dᵖ φ₁(a)` to the `p`-th derivative. The image `x̃ - L` lies below every
support, and `evaluate` now sums `x̃` and `x̃ + L` only.

## [0.4.0] — 2026-11-02

### Breaking Changes

**An evaluation at an IEEE float point returns the precision of the point.** Where the basis and
the coefficients are IEEE floats (`Float16`, `Float32`, `Float64`) or complex numbers of them, and
the point is an IEEE float, the result takes the precision of the point. This changes the result
wherever the point is narrower than the promotion of the basis and the coefficients. A `Float64`
basis with `Float64` coefficients at a `Float32` point returns a `Float32`, where 0.3.5 returned a
`Float64`; so does a `Float32` basis with `Float64` coefficients at a `Float32` point; complex
`Float64` coefficients there return a `ComplexF32`, where 0.3.5 returned a `ComplexF64`; and
`evaluate_all` returns buffers of `Float32`. This holds for `evaluate`,
`evaluate_all` and `Spline` evaluation on a one-dimensional basis, `TensorProductBasis`,
`RecombinedBSplineBasis` and `PolarSplineBasis`, including the forms for one basis function and
the forms for a vector of points. A caller that needs the 0.3.5 result passes the point in the
precision of `promote_type(eltype(basis), eltype(û))`: for `Float64` coefficients, `Float64(x)`, or
`Float64.(x)` for a tuple or a vector of coordinates.
Every other type is kept by promotion of the types of the basis, the coefficients and the point,
as in 0.3.5: a `ForwardDiff.Dual` point or `Dual` coefficients return a `Dual`, so
`ForwardDiff.gradient` with respect to the coefficients works; a `BigFloat` basis or `BigFloat`
coefficients return a `BigFloat`; and an `Int` or a `Rational` point on a `Float64` basis returns
a `Float64`. A point of the precision of that promotion, or a wider one, returns the type of
0.3.5.

**`mass_solve!(y, op, x)` on a `KroneckerMass`, and so `ldiv!(y, op, x)`, raise a
`DimensionMismatch` for an `x` whose length is not that of `y`.** In 0.3.4 and 0.3.5 an `x`
shorter than `y` raised no error: the solve copied `x` into the start of `y` and solved the whole
of `y`, so it ran on whatever the rest of `y` held. An `x` longer than `y` raised a `BoundsError`.
A caller passes an `x` of `length(y)`; a caller that catches the `BoundsError` catches the
`DimensionMismatch` instead. `\` is not affected: it builds its output with `similar(x)`, and a
wrong-length `x` raises a `DimensionMismatch` there in 0.3.5 and in this release.

**The new caller-buffer forms refuse some buffers.** These forms are new in this release, so no
call of 0.3.5 changes. `evaluate!` raises an `ArgumentError` for a buffer that does not hold the
type of the point, or whose element type is not a floating-point type; an `Int` buffer is refused
even at an `Int` point, where the allocating form returns a `Float64`. A caller allocates the
buffer in the type of the point, `zeros(typeof(x), local_width(b))`, or in a wider floating-point
type. `mass_solve!(y, op, x, work)` and `contract!(L, q, F, work, d)` raise an `ArgumentError` for
a workspace whose element type is not that of `y` or `L`, or whose sizes do not fit the operator
or the quadrature: a caller builds the workspace with `mass_workspace(op, eltype(y))` or
`contract_workspace(q, eltype(L))`.

### New Features

The hot evaluation, solve and projection paths take buffers that the caller holds, and then
allocate nothing, except for the solve on a periodic axis with a non-uniform mesh
(`GradedMesh` or `RandomMesh`). The `FactorizedMass` of that axis allocates a CHOLMOD
temporary, because CHOLMOD has no in-place `ldiv!`. Measured in a cold process with `Float64`,
periodic × clamped, cubic, on 8 × 8 cells: 0 bytes on a `UniformMesh`, and 9328 bytes per
`mass_solve!(y, op, x, work)` and per `l2_projection!(û, q, F, work)` on a `GradedMesh` or a
`RandomMesh`.
`evaluate!(buf, b, û, x, d)` and `evaluate!(buf, s, x, d)` evaluate a spline on a
one-dimensional basis with a buffer of `local_width(b)` entries; `evaluate!(bufs, B, û, x, d)`
does it on a `TensorProductBasis` with one buffer per axis. `mass_workspace(op, T)` and
`mass_solve!(y, op, x, work)` solve with a `KroneckerMass`; `contract_workspace(q, T)`,
`contract!(L, q, F, work, d)` and `l2_projection!(û, q, F, work)` contract and project on a
`TensorProductQuadrature`. Each buffer and workspace belongs to one task. Tasks must not share a
mass operator or `TensorProductQuadrature`, because a `CirculantMass` factor writes scratch space
during each solve. The type of the result follows the rule of the first breaking change above,
for the buffer forms and for the allocating forms alike. `evaluate!` computes in the buffer's type
and returns it. The buffer must hold `typeof(x)` (`eltype(x)` for the tensor-product form), and it
must have a floating-point element type; the last breaking change above gives the refusals. So a
`Float64` basis with `Float64` coefficients at a `Float32` point works in a `Float32` buffer. It
returns a `Float32` and allocates 0 bytes, measured with `@allocated` after a warm call on a cubic
clamped basis. A `Float64` point into a `Float32` buffer raises, and so does a `ForwardDiff.Dual`
point into a `Float64` buffer. The allocating forms stay, and build their buffers and call these.
`evaluate_all!` forms each difference of a knot and the point in the promotion of their own types,
and converts only the difference to the buffer type. A `Float64` basis on
`UniformMesh(8, 1e8 .. (1e8 + 8))` at the `Float32` point `1e8` into a `Float32` buffer therefore
returns the value of the span. The knots `1e8` and `1e8 + 1` are the same `Float32`, so converting
them before the subtraction divides by zero and returns `NaN`.

Bytes per call, measured with `@allocated` after a warm call through a function barrier, in a
cold process on Julia 1.13.3, on `cb82e6f` and on this release. The one-dimensional basis is
clamped and cubic on 8 cells; the two-dimensional one is periodic × clamped, cubic, on 8 × 8
cells. Each pair is `Float64` / `Float32`.

| call | `cb82e6f` | the allocating form now | the caller-buffer form |
|:--|--:|--:|--:|
| `evaluate(b, û, x, d)` | 96 / 80 | 96 / 80 | 0 / 0 |
| `evaluate(B, û, x, d)` | 192 / 160 | 192 / 160 | 0 / 0 |
| `mass_solve!(y, op, x)` | 1232 / 1104 | 544 / 416 | 0 / 0 |
| `contract(q, F, d)` | 24064 / 13536 | 29584 / 14912 | 0 / 0 |
| `l2_projection!(û, q, F)` | 25296 / 14640 | 29344 / 14880 | 0 / 0 |

The solve along the axes of a `KroneckerMass` and the contraction along the axes of `contract`
are unrolled over the tuple of axes, so an operator or a quadrature whose axes have different
types no longer dispatches dynamically: that is the drop of the three-argument `mass_solve!` on
the periodic × clamped basis. The allocating `contract` and `l2_projection!` allocate more than
before, because each builds two buffers of the largest intermediate array, and `l2_projection!`
also the buffers of the mass solve. `mass_solve!` on a `KroneckerMass` checks the lengths of `y`
and `x` before it copies `x`, and raises a `DimensionMismatch` for a `y` or an `x` whose length
is not that of the operator. Where the element types of the arguments are equal, the results of
the allocating forms are bit-for-bit those of `cb82e6f`. The three-argument `l2_projection!`
contracts in `eltype(û)`, not in the promoted type of the quadrature and the sample, so where
these types differ and the call runs, its result can differ from that of `cb82e6f` by the
round-off of the narrower type. A `Float32` `û` does not run on a `Float64` quadrature with a
periodic axis on a `UniformMesh`, in `cb82e6f` and in this release: the `CirculantMass` factor
raises a `MethodError` in its `Float64` FFT plan (known issue K7). A periodic axis on a
`GradedMesh` runs.

`ForwardDiff` joins the test dependencies: the tests evaluate with `ForwardDiff.Dual` arguments
and buffers, which also allocate nothing.

## [0.3.5] — 2026-11-02

### Bug Fixes

`mass_operator` of a periodic basis on a `UniformMesh`, and `CirculantMass` itself, raised
`MethodError: … plan_rfft … is ambiguous` whenever FFTA 0.3.2 or later was loaded beside FFTW.
FFTA comes in with Makie, so every environment that plots with CairoMakie hit it. FFTA adds
`plan_rfft` and `plan_brfft` methods for any real or complex array that are neither more nor less
specific than FFTW's. `CirculantMass` now calls FFTW's `plan_rfft` method by `invoke`, and takes the
inverse plan from the forward one with `inv`, which FFTW implements for its own plans. The plans
have the same flags as before, and the solve gives the same values.

## [0.3.4] — 2026-10-31

### Bug Fixes

A clamped `BSplineBasis` on a `UniformMesh` or a `GradedMesh` could vanish at the right
endpoint `b`, with no error. `GradedMesh` computed its last breakpoint as `a + (b - a) * 1`, and
`UniformMesh` as `a + (b - a) * n / n`, which does not round back to `b` on some spans: on
`UniformMesh(11, 0.41192477391208715 .. 2.1570321732324698)` it is `2.1570321732324693`. The knot
vector then ended short of `b`, so every basis function was zero there, and a Newton solve that
evaluates the basis at `b` saw a singular matrix. Both meshes now set the end breakpoints to `a`
and `b` exactly; `RandomMesh` already did.

`nodes` of a clamped basis could round outside `[a, b]`: the Greville average of `p` equal end
knots need not round back to that knot. For `p ≥ 1`, the first and last node are now exactly
`a` and `b`, and every node lies in `[a, b]`.

Only values next to the ends change: the last breakpoint and the `p + 1` end knots of a uniform
or graded mesh, the nodes that average an end knot, and through them the basis on the last cell
and the matrices assembled from it, periodic ones included. Over 1000 random spans per mesh
family and element type, each breakpoint and node changes by at most 3 `eps(max(|a|, |b|))`.

## [0.3.3] — 2026-10-24

### Changed

CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`, and a test
job saves the Julia cache only when it succeeds.

- `Pkg.test()` no longer runs the doctests. `test/quality/doctests.jl` is now the group
  `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it.
  In CI the Doctests job stays their runner, so the test matrix no longer runs them a second
  time.

`test/basis.jl` moved to `test/integration/basis.jl`. The test convention keeps a test file at
the top level of `test/` only where it mirrors `src/<name>.jl`, and there is no
`src/basis.jl`: the file tests clamped and recombined bases across `src/bspline.jl`,
`src/recombined.jl`, `src/boundary.jl`, `src/mesh.jl`, `src/quadrature.jl`, `src/mass.jl`,
`src/spline.jl` and `src/tensorproduct.jl`.

- `[compat] CairoMakie` in the docs environment is `"0.15"`, narrowed from
  `"0.12, 0.13, 0.14, 0.15"`. Only 0.15 is tested, and CairoMakie 0.12 fails to precompile on
  Julia 1.13, so the wider range claimed support that does not hold. The package itself does not
  depend on CairoMakie; only its documentation build does.

- **Julia 1.12 is the floor** (`[compat] julia = "1.12"`, from 1.11). A patch release, because no
  API changes: a caller on Julia 1.11 can no longer install this version.
  Nothing in the package's code changes: it had no code that branched on the Julia version, and
  the repository records no reason for the new floor beyond the raised compat bound.

- **Three `[compat]` lower bounds rise to the lowest versions that resolve together.** `FFTW`
  from `"1"` to `"1.3.1"`, `ContinuumArrays` from `"0.18, 0.19, 0.20, 0.21"` to `"0.20.5, 0.21"`
  and `BandedMatrices` from `"1"` to `"1.7.6"`. The `Downgrade` job resolves every lower bound at
  once and named these three as unreachable at their old values. It failed the same way on `main`
  before the raise, so the bounds were already false.

## [0.3.2] — 2026-10-03

### Bug Fixes

`mass_solve!`, `ldiv!` and `l2_projection!` on a bounded basis returned wrong values, with no
error, when the result was a non-contiguous view such as `view(w, 1:2:2m)`. They also wrote
into the entries of the parent array that the view skips. The cause is the LAPACK banded
Cholesky solve behind `BandedMass`: it addresses its argument as contiguous memory, and the
BandedMatrices wrapper does not check the stride. A `CirculantMass` refused such a view, or a
strided right-hand side, with FFTW's "plan applied to wrong-strides array". Both operators now
stage a non-contiguous argument through a buffer they own. The solve is correct for any stride,
negative strides included, and stays allocation-free. A contiguous argument takes the same path
as before.

Because the buffer belongs to the operator, a `BandedMass` is no longer to be shared between
threads, as was already the case for a `CirculantMass`.

## [0.3.1] — 2026-10-02

### New Features

The test files mirror `src/`, with one `@safetestset` per file, each running in its own module.
`runtests.jl` uses `SafeTestsets` with a `GROUPS` mechanism (`["core","slow"]` by default, or
from `ARGS`). Test dependencies moved to `test/Project.toml`. A fixed seed per file replaces the
global seed; the shared mesh collection moved to `test/helpers/meshes.jl`. A new
`test/quality/doctests.jl` runs docstring doctests via `doctest(SimpleSplines; manual = false)`
in the slow group.

A new `test/quality/jet.jl` runs static optimisation analysis with `JET.report_opt` on the hot
paths that are tested for allocations, using the concrete argument types the tests pass. Dispatch
issues that allocation tests alone cannot identify are caught here. The analysis runs where JET is
available; on other Julia versions the test skips. JET is added to `test/Project.toml` with no
compat bound.

An unused binding goes out of `test/tensorproduct.jl`, as fatou 0.22.0 reports it; no source file
changes.

### Bug Fixes

The floors rise to Julia 1.11, GeometricBase 0.15.0, CompactBasisFunctions 0.4.2 and
QuadratureRules 0.2.2, because GeometricBase 0.15 declares its stubs public and requires Julia
1.11.

## [0.3.0] — 2026-09-20

### New Features

Polar spline spaces, `PolarSplineBasis(radial, angular)`, handle parameter rectangles whose left
radial edge is a pole — a single point of the physical domain reached from every angle, as on a
mapped disk.

A tensor product of a radial and an angular basis is discontinuous at the pole, because the
geometry map collapses the whole circle s = 0 to a single point and nothing constrains the
basis's θ-dependence there. `PolarSplineBasis` replaces the first two rows of the radial
basis (2·Nθ functions) with a "pole triangle" of three, spanning the constants and the two linear
functions of a pseudo-Cartesian chart at the pole. This makes the space C⁰ and C¹ at the pole by
construction. The basis has `nbasis = 3 + (Ns−2)·Nθ` functions. The construction follows Toshniwal,
Speleers, Hiemstra & Hughes, CMAME 316 (2017) 1005–1061.

A pole is not a boundary condition — it couples the two axes — so it is not reachable through
`BSplineBasis(mesh, p, bc)`, and the tensor-product layer's independent-per-axis promise is
untouched. The space is a partition of unity including across the pole rows and non-negative; the
pole-triangle vertex radius buys both. It contains 1, x̃ and ỹ (the chart's constants and
linears) exactly, to round-off.

Coefficients are a **vector**, not an array: the index set is not a product. `parent_coefficients(B, û)`
gives the parent tensor-product coefficient array. `evaluate_all(B, x, d)` returns `(idx, values)` —
the global indices of the nonzero block — rather than a first index, because the block is not
contiguous. `recombination_matrix` is extended to the new basis, so the polar space conjugates
the parent tensor product by a sparse matrix, exactly as `RecombinedBSplineBasis` does in one
dimension.

`PolarSplineQuadrature(B)` provides assembly operations: `basis_values`, `mass_matrix`,
`mass_operator`, `mixed_matrix`, `weighted_matrix`, `stiffness_matrix`, `basis_integrals`,
`l2_projection`. There is no `KroneckerMass` — the pole rows break the Kronecker structure — so
the mass matrix is a sparse Cholesky factorisation with only a 3×3 dense block rather than one
solve per axis, and tabulation is a single memoised N×Q matrix instead of per-axis tables.

Six new exports: `PolarSplineBasis`, `PolarSplineQuadrature`, `pole`, `pole_triangle`,
`pseudo_cartesian`, `parent_coefficients`.

**Measurements**, all reproducible by archived scripts in `scripts/`:

- **Continuity at the pole.** Over 32 angles: C⁰ spread is 3.3×10⁻¹⁶ for a random polar spline
  and 5.0×10⁻¹⁶ for the worst single basis function, against 2.3 for a tensor-product control.
  C¹: the relative residual of one gradient fitted over 32 angles is 4.4×10⁻¹⁶, against 1.0 for
  a control that imposes C⁰ alone. Dropping one of the three pole functions leaves a space still
  C¹ but missing ỹ: the relative L² projection error on the pole cells goes from 5.4×10⁻¹⁵ to
  6.0×10⁻².
- **Approximation order.** Cubic on both axes, L² projection of a smooth function over the disk
  from 8×16 to 64×128 cells: measured order 4.06 in the parameter measure and 4.06 in the disk
  measure, against the expected p+1 = 4. The per-radial-cell RMS residual in the two pole cells
  is smaller than the worst cell elsewhere by a factor of 250 at the finest level.
- **Partition of unity.** Σ_k Ψ_k − 1 at most 1.6×10⁻¹⁵ over 176 points including the pole;
  𝟙ᵀ𝕄𝟙 = 2π to 6.2×10⁻¹⁵ on the parameter square; with the Jacobian of the Grad–Shafranov
  case C2 map as weight, 𝟙ᵀ𝕄_J𝟙 = 114.776991 against the independent value 114.777, a
  relative error of 8.1×10⁻⁸.
- **What the pole costs.** At 64×128 cubic cells, N = 8323: the sparse triple product that
  assembles the mass matrix takes 41 ms and its Cholesky 16 ms, both paid once per space. One
  mass solve — the figure a Newton iteration pays — is 0.74 ms, against 0.136 ms for the
  `KroneckerMass` solve of the tensor-product space at the same mesh. So the pole costs a
  factor of 5.4 on the solve and stays under a millisecond; it is not where the time of a
  nonlinear flow goes.

Requirements the constructor enforces: the radial axis a clamped `BSplineBasis` of degree ≥ 2,
and the angular axis a `PeriodicBSplineBasis` with at least three functions. The radial axis
needs no count of its own — a clamped basis has `ncells + p` functions and both are already
bounded below, so at least one row always survives the pole triangle.

---

A polar spline space can now carry a boundary condition on its **rim**, the outer radial end.
`PolarSplineBasis` accepts a `RecombinedBSplineBasis` as its radial axis, provided that basis
is unconstrained at the pole end:

```julia
radial = RecombinedBSplineBasis(BSplineBasis(UniformMesh(8, 0 .. 1), 3), Free(), Dirichlet())
B = PolarSplineBasis(radial, PeriodicBSplineBasis(UniformMesh(16, 0 .. 2π), 3))
```

This is what a Dirichlet problem on a mapped disk needs, and without it such a problem could
only be posed on a space that still contains the constants. A homogeneous-Dirichlet rim removes
`Nθ` functions and, with them, the constant — so `Σ_k Ψ_k ≡ 1` no longer holds, which is the
point rather than a defect. The pole is not a boundary condition and still is not one; the rim
is, and it is imposed where every other boundary condition is, by recombining the radial axis.

**Nothing about the pole changes, and not merely to round-off.** The pole triangle is built
from the first two radial functions and their derivatives at `s = a`, and a right-recombined
basis's first two functions are the clamped parent's, byte for byte. So the two recombinations
compose with nothing to reconcile, and any rim condition — `Neumann`, `Robin` — works the same
way. Recombining the *pole* end is still rejected, and the error message now says which end it
means.

Two guards come with it. One was previously unreachable and is restored: a rim condition removes
a radial function, so `ncells = 1` at degree 2 leaves only the two rows the pole triangle
replaces. The other is new and is what makes "the first two radial functions are the clamped
parent's" true rather than merely usually true — a rim condition of order `m` recombines the
parent's last `m+1` functions, so a parent with fewer than `m+3` of them has its rim block reach
function two, and the C¹ constraint is then built on the wrong rows while C⁰ still holds.
Measured before the guard, on a `Natural` rim at 2 cells of degree 2: the C¹ gradient residual
at the pole was 0.635, against 3.6×10⁻¹⁶ for every valid basis. Only a condition of order ≥ 2 can
reach past the first guard, which is why `Dirichlet` and `Neumann` rims cannot hit it.

**Measurements**, in the same four scripts:

- **The pole is untouched.** At 12×24 cubic cells the C⁰ spread over 32 angles is 2.2×10⁻¹⁶ for
  a random spline and 5.0×10⁻¹⁶ for the worst basis function, and the C¹ gradient residual is
  2.9×10⁻¹⁶ — the free space's own figures. The two radial rows the triangle reads and the
  N₂′(a) it rests on differ by exactly zero.
- **The constant has left.** Its relative L² error is 8.9×10⁻² on the rim space against
  2.4×10⁻¹⁵ on the free one, and every basis function is exactly zero at `s = 1`.
- **The partition of unity fails only at the rim.** `|Σ_k Ψ_k − 1|` is 1.6×10⁻¹⁵ over the
  points with `s ≤ 1 − h` and 1.0 overall; at `s = 1` the sum is exactly zero. The pole
  triangle's own identity and its non-negativity are unchanged. `𝟙ᵀ𝕄𝟙` is 6.189686 against
  2π = 6.283185, short by the row the rim removes.
- **The approximation order is unchanged**, on a target the space can represent: cubic, L²
  projection of a smooth function vanishing on the disk's boundary, measured order 4.045 at
  64×128 against the expected 4, with the pole cells' error still an order below the worst cell
  elsewhere. The free space's error on the same target agrees to five digits, so the rim costs
  no approximation power.
- **It costs slightly less.** At 64×128, N = 8195 against 8323: assembly 39.5 ms, Cholesky
  15.0 ms, one mass solve 0.708 ms, against 41.6, 16.4 and 0.743 ms for the free space.

---

A circulant mass operator can be built from its **first column** instead of from a
materialised matrix: `mass_operator(c, b)` and `CirculantMass(c, n)`, with `c` the first
column. Closes issue #10.

A circulant matrix *is* its first column, and `CirculantMass` only ever read one column out of
what it was given. A caller that could describe its operator in `O(n)` still had to build
`O(n²)` entries for it to read `n` of them back, and the operator then kept the matrix for its
whole life. The case this comes from is a periodic B-spline Poisson solve: the constants lie
in the kernel of the periodic stiffness matrix, so the solver shifts it by the rank-one mean
projector before factorising, and `S + 𝟙𝟙ᵀ/n` is circulant like `S` — first column
`S[:, 1] .+ 1/n` — but structurally full.

The column is wrapped in a new internal `Circulant`, an `AbstractMatrix` holding that column
alone, with `getindex`, `size` and a `Matrix` that materialises on demand. `mass_matrix` of
such an operator returns the `Circulant`; nothing else about the operator changes, because
the solve never touched the stored matrix — it works from the transform of the column, which
is what the representation exists for.

The circulance check is skipped on a `Circulant`, since there is no entry that could disagree
with the column. That is what makes the path `O(n)` in construction as well as in storage:
the generic check probes all `n²` positions. It is skipped **only** for that type — a dense or
sparse matrix is verified exactly as before, and the suite checks that a graded-mesh matrix
and a clamped-basis matrix are both still refused.

**Measured**, periodic quintic on a uniform mesh, by `scripts/circulant_column_cost.jl`:

| `n` | operator, from the matrix | from the column | ratio | build, matrix | build, column |
|----:|--------------------------:|----------------:|------:|--------------:|--------------:|
| 64 | 34160 B | 1896 B | 18.0 | 12.2 µs | 6.4 µs |
| 128 | 133488 B | 3432 B | 38.9 | 22.1 µs | 6.8 µs |
| 256 | 528752 B | 6504 B | 81.3 | 76.4 µs | 16.5 µs |
| 512 | 2105712 B | 12648 B | 166.5 | 253.5 µs | 17.5 µs |

The storage ratio grows linearly in `n`, which is the `O(n²)` against `O(n)` the change is
for. Note that the construction saving is in **time**, not allocation: an allocation counter
reports the column path as the *more* allocating of the two (7248 B against 6096 B at
`n = 128`), because `Circulant` copies its column while the matrix path only reads a matrix
the caller had already built, and the check it skips is an allocation-free loop. The suite
therefore asserts storage; the script measures the time.

Only a `UniformMesh` is accepted. A first column describes the whole matrix only when the
matrix is circulant, so a periodic basis on a graded or random mesh raises rather than falling
through to `FactorizedMass`, which would read the vector as something it is not. `kernel =
:project` works through the column exactly as through the matrix.

Nothing changes for an existing caller: no signature and no return value is altered, and the
matrix forms of both `mass_operator` and `CirculantMass` behave as before. What this does
**not** do is make a `CirculantMass` built from a matrix stop storing it — dropping `M` there
would change what `mass_matrix` returns for existing callers, and that is a separate decision.

### Bug Fixes

`[compat]` pins `Aqua` to exactly `0.8.16`. This is a **compat-only change**; no package code
is touched and nothing a caller sees changes.

`Aqua v0.8.17`, released 2026-09-17, turns the `persistent_tasks` check red for this package
on every CI platform and Julia version. Its
[#394](https://github.com/JuliaTesting/Aqua.jl/pull/394) writes the precompile wrapper's
manifest from `Base.locate_package` instead of `Pkg.develop`, and the `manifest_entries` walk
it added iterates each project's `deps` **and `weakdeps`**, raising
`Unable to locate <name>, a dependency of <project>` when one cannot be located. A weak
dependency that is not installed is the normal case: here `ChainRulesCore` behind
`AbstractFFTs`, which this package reaches through FFTW. So the check fails on a healthy
environment.

`Aqua.test_all` adds no enclosing testset and stops at its first failing check, so the error
took the rest of `runtests.jl` with it — a suite that appears to have run had verified nothing
after `aqua_tests.jl`.

An exact bound rather than `0.8`, because `0.8.17` is the broken version and a range that
excludes it has no other spelling. Lift it to `0.8` when the walk skips weak dependencies it
cannot locate, and drop this pin with it.

**The pin above is lifted.** Aqua 0.8.18, released 2026-09-18, fixes exactly the case the pin
describes — its own release notes say `test_persistent_tasks` "no longer errors on a weak
dependency that is also listed in `[deps]` but not installed" — so `ChainRulesCore` behind
`AbstractFFTs` no longer stops the manifest walk. `[compat]` reads plain `Aqua = "0.8"` again.

### Documentation

The gallery gains a ninth problem, **Poisson on a disc**, placed after Poisson on a box:
`-Δu = f` on the unit disc with `u = 0` on the boundary, on a `PolarSplineBasis`. It is the
manual's first worked **mapped** assembly, which is the thing a reader who has just met the polar
space still does not know how to write.

Two points it exists to make. The polar `stiffness_matrix` is the gradient of the *parameter
square*, so it is not the operator this problem needs; the metric of the map goes into the weight,
and the disc's operator is two `weighted_matrix` calls with weights `s` and `1/s` — the area
element `s ds dθ` and the gradient `(∂_s, s⁻¹∂_θ)`. The `1/s` is not a singularity of the
integrand, because a pole function's θ-derivative vanishes like `s`. And the **outer** boundary
condition has to be imposed by hand: a recombined radial axis has no pole, so `Dirichlet()` is
not available on that axis, and the `Nθ` functions nonzero at `s = 1` are dropped from the index
set instead. That is the contrast with the two earlier Poisson problems, where the recombined
basis carries the condition and there is no such step.

The manufactured solution `u = (1 − r²)(1 + x₁)` has a nonzero value *and* a nonzero gradient at
the pole, so all three pole functions are exercised rather than only the constant.

Measured by the build, over `n = 4, 8, 16, 32` radial cells with `2n` angular cells:

- **Order.** p = 2: rates 3.06, 3.06, 2.99, down to an error of 3.2×10⁻⁶. p = 3: rates 4.15,
  4.04, 4.01, down to 5.0×10⁻⁸. p = 4: rates 5.23, 5.44, 4.74, down to 6.6×10⁻¹⁰. So `p+1`, the
  same as on the box — the pole costs the Kronecker structure, not the approximation order.
- **Single-valuedness.** The value at the pole read from 64 angles spans a few units in the last
  place, against the `O(1)` range a tensor-product spline gives at the same place.
- **The boundary condition.** The residual on the outer boundary is exactly zero, because the
  dropped functions are the only ones that could violate it.
- **Where the error is.** The new figure shows it banded in θ, one oscillation per angular cell,
  and *not* concentrated at the pole — the claim `scripts/polar_approximation_order.jl` measures
  for a projection, now seen on a solve.

---

The manual gains a **Polar Splines** usage page, `docs/src/usage/polar.md`, beside the theory
page of the same name. Every other object has one, and the polar space did not; the README
promises "a usage page per object".

It carries what the theory page deliberately does not: the constructor and its six guards,
the accessor table, and the three shapes that differ from the tensor-product layer a reader
arrives from. Coefficients are a **vector**, not an array, because the index set is not a
product. `evaluate_all` returns the indices of the nonzero block rather than its first index,
because near the pole the block is not contiguous — the three pole functions sit at the front
of the index set. And `quadrature_weights` is one number per grid point where the parent's is
a per-axis tuple.

It also states what has **no** polar method, and why each absence is a statement rather than a
gap: `size`, `nodes` and `LinearIndices`, because there is no per-axis shape;
`boundary` and `local_width`, because the pole is not a boundary condition and a pole
function is not local in θ; `Spline`, which holds an array; and
`polynomial_reproduction`. That last one needs care, so the page measures it rather than
describing it: the **radial** axis is the discriminator — `p` on a free space and `-1` with a
homogeneous-Dirichlet rim, which is the partition of unity the rim removed — while the
angular axis reports `0` on every polar space and says nothing about it. Neither number is a
statement about the disk, where the free space reproduces 1, x̃ and ỹ.

Every block that computes something is executed by the docs build — 32 of the 35. The other
three give a signature and are not run.

---

The README is corrected on three counts. It said no version was registered and sent the reader to
the repository URL; 0.1.0 and 0.2.0 are both in the General registry, so it now gives
`Pkg.add("SimpleSplines")`. Its overview named every part of the package except the polar spline
space, which is the largest thing this release adds. And its *Git hooks* section was a stage
behind the hook it describes — the **Unicode NFC** check blocks a commit, and the README did not
say so. That section is again verbatim the shared copy.

The two example blocks were run rather than read. The first still gives `2.08e-6`, to three
significant figures the number beside it, and both prose claims it makes still hold.

`scripts/weighted_matrix_allocation.jl` is new. It reproduces every figure of the
`weighted_matrix` allocation, and prints the result matrix's own size beside the allocation
totals; see issue #26 for what the re-measurement changed.

---

**`CHANGELOG.md` no longer carries an `## Open Issues` section.** A changelog records what
changed; an open question is not history, and a reader looking for known problems does not
think to scroll past every past release to find them. The two entries it held are now issues:

- **#25**, an ill-scaled `Robin` condition degrading silently. Still open, and it needs a
  decision rather than a commit: the cause-level fix is to pivot the recombination anchor,
  which changes which basis functions a `RecombinedBSplineBasis` produces.
- **#26**, `weighted_matrix` allocating a fresh matrix per call. Measured and deliberately not
  acted on — one call costs less than one mass solve, so it is not on the critical path.

#25 is the same text restructured, with a section naming what a decision turns on. **#26 is
rewritten**, which was the point: it had a wrong attribution with a correction stacked
underneath it, because the rule that an entry is never rewritten was being applied to text
that was never history. The issue says it once, correctly.

Open questions belong in the tracker from now on, or in a task file when they are a body of
work rather than a single decision.

The manual carried the **same wrong attribution**, and it is corrected. The `weighted_matrix`
warning on the *Assembly* usage page said the 260 kB per call was "most of it the freshly built
`SparseMatrixCSC` result rather than a temporary". The result is 15 kB of it; almost all the
rest is the `Φₐ D` intermediate and scratch inside the sparse-sparse product. The warning now
says that, and points at `scripts/weighted_matrix_allocation.jl` for the breakdown. This
sentence shipped in 0.1.0 and 0.2.0, so a reader of either manual has it wrong.

### Breaking Changes

**None.** Nothing a caller can reach changes behaviour, and nothing is removed or renamed. The
`src/` diff against 0.2.0 is 964 inserted lines and **no deleted line**: five new exports, a
new file, and new methods on existing generics. The two `[compat]` bounds that move are
*widened* — `CompactBasisFunctions = "0.3, 0.4"` and
`ContinuumArrays = "0.18, 0.19, 0.20, 0.21"` — so an environment that resolved against 0.2.0
resolves against this release too.

The minor bump reflects the size of the release rather than a break. Registrator labels any
`0.y.0` version BREAKING whatever it contains, which is why this section exists and says so
explicitly rather than being absent.

**What it costs a downstream package:** a `[compat] SimpleSplines = "0.2"` bound does not admit
this version. Widen it to `"0.2, 0.3"`; no other change is needed.

## [0.2.0] — 2026-09-14

### New Features

A `kernel` keyword on `mass_operator`, `CirculantMass` and `FactorizedMass` handles singular
assemblies on periodic bases. The three `MassOperator` representations carry not only the mass
matrix but also other assemblies from a `SplineQuadrature`, and a stiffness matrix on a periodic
basis is singular: the constants lie in its kernel because `-φ'' = ρ` says nothing about them.

`kernel = :reject` keeps the previous behaviour — a singular matrix raises an error.
`kernel = :project` states that the kernel is the constants and asks for the mean-free
solution. Both periodic representations implement it in the way their own structure allows, and
both verify the assertion rather than trusting it: `CirculantMass` checks that the constant
Fourier mode is the one that vanishes and that no other does, and `FactorizedMass` checks that
`M𝟙 ≈ 0`.

For a caller solving a periodic equation, this replaces the textbook rank-one shift
`S + 𝟙𝟙ᵀ/N`, which removes the singularity by making the matrix structurally full. At degree 4
on 1024 cells the shift takes a periodic stiffness matrix `S` from 9 216 stored entries
(155 816 B) to 1 048 576 (`S .+ inv(N)`, which stays a `SparseMatrixCSC` and so carries a row
index beside every entry: 16 785 576 B; as the dense `Matrix(S) .+ inv(N)` it is 8 388 656 B),
and construction from `O(N)` to `O(N²)`. The deflation leaves the matrix untouched. Measured
over 32 to 1024 cells: the deflated solve and the shifted one agree to 1e-15 relative, and the
mean of the result is zero to 1e-15.

A bounded basis raises rather than accepting `kernel = :project`; the banded representation
carries no deflation.

### Bug Fixes

The circulant invertibility check used an absolute tolerance, and so accepted a singular
matrix. The zero eigenvalue of a periodic stiffness matrix comes out of the transform at about
1e-14 rather than at zero, so `abs(λ) > eps(T)` passed it, the solve then divided by it, and
what came back was amplified noise rather than an error. The tolerance is now relative —
`N * eps(T)` times the largest eigenvalue, where `pinv` puts the same cutoff — so a matrix
singular in this sense raises.

Every tolerance in the mass operators is now relative and depends on the element type. Three
of them were absolute, and each accepted something it should have refused:

  - The constant-kernel check of `kernel = :project` could not fall below `sqrt(eps(T))`,
    which made it absolute for every matrix whose entries are smaller than that. An
    *invertible* mass matrix scaled below 1e-8 was accepted as having the constants in its
    kernel, and the solve then returned a vector with relative residual of order one rather
    than raising. The bound is now a decade above `N * eps(T)` times `‖M‖∞`, with no floor:
    the residual of a genuine singular assembly saturates half that scale in the worst case,
    and the smallest violation an invertible one produces sits 1e4 to 1e12 above it.
  - The circulance check used `atol = 1e-10`, which is below `Float32` rounding: **no
    `Float32` assembly was circulant at all**, so `CirculantMass` could not be built in that
    element type and every periodic uniform `Float32` quadrature raised. The tolerance is now
    `rtol`, relative to the largest entry of the first column and defaulting to
    `sqrt(eps(T))`.
  - `FactorizedMass` with `kernel = :project` took CHOLMOD's `issuccess` as proof that the
    minor is positive definite. CHOLMOD calls a positive *semi*definite factorisation a
    success, so a matrix whose kernel is one dimension larger than the constants was accepted,
    and the solve returned amplified noise — for a 4×4 example, entries of 8.5e15 at a
    residual of 2.0. The pivots of the factor are now read: the smallest must exceed
    `N * eps(T)` of the largest, where a genuine assembly holds the ratio above 0.19.

### Breaking Changes

`FactorizedMass` gained a fourth type parameter, which carries the kernel mode
(`{T, MT, FT, K}`). Code that spells the type out as `FactorizedMass{T, MT, FT}` in a signature
needs the extra parameter. The constructor is unchanged.

A `CirculantMass` solve multiplies by precomputed reciprocal eigenvalues instead of dividing by
the eigenvalues themselves. It moves `N ÷ 2 + 1` divisions out of every solve and into the
construction, and results can differ in the last ULP.

`CirculantMass`'s `atol` keyword is now `rtol`, and it is relative rather than absolute: the
tolerance is multiplied by the largest entry of the first column, and it defaults to
`sqrt(eps(T))` rather than to `1e-10`. A caller that passed `atol` needs the new name, and a
caller that passed a figure chosen against entries of a particular size needs a new figure.

## [0.1.0] — 2026-09-07

The first release with any implementation in it. Before this the package was a
`PkgTemplates` skeleton: a registered UUID, CI, docs scaffolding and a declared dependency
set, with `src/SimpleSplines.jl` a bare `module … end`.

### The manual

The documentation was one page ending in an `@autodocs` dump, and its opening two paragraphs
still described the package as periodic-only with "one basis" — which had not been true since
the boundary conditions and tensor products landed. It is now a manual of fourteen pages:

| | |
|:--|:--|
| **Tutorial** | one narrative from a bare `using` to a solved boundary-value problem |
| **Theory** | the Cox-de Boor recursion, the derivative recursion, support, smoothness and the three dimension counts; recombination and what it costs; the tensor-product space and its flattening convention |
| **Usage** | one page per object — meshes, bases, boundary conditions, assembly, tensor products, splines — with the exact constructors, the accessor tables, what is rejected, and the traps |
| **Gallery** | eight solved problems, each printing what it measured — a convergence rate where one is meaningful, otherwise the errors themselves |
| **Library** | every export, grouped by topic, with explicit `@docs` blocks rather than `@autodocs` |
| **References** | a bibliography, via `DocumenterCitations` |

Everything computational in it is an `@example` block, so the numbers, the rates and the
sixteen `CairoMakie` figures are produced by the build and a claim that stops being true stops
the build. Three of the gallery problems are new rather than lifted from the suite: Poisson in
one dimension with a `Dirichlet` basis and its variable-coefficient variant, which reports a
measured order of `p+1`; the Dirichlet eigenvalues against `(kπ)²`, which reports the relative
error per mode and per degree; and Poisson on a box through the separable Laplacian, which
reports the error at three refinements.

The library page is written out by hand instead of generated, for two reasons: `@autodocs`
rendered the internal `_bspline` alongside the public API, and an explicit list is what makes
a missing docstring visible. `checkdocs = :exports` is on.

**One documentation bug fixed.** The `@doc raw` block whose signatures read
`findcell(b, x)` / `findcell(m, x)` sat immediately above the internal `_findcell` and so
documented *that*: `?findcell` showed nothing, `@docs findcell` would have failed the build,
and `@autodocs` rendered the text under `SimpleSplines._findcell`. It is now attached to
`findcell` itself. The same class of mistake as a comment between a docstring and its
definition, and equally silent — nothing but a docs build notices.

**One complexity claim corrected.** Writing the cost table for the manual turned up a wrong
figure in the source: `evaluate`'s and `evaluate_all!`'s docstrings gave the single-function
path as `O(p²)`, but `_bspline` runs the recursion unmemoised — it splits into two subproblems
at every level — so one value costs `O(2^p)`. Measured over 20 000 evaluations on a 40-cell
mesh, `evaluate` takes 26 ns at `p = 3` and 15.5 µs at `p = 12`, against 21 ns and 104 ns for
the *whole block* through `evaluate_all`. Nothing about the implementation changed; the
choice to run the formula as written is deliberate, and the reason `evaluate_all!` exists.
What was wrong was the number, in the one place a reader would take it from.

Docstrings were added for the exports that had none: `quadratures`,
`PeriodicBSplineDerivative`, `nnodes`, `grid`, `basis` on a `SplineQuadrature`, and `basis`,
`mass_operator`, `mass_matrix` and `nnodes` on the tensor-product types. `Basis`, `..`,
`leftendpoint` and `rightendpoint` are re-exported unchanged and are documented by the packages
that own them, which the library page says.

**The README now says how to install the package and what using it looks like.** It had
neither: a reader landing on the repository got the feature summary and the git-hook
instructions for developing it, and had to follow the link to the manual to find the `Pkg.add`
line or a single line of code. It now carries the installation command, the `-u'' = f` solve
end to end with its measured error, the L² projection, and one sentence saying what the package
is *not* — no NURBS, no knot insertion, no fitting — since that is the question a visitor
arriving from a search for "Julia splines" is actually asking. The pointer to the manual now
enumerates the Usage pages and the gallery's eight problems, which it had left out.

### General boundary conditions and tensor products

The package was periodic-only: one basis, on `[0,L)`, on a torus. It now covers bounded
intervals with arbitrary homogeneous boundary conditions, and tensor products of any number
of such bases with independent degree, mesh, domain and boundary condition on each axis.

Nothing here was released before, so the reshaping below is not a breaking change to anything
outside the package. Within it, two things moved: `Mesh` now describes a partition of a closed
interval rather than a periodic one, and `breakpoints` accordingly returns `n+1` points instead
of `n`. `cellbounds` is gone — it was `breakpoints` plus the periodic image of the first point,
which is now what `breakpoints` itself returns.

#### The three bases

| basis | closure | dimension | reproduces |
|:--|:--|:--|:--|
| `BSplineBasis` | clamped — end knots repeated `p+1` times | `n + p` | polynomials of degree `≤ p` |
| `PeriodicBSplineBasis` | breakpoints continued periodically | `n` | constants |
| `RecombinedBSplineBasis` | clamped, plus one constraint per constrained end | `n + p − #constraints` | see below |

`BSplineBasis(mesh, p, bc)` returns whichever of the three the boundary condition calls for.
That is deliberate rather than an accident of naming: it lets one call site select any of them,
which is what a tensor product with a different condition on each axis needs.

#### Boundary conditions are types, not symbols

`Periodic`, `Free`, `Dirichlet`, `Neumann`, `Natural`, `Robin(α, β)` and the general local
`Constraint(c...)`. A single condition applies to both ends, a two-tuple gives left and right,
and lowercase symbols are accepted as sugar and normalised on construction.

Three reasons this is not a symbol:

- **`Robin` carries coefficients.** `:robin` has nowhere to put `α` and `β`.
- **The ends can differ.** `(Dirichlet(), Neumann())` is the natural spelling; `Periodic` is
  rejected in a pair, because it identifies the two ends rather than constraining one.
- **A typo fails at the call site.** In the code this replaces, an unrecognised symbol fell
  through an `else` branch to the unconstrained basis, so `:nothing` selected the clamped basis
  *by accident* and `:Perodic` would have done the same silently. `Free()` says it, and
  `BoundaryCondition(:perodic)` throws and names the accepted set.

Two names changed meaning and therefore throw rather than being accepted case-insensitively:
`:Natural` used to mean the *unconstrained* clamped basis, which is now `Free()`, while
`:natural` now means the actual natural condition `u'' = 0`. Silently handing back a different
function space than a caller's old code had is exactly the failure this API exists to prevent,
so the error spells the rename out.

Constraints are imposed by **recombination**: for a condition `L u(a) = 0` of order `m`, the
`m+1` functions that violate it are replaced by the `m` combinations
`ψ_t = φ_t − (Lφ_t(a) / Lφ_{m+1}(a)) φ_{m+1}` that `L` annihilates identically. Each
constrained end costs exactly one degree of freedom whatever the order of its condition, and
for `Dirichlet` the construction degenerates to dropping `φ_1` — the textbook elimination.
The mass matrix stays symmetric positive definite and banded, and every assembly is the
parent's conjugated by the sparse recombination matrix, `M̃ = Rᵀ M R`, which is why
`SplineQuadrature` needed no recombined special case.

Deliberately out of scope: **nonlocal** constraints. Imposing `u(a) = u(b)` other than through
`Periodic`, or an integral condition, needs the nullspace of a dense constraint matrix, which
destroys the banding every assembly here relies on.

#### `polynomial_reproduction`

Reports the largest `m` with every polynomial of degree `≤ m` in the span: `p` for a clamped
basis, `0` for a periodic one, and the minimum over the axes for a tensor product. For a
recombined basis it is one less than the order of the lowest derivative either condition
involves, minimised over the two ends — `-1` for `Dirichlet`, `0` for `Neumann`, `1` for
`Natural`, since a linear polynomial has vanishing second derivative everywhere.

This exists because the boundary condition is **not** a free choice in a conservative scheme.
A Galerkin or particle discretisation conserves `∫ π(v) f dv` for a polynomial `π` exactly when
`π` is in the span of the basis, so a scheme whose conservation of mass, momentum and energy
rests on `1, v, v²` needs the value to be at least `2` — which a periodic axis (`v` is not
periodic) and a Dirichlet condition (nothing survives, not even the constants) both fail.
Turning that from a property a reader has to know into a number a test can assert is the whole
point.

#### `evaluate_all` — local evaluation

`evaluate_all!(values, b, x, d)` gives the `local_width(b)` basis functions that do not vanish
at `x`, and the index of the first. Depositing `N_p` particles costs `O(N_p p²)` through it and
`O(N_p N)` through `evaluate` one index at a time, which is the difference between a loop over
the `p+1` functions overlapping a particle and a loop over the whole basis. It is
allocation-free, and the suite asserts that: the breakpoints are cached in the basis rather than
rebuilt from the mesh on every `findcell`, which was a 320-byte allocation per call in the
innermost loop of a deposition.

`evaluate_all` runs de Boor's triangular scheme and then lifts the block from degree `p−d` to
degree `p` by the derivative recursion. `_bspline` — the Cox-de Boor recursion written out as it
stands — remains the reference, and the suite checks the two against each other at every degree,
every derivative order, all four mesh families and every boundary condition, and separately that
nothing outside the reported block is nonzero.

#### `GeneralMesh`

A mesh from explicit breakpoints, for a subdivision none of the three families describes. The
case it exists for is a mesh that is uniform inside but carries one oversized cell at each end —
the device particle discretisations of kinetic equations use to keep a particle that strays
outside the resolved region inside the support of the basis.

#### Domains via `DomainSets`

`domain(mesh)` and `domain(basis)` return a `ClosedInterval`; `domain` of a tensor product
returns a `ProductDomain`, so `x ∈ domain(B)` answers for a vector. `DomainSets` re-exports the
`IntervalSets` `..` that `ContinuumArrays` already used, so `0 .. 1` is the same binding reached
through two re-exporters rather than two competing ones, and `..` is re-exported here so that
`using SimpleSplines` is enough to write a domain.

Mesh constructors take a domain as an interval, a tuple, or a single number `L` standing for
`[0,L]`. An integer domain is promoted: `UniformMesh(4, 0 .. 1)` would otherwise try to store
`0.25` in an `Int` and throw from inside `breakpoints`, a long way from the constructor that
chose the type. `Rational` and extended-precision types are left alone, being closed under the
division `breakpoints` performs.

#### `TensorProductBasis` and `TensorProductQuadrature`

`TensorProductBasis(b₁, …, b_D)`, or `b₁ ⊗ b₂`. Coefficients are a `D`-dimensional array of
size `size(B)`, which is the shape that makes the Kronecker structure of every operator visible
and lets `CartesianIndices` do the index arithmetic — one of the places a hand-rolled tensor
product reliably goes wrong, since the flattening convention has to agree between the
evaluation, the mass matrix and the projection.

The Kronecker structure is **used**, not merely noted:

- `KroneckerMass` never forms `M = M⁽ᴰ⁾ ⊗ … ⊗ M⁽¹⁾`. A solve applies each factor's inverse
  along its own axis, which is an identity and not an approximate splitting. Each factor keeps
  its own representation, so a periodic uniform axis still takes the Fourier path while a
  clamped one takes the Cholesky. At the 41-element cubic basis of a two-dimensional velocity
  space this avoids a 1681×1681 dense Cholesky; in three dimensions it avoids a 68921² one,
  which does not fit.
- `contract` assembles a load array as `D` successive sparse contractions with the
  one-dimensional tabulations, cycling each contracted axis to the back so that every step is
  one sparse matrix product. The integrand need not be separable — only the basis is, and that
  is enough. This is what `l2_projection` uses, and `quadrature_sample` exposes the grid for an
  integrand that is built from a spline already in hand rather than given as a function of
  position.
- There is no `D`-dimensional tabulation. Holding the per-axis ones is `O(Σ_d N_d n_d n_{q,d})`
  rather than the `O(N Π_d n_d n_{q,d})` a `D`-dimensional table would cost.

`mass_operator` now dispatches on the **basis** rather than the mesh. A uniform mesh is
necessary but not sufficient for circulance: it also needs the periodic closure, since a clamped
basis has `p` boundary functions at each end that are not translates of anything. Dispatching on
the mesh alone, as the periodic-only version did, would take the Fourier path for a clamped
basis.

One trap is recorded in the source alongside the FFTW planner one below, for the same reason.
`_apply_along!` copies each fibre into a contiguous buffer rather than passing a view: a view
into the middle index of a three-way reshape has a stride, and an FFTW plan encodes the strides
of the array it was planned for, not merely its alignment — so the `CirculantMass` plan rejects
such a fibre outright with "plan applied to wrong-strides array". Creating the plans `UNALIGNED`,
which is what lets them accept a *contiguous* column view, does not help.

#### Argument and dispatch holes closed after review

Five defects found by review rather than by the suite, all in exported API and none of them
visible to the 63 875 assertions that were passing at the time.

`mass_matrix` and `Matrix` of a `KroneckerMass` threw `MethodError` on a one-factor product.
The assembly splatted into `kron`, which has no one-argument method, so a `D = 1`
`TensorProductBasis` — explicitly legal, and constructed by the suite — could be solved with
but not assembled. Nothing else built a `TensorProductQuadrature` on one axis. The assembled
matrix is a copy at `D = 1` as well, where the fold is the identity and would otherwise hand
back the factor's own storage rather than the matrix formed on demand that is documented.

`derivative(s, k)` on a tensor-product `Spline` silently did the wrong thing whenever the
coefficients were wider than the basis. `Spline`'s element type is the promotion of the two,
so binding it to the basis type as well made the axis-selecting method unreachable for, say,
complex coefficients on a real basis: the fallback stored the bare integer `k` in the
derivative slot and the result raised `MethodError` when called. An out-of-range `k` now
throws instead of returning the zeroth derivative.

`RecombinedBSplineBasis` built a basis with **no functions at all** rather than refusing.
The existing guard enforced that the two end blocks stay disjoint, which is a weaker
requirement than the result spanning something: each constrained end costs one degree of
freedom, so `BSplineBasis(UniformMesh(1, 0 .. 1), 1, Dirichlet())` produced a basis of
dimension zero that answered the whole interface and reproduced nothing. Both conditions are
now checked, and the docstring states them separately.

`isequal` on a `Mesh` is now type-aware. `==` remains geometric — the domain and the
breakpoints, not the family that produced them — but the mesh *type* selects the assembly
path, an equally spaced `GeneralMesh` deliberately taking the general route where the
`UniformMesh` with identical breakpoints takes the circulant one. The two therefore no longer
collide as dictionary keys. `hash` stays geometric, which the `isequal ⟹ hash` contract
permits.

One smaller one: `size(::KroneckerMass, d)` answered for `d ≤ 0` where `Base` throws a
`BoundsError`, and now throws it too.

`weighted_matrix` is unchanged, but its element type is now stated and tested: the promotion of
the quadrature's with the sample's, so that a complex coefficient field gives a complex matrix.
It is the one assembly with a user-supplied weight, and therefore the one that cannot narrow to
`eltype(q)` the way `mixed_matrix` does — a narrowing that would `InexactError` on a complex
field and silently round a `Float64` one sampled against a `Float32` basis, which is what
`l2_projection!` takes its own care to avoid.

### Periodic B-spline finite elements

The package now provides one basis and one assembly table built on it.

`PeriodicBSplineBasis` is the B-spline basis of arbitrary degree on the torus, built from the
Cox-de Boor recursion written out as it stands rather than through a faster equivalent, so
that the assembly doubles as a check of the formulae. Derivatives of arbitrary order come
from the same recursion; the discrete brackets downstream need up to third order, and the
lazy `Derivative` products of `ContinuumArrays` do not compose that deep.

The dimension is `N = n`, the number of *cells* — not `n + p`. On a torus the `p` extra
functions of the bounded case are the ones the clamping introduces at the two ends, and the
periodic wrap identifies them in pairs. There are no boundary functions at all: every basis
function spans `p+1` cells and the basis is `C^{p-1}` across the seam as well as inside, so
integration by parts over the domain leaves no boundary terms.

Three mesh families are provided, and the difference between them is about testing rather
than about the discretisation:

| mesh | refining `n` gives | use it for |
|:--|:--|:--|
| `UniformMesh` | a uniform refinement | ordinary computation — but its assemblies are *circulant*, so it confirms some identities for the wrong reason |
| `GradedMesh` | a genuine mesh family | convergence rates |
| `RandomMesh` | an unrelated mesh | properties that must hold on *any* mesh |

The bases join the `Basis` hierarchy of `CompactBasisFunctions` and extend the accessor
generics of `GeometricBase` rather than redefining them, so that the packages of the
ecosystem share one function per accessor.

### `SplineQuadrature`

The assembly table: the basis and its derivatives tabulated at the global Gauß-Legendre
points, with the weights and the mass matrix. Every matrix of the form
`∫ f(x) Dᵃφ_k Dᵇφ_l dx` is then one weighted contraction, `Φₐ diag(f ⊙ w) Φᵦᵀ`, which is
what makes a variable coefficient cost no more than a constant one.

`quadrature_order(p) = ⌈3p/2⌉` by default, which integrates degree `3p-1` exactly — what the
consistency of a Galerkin discretisation of a quadratic nonlinearity needs. Two lower
thresholds are worth knowing and are documented: the mass matrix needs `nq ≥ p+1`, and the
antisymmetry of `derivative_matrix` needs `nq ≥ p` and fails outright below it on a
non-uniform mesh.

### `MassOperator`

Solves against the mass matrix go through a representation chosen by the **basis**:

- `CirculantMass` for a periodic basis on a `UniformMesh`, where the basis functions are
  translates of a single cardinal spline and the matrix is circulant, hence diagonalised by
  the discrete Fourier transform. A solve is two planned transforms and a pointwise division,
  and allocates nothing beyond its result.
- `BandedMass` for a bounded basis, clamped or recombined. There is no seam, so the overlaps
  are contiguous and the matrix is banded outright rather than banded modulo `N`. A banded
  Cholesky solves it in `O(Np)` and — unlike CHOLMOD, which has no in-place `ldiv!` — solves
  it with **no allocation at all**.
- `FactorizedMass` for a periodic basis on a graded or random mesh. There the matrix is banded
  modulo `N` but *not* circulant — the basis functions are no longer translates of one
  another — so there is nothing for a transform to diagonalise, and the wrap-around entries
  put it outside the banded representation too. A sparse Cholesky is what is left.

Dispatching on the basis rather than the mesh is what makes this correct: a uniform mesh is
necessary for circulance but not sufficient, since a clamped basis on one has `p` boundary
functions at each end that are not translates of anything.

The construction *verifies* circulance rather than assuming it. A matrix that is banded but
not circulant would still produce plausible numbers through the transform, and the failure
would surface much later as a wrong conservation law downstream. The check walks the stored
entries rather than probing all `N²` positions: within a column the row indices are distinct
and `r = mod1(i-j+1, N)` is a bijection, so comparing the count of above-tolerance hits with
the count in the first column covers the unstored positions as well. At `N = 512` that is
0.004 ms against 9.1 ms, and it is what keeps `SplineQuadrature` construction linear in `n`
on a periodic uniform mesh instead of growing as roughly `n^2.7`.

One trap is recorded in the source because it cost real time to find:
`plan_rfft(c; flags = FFTW.UNALIGNED)` *replaces* the planner flags rather than adding to
them, and FFTW's default rigor then measures — which overwrites the array being planned for.
That destroys the first column before its transform is taken, and the symptom is a mass
matrix that appears singular at some sizes and not others.
`FFTW.ESTIMATE | FFTW.UNALIGNED` is the correct spelling.

### Storage and cost

The basis tabulation is **sparse**. A basis function is supported on `p+1` cells, so only
`(p+1)·nq` of the `n·nq` entries in its row are structurally nonzero, and storing `Φ` densely
makes every contraction cost `O(N² n nq)` where it should cost `O(N p² nq)`. Measured from
[PoissonBrackets.jl](https://github.com/JuliaGNI/PoissonBrackets.jl) at `N = 384`, that alone
was the difference between 6.0 ms and 0.4 ms for assembling one Hessian.

The constant assemblies — `mass_matrix`, `stiffness_matrix`, `derivative_matrix` and any
`mixed_matrix` — are memoised on first use. They do not depend on the field, but a downstream
time integrator asks for them inside every Newton iteration of every step. `basis_integrals`
is one of these constants too, and is now assembled with the quadrature and returned by
reference rather than recomputed per call.

The paths a time integrator actually runs per step allocate nothing. Evaluation is
allocation-free at any degree and derivative order on any mesh; a `CirculantMass` and a
`BandedMass` solve are both allocation-free; and `l2_projection!` is allocation-free end to
end on every basis except the periodic non-uniform one, the `f ⊙ w` product going into a
buffer held by the quadrature and the load vector being formed with `mul!` straight into the
output. The buffer is taken only when the product lands in the quadrature's element type, so
a wider sample — a complex `f` — is still projected, through a product of its own, rather
than narrowed into it. Only the periodic non-uniform case keeps a CHOLMOD temporary, that
being the one representation with no in-place solve.

Evaluating a spline — `evaluate(b, û, x)`, and therefore a callable `Spline` — sums the local
block of `p+1` functions rather than the whole basis, which it did until this was measured:
at `N = 1027` a single evaluation cost 24 µs and scaled linearly with `N`. It is now flat in
`N`, 21.8 ns per point at every size from 64 to 4096 cells. Outside a bounded domain the
result is still zero, which the local path has to be told, `findcell` clamping to the nearest
cell where de Boor's recursion would otherwise extrapolate its polynomial. That guard sits in
`evaluate_all!` itself, so every caller of the local block inherits it — the one-dimensional
sum, the tensor-product one, and a hand-written particle deposition alike.

Evaluating at a *vector* of points shares one block buffer across the sweep, so
`evaluate(b, û, xs)` — and `s(xs)`, which routes to it — costs 13.6 ns and 8 bytes per point
against the 22.1 ns and 190 bytes of going through the scalar method once per point. The
scalar method still takes a buffer per call: the degree is a field here rather than a type
parameter, so the block length is a run-time value and cannot live on the stack. A
`Val`-sized `MVector` was measured and rejected — it halves the allocation and gives the
saving straight back in dispatch, `evaluate_all!` taking an `AbstractVector` into which the
buffer escapes either way.

That buffer is mutable state on a struct that reads as immutable, as the memoising `cache`
behind `mixed_matrix` already was, so the `SplineQuadrature` docstring now warns that one
quadrature must not be shared between threads.

### Dependencies

`BSplineKit` was dropped: the basis is implemented here, and its variable-coefficient
assemblies do not map onto that package's Galerkin interface. `FFTW` and `SparseArrays` were
added for the above, and `CompactBasisFunctions` for the shared `Basis` hierarchy.

`BandedMatrices` was added for `BandedMass`. It adds nothing to the dependency tree: it is
already a hard dependency of `ContinuumArrays`, so this only makes an existing transitive
dependency explicit.

### Repository and CI

The documentation build moved out of `CI.yml` into its own `Documenter.yml` workflow, so that
a docs failure and a test failure are separate signals and the docs job is not queued behind
the test matrix. The README gained a badge for it.

The workflows were brought up to current action versions — `actions/checkout@v7`,
`julia-actions/setup-julia@v3`, `julia-actions/cache@v3`, `codecov/codecov-action@v7` — and
the test matrix now names Julia versions by alias rather than by number:

- `min` resolves the lower bound of the `julia` compat entry, so the matrix tracks the
  declared support window instead of having to be edited alongside it;
- `lts` and `1` cover the long-term-support and current stable releases;
- `pre` and `nightly` run on Linux only and are `continue-on-error`, since an upcoming-release
  failure is information rather than a broken build.

`arch` is now `default` rather than `x64`, which is what tests Julia natively on the ARM64
macOS runners instead of under Rosetta.

`AUTHORS.md` was added and `LICENSE` renamed to `LICENSE.md`, whose copyright line now names
"The SimpleSplines Authors" and points at it.

The `pre-push` hook the README asks the reader to enable now exists in `.githooks/`. It runs
the test suite and refuses the push if it fails; `SIMPLESPLINES_SKIP_TESTS=1` overrides it.

### Fixed

Found in review of the branch, not by the suite, and each now has a regression test:

- **`evaluate_all!` extrapolated outside the domain, and so did every tensor-product
  evaluation.** The guard was on the one-dimensional sum rather than on the block it sums:
  `findcell` clamps to the nearest cell, so de Boor's scheme evaluated that cell's polynomial
  at a point outside it. On a degree-3 basis on `0 .. 1` the block at `x = -0.5` came out as
  `[125.0, -196.0, 82.67, -10.67]` instead of zero, and `evaluate(B, û, x)` on a tensor
  product reached `-418` where the answer is `0` — in exactly the straying-particle case the
  `evaluate` docstring names, and with the identity in its own doctest failing off-domain.
  The guard now sits in `evaluate_all!`, which is the routine that had the fault and the one
  every other path goes through. It costs nothing measurable: the out-of-domain call is
  allocation-free and, short-circuiting the recursion, faster than an interior one.
- **`polynomial_reproduction` understated what a recombined basis reproduces.** It reported
  `0` whenever both conditions admitted the constants and `-1` otherwise, which is right only
  for conditions on `u` and `u'`. A `Natural` basis (`u'' = 0`) reproduces the linears as well,
  and `Constraint(0, 0, 0, 1)` (`u''' = 0`) the quadratics, so both were reported one or two
  degrees low. Understating this is not the safe direction: the number is the predicate a
  conservative scheme tests, so `polynomial_reproduction(b) ≥ 2` refused a `u''' = 0` basis at
  `p = 3` that does preserve all three moments. The value is now derived rather than
  enumerated — one less than the order of the lowest derivative either condition involves,
  minimised over the ends — and the suite checks it against an L² projection at every degree
  for eight conditions, monomials up to the reported degree being exact and the next one not.
- **`nodes` on a recombined basis returned repeated points.** The abscissa of a recombined
  function is meant to be that of the parent function it carries with unit coefficient; the code
  took the one of largest magnitude instead, which for an end block is the anchor row every one
  of that block's columns shares. On `Natural()` at `p = 3`, `n = 8` that gave 7 distinct points
  out of 9 and on `Constraint(0, 0, 0, 1)` five, so a collocation matrix built on them was
  singular — rank 7 and 5 against 9 on the correct abscissae. `nodes` is
  `ContinuumArrays.grid`, so this reached anything that asked the basis for a grid. The rows are
  now recorded by the recombination that creates them rather than recovered afterwards by
  searching `R`, which also removes a tie that is not hypothetical: for `Neumann` the anchor
  coefficient is exactly `1.0`, the two end derivatives being `∓p/h`, so searching a column for
  the value `1` cannot tell the two rows apart.
- **`TensorProductQuadrature` left its basis field abstract.** `basis::TensorProductBasis{T, D}`
  does not fix the tuple of bases, so `size`, `contract` and `l2_projection` inferred `Any`
  through it; a caller differing only in that took 19 936 bytes and 9.67 µs against 12 912 bytes
  and 5.83 µs. It now carries the basis type as a parameter, as `SplineQuadrature` already did.
- **The scalar `evaluate` of a tensor product allocated, and lost inference**, through two
  independent faults in one loop: a weight accumulated from inside the index `ntuple` is
  boxed, and `size(B, k)` reads the tuple of bases with a loop variable, which dispatches
  dynamically once per term whenever the axes differ in basis type. On a clamped ⊗ periodic ⊗
  Dirichlet basis that was 72 832 bytes and 34× the runtime; it now allocates its `D` per-axis
  buffers and nothing else — 256 bytes — for any mix of bases. `evaluate_all!` on the same
  bases was already allocation-free, which is why the suite could not see it. The deposition
  loop the `evaluate_all!` docstring recommends had the same `size(B, k)` in it, and now
  hoists the extents as the implementation does.
- **`RecombinedBSplineBasis` accepted `Periodic` at an end.** It imposes no local condition, so
  it passed through the constructor as `Free` does and produced an identity recombination of
  the clamped basis — a basis that is not periodic, under a name saying it is. Only the
  exported type was reachable this way; `boundary_conditions` already rejected `Periodic` in a
  pair, and it is now rejected in the constructor too. The same docstring advertised a
  two-argument form that does not exist, and now names the real one.
- **`?SplineDerivative` printed `derivative`'s signature.** The type's docstring was headed
  with the function's, so the type had no description of its own and the two overlapped.
- **`_apply_along!` claimed the operator was usable from several threads at once.** Its
  buffers are local to the call, which is not the same thing: a `CirculantMass` holds a
  scratch vector that `mass_solve!` writes, so two threads applying one operator would
  collide inside it. The comment now says what the buffers do buy — `O(D)` of them per call
  rather than one pair per fibre — and nothing more.
- **`breakpoints` had no documented aliasing contract**, while returning the mesh's own array
  for `GradedMesh`, `RandomMesh` and `GeneralMesh` and a fresh one for `UniformMesh`. Writing
  to the result therefore corrupted the mesh on three families out of four, silently: the
  domain and cell count still agree, so nothing rejects it, but `hash` and `==` then report a
  different mesh. Returning a copy is not the fix — sharing the array is what keeps `findcell`
  off the allocator — so the contract is now stated on both `breakpoints` methods, and the
  uniform case is documented as an implementation detail rather than a licence.
- **`evaluate(b, û, X)` over a vector of points assumed `X` was 1-based.** It indexed its
  output with the keys of `X`, so a vector with offset axes raised a `BoundsError` instead of
  being evaluated. It counts its own output now.
- **`Constraint`'s inner constructor left a type parameter unbound.** `NTuple{N, T}` admits
  `N = 0`, where there is nothing in `()` from which to infer `T`; the empty tuple is its own
  method now, and the general one requires a coefficient. Behaviour is unchanged — both
  spellings threw the intended `ArgumentError` already, by the order of the checks rather than
  by construction — but the signature was one Aqua's `unbound_args` check reports, and the
  suite now runs Aqua.
- **`contract` consumed the array it was given.** The quadrature weights are applied in
  place, and the copy that was meant to protect the caller was `convert(Array{R}, F)` —
  the *identity* when `F` already has the working element type, which is exactly what
  `quadrature_sample` returns. The caller's sample came back scaled by the weights, so a
  second `l2_projection` of the same array gave a different answer. It now copies.
- **The per-axis loops of a tensor product were type-unstable**, and it cost 248×.
  `prod(dims[1:(k-1)])` slices a tuple to a length inference cannot know, so the reshape
  built from it inferred as `Any` and every element access in `contract` and in every
  `KroneckerMass` solve became a dynamic dispatch. Multiplying the extents out in a plain
  loop fixes it: `_scale_along!` on a 160×160 array went from 1862 µs and 2.9 MB to 14.8 µs
  and no allocation, `contract` from 5.3 MB to 0.33 MB per call.
- **`KroneckerMass` multiplication copied every fibre.** `_apply_along!` now hands `f!` two
  distinct buffers, so `mul!` needs no defensive copy of its own.
- **`local_width` was recomputed on every `evaluate_all!` of a recombined basis**, making the
  particle path `O(ncells)` per point rather than `O(p²)`. It is a constant of the basis and
  is now stored with `firstcol`/`lastcol`.
- **Building a `RecombinedBSplineBasis` was `O(n²)`**: the cell-to-column table scanned every
  nonzero of `R` once per cell. Each nonzero is now visited once and the cells it reaches are
  updated, which at `n = 1024` is 0.01 ms against 1.24 ms.
- **`GradedMesh` and `RandomMesh` rebuilt their breakpoints on every call**, `RandomMesh`
  re-running its `Xoshiro` stream each time — 19 kB per `findcell`. Both now hold the vector,
  as `GeneralMesh` always did. `meshwidth` no longer materialises a `diff`.
- A stale paragraph in the `SplineQuadrature` docstring described `Φ` as stored densely "so
  the contractions run as one BLAS call". It is a `SparseMatrixCSC`, and the comment beside
  the assembly argues correctly for the opposite.
- The `mass_operator(::SplineQuadrature)` docstring still offered the choice as `CirculantMass`
  on a uniform mesh and `FactorizedMass` otherwise, which adding `BandedMass` made wrong, and
  `MassOperator`'s said "Both answer `\`, `ldiv!` and `Matrix`" after the same change took its
  list to three.
- `StaticArrays` was a dependency no source file used: the module's `using` was its only
  occurrence in `src/`. It is a test dependency now rather than a package one.
- `QuadratureRules` compat was `"0.1"`, which could not co-resolve with
  `CompactBasisFunctions`; it is now `"0.2"`.
- `LinearAlgebra` compat was `"1.12.0"` alongside `julia = "1.10"`, which contradicted the
  1.10 row of the CI matrix; it is now `"1"`.
- `docs/Project.toml` pinned `CompactBasisFunctions` to an absolute path on a developer's
  machine through a `[sources]` entry. That path does not exist on a CI runner, so the
  documentation build could only ever have succeeded locally; the entry is removed and the
  dependency now resolves from the registry.
- `CompatHelper.yml` invoked `julia` without installing it. The runner images no longer ship
  a Julia, so the workflow failed before CompatHelper started; it now sets Julia up first.
