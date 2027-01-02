```@meta
CurrentModule = SimpleSplines
```

# [Refinement](@id usage-refinement)

A computation that refines its basis in stages starts each stage from the function that the last
one ended with. [`prolongation_matrix`](@ref) carries the coefficients of a spline to the refined
basis, and the function stays the same up to round-off. For the derivation see
[Refinement](@ref theory-refinement) in the theory of B-splines, and
[Refinement](@ref theory-polar-refinement) in the theory of polar splines.

```@example refine
using SimpleSplines
using LinearAlgebra
using SparseArrays
```

## In one variable

Take a spline on four cells and carry it to eight:

```@example refine
coarse = BSplineBasis(UniformMesh(4, 0 .. 1), 3)
fine = BSplineBasis(UniformMesh(8, 0 .. 1), 3)

û = l2_projection(SplineQuadrature(coarse), x -> sin(5x))
P = prolongation_matrix(fine, coarse)
v̂ = P * û

maximum(abs(evaluate(fine, v̂, x) - evaluate(coarse, û, x)) for x in range(0, 1; length = 101))
```

The order of the arguments is that of the size of the matrix, `(nbasis(fine), nbasis(coarse))`:

```@example refine
size(P) == (nbasis(fine), nbasis(coarse)), nnz(P)
```

The new breaks can be anywhere, as long as the old ones stay. Here one cell is divided, and the
coefficients away from it do not change:

```@example refine
y = breakpoints(coarse)
locally = BSplineBasis(GeneralMesh(sort([y; 0.1])), 3)
Matrix(prolongation_matrix(locally, coarse))
```

Each row holds the weights of a mean: no entry is negative, and a row sums to one.

```@example refine
minimum(nonzeros(P)), extrema(sum(P; dims = 2))
```

A [`PeriodicBSplineBasis`](@ref) works in the same way.

```@example refine
size(prolongation_matrix(PeriodicBSplineBasis(12, 3), PeriodicBSplineBasis(6, 3)))
```

### A higher degree

The degree can rise only from a basis with **one cell**, which holds plain polynomials. The mesh
can be refined in the same step:

```@example refine
parabola = BSplineBasis(UniformMesh(1, 0 .. 1), 2)
quartic = BSplineBasis(UniformMesh(3, 0 .. 1), 4)
ŵ = [1.0, -1.0, 2.0]
evaluate(quartic, prolongation_matrix(quartic, parabola) * ŵ, 0.3), evaluate(parabola, ŵ, 0.3)
```

## Restriction of a gradient

If ``F`` is a function of the fine coefficients, then ``\hat{u} \mapsto F(P \hat{u})`` is the same
function on the coarse space, and its gradient is ``P^{\mathsf T} \nabla F``. This is why the
function returns a matrix. For a quadratic form, ``P^{\mathsf T} A P`` is the matrix on the coarse
space; for the mass matrix it is the one that the coarse basis assembles itself:

```@example refine
M(b) = mass_matrix(SplineQuadrature(b))
maximum(abs, P' * M(fine) * P - M(coarse))
```

## On a product basis

A [`TensorProductBasis`](@ref) is refined axis by axis, each with its own mesh. The matrix
multiplies `vec` of the coefficient array, so the result is reshaped to `size(fine)`:

```@example refine
product(n, m) = BSplineBasis(UniformMesh(n, 0 .. 1), 2) ⊗ PeriodicBSplineBasis(UniformMesh(m, 2π), 3)
B, C = product(6, 10), product(3, 5)
Û = l2_projection(TensorProductQuadrature(C), x -> x[1]^3 * cos(x[2]))
V̂ = reshape(prolongation_matrix(B, C) * vec(Û), size(B))
evaluate(B, V̂, (0.4, 1.3)) ≈ evaluate(C, Û, (0.4, 1.3))
```

## [On a polar basis](@id usage-refinement-polar)

A [`PolarSplineBasis`](@ref) has two angular splines ``C`` and ``S`` that define its chart at the
pole. By default they come from the Greville points of the angular basis, so **a finer angular mesh
has other ones**, and its polar space does not contain the coarse one. Build the fine basis with
the coarse one as the second argument, and it keeps them:

```@example refine
disk(n, m) = BSplineBasis(UniformMesh(n, 0 .. 1), 3) ⊗ PeriodicBSplineBasis(UniformMesh(m, 2π), 3)

c = PolarSplineBasis(disk(4, 8))
f = PolarSplineBasis(disk(8, 16), c)

p̂ = l2_projection(PolarSplineQuadrature(c), x -> exp(-x[1]^2) + x[1] * cos(x[2]))
q̂ = prolongation_matrix(f, c) * p̂

maximum(abs(evaluate(f, q̂, (s, θ)) - evaluate(c, p̂, (s, θ)))
        for s in range(0, 1; length = 21), θ in range(0, 2π; length = 21))
```

The chart is then the one of the coarse basis:

```@example refine
pseudo_cartesian(f, (0.5, 0.7)) .≈ pseudo_cartesian(c, (0.5, 0.7))
```

Without the second argument the pair is refused, and the message names the remedy:

```@example refine
try
    prolongation_matrix(PolarSplineBasis(disk(8, 16)), c)
catch err
    println(err.msg)
end
```

A refinement of the radius alone needs no second argument where the coarse basis was built without
one, because the angular basis and its Greville points stay the same. For several stages, pass the
basis of the last stage each time.

**What it costs.** ``C`` and ``S`` keep the accuracy of the first angular mesh: the unit circle of
the chart does not come closer to a circle under refinement. The chart is part of the space, not an
error of it. The space is ``\mathcal{C}^1`` at the pole in that chart, which for an angular degree of
at least two is itself a ``\mathcal{C}^1`` curve around the pole.

## What is refused

A pair whose coarse space is not in the fine one has no prolongation, and the function raises an
`ArgumentError`. Each message names the condition that fails:

```@example refine
clamped(y, p) = BSplineBasis(GeneralMesh(y), p)
for (fine, coarse) in (
    (clamped([0, 0.3, 0.6, 1], 2), clamped([0, 0.5, 1], 2)),       # the break 0.5 is missing
    (clamped([0, 0.5, 1], 3), clamped([0, 0.5, 1], 2)),            # a knot inside
    (clamped([0, 0.5, 2], 2), clamped([0, 0.5, 1], 2)),            # another interval
    (PeriodicBSplineBasis(6, 2), clamped([0, 2π], 2)))             # another kind
    try
        prolongation_matrix(fine, coarse)
    catch err
        println(err.msg, "\n")
    end
end
```

| refused | what to do |
|:--|:--|
| a higher degree with more than one coarse cell | keep the degree; the splines of a higher degree are smoother at each break |
| a periodic basis in a clamped one | keep the kind of the basis; the pair is refused even where the space is nested |
| a [`RecombinedBSplineBasis`](@ref), also as the radial axis of a polar basis | use the unconstrained basis and impose the condition on the coefficients |
| an [`MSplineBasis`](@ref) | use the B-spline basis of the same degree |
| integer breaks, as in `GeneralMesh{Int}`, also on one axis of a product or of a polar basis | use a mesh with floating-point or rational breaks |

[`l2_projection`](@ref) exists for every pair, but it gives another function where the spaces are
not nested, and it gives no message.

## The tolerance for a break

Two meshes can compute one break with different rounding:

```@example refine
c₁, f₁ = breakpoints(UniformMesh(6, 2π)), breakpoints(UniformMesh(18, 2π))
maximum(abs, f₁[1:3:end] - c₁) / eps()
```

A coarse break therefore counts as a break of the fine mesh within ``4\varepsilon \max(|a|, |b|)``
on the interval ``[a,b]`` of the fine mesh. The functions differ by the same small shift of the
break, which is round-off as long as the cells are wide against it. Where many cells are as narrow
as ``h``, the slope of a spline grows as ``1/h``, and the difference with it. Here a break moves by
``3.5\varepsilon``, in `Float32`, between cells of width ``h``:

```@example refine
function shifted(h)
    y = Float32[0; 0.5 .+ h .* (-4:4); 1]
    x = copy(y)
    x[6] += 3.5f0 * eps(Float32)
    a, b = BSplineBasis(GeneralMesh(y), 3), BSplineBasis(GeneralMesh(x), 3)
    û = [(-1.0f0)^j for j in 1:nbasis(a)]
    v̂ = prolongation_matrix(b, a) * û
    ts = Float32.(range(0.5 - 4h, 0.5 + 4h; length = 401))
    maximum(abs(evaluate(b, v̂, t) - evaluate(a, û, t)) for t in ts) / eps(Float32)
end
[(h, shifted(h)) for h in (1e-1, 1e-2, 1e-3)]
```

For degree 0 the two functions differ between the two breaks by the jump. Where this matters, build
the fine mesh from the breaks of the coarse one with [`GeneralMesh`](@ref), and the common breaks
are equal in every bit.
