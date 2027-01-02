```@meta
CurrentModule = SimpleSplines
```

# [Polar Splines](@id theory-polar)

A disk is not a box, and the natural way to mesh one — the parameter square
``(s,\theta) \in [0,1] \times [0,2\pi)``, periodic in ``\theta`` — is not a
[tensor product](@ref theory-tensorproduct) of two spline spaces. The obstruction is
geometric rather than numerical, and no refinement removes it.

```@example polar
using SimpleSplines
using CairoMakie
using LinearAlgebra
CairoMakie.activate!(type = "png")     # hide
nothing                                # hide
```

## The pole collapses a circle to a point

The map that carries the parameter square onto the disk sends the **whole** circle ``s = 0``
to one point. A function on the square is therefore single-valued at that point only if its
``\theta``-dependence there is constant — and a tensor-product basis imposes no such
constraint. A spline in it takes an ``O(1)`` range of values over a set the geometry has
collapsed to a single place, so the discrete function is not even ``C^0`` on the disk:

```@example polar
radial = BSplineBasis(UniformMesh(12, 0 .. 1), 3)
angular = PeriodicBSplineBasis(UniformMesh(24, 0 .. 2π), 3)

using Random                          # hide
Random.seed!(20260917)                # hide
angles = range(0, 2π; length = 33)[1:32]

P = radial ⊗ angular
û = randn(size(P)...)
vals = [evaluate(P, û, (0.0, θ)) for θ in angles]
extrema(vals)
```

This is a stronger obstruction than the loss of ``C^1`` one might expect from a polar
coordinate singularity, and it cannot be met by an ``\varepsilon`` floor on ``s``, a puncture
at the origin or a modified basis near the pole. Each of those produces a discretisation whose
answers are about the regularisation.

## The polar space

[`PolarSplineBasis`](@ref) replaces the **first two rows** of the radial basis —
``2 N_\theta`` tensor-product functions — by **three**. That the number is three, and not two
or four, is the count of the bivariate polynomials of total degree at most one: a constant and
two linear functions. Those are exactly what a ``C^1`` function has at a point.

```@example polar
B = PolarSplineBasis(radial, angular)
nbasis(B), nbasis(parent(B)), nbasis(parent(B)) - nbasis(B)
```

Write a tensor-product spline as ``u = \sum_{ij} \hat{u}_{ij} N_i(s) M_j(\theta)``. A clamped
radial basis of degree ``p \ge 2`` has ``N_1(a) = 1``, ``N_i(a) = 0`` for ``i > 1``, and a
nonzero derivative at ``a`` only for ``N_1`` and ``N_2``, with ``N_1'(a) = -N_2'(a)``. So the
value and the radial derivative at the pole read

```math
u(a,\theta) = \sum_j \hat{u}_{1j} M_j(\theta) ,
\qquad
\partial_s u(a,\theta) = N_2'(a) \sum_j (\hat{u}_{2j} - \hat{u}_{1j}) \, M_j(\theta) ,
```

and no other coefficient of the basis can affect either. Imposing

```math
\hat{u}_{1j} = c ,
\qquad
\hat{u}_{2j} = c + \frac{\alpha \cos\theta_j + \beta \sin\theta_j}{N_2'(a)}
```

with ``\theta_j`` the Greville abscissae of the angular basis makes the value a constant and
the radial derivative

```math
\partial_s u(a,\theta) = \alpha \, C(\theta) + \beta \, S(\theta) ,
\qquad
C = \sum_j \cos\theta_j \, M_j , \quad S = \sum_j \sin\theta_j \, M_j .
```

The constrained set is three-dimensional, parametrised by ``(c,\alpha,\beta)``.

## The chart the smoothness is measured in

``C`` and ``S`` are splines, not the trigonometric functions: ``\cos\theta`` is not in the
angular spline space, and no choice of coefficients puts it there. The chart in which the
space is ``C^1`` is therefore built from them,

```math
\tilde{x} = (s-a) \, C(\theta) , \qquad \tilde{y} = (s-a) \, S(\theta) ,
```

which is what [`pseudo_cartesian`](@ref) returns. In it the radial derivative above is exactly
the linear function ``\alpha \tilde{x} + \beta \tilde{y}``, so the ``C^1`` property is exact
rather than approximate. On a free space — the one built below — the space also contains
``1``, ``\tilde{x}`` and ``\tilde{y}`` to round-off; a homogeneous-Dirichlet rim removes them
along with the constant, and [`polynomial_reproduction`](@ref) says which regime a basis is in:

```@example polar
Ns, Nθ = nbasis(radial), nbasis(angular)
θnodes, greville, V = nodes(angular), nodes(radial), pole_triangle(B)

function chart(α, β)
    û = zeros(nbasis(B))
    for k in 1:3
        û[k] = α * V[k, 1] + β * V[k, 2]
    end
    for i in 3:Ns, j in 1:Nθ
        û[3 + (i - 2) + (j - 1) * (Ns - 2)] =
            greville[i] * (α * cos(θnodes[j]) + β * sin(θnodes[j]))
    end
    û
end

pts = [(s, θ) for s in range(0, 1; length = 11), θ in angles]
maximum(x -> abs(evaluate(B, chart(0.0, 1.0), x) - pseudo_cartesian(B, x)[2]), pts)
```

A geometry map that is itself represented in this space — the isogeometric case — carries the
smoothness to the physical domain, because the physical coordinates near the pole are then an
invertible linear image of ``(\tilde{x}, \tilde{y})``.

## The pole triangle

Any basis of the three-dimensional constrained set would do for the span. The one used is the
set of **barycentric coordinates of an equilateral triangle** in the ``(\tilde{x},\tilde{y})``
plane, with vertices at radius ``2/N_2'(a)``:

```@example polar
pole_triangle(B)
```

The radius is not free. Written out, the coefficients of ``\Psi_k`` on the first two rows are
``\lambda^{(1)}_{kj} = 1/3`` and
``\lambda^{(2)}_{kj} = \tfrac{1}{3}(1 + \cos(\psi_k - \theta_j))``, and that radius is the
smallest for which the second is non-negative. The three vertices sum to zero, so
``\sum_k \Psi_k`` is the sum the two rows had before, and the whole basis is still a partition
of unity:

```@example polar
maximum(x -> abs(sum(evaluate(B, k, x) for k in 1:nbasis(B)) - 1), pts)
```

Each ``\Psi_k`` therefore takes the value ``1/3`` at the pole, and the three of them together
place the value and the tangent plane of a surface at the pole on the triangle of their own
control points — the geometric statement of the construction
[ToshniwalSpeleersHiemstraHughes:2017](@cite), which is what
[Zoni:2019:SingularMappedDiskLikeDomains](@cite) builds its elliptic solver on.

```@example polar
ss = range(0, 0.35; length = 90)
θθ = range(0, 2π; length = 181)
xs = [(s * cos(θ)) for s in ss, θ in θθ]
ys = [(s * sin(θ)) for s in ss, θ in θθ]
Z = [evaluate(B, 1, (s, θ)) for s in ss, θ in θθ]

fig = Figure(size = (760, 330))
ax1 = Axis3(fig[1, 1]; xlabel = "x", ylabel = "y", zlabel = "Ψ₁",
    title = "the first pole function, on the disk")
surface!(ax1, xs, ys, Z)
ax2 = Axis(fig[1, 2]; xlabel = "θ", ylabel = "Ψ(0,θ)",
    title = "the three, at the pole")
for k in 1:3
    lines!(ax2, angles, [evaluate(B, k, (0.0, θ)) for θ in angles]; label = "Ψ$(k)")
end
ylims!(ax2, 0, 0.7)
axislegend(ax2; position = :rt)
fig
```

## [Refinement](@id theory-polar-refinement)

Let the two axes be refined, with the prolongation matrices ``P_s`` and ``P_\theta`` of
[the one-dimensional bases](@ref theory-refinement). Write ``a_j`` and ``b_j`` for the coefficients
of ``C`` and ``S``, which are ``\cos\theta_j`` and ``\sin\theta_j`` above, and a tilde for the fine
space. The derivation below proves the proposition `prop:polar-nested` of the note that the
one-dimensional section cites.

**When the spaces are nested.** For the splines ``u`` of a polar space, ``u(a,\theta)`` is constant
and ``\partial_s u(a,\theta)`` runs through the span of ``C`` and ``S``, and these two conditions
define the space inside its parent. So the coarse polar space is in the fine one if and only if
``C`` and ``S`` are in the span of ``\tilde{C}`` and ``\tilde{S}``.

* A refinement in ``s`` alone keeps the angular basis and its Greville abscissae, so it is nested.
* A refinement in ``\theta`` with the Greville abscissae of the fine basis is in general **not**
  nested. On equal cells of width ``\delta = 2\pi/N_\theta``, the Fourier coefficient of
  ``C + \mathrm{i} S = \sum_j \mathrm{e}^{\mathrm{i}\theta_j} M_j`` at the frequency ``k`` has the
  factor ``\sum_j \mathrm{e}^{\mathrm{i} j \delta (1-k)}``, which is ``N_\theta`` for
  ``k \equiv 1`` modulo ``N_\theta`` and zero otherwise, and a factor from ``M_j`` that vanishes only at
  nonzero multiples of ``N_\theta``. So the frequency ``1 + N_\theta`` is present. On ``2N_\theta``
  cells the complex span of ``\tilde{C}`` and ``\tilde{S}`` has only the frequencies
  ``\pm 1`` modulo ``2N_\theta``, and ``1 + N_\theta`` is not one of them for ``N_\theta \ge 3``.
* With ``\tilde{a} = P_\theta a`` and ``\tilde{b} = P_\theta b``, the splines are the same functions,
  ``\tilde{C} = C`` and ``\tilde{S} = S``, and **every** refinement is nested.
  `PolarSplineBasis(parent, coarse)` makes this choice.

```@example polar
inherited = PolarSplineBasis(radial ⊗ PeriodicBSplineBasis(UniformMesh(48, 0 .. 2π), 3), B)
default = PolarSplineBasis(parent(inherited))
chart_error(A) = maximum(
    maximum(abs, pseudo_cartesian(A, x) .- pseudo_cartesian(B, x)) for x in pts)
chart_error(inherited), chart_error(default)
```

**The new basis is a polar basis like any other.** The construction uses the angles only through
``a_j`` and ``b_j``, with ``\lambda^{(2)}_{kj} = \tfrac13 (1 + a_j \cos\psi_k + b_j \sin\psi_k)``. This is
non-negative if ``a_j^2 + b_j^2 \le 1``. The rows of ``P_\theta`` hold the weights of a mean, so each
point ``(\tilde{a}_j, \tilde{b}_j)`` is a mean of points of the unit disc and lies in it. The sum over
``k`` is one as before. The vectors ``\tilde{a}``, ``\tilde{b}`` and ``\mathbf{1}`` stay independent,
because the columns of ``P_\theta`` are.

**The coefficients.** Where the spaces are nested, one matrix ``P`` satisfies
``\tilde{R} P = (P_\theta \otimes P_s) R``, because the columns of ``\tilde{R}`` are independent. An
outer row of ``\tilde{R}``, with ``i \ge 3``, holds a single one, so the outer rows of ``P`` are the
rows ``i \ge 3`` of ``(P_\theta \otimes P_s) R``. The three pole coefficients follow from the value and
the derivative at the pole. Put ``\kappa = N_2'(a)``. From the values of ``\lambda``,

```math
c = \tfrac13 \sum_k \hat{u}_k , \qquad
\alpha = \tfrac{\kappa}{3} \sum_k \hat{u}_k \cos\psi_k , \qquad
\beta = \tfrac{\kappa}{3} \sum_k \hat{u}_k \sin\psi_k ,
```

and, since the three directions ``(\cos\psi_k, \sin\psi_k)`` sum to zero and are those of an
equilateral triangle, the inverse is

```math
\hat{u}_k = c + \frac{2}{\kappa} \left( \alpha \cos\psi_k + \beta \sin\psi_k \right) ,
```

the value of a linear function at the vertex ``v_k`` of the pole triangle. The numbers ``c``,
``\alpha`` and ``\beta`` belong to the function and do not change. Only ``\kappa`` does, because the
first radial cell becomes narrower or the radial degree higher. So the three coefficients **keep
their mean, and their differences from it are multiplied by** ``\rho = \kappa / \tilde\kappa``:

```math
\tilde{u}_k = \sum_l \left( \frac{1 - \rho}{3} + \rho \, \delta_{kl} \right) \hat{u}_l .
```

They change under a radial refinement at the pole, even though the space is nested without any
further condition. A refinement that leaves the first radial cell alone has ``\rho = 1``.

```@example polar
finer = PolarSplineBasis(BSplineBasis(UniformMesh(24, 0 .. 1), 3), angular)
Matrix(prolongation_matrix(finer, B)[1:3, 1:3])      # ρ = 1/2
```

**What is proved and what is measured.** The function is the same in exact arithmetic. The
computed error is measured: the tests compare both splines for the degrees ``(2,1)``, ``(2,2)``,
``(3,3)`` and ``(5,4)`` on random meshes, in `Float32` and `Float64`, and accept a difference of 60
`eps` for coefficients in ``[-1,1]``. For an angular degree of one, ``C`` and ``S`` are only
continuous, and so is the chart; the value and the radial derivative at the pole are kept as above.

## What the pole costs

Two things the tensor-product layer promises are gone, and both are consequences of a pole
function reaching around the whole angular axis:

* **The index set is not a product.** A spline carries a coefficient *vector*, not an array,
  and [`evaluate_all`](@ref) returns the indices of the nonzero block rather than its first
  index, because the block is not contiguous. [`parent_coefficients`](@ref) is the bridge back
  to the parent's array shape.
* **There is no [`KroneckerMass`](@ref).** The mass matrix is assembled and factorised — a
  sparse Cholesky, with only a ``3 \times 3`` dense block — instead of being ``D``
  one-dimensional solves. The tabulation ``\Phi_d`` is likewise formed once and memoised,
  rather than held per axis.

What is *not* lost is the approximation order. The ``L^2`` projection of a smooth function of
the disk converges at ``p+1``, and the error is not concentrated in the pole cells; see
`scripts/polar_approximation_order.jl`, which measures both, and
`scripts/polar_continuity.jl`, which measures ``C^0`` and ``C^1`` against controls that must
fail.

## [The rim](@id theory-polar-rim)

The pole is not a boundary condition — it couples the two axes, which is why
[`PolarSplineBasis`](@ref) exists beside [`TensorProductBasis`](@ref) rather than as a fourth
`BSplineBasis(mesh, p, bc)` method. The **rim**, the outer end ``s = b``, is an ordinary
boundary condition on the radial axis, and it is imposed where every other one is:

```julia
radial = RecombinedBSplineBasis(BSplineBasis(UniformMesh(8, 0 .. 1), 3), Free(), Dirichlet())
B = PolarSplineBasis(radial, PeriodicBSplineBasis(UniformMesh(16, 0 .. 2π), 3))
```

The two recombinations compose with nothing to reconcile, and the reason is the whole of it:
the pole triangle is built from the first two radial functions and their derivatives at
``s = a``, and a basis recombined at the *right* end leaves those two functions exactly as the
clamped parent has them. So ``R`` is built as before on the smaller ``N_s``, and ``C^0`` and
``C^1`` at the pole are preserved identically rather than to round-off. Recombining the *pole*
end is rejected, and so is a rim condition of order ``m`` on a parent of fewer than ``m + 3``
functions, whose recombination block would reach the first two: both are guards
[`PolarSplineBasis`](@ref) enforces.

What a homogeneous-Dirichlet rim costs is the **partition of unity**. It removes ``N_\theta``
functions and with them the constant, so ``\sum_k \Psi_k \equiv 1`` becomes false — in the last
radial cell, and only there. That is the point of such a space rather than a defect in it: a
relaxation whose state lives in a space containing ``1`` conserves the mass Casimir of any
bracket built on it, and relaxes to a different member of the equilibrium family than the one a
Dirichlet problem asks for.

The approximation order survives, on a target the space can represent. Measured on a smooth
function vanishing on the disk's boundary, the order is ``p+1`` and the free space's error on
the same target agrees to five digits, so the rim costs no approximation power. A target that
does *not* vanish at the rim converges at a reduced rate, which is a statement about the target
and not about the space. `scripts/polar_continuity.jl`,
`scripts/polar_partition_of_unity.jl` and `scripts/polar_approximation_order.jl` each measure
their own part of this, with the constant as the control that the rim condition did something.
