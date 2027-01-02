# SimpleSplines

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaDEC.github.io/SimpleSplines.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaDEC.github.io/SimpleSplines.jl/dev/)
[![Build Status](https://github.com/JuliaDEC/SimpleSplines.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaDEC/SimpleSplines.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Documentation](https://github.com/JuliaDEC/SimpleSplines.jl/actions/workflows/Documenter.yml/badge.svg?branch=main)](https://github.com/JuliaDEC/SimpleSplines.jl/actions/workflows/Documenter.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaDEC/SimpleSplines.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaDEC/SimpleSplines.jl)
[![PkgEval](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/S/SimpleSplines.svg)](https://JuliaCI.github.io/NanosoldierReports/pkgeval_badges/S/SimpleSplines.html)

B-spline finite elements on an interval, built from the Cox-de Boor recursion, with the
quadrature and assembly a Galerkin discretisation needs.

The package provides the clamped, periodic and recombined B-spline bases of arbitrary degree
on uniform, graded, random or arbitrary meshes; homogeneous Dirichlet, Neumann, Robin, natural
and general local boundary conditions per end; tensor products in any number of dimensions,
with degree, mesh, domain and boundary condition per axis; and an assembly table from which the
mass, stiffness, derivative and variable-coefficient matrices follow as single weighted
contractions. Mass solves go through a representation chosen by the basis — an FFT for a
periodic uniform basis, a banded Cholesky for a bounded one, and a factored Kronecker product
in several dimensions.

It also provides the polar spline space of a mapped disk, where the left radial edge of the
parameter rectangle is a pole rather than a boundary. A plain tensor product is discontinuous
there; the polar basis replaces the first two radial rows with three functions spanning the
constants and linears of a chart at the pole, which makes the space C¹ across it by
construction. That space carries its own assembly and a boundary condition on the rim.

A spline can be carried to a refined basis without a change of the function, for all of these
bases but the recombined ones.

It is not a curve- and surface-modelling library: there are no NURBS and no least-squares
fitting of data. It is for discretising a differential equation and then solving with the
result.

## Installation

The package is registered in the General registry:

```julia
using Pkg
Pkg.add("SimpleSplines")
```

## Example

Solving `-u'' = f` with `u(0) = u(1) = 0`, on a cubic basis over 16 uniform cells:

```julia
using SimpleSplines

# the boundary condition is built into the basis, not applied to the matrix afterwards
b = BSplineBasis(UniformMesh(16, 0 .. 1), 3, Dirichlet())

# assembly tabulates the basis and its derivatives at the global Gauß-Legendre points,
# and every matrix is a weighted contraction of that one table
q = SplineQuadrature(b)
M = mass_matrix(q)
K = stiffness_matrix(q)

f(x) = π^2 * sin(π * x)
rhs = basis_values(q, 0) * (quadrature_weights(q) .* f.(quadrature_nodes(q)))
û = Matrix(K) \ rhs

maximum(abs(evaluate(b, û, x) - sin(π * x)) for x in range(0, 1; length = 101))
```

which is `2.08e-6`. Fitting a function to the space instead is an L² projection, and the
result is callable:

```julia
u = Spline(b, l2_projection(q, x -> sin(π * x)))
u(0.5), u(0.5, 1), u(0.0)        # value, first derivative, and the imposed u(0) = 0
```

The [manual](https://JuliaDEC.github.io/SimpleSplines.jl/dev/) has a tutorial, the spline
theory the package rests on, a usage page per object with the constructors and the traps, a
gallery of nine solved problems with their measured errors, and the full API.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/splines/bspline_galerkin_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/splines/bspline_galerkin_light.png">
  <img alt="Cubic homogeneous Dirichlet B-spline basis functions, Galerkin solution to -u'' = f, and L∞ error convergence rates O(h^(p+1)) for spline degrees p = 1 to 4." src="https://juliagni.github.io/GeometricFigures.jl/animations/splines/bspline_galerkin_light.png" width="100%">
</picture>

Reproduce this figure from the repository root:

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs scripts/readme_figures.jl --results-dir results
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
