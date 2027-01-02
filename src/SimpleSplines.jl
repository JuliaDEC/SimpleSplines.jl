"""
    SimpleSplines

B-spline finite elements built from the Cox-de Boor recursion, with the quadrature and the
assembly that a Galerkin discretisation needs.

The package provides:

  - meshes on an interval: [`UniformMesh`](@ref), [`GradedMesh`](@ref), [`RandomMesh`](@ref)
    and [`GeneralMesh`](@ref);
  - boundary conditions per end, [`Free`](@ref), [`Dirichlet`](@ref), [`Neumann`](@ref),
    [`Natural`](@ref), [`Robin`](@ref) and [`Constraint`](@ref), and [`Periodic`](@ref) for
    the whole basis;
  - B-spline bases of any degree under [`AbstractSplineBasis`](@ref): clamped
    ([`BSplineBasis`](@ref)), periodic ([`PeriodicBSplineBasis`](@ref)), recombined
    ([`RecombinedBSplineBasis`](@ref)) and Curry–Schoenberg ([`MSplineBasis`](@ref));
  - assembly through a [`SplineQuadrature`](@ref): mass, stiffness, derivative, mixed and
    weighted matrices, basis integrals and the ``L^2`` projection;
  - mass operators for the solve with a mass matrix, under [`MassOperator`](@ref);
  - tensor-product bases and quadratures in any number of dimensions,
    [`TensorProductBasis`](@ref) and [`TensorProductQuadrature`](@ref), and polar bases
    that are ``C^1`` at the pole in the pseudo-Cartesian chart, [`PolarSplineBasis`](@ref);
  - the exact transfer of the coefficients to a refined basis, [`prolongation_matrix`](@ref);
  - spline functions, [`Spline`](@ref) and [`SplineDerivative`](@ref), and a two-dimensional
    discrete de Rham complex, [`DeRhamComplex`](@ref).
"""
module SimpleSplines

using BandedMatrices: BandedMatrices, BandedMatrix, band
using FFTW: FFTW, plan_fft!, plan_rfft
using GPUArraysCore: GPUArraysCore, AbstractGPUArray
using LinearAlgebra: LinearAlgebra, Diagonal, Factorization, Hermitian, I, LU, Symmetric,
                     ZeroPivotException, cholesky, diag, dot, issuccess, ldiv!, lu, lu!,
                     mul!, norm, transpose!
using QuadratureRules: QuadratureRules, gauss_legendre_nodes, gauss_legendre_weights
using Random: Random, Xoshiro
using SparseArrays: SparseArrays, SparseMatrixCSC, SparseVector, dropzeros!, nonzeros,
                    nzrange,
                    rowvals, sparse, sparsevec, spzeros

import Base: *

# The interval constructor and the interval and product-domain types the bases report through
# `domain`. Imported by name rather than brought in with `using`, so that it is visible which
# package each of them comes from; `..` and `ClosedInterval` are IntervalSets' bindings, which
# DomainSets re-exports.
import DomainSets: (..), ClosedInterval, ProductDomain, leftendpoint, rightendpoint

# extended rather than defined here, so that the packages of the ecosystem share one
# generic function per accessor: `basis`, `degree`, `nbasis`, `nodes`, `nnodes` and `order`
# belong to GeometricBase.
import GeometricBase: basis, degree, nbasis, nnodes, nodes, order

export basis, nbasis, degree, nodes, nnodes, order

# Re-exported so that `using SimpleSplines` is enough to write a domain. Every constructor
# here takes one, and `UniformMesh(16, -10 .. 10)` failing with `.. not defined` would be a
# poor first experience of the package.
export ..

export Mesh, UniformMesh, GradedMesh, RandomMesh, GeneralMesh
export breakpoints, ncells, domain, domainlength, meshwidth
export leftendpoint, rightendpoint

include("mesh.jl")

export BoundaryCondition
export Periodic, Free, Dirichlet, Neumann, Natural, Robin, Constraint
export boundary_conditions, constraint_coefficients, nconstraints, constraint_order

include("boundary.jl")

export AbstractSplineBasis, AbstractBSplineBasis, BSplineBasis, PeriodicBSplineBasis,
       MSplineBasis
export knotvector, evaluate, evaluate!, evaluate_all, evaluate_all!, mesh
export boundary, basis_index, findcell, local_width, polynomial_reproduction

include("bspline.jl")

export CyclicBandedLU

include("cyclic_banded_lu.jl")

export SpectralOperator

include("spectral.jl")

export MassOperator, CirculantMass, FactorizedMass, BandedMass, CyclicBandedMass
export mass_operator, mass_solve!

include("mass.jl")

export RecombinedBSplineBasis, recombination_matrix

include("recombined.jl")

export SplineQuadrature, quadrature_order, local_indices
export quadrature_nodes, quadrature_weights, basis_values
export mass_matrix, mass_factorization, stiffness_matrix, derivative_matrix,
       mixed_matrix, weighted_matrix, basis_integrals, l2_projection, l2_projection!

include("quadrature.jl")

export TensorProductBasis, TensorProductQuadrature, KroneckerMass, ⊗
export bases, quadratures, mass_factors, mass_workspace, contract, contract!,
       contract_workspace
export quadrature_sample, quadrature_grid_size
public ContractWorkspace, KroneckerMassWorkspace

include("tensorproduct.jl")

export PolarSplineBasis, PolarSplineQuadrature
export pole, pole_triangle, pseudo_cartesian, parent_coefficients

include("polar.jl")

export prolongation_matrix

include("prolongation.jl")

export Spline, SplineDerivative, coefficients, derivative

include("spline.jl")

export DeRhamComplex, project_0form, project_1form, project_2form

include("derham.jl")

end
