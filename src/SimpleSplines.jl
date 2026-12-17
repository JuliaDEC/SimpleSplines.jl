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
  - spline functions, [`Spline`](@ref) and [`SplineDerivative`](@ref), and a two-dimensional
    discrete de Rham complex, [`DeRhamComplex`](@ref).
"""
module SimpleSplines

using BandedMatrices: BandedMatrices, BandedMatrix, band
using ContinuumArrays: ContinuumArrays, Derivative, Inclusion, grid
using FFTW: FFTW, plan_fft!, plan_rfft
using GPUArraysCore: GPUArraysCore, AbstractGPUArray
using LinearAlgebra: LinearAlgebra, Diagonal, Factorization, Hermitian, I, LU, Symmetric,
                     ZeroPivotException, cholesky, diag, dot, issuccess, ldiv!, lu, lu!,
                     mul!, norm, transpose!
using QuadratureRules: QuadratureRules, gauss_legendre_nodes, gauss_legendre_weights
using Random: Random, Xoshiro
using SparseArrays: SparseArrays, SparseMatrixCSC, dropzeros!, nonzeros, nzrange, rowvals,
                    sparse

import Base: *

# QuasiAdjoint is not referenced in the source, but the code that @simplify generates defines
# a method on it in this module, so the name must be in scope. ExplicitImports reads the source
# only and reports the import as stale.
import ContinuumArrays: Mul, QMul2, QuasiAdjoint, (..), @simplify

# The interval and product-domain types the bases report through `domain`. Imported by name
# rather than brought in with `using`, so that it is visible which package each of them comes
# from -- `..` above and `ClosedInterval` here are the *same* IntervalSets binding, reached
# through two different re-exporters, and an explicit import is what makes that checkable.
import DomainSets: ClosedInterval, ProductDomain, leftendpoint, rightendpoint

# extended rather than defined here, so that the packages of the ecosystem share one
# generic function per accessor. `degree`, `nodes`, `nnodes` and `order` belong to
# GeometricBase, `grid` to ContinuumArrays, and `nbasis` to CompactBasisFunctions.
# `Basis` from CompactBasisFunctions is re-exported for downstream compatibility.
import GeometricBase: basis, degree, nnodes, nodes, order
import CompactBasisFunctions: Basis, nbasis

export Basis, basis, nbasis, degree, nodes, nnodes, order, grid

"""
    Basis{T}

The abstract type of a basis as a quasi-matrix with element type `T`, owned by
ContinuumArrays. SimpleSplines re-exports it from CompactBasisFunctions, whose polynomial
bases are subtypes of it.

The spline bases of SimpleSplines are not subtypes of `Basis`: their supertype is
[`AbstractSplineBasis`](@ref).
"""
Basis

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
export BSplineDerivative, PeriodicBSplineDerivative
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

export Spline, SplineDerivative, coefficients, derivative

include("spline.jl")

export DeRhamComplex, project_0form, project_1form, project_2form

include("derham.jl")

end
