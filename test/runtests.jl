using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "JET" include("quality/jet.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "Meshes" include("mesh.jl")
    @safetestset "Boundary conditions" include("boundary.jl")
    @safetestset "Periodic B-spline bases" include("bspline.jl")
    @safetestset "Clamped and recombined bases" include("integration/basis.jl")
    @safetestset "Spectral operators" include("spectral.jl")
    @safetestset "Mass operators" include("mass.jl")
    @safetestset "Cyclic banded LU" include("cyclic_banded_lu.jl")
    @safetestset "Spline quadrature" include("quadrature.jl")
    @safetestset "Tensor products" include("tensorproduct.jl")
    @safetestset "Polar splines" include("polar.jl")
    @safetestset "Caller-held workspaces" include("integration/workspaces.jl")
    @safetestset "DeRhamComplex" include("derham.jl")
end
if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
