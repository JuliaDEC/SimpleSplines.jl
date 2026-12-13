using ExplicitImports
using SimpleSplines
using Test

# The checks of ExplicitImports that the package passes, kept passing: every name of a
# dependency is imported by name, every qualified access goes through the name's owner, and
# no access is qualified with `SimpleSplines` itself.
# The other four checks fail on names that only the upstream packages can fix: `QuasiAdjoint`,
# which `@simplify` needs in scope although the source never names it; `Mul` and
# `QuasiAdjoint`, reached through ContinuumArrays rather than their owners; and names that
# their owners do not declare public, such as `@simplify` and `FFTW.ESTIMATE`.
@test check_no_implicit_imports(SimpleSplines) === nothing
@test check_all_qualified_accesses_via_owners(SimpleSplines) === nothing
@test check_no_self_qualified_accesses(SimpleSplines) === nothing
