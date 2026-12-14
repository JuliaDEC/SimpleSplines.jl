using ExplicitImports
using SimpleSplines
using Test

# All seven checks of ExplicitImports run. Each ignore list holds the names that fail its check,
# so any other name that fails a check fails the test:
# - `QuasiAdjoint` is imported for the code that `@simplify` generates; the source never names it.
# - `Mul`, `QMul2`, `QuasiAdjoint` and `@simplify` are imported from ContinuumArrays, which owns
#   neither `Mul` nor `QuasiAdjoint` and declares none of the four public.
# - `Base.IEEEFloat`, `Base.broadcastable`, `FFTW.ESTIMATE` and `FFTW.UNALIGNED` are qualified
#   accesses to names that their owners do not declare public.
test_explicit_imports(SimpleSplines;
    no_stale_explicit_imports = (; ignore = (:QuasiAdjoint,)),
    all_explicit_imports_via_owners = (; ignore = (:Mul, :QuasiAdjoint)),
    all_explicit_imports_are_public = (;
        ignore = (Symbol("@simplify"), :Mul, :QMul2, :QuasiAdjoint)),
    all_qualified_accesses_are_public = (;
        ignore = (:ESTIMATE, :IEEEFloat, :UNALIGNED, :broadcastable)))
