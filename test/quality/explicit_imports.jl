using ExplicitImports
using SimpleSplines
using Test

# All seven checks of ExplicitImports run. Each ignore list holds the names that fail its check,
# so any other name that fails a check fails the test:
# - `Base.IEEEFloat`, `Base.broadcastable`, `FFTW.ESTIMATE` and `FFTW.UNALIGNED` are qualified
#   accesses to names that their owners do not declare public.
test_explicit_imports(SimpleSplines;
    all_qualified_accesses_are_public = (;
        ignore = (:ESTIMATE, :IEEEFloat, :UNALIGNED, :broadcastable)))
