using Aqua
using SimpleSplines
using Test

# Package-level quality assurance: type piracy, method ambiguities, stale and duplicated
# dependencies, undefined exports, unbound type parameters, `Project.toml` validity. These are
# the faults the rest of the suite is structurally unable to see -- it exercises behaviour,
# and every one of these is a property of the package as a whole.
#
# `stale_deps` is the reason a live-but-useless `using` matters here: it hides a dependency
# that could be dropped.
Aqua.test_all(SimpleSplines)

# Every public name but `Basis` has a docstring. Documenter's `checkdocs` reports a docstring
# that the manual leaves out, but not a public name that has no docstring at all; this check
# covers that case, re-exported names included.
# `Basis` is ContinuumArrays' re-exported type, and its re-export is planned for removal.
@test Docs.undocumented_names(SimpleSplines) == [:Basis]
