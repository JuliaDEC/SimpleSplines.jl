- **`prolongation_matrix(fine, coarse)` carries the coefficients of a spline to a refined basis
  without a change of the function.** It returns a sparse matrix for two clamped or two periodic
  bases with nested breaks and equal degrees, for a clamped basis with one cell and a higher fine
  degree, for tensor products of these, and for polar bases. Its transpose restricts a gradient.
  Every other pair of spline bases raises an `ArgumentError` that names the condition that fails,
  where an ``L^2`` projection gives another function without a message. So does a basis with integer
  breaks, as in `GeneralMesh{Int}`; the remedy is a mesh with floating-point or rational breaks.
- **`PolarSplineBasis(parent, coarse)` builds a refined polar basis that keeps the two angular
  splines of `coarse` at the pole.** The default ones come from the Greville points of the angular
  basis, so the polar space of a refined angular mesh does not contain the coarse one.
  `PolarSplineBasis(parent)` keeps its choice; the entries of its `recombination_matrix` can change
  in the last bits.
- **`==` and `hash` of a `PolarSplineBasis` see the pole functions.** Two bases with equal parents
  and different angular splines at the pole are not equal.
