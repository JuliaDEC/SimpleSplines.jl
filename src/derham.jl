## ---------------------------------------------------------------------------------------
## 2D compatible B-spline de Rham complex
## ---------------------------------------------------------------------------------------

function _check_derham_bc(b::AbstractBSplineBasis, axis_name::AbstractString)
    bc = boundary(b)
    if bc isa Periodic
        return nothing
    elseif bc isa Tuple{BoundaryCondition, BoundaryCondition} &&
           (bc[1] isa Free || bc[1] isa Dirichlet) &&
           (bc[2] isa Free || bc[2] isa Dirichlet)
        return nothing
    end
    throw(ArgumentError(
        "DeRhamComplex supports only Periodic(), Free(), and Dirichlet() boundary " *
        "conditions on axis $(axis_name), got $(bc)"))
end

function _diff_matrix_1d(b0::PeriodicBSplineBasis, m1::MSplineBasis,
        ::Type{T}) where {T}
    n = nbasis(b0)
    Is = Vector{Int}(undef, 2n)
    Js = Vector{Int}(undef, 2n)
    Vs = Vector{T}(undef, 2n)
    for j in 1:n
        Is[j] = j
        Js[j] = j
        Vs[j] = one(T)
        Is[n + j] = j
        Js[n + j] = mod1(j - 1, n)
        Vs[n + j] = -one(T)
    end
    return sparse(Is, Js, Vs, nbasis(m1), n)
end

function _diff_matrix_1d(b0::BSplineBasis, m1::MSplineBasis, ::Type{T}) where {T}
    N0 = nbasis(b0)
    N1 = nbasis(m1)
    Is = Vector{Int}(undef, 2 * N1)
    Js = Vector{Int}(undef, 2 * N1)
    Vs = Vector{T}(undef, 2 * N1)
    for j in 1:N1
        Is[j] = j
        Js[j] = j
        Vs[j] = -one(T)
        Is[N1 + j] = j
        Js[N1 + j] = j + 1
        Vs[N1 + j] = one(T)
    end
    return sparse(Is, Js, Vs, N1, N0)
end

function _diff_matrix_1d(b0::RecombinedBSplineBasis, m1::MSplineBasis,
        ::Type{T}) where {T}
    D_free = _diff_matrix_1d(parent(b0), m1, T)
    R = SparseMatrixCSC{T, Int}(recombination_matrix(b0))
    return dropzeros!(D_free * R)
end

function _consecutive_pairs(pts::AbstractVector)
    [(pts[i], pts[i + 1]) for i in 1:(length(pts) - 1)]
end

function _build_projector_1d(b0::AbstractBSplineBasis, m1::MSplineBasis,
        nq_proj::Int, ::Type{T}) where {T}
    N0 = nbasis(b0)
    N1 = nbasis(m1)
    bc = boundary(b0)

    # Periodic Greville nodes are wrapped onto [a, b) and unsorted; sort them before
    # building the cyclic histopolation intervals.
    xi = bc isa Periodic ? sort!(Vector{T}(nodes(b0))) : Vector{T}(nodes(b0))

    I0 = zeros(T, N0, N0)
    buf0 = Vector{T}(undef, local_width(b0))
    for i in 1:N0
        j0 = evaluate_all!(buf0, b0, xi[i], 0)
        for t in eachindex(buf0)
            j = basis_index(b0, j0 + t - 1)
            1 ≤ j ≤ N0 || continue
            I0[i, j] = buf0[t]
        end
    end
    I0_lu = lu(I0)

    a = convert(T, leftendpoint(domain(b0)))
    b = convert(T, rightendpoint(domain(b0)))
    L = b - a

    intervals = if bc isa Periodic
        [(xi[i], i < N0 ? xi[i + 1] : xi[1] + L) for i in 1:N0]
    elseif bc == (Free(), Free())
        _consecutive_pairs(xi)
    elseif bc == (Dirichlet(), Dirichlet())
        _consecutive_pairs(vcat(a, xi, b))
    elseif bc == (Dirichlet(), Free())
        _consecutive_pairs(vcat(a, xi))
    else # (Free(), Dirichlet())
        _consecutive_pairs(vcat(xi, b))
    end

    qnodes = gauss_legendre_nodes(T, nq_proj)
    qweights = gauss_legendre_weights(T, nq_proj)
    bps = Vector{T}(breakpoints(mesh(b0)))

    h_nodes = Vector{Vector{T}}(undef, N1)
    h_weights = Vector{Vector{T}}(undef, N1)
    for row in 1:N1
        xl, xr = intervals[row]
        segs = xr ≤ b ? ((xl, xr),) : ((xl, b), (a, xr - L))
        xs = T[]
        ws = T[]
        for (s1, s2) in segs
            s1 < s2 || continue
            cuts = [s1]
            for z in bps
                s1 < z < s2 && push!(cuts, z)
            end
            push!(cuts, s2)
            for c in 1:(length(cuts) - 1)
                c1, c2 = cuts[c], cuts[c + 1]
                len = c2 - c1
                for r in eachindex(qnodes)
                    push!(xs, c1 + len * qnodes[r])
                    push!(ws, len * qweights[r])
                end
            end
        end
        h_nodes[row] = xs
        h_weights[row] = ws
    end

    H1 = zeros(T, N1, N1)
    buf1 = Vector{T}(undef, local_width(m1))
    for row in 1:N1
        hxs = h_nodes[row]
        hws = h_weights[row]
        for q in eachindex(hxs)
            j0 = evaluate_all!(buf1, m1, hxs[q], 0)
            wt = hws[q]
            for t in eachindex(buf1)
                k = basis_index(m1, j0 + t - 1)
                1 ≤ k ≤ N1 || continue
                H1[row, k] += wt * buf1[t]
            end
        end
    end
    H1_lu = lu(H1)

    return xi, I0_lu, H1_lu, h_nodes, h_weights
end

function _solve_2d_kron!(F1::LU{T, Matrix{T}, Vector{Int}},
        F2::LU{T, Matrix{T}, Vector{Int}}, R::Matrix{T}) where {T}
    ldiv!(F1, R)
    buf_t = Matrix{T}(transpose(R))
    ldiv!(F2, buf_t)
    transpose!(R, buf_t)
    return vec(R)
end

@doc raw"""
    DeRhamComplex(V0::TensorProductBasis{T, 2};
                  form = :curl, nq = nothing, dmax = 1, nq_proj = nothing)

A two-dimensional compatible B-spline de Rham complex built from a primal 0-form space
``V^0 = B_x \otimes B_y`` with per-axis degrees ``p_x, p_y \ge 1`` and boundary conditions
in `{Periodic(), Free(), Dirichlet()}` (including one-sided `(Dirichlet(), Free())` and
`(Free(), Dirichlet())`).

Two orientations are supported via `form`:

  - `form = :curl` (default): ``V^0 \xrightarrow{\nabla} V^1 \xrightarrow{\mathrm{rot}} V^2``
    with ``V^1 = (M_x \otimes B_y,\, B_x \otimes M_y)`` and ``V^2 = M_x \otimes M_y``.
  - `form = :div` (rotated): ``V^0 \xrightarrow{\mathrm{curl}} V^1_{\mathrm{div}} \xrightarrow{\mathrm{div}} V^2``
    with ``V^1_{\mathrm{div}} = (B_x \otimes M_y,\, M_x \otimes B_y)`` and
    ``V^2 = M_x \otimes M_y``.

Here ``M_x = \mathrm{MSplineBasis}(B_x)`` and ``M_y = \mathrm{MSplineBasis}(B_y)`` are the
Curry–Schoenberg derivative B-spline spaces of degrees ``p_x - 1`` and ``p_y - 1``.

# Fields

  - `form::Symbol`: `:curl` or `:div`.
  - `V0`, `V1`, `V2`: primal 0-form, 1-form (2-tuple), and 2-form [`TensorProductBasis`](@ref)es.
  - `Q0`, `Q1`, `Q2`: matching [`TensorProductQuadrature`](@ref)s sharing `V0`'s quadrature
    order `nq` (default `quadrature_order.(degree(V0))`) and carrying [`KroneckerMass`](@ref)
    operators.
  - `Dx`, `Dy`, `G`, `C`: exact topological sparse incidence matrices (`SparseMatrixCSC{T, Int}`,
    entries in ``\{-1, 0, +1\}``) satisfying ``C G = 0`` identically.
  - Factored 1D Greville interpolation and histopolation operators (`LinearAlgebra.lu`) used
    by [`project_0form`](@ref), [`project_1form`](@ref), and [`project_2form`](@ref).

```jldoctest
julia> V0 = BSplineBasis(UniformMesh(6, 0 .. 1), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0 .. 1), 2, Periodic());

julia> dr = DeRhamComplex(V0);

julia> iszero(dr.C * dr.G)
true
```
"""
struct DeRhamComplex{T, BV0, BV1, BV2, QV0, QV1, QV2, FT}
    form::Symbol
    V0::BV0
    V1::BV1
    V2::BV2
    Q0::QV0
    Q1::QV1
    Q2::QV2
    Dx::SparseMatrixCSC{T, Int}
    Dy::SparseMatrixCSC{T, Int}
    G::SparseMatrixCSC{T, Int}
    C::SparseMatrixCSC{T, Int}
    xi_x::Vector{T}
    xi_y::Vector{T}
    I0x_lu::FT
    I0y_lu::FT
    H1x_lu::FT
    H1y_lu::FT
    hx_nodes::Vector{Vector{T}}
    hx_weights::Vector{Vector{T}}
    hy_nodes::Vector{Vector{T}}
    hy_weights::Vector{Vector{T}}
end

Base.@constprop :aggressive function DeRhamComplex(V0::TensorProductBasis{T, 2};
        form::Symbol = :curl, nq = nothing, dmax::Integer = 1,
        nq_proj = nothing) where {T}
    form === :curl || form === :div ||
        throw(ArgumentError(
            "DeRhamComplex form must be :curl or :div, got $(repr(form))"))

    bx, by = bases(V0)
    (bx isa MSplineBasis || by isa MSplineBasis) && throw(ArgumentError(
        "MSplineBasis cannot be constructed from another MSplineBasis; pass a primal " *
        "B-spline basis in V0"))
    (degree(bx) ≥ 1 && degree(by) ≥ 1) || throw(ArgumentError(
        "DeRhamComplex requires degree p ≥ 1 on every axis, got degree(V0) = $(degree(V0))"))
    _check_derham_bc(bx, "x")
    _check_derham_bc(by, "y")

    dmax ≥ 0 || throw(ArgumentError(
        "DeRhamComplex requires dmax ≥ 0, got dmax = $(dmax)"))

    nqs = if nq === nothing
        map(quadrature_order, degree(V0))
    elseif nq isa Integer
        nq ≥ 1 || throw(ArgumentError(
            "DeRhamComplex requires nq ≥ 1, got nq = $(nq)"))
        (Int(nq), Int(nq))
    elseif nq isa NTuple{2, Integer}
        (nq[1] ≥ 1 && nq[2] ≥ 1) || throw(ArgumentError(
            "DeRhamComplex requires nq ≥ 1 on every axis, got nq = $(nq)"))
        (Int(nq[1]), Int(nq[2]))
    else
        throw(ArgumentError(
            "DeRhamComplex expects nq to be nothing, an Integer, or a 2-tuple of " *
            "Integers, got $(repr(nq))"))
    end

    nqp = if nq_proj === nothing
        max(max(degree(bx), degree(by)) + 6, 8)
    elseif nq_proj isa Integer
        nq_proj ≥ 1 || throw(ArgumentError(
            "DeRhamComplex requires nq_proj ≥ 1, got nq_proj = $(nq_proj)"))
        Int(nq_proj)
    else
        throw(ArgumentError(
            "DeRhamComplex expects nq_proj to be nothing or a positive Integer, got " *
            "$(repr(nq_proj))"))
    end

    mx = MSplineBasis(bx)
    my = MSplineBasis(by)

    V1 = form === :curl ? (mx ⊗ by, bx ⊗ my) : (bx ⊗ my, mx ⊗ by)
    V2 = mx ⊗ my

    Q0 = TensorProductQuadrature(V0; nq = nqs, dmax = dmax)
    Q1 = (TensorProductQuadrature(V1[1]; nq = nqs, dmax = dmax),
        TensorProductQuadrature(V1[2]; nq = nqs, dmax = dmax))
    Q2 = TensorProductQuadrature(V2; nq = nqs, dmax = dmax)

    Dx = _diff_matrix_1d(bx, mx, T)
    Dy = _diff_matrix_1d(by, my, T)

    Nx0, Ny0 = nbasis(bx), nbasis(by)
    Nx1, Ny1 = nbasis(mx), nbasis(my)
    Ix0 = sparse(one(T) * I, Nx0, Nx0)
    Iy0 = sparse(one(T) * I, Ny0, Ny0)
    Ix1 = sparse(one(T) * I, Nx1, Nx1)
    Iy1 = sparse(one(T) * I, Ny1, Ny1)

    if form === :curl
        G = vcat(kron(Iy0, Dx), kron(Dy, Ix0))
        C = hcat(-kron(Dy, Ix1), kron(Iy1, Dx))
    else
        G = vcat(kron(Dy, Ix0), -kron(Iy0, Dx))
        C = hcat(kron(Iy1, Dx), kron(Dy, Ix1))
    end

    xi_x, I0x_lu, H1x_lu, hx_nodes, hx_weights = _build_projector_1d(bx, mx, nqp, T)
    xi_y, I0y_lu, H1y_lu, hy_nodes, hy_weights = _build_projector_1d(by, my, nqp, T)

    return DeRhamComplex{T, typeof(V0), typeof(V1), typeof(V2), typeof(Q0), typeof(Q1),
        typeof(Q2), typeof(I0x_lu)}(
        form, V0, V1, V2, Q0, Q1, Q2, Dx, Dy, G, C,
        xi_x, xi_y, I0x_lu, I0y_lu, H1x_lu, H1y_lu,
        hx_nodes, hx_weights, hy_nodes, hy_weights)
end

Base.eltype(::DeRhamComplex{T}) where {T} = T
Base.eltype(::Type{<:DeRhamComplex{T}}) where {T} = T

function Base.show(io::IO, dr::DeRhamComplex{T}) where {T}
    print(io, "DeRhamComplex{", T, "}(form=:", dr.form, ", dims=(",
        nbasis(dr.V0), ", (", nbasis(dr.V1[1]), ", ", nbasis(dr.V1[2]), "), ",
        nbasis(dr.V2), "))")
end

function _project_0form(xi_x::Vector{T}, xi_y::Vector{T},
        I0x_lu::LU{T, Matrix{T}, Vector{Int}},
        I0y_lu::LU{T, Matrix{T}, Vector{Int}}, f) where {T}
    R = Matrix{T}(undef, length(xi_x), length(xi_y))
    for j in eachindex(xi_y), i in eachindex(xi_x)

        R[i, j] = convert(T, f(xi_x[i], xi_y[j]))
    end
    return _solve_2d_kron!(I0x_lu, I0y_lu, R)
end

function _project_1form_hist_interp(hx_n::Vector{Vector{T}}, hx_w::Vector{Vector{T}},
        xi_y::Vector{T}, H1x_lu::LU{T, Matrix{T}, Vector{Int}},
        I0y_lu::LU{T, Matrix{T}, Vector{Int}}, v) where {T}
    R = Matrix{T}(undef, length(hx_n), length(xi_y))
    for j in eachindex(xi_y)
        y = xi_y[j]
        for m in eachindex(hx_n)
            xs, ws = hx_n[m], hx_w[m]
            s = zero(T)
            for r in eachindex(xs)
                s += ws[r] * convert(T, v(xs[r], y))
            end
            R[m, j] = s
        end
    end
    return _solve_2d_kron!(H1x_lu, I0y_lu, R)
end

function _project_1form_interp_hist(xi_x::Vector{T}, hy_n::Vector{Vector{T}},
        hy_w::Vector{Vector{T}}, I0x_lu::LU{T, Matrix{T}, Vector{Int}},
        H1y_lu::LU{T, Matrix{T}, Vector{Int}}, v) where {T}
    R = Matrix{T}(undef, length(xi_x), length(hy_n))
    for n in eachindex(hy_n)
        ys, ws = hy_n[n], hy_w[n]
        for i in eachindex(xi_x)
            x = xi_x[i]
            s = zero(T)
            for r in eachindex(ys)
                s += ws[r] * convert(T, v(x, ys[r]))
            end
            R[i, n] = s
        end
    end
    return _solve_2d_kron!(I0x_lu, H1y_lu, R)
end

function _project_2form(hx_n::Vector{Vector{T}}, hx_w::Vector{Vector{T}},
        hy_n::Vector{Vector{T}}, hy_w::Vector{Vector{T}},
        H1x_lu::LU{T, Matrix{T}, Vector{Int}},
        H1y_lu::LU{T, Matrix{T}, Vector{Int}}, g) where {T}
    R = Matrix{T}(undef, length(hx_n), length(hy_n))
    for n in eachindex(hy_n)
        ys, wys = hy_n[n], hy_w[n]
        for m in eachindex(hx_n)
            xs, wxs = hx_n[m], hx_w[m]
            s = zero(T)
            for ry in eachindex(ys)
                y = ys[ry]
                wy = wys[ry]
                sx = zero(T)
                for rx in eachindex(xs)
                    sx += wxs[rx] * convert(T, g(xs[rx], y))
                end
                s += wy * sx
            end
            R[m, n] = s
        end
    end
    return _solve_2d_kron!(H1x_lu, H1y_lu, R)
end

@doc raw"""
    project_0form(dr::DeRhamComplex{T}, f) -> Vector{T}

Project a scalar function `f(x, y)` onto the 0-form space `dr.V0` by tensor-product
Greville interpolation, returning a flat coefficient vector of length `nbasis(dr.V0)`.

Together with [`project_1form`](@ref) and [`project_2form`](@ref), this forms a commuting
diagram with the discrete incidence operators `dr.G` and `dr.C`:
``\Pi^1(d_0 f) = G \, \Pi^0(f)`` holds for smooth functions `f` satisfying the boundary
conditions of the complex (periodic along `Periodic()` axes and vanishing on `Dirichlet()`
boundaries) up to the accuracy of the histopolation quadrature (`nq_proj`).
"""
function project_0form(dr::DeRhamComplex, f)
    return _project_0form(dr.xi_x, dr.xi_y, dr.I0x_lu, dr.I0y_lu, f)
end

@doc raw"""
    project_1form(dr::DeRhamComplex{T}, vx, vy) -> Vector{T}

Project a vector field `(vx(x, y), vy(x, y))` onto the 1-form space `dr.V1` by
tensor-product Greville interpolation and histopolation matching `dr.form`, returning a
concatenated coefficient vector of length `nbasis(dr.V1[1]) + nbasis(dr.V1[2])`.

The returned vector is directly compatible with `dr.C * project_1form(dr, vx, vy)` and
satisfies ``\Pi^2(d_1 v) = C \, \Pi^1(v)`` for smooth fields `v` satisfying the boundary
conditions of the complex (periodic along `Periodic()` axes and vanishing on `Dirichlet()`
boundaries — tangential for `form = :curl`, normal for `form = :div`) up to the accuracy of
the histopolation quadrature (`nq_proj`).
"""
function project_1form(dr::DeRhamComplex, vx, vy)
    if dr.form === :curl
        c1 = _project_1form_hist_interp(
            dr.hx_nodes, dr.hx_weights, dr.xi_y, dr.H1x_lu, dr.I0y_lu, vx)
        c2 = _project_1form_interp_hist(
            dr.xi_x, dr.hy_nodes, dr.hy_weights, dr.I0x_lu, dr.H1y_lu, vy)
        return vcat(c1, c2)
    else
        c1 = _project_1form_interp_hist(
            dr.xi_x, dr.hy_nodes, dr.hy_weights, dr.I0x_lu, dr.H1y_lu, vx)
        c2 = _project_1form_hist_interp(
            dr.hx_nodes, dr.hx_weights, dr.xi_y, dr.H1x_lu, dr.I0y_lu, vy)
        return vcat(c1, c2)
    end
end

@doc raw"""
    project_2form(dr::DeRhamComplex{T}, g) -> Vector{T}

Project a scalar density `g(x, y)` onto the 2-form space `dr.V2` by two-dimensional Greville
histopolation, returning a flat coefficient vector of length `nbasis(dr.V2)`.
"""
function project_2form(dr::DeRhamComplex, g)
    return _project_2form(
        dr.hx_nodes, dr.hx_weights, dr.hy_nodes, dr.hy_weights, dr.H1x_lu, dr.H1y_lu, g)
end
