using LinearAlgebra
using Random
using SimpleSplines
using SparseArrays
using Test

struct _ZeroBasedVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_ZeroBasedVec) = size(v.data)
Base.axes(v::_ZeroBasedVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_ZeroBasedVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_ZeroBasedVec, val, i::Int) = (v.data[i + 1] = val)

struct _ZeroBasedMat{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(m::_ZeroBasedMat) = size(m.data)
Base.axes(m::_ZeroBasedMat) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.getindex(m::_ZeroBasedMat, i::Int, j::Int) = m.data[i + 1, j + 1]

function _direct_1d_weighted(q1::SplineQuadrature{T}, q2::SplineQuadrature{T},
        f::AbstractVector, a::Int, b::Int) where {T}
    b1, b2 = basis(q1), basis(q2)
    xs, ws = quadrature_nodes(q1), quadrature_weights(q1)
    R = promote_type(T, eltype(f))
    A = zeros(R, nbasis(b1), nbasis(b2))
    for i in 1:nbasis(b1), j in 1:nbasis(b2)

        s = zero(R)
        for r in eachindex(xs)
            s += ws[r] * f[r] * evaluate(b1, i, xs[r], a) * evaluate(b2, j, xs[r], b)
        end
        A[i, j] = s
    end
    return A
end

function _direct_2d_weighted(q1::TensorProductQuadrature{T, 2},
        q2::TensorProductQuadrature{T, 2}, F::AbstractMatrix,
        a::NTuple{2, Int}, b::NTuple{2, Int}) where {T}
    b1, b2 = basis(q1), basis(q2)
    xs, ys = quadrature_nodes(q1)
    wx, wy = quadrature_weights(q1)
    R = promote_type(T, eltype(F))
    N1, N2 = nbasis(b1), nbasis(b2)
    A = zeros(R, N1, N2)
    lin1, lin2 = LinearIndices(b1), LinearIndices(b2)
    for I1 in CartesianIndices(b1), I2 in CartesianIndices(b2)

        s = zero(R)
        for qy in eachindex(ys), qx in eachindex(xs)

            v1 = evaluate(bases(b1)[1], I1[1], xs[qx], a[1]) *
                 evaluate(bases(b1)[2], I1[2], ys[qy], a[2])
            v2 = evaluate(bases(b2)[1], I2[1], xs[qx], b[1]) *
                 evaluate(bases(b2)[2], I2[2], ys[qy], b[2])
            s += wx[qx] * wy[qy] * F[qx, qy] * v1 * v2
        end
        A[lin1[I1], lin2[I2]] = s
    end
    return A
end

function _eval_all_allocs(buf::Vector{T}, b::MSplineBasis{T}, x::T, d::Int) where {T}
    evaluate_all!(buf, b, x, d)
    @allocated evaluate_all!(buf, b, x, d)
end
function _eval_scalar_allocs(b::MSplineBasis, j::Int, x::Number, d::Int)
    evaluate(b, j, x, d)
    @allocated evaluate(b, j, x, d)
end
_alloc_control(v::Vector{T}) where {T} = (collect(v); @allocated collect(v))

struct _Trig1D{T}
    a::T
    k::T
    csin::T
    ccos::T
    c0::T
end
function (f::_Trig1D{T})(x) where {T}
    f.csin * sin(f.k * (x - f.a)) + f.ccos * cos(f.k * (x - f.a)) + f.c0
end

struct _Prod2D{T}
    fx::_Trig1D{T}
    fy::_Trig1D{T}
    scale::T
end
(f::_Prod2D{T})(x, y) where {T} = f.scale * f.fx(x) * f.fy(y)
(f::_Prod2D{T})(pt::NTuple{2}) where {T} = f(pt[1], pt[2])

struct _SumProd2D{T}
    a1::_Trig1D{T}
    b1::_Trig1D{T}
    a2::_Trig1D{T}
    b2::_Trig1D{T}
    s2::T
end
function (f::_SumProd2D{T})(x, y) where {T}
    f.a1(x) * f.b1(y) + f.s2 * f.a2(x) * f.b2(y)
end

struct _ComplexWeight1D{T}
    re::_Trig1D{T}
    im::_Trig1D{T}
end
(f::_ComplexWeight1D{T})(x) where {T} = Complex{T}(f.re(x), f.im(x))

struct _Weight2D{T} end
function (::_Weight2D{T})(pt::NTuple{2}) where {T}
    T(0.8) + T(0.5) * sin(T(2) * pt[1]) * cos(T(3) * pt[2])
end

struct _ComplexWeight2D{T} end
function (::_ComplexWeight2D{T})(pt::NTuple{2}) where {T}
    Complex{T}(_Weight2D{T}()(pt), T(0.3) * pt[1] - T(0.2) * pt[2])
end

struct _BasisEval2D{T}
    bufs::Tuple{Vector{T}, Vector{T}}
    basis::TensorProductBasis{T, 2}
    coeffs::Matrix{T}
end
(e::_BasisEval2D{T})(x, y) where {T} = evaluate!(e.bufs, e.basis, e.coeffs, (x, y))

@testset "AbstractSplineBasis hierarchy and compatibility" begin
    @test isdefined(SimpleSplines, :Basis)
    @test isdefined(SimpleSplines, :AbstractSplineBasis)

    for T in (Float64, Float32)
        m = UniformMesh(6, zero(T) .. one(T))
        bc_free = BSplineBasis(m, 3)
        bc_per = PeriodicBSplineBasis(m, 3)
        bc_dir = BSplineBasis(m, 3, Dirichlet())
        bc_ms = MSplineBasis(bc_free)
        tp = bc_free ⊗ bc_per
        pol = PolarSplineBasis(bc_free, PeriodicBSplineBasis(
            UniformMesh(8, zero(T) ..
                           T(2π)), 3))

        for b in (bc_free, bc_per, bc_dir, bc_ms)
            @test b isa AbstractBSplineBasis{T}
            @test b isa AbstractSplineBasis{T}
            @test eltype(b) === T
            @test eltype(typeof(b)) === T
            @test ndims(b) == 2
            @test ndims(typeof(b)) == 2
            @test axes(b, 1) == axes(b)[1]
            @test axes(b, 2) == Base.OneTo(nbasis(b))
            @test axes(b, 3) == Base.OneTo(1)
            @test_throws BoundsError(axes(b), 0) axes(b, 0)
            @test size(b) == (length(axes(b, 1)), nbasis(b))
            @test size(b, 1) == length(axes(b, 1))
            @test size(b, 2) == nbasis(b)
            @test size(b, 3) == 1
            @test_throws BoundsError(axes(b), 0) size(b, 0)
            @test length(b) == prod(size(b))
            @test ([b] .== b) == BitVector([true])

            # Derivative operator b' and Derivative(axes(b, 1)) * b
            D = SimpleSplines.Derivative(axes(b, 1))
            db1 = b'
            db2 = D * b
            @test db1 isa BSplineDerivative
            @test db2 isa BSplineDerivative
            for j in 1:nbasis(b)
                x = T(0.37)
                @test isapprox(db1[x, j], evaluate(b, j, x, 1); atol = 16 * eps(T),
                    rtol = 16 * eps(T))
                @test isapprox(db2[x, j], evaluate(b, j, x, 1); atol = 16 * eps(T),
                    rtol = 16 * eps(T))
            end
        end

        @test tp isa AbstractSplineBasis{T}
        @test ([tp] .== tp) == BitVector([true])
        @test pol isa AbstractSplineBasis{T}
        @test ([pol] .== pol) == BitVector([true])
    end
end

@testset "MSplineBasis construction, interface, unit integral, and mass_operator" begin
    @test quadrature_order(0) == 1
    @test quadrature_order.(1:4) == [2, 3, 5, 6]

    for T in (Float64, Float32)
        for mkind in (:uniform, :graded)
            m = mkind === :uniform ?
                UniformMesh(8, T(-0.5) .. T(1.7)) :
                GradedMesh(8, T(-0.5) .. T(1.7); amplitude = T(0.3))
            for p in 1:4
                for bc in (Periodic(), Free())
                    b0 = BSplineBasis(m, p, bc)
                    ms = MSplineBasis(b0)
                    q = p - 1

                    @test ms isa MSplineBasis{T}
                    @test ms isa AbstractBSplineBasis{T}
                    @test eltype(ms) === T
                    @test degree(ms) == q
                    @test order(ms) == p
                    @test mesh(ms) == m
                    @test breakpoints(ms) == breakpoints(m)
                    @test knotvector(ms) == knotvector(parent(ms))
                    @test nbasis(ms) == nbasis(parent(ms))
                    @test local_width(ms) == q + 1
                    @test polynomial_reproduction(ms) == polynomial_reproduction(parent(ms))
                    @test nodes(ms) == nodes(parent(ms))
                    @test eltype(nodes(ms)) === T
                    if bc isa Periodic
                        @test boundary(ms) == Periodic()
                        @test parent(ms) isa PeriodicBSplineBasis{T}
                        @test basis_index(ms, 0) == nbasis(ms)
                        @test basis_index(ms, nbasis(ms) + 1) == 1
                    else
                        @test boundary(ms) == (Free(), Free())
                        @test parent(ms) isa BSplineBasis{T}
                        @test basis_index(ms, 1) == 1
                        # Dirichlet and one-sided clamped parents map to the same M-spline basis
                        for bc_dir in (
                            Dirichlet(), (Dirichlet(), Free()), (Free(), Dirichlet()))
                            @test MSplineBasis(BSplineBasis(m, p, bc_dir)) == ms
                        end
                    end

                    # Direct mesh constructor matches primal-basis constructor
                    ms_direct = bc isa Periodic ?
                                MSplineBasis(m, q, Periodic()) :
                                MSplineBasis(m, q)
                    @test ms == ms_direct
                    @test isequal(ms, ms_direct)
                    @test hash(ms) == hash(ms_direct)
                    @test isapprox(ms, ms_direct)
                    @test ms != parent(ms)
                    @test hash(ms) != hash(parent(ms))
                    @test occursin("MSplineBasis", sprint(show, ms))
                    if !(bc isa Periodic)
                        @test MSplineBasis(m, q, Free()) == ms_direct
                    end

                    # Unit integral of every M-spline basis function via SplineQuadrature
                    sq = SplineQuadrature(ms; nq = max(quadrature_order(q), 2), dmax = 2)
                    ints = basis_integrals(sq)
                    @test eltype(ints) === T
                    @test maximum(abs.(ints .- one(T))) <= T(16) * eps(T)

                    # Mass operator selection
                    op = mass_operator(sq)
                    if bc isa Periodic && mkind === :uniform
                        @test op isa CirculantMass{T}
                    elseif bc isa Periodic
                        @test op isa CyclicBandedMass{T}
                    else
                        @test op isa BandedMass{T}
                    end

                    # local_indices, findcell, evaluate, and evaluate_all!
                    a, b_end = leftendpoint(domain(ms)), rightendpoint(domain(ms))
                    pts = [a, a + T(0.13) * (b_end - a), a + T(0.61) * (b_end - a),
                        bc isa Periodic ? a + T(0.99) * (b_end - a) : b_end]
                    buf = Vector{T}(undef, local_width(ms))
                    for x in pts
                        c = findcell(ms, x)
                        @test 1 <= c <= ncells(m)
                        @test collect(local_indices(ms, c)) ==
                              collect(local_indices(parent(ms), c))
                        for d in 0:min(2, p)
                            j0 = evaluate_all!(buf, ms, x, d)
                            j0_alloc, vals_alloc = evaluate_all(ms, x, d)
                            @test j0 == j0_alloc
                            @test eltype(vals_alloc) === T
                            @test buf == vals_alloc
                            for t in eachindex(buf)
                                j = basis_index(ms, j0 + t - 1)
                                ref = evaluate(ms, j, x, d)
                                @test typeof(ref) === T
                                # Derivative recursion scales intermediate terms by O(h^-d)
                                scale_d = max(one(T), inv(meshwidth(m))^d)
                                tol_eval = T(32) * eps(T) * scale_d
                                @test isapprox(buf[t], ref; atol = tol_eval, rtol = tol_eval)
                            end
                        end
                    end

                    # Bounded MSplineBasis evaluates to zero outside domain
                    if !(bc isa Periodic)
                        @test evaluate(ms, 1, a - T(0.25), 0) == zero(T)
                        @test evaluate(ms, nbasis(ms), b_end + T(0.25), 0) == zero(T)
                        evaluate_all!(buf, ms, a - T(0.25), 0)
                        @test all(iszero, buf)
                    end

                    # SplineQuadrature with default nq works cleanly even at q = 0
                    sq_def = SplineQuadrature(ms)
                    @test length(basis_integrals(sq_def)) == nbasis(ms)
                end
            end
        end
    end

    # Result-type rules and promoted-type scaling on MSplineBasis.evaluate
    ms64 = MSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2)
    ms32 = MSplineBasis(UniformMesh(6, 0.0f0 .. 1.0f0), 2)
    @test typeof(evaluate(ms64, 1, 0.25f0, 0)) === Float32
    @test typeof(evaluate(ms32, 1, 0.25, 0)) === Float64
    @test typeof(evaluate(ms32, 1, 0, 0)) === Float32
    @test_throws BoundsError(ms64, 0) evaluate(ms64, 0, 0.25, 0)
    @test_throws BoundsError(ms64, nbasis(ms64) + 1) evaluate(ms64, nbasis(ms64) + 1, 0.25, 0)
    @test_throws r"^ArgumentError: the derivative order must be non-negative" evaluate(ms64, 1, 0.25, -1)

    # Scaling in promoted working type avoids premature Float32 underflow on tiny cells
    ms_tiny = MSplineBasis(UniformMesh(1, 0.0 .. 2.0^-40), 2)
    x_tiny = Float32(2.0^-120)
    val_tiny = evaluate(ms_tiny, 3, x_tiny, 0)
    @test typeof(val_tiny) === Float32
    @test isapprox(val_tiny, Float32(3 * 2.0^-120); rtol = 8 * eps(Float32))

    # Periodic MSplineBasis promoted scaling and mixed-precision parity
    h_tiny = 2.0^-40
    ms_per_tiny = MSplineBasis(UniformMesh(4, 0.0 .. 4 * h_tiny), 2, Periodic())
    j_per_tiny = findfirst(
        j -> begin
            v = evaluate(ms_per_tiny, j, Float64(x_tiny), 0)
            0 < v < 1e-30
        end, 1:nbasis(ms_per_tiny))
    @test j_per_tiny !== nothing
    val_per_tiny = evaluate(ms_per_tiny, j_per_tiny, x_tiny, 0)
    ref_per_tiny = Float32(evaluate(ms_per_tiny, j_per_tiny, Float64(x_tiny), 0))
    @test typeof(val_per_tiny) === Float32
    @test ref_per_tiny > 0.0f0
    @test isapprox(val_per_tiny, ref_per_tiny; rtol = 8 * eps(Float32))

    ms_per64 = MSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2, Periodic())
    ms_per32 = MSplineBasis(UniformMesh(6, 0.0f0 .. 1.0f0), 2, Periodic())
    for d in 0:2
        v_p32 = evaluate(ms_per64, 2, 0.37f0, d)
        @test typeof(v_p32) === Float32
        @test isapprox(v_p32, Float32(evaluate(ms_per64, 2, Float64(0.37f0), d));
            rtol = 16 * eps(Float32), atol = 16 * eps(Float32))
        v_p64 = evaluate(ms_per32, 2, 0.37, d)
        @test typeof(v_p64) === Float64
        @test isapprox(v_p64, Float64(evaluate(ms_per32, 2, 0.37f0, d));
            rtol = 64 * eps(Float32), atol = 64 * eps(Float32))
    end
    @test typeof(evaluate(ms_per32, 2, 0, 0)) === Float32
    @test_throws BoundsError(ms_per64, 0) evaluate(ms_per64, 0, 0.25, 0)
    @test_throws r"^ArgumentError: the derivative order must be non-negative" evaluate(ms_per64, 1, 0.25, -1)
    # Non-Int checked ordinals (BigInt, Int32) agree with Int on periodic MSplineBasis
    for d in 0:1
        @test evaluate(ms_per64, big(1), 0.37, d) === evaluate(ms_per64, 1, 0.37, d)
        @test evaluate(ms_per64, big(2), 0.37, d) === evaluate(ms_per64, 2, 0.37, d)
        @test evaluate(ms_per64, Int32(2), 0.37, d) === evaluate(ms_per64, 2, 0.37, d)
        @test evaluate(ms_per32, big(1), 0.37f0, d) === evaluate(ms_per32, 1, 0.37f0, d)
        @test evaluate(ms_per32, big(2), 0.37f0, d) === evaluate(ms_per32, 2, 0.37f0, d)
        @test evaluate(ms_per32, Int32(2), 0.37f0, d) === evaluate(ms_per32, 2, 0.37f0, d)
    end
    @test_throws BoundsError(ms_per64, big(0)) evaluate(ms_per64, big(0), 0.25, 0)
    @test_throws BoundsError(ms_per64, big(nbasis(ms_per64) + 1)) evaluate(
        ms_per64, big(nbasis(ms_per64) + 1), 0.25, 0)

    # Zero-allocation evaluate_all! and scalar evaluate checks (skipped where a run forces --check-bounds=yes)
    if Base.JLOptions().check_bounds != 1
        for ms_a in (MSplineBasis(UniformMesh(16, 0.0 .. 1.0), 2),
            MSplineBasis(UniformMesh(16, 0.0 .. 1.0), 2, Periodic()))
            buf = Vector{Float64}(undef, local_width(ms_a))
            @test _alloc_control(buf) > 0
            @test _eval_all_allocs(buf, ms_a, 0.37, 0) == 0
            @test _eval_all_allocs(buf, ms_a, 0.37, 1) == 0
            @test _eval_scalar_allocs(ms_a, 2, 0.37, 0) == 0
            @test _eval_scalar_allocs(ms_a, 2, 0.37f0, 0) == 0
            @test _eval_scalar_allocs(ms_a, 2, 0.37f0, 1) == 0
        end
    end

    # Offset-array guard on MSplineBasis evaluate_all!
    for T in (Float64, Float32)
        m_off = UniformMesh(6, zero(T) .. one(T))
        for ms_off in (MSplineBasis(m_off, 2), MSplineBasis(m_off, 2, Periodic()))
            sentinel = T(7.5)
            buf0 = _ZeroBasedVec(fill(sentinel, local_width(ms_off)))
            for (x, d) in ((T(-0.25), 0), (T(0.25), degree(ms_off) + 1), (T(0.25), 0))
                @test_throws r"^ArgumentError: offset arrays are not supported" evaluate_all!(
                    buf0, ms_off, x, d)
                @test all(==(sentinel), buf0.data)
            end
        end
    end

    # Error guards on MSplineBasis constructors and mass_operator
    m = UniformMesh(6, 0.0 .. 1.0)
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) requires primal basis degree p ≥ 1" MSplineBasis(BSplineBasis(
        m, 0))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) requires primal basis degree p ≥ 1" MSplineBasis(PeriodicBSplineBasis(
        m, 0))
    @test_throws r"^ArgumentError: MSplineBasis cannot be constructed from another MSplineBasis" MSplineBasis(MSplineBasis(
        m, 2))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) supports only Periodic\(\), Free\(\), and Dirichlet\(\)" MSplineBasis(BSplineBasis(
        m, 3, Neumann()))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) supports only Periodic\(\), Free\(\), and Dirichlet\(\)" MSplineBasis(BSplineBasis(
        m, 3, Natural()))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) supports only Periodic\(\), Free\(\), and Dirichlet\(\)" MSplineBasis(BSplineBasis(
        m, 3, Robin(1.0, 2.0)))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) supports only Periodic\(\), Free\(\), and Dirichlet\(\)" MSplineBasis(BSplineBasis(
        m, 3, Constraint(0.0, 0.0, 0.0, 1.0)))
    @test_throws r"^ArgumentError: MSplineBasis\(b0\) supports only Periodic\(\), Free\(\), and Dirichlet\(\)" MSplineBasis(BSplineBasis(
        m, 3, (Dirichlet(), Neumann())))

    @test_throws r"^ArgumentError: the degree of an M-spline basis must be non-negative" MSplineBasis(m, -1)
    @test_throws r"^ArgumentError: MSplineBasis\(mesh, q, bc\) supports only Periodic\(\) or Free\(\)" MSplineBasis(
        m, 2, Dirichlet())
    @test_throws r"^ArgumentError: MSplineBasis\(mesh, q, bc\) supports only Periodic\(\) or Free\(\)" MSplineBasis(
        m, 2, Neumann())
    @test_throws r"^ArgumentError: MSplineBasis\(mesh, q, bc\) supports only Periodic\(\) or Free\(\)" MSplineBasis(
        m, 2, Natural())
    @test_throws r"^ArgumentError: MSplineBasis\(mesh, q, bc\) supports only Periodic\(\) or Free\(\)" MSplineBasis(
        m, 2, Robin(1.0, 1.0))
    @test_throws r"^ArgumentError: MSplineBasis\(mesh, q, bc\) supports only Periodic\(\) or Free\(\)" MSplineBasis(
        m, 2, Constraint(1.0, 1.0))
    @test_throws r"^ArgumentError: a periodic B-spline basis of degree 3 needs more than 3 cells" MSplineBasis(
        UniformMesh(3, 0.0 .. 1.0), 3, Periodic())

    # mass_operator kernel guards on clamped MSplineBasis
    ms_clamped = MSplineBasis(m, 2)
    M_clamped = mass_matrix(SplineQuadrature(ms_clamped))
    @test_throws r"^ArgumentError: kernel = :project is implemented for a periodic basis only" mass_operator(
        M_clamped, ms_clamped; kernel = :project)
    @test_throws r"^ArgumentError: kernel must be :reject or :project" mass_operator(
        M_clamped, ms_clamped; kernel = :bogus)

    # Periodic MSplineBasis kernel = :project on non-uniform and uniform meshes
    rng_m = Xoshiro(20261206)
    _project_ms(M, b) = mass_operator(M, b; kernel = :project)
    for T in (Float64, Float32)
        tol_m = T === Float64 ? 1e-10 : 5.0f-4
        # Exact cell widths (1, 1, 2) with degree 1 -> constant kernel proportional to (1, 3/2, 3/2)
        m_112 = GeneralMesh(T[0, 1, 2, 4])
        ms_112 = MSplineBasis(m_112, 1, Periodic())
        @test isapprox(inv.(ms_112.weights), T[1, 1.5, 1.5]; rtol = 8 * eps(T))
        q_112 = SplineQuadrature(ms_112)
        S_112 = stiffness_matrix(q_112)
        op_112 = @inferred _project_ms(S_112, ms_112)
        @test op_112 isa CyclicBandedMass{T}
        k_112 = inv.(ms_112.weights) ./ norm(inv.(ms_112.weights))
        rhs_112 = randn(rng_m, T, 3)
        rhs_112_proj = rhs_112 .- dot(k_112, rhs_112) .* k_112
        x_112 = op_112 \ rhs_112
        @test eltype(x_112) === T
        @test norm(S_112 * x_112 - rhs_112_proj, Inf) <=
              tol_m * max(norm(rhs_112_proj, Inf), one(T))
        @test abs(dot(k_112, x_112)) <= tol_m * max(norm(x_112, Inf), one(T))
        @test isapprox(x_112, (Matrix(S_112) + k_112 * k_112') \ rhs_112_proj;
            rtol = tol_m, atol = tol_m)
        y_112 = copy(rhs_112)
        @test isapprox(mass_solve!(y_112, op_112, y_112), x_112; rtol = tol_m, atol = tol_m)
        @test isapprox(op_112 \ rhs_112_proj, x_112; rtol = tol_m, atol = tol_m)

        # Positive-definite mass matrix is still rejected by kernel = :project
        M_112 = mass_matrix(q_112)
        @test_throws r"^ArgumentError: kernel = :project deflates the constants" mass_operator(
            M_112, ms_112; kernel = :project)

        # Asymmetric kernel vector with tiny first entry: global residual passes,
        # but the dropped row-1 equation is violated relative to its own entry scale
        s_bad = T === Float32 ? Float32(2.0^-20) : 2.0^-48
        ms_bad = MSplineBasis(GeneralMesh(T[0, s_bad, 1]), 0, Periodic())
        M_bad = T[4 -2 * s_bad; -2 * s_bad s_bad^2]
        @test_throws r"^ArgumentError: kernel = :project deflates the constants, but the dropped equation \(M\*k\)\[1\]" mass_operator(
            M_bad, ms_bad; kernel = :project)
        @test_throws r"^ArgumentError: kernel = :project deflates the constants, but the dropped equation \(M\*k\)\[1\]" mass_operator(
            sparse(M_bad), ms_bad; kernel = :project)
        @test_throws r"^ArgumentError: kernel must be :reject or :project" mass_operator(
            S_112, ms_112; kernel = :bogus)

        # Rank-1 matrix with a 2D kernel containing k is rejected as singular beyond the constants
        w_orth = T[1, -2, 1]
        w_orth = w_orth .- dot(k_112, w_orth) .* k_112
        w_orth ./= norm(w_orth)
        P_2d = sparse(w_orth * w_orth')
        @test_throws r"^ArgumentError: the matrix is singular beyond the constants" mass_operator(
            P_2d, ms_112; kernel = :project)

        # mass_solve! dimension and offset-array guards without mutating output buffer
        y_short = fill(T(9.0), 2)
        @test_throws r"^DimensionMismatch: mass_solve!: y has length 2, expected 3" mass_solve!(
            y_short, op_112, rhs_112)
        @test all(==(T(9.0)), y_short)
        y_ok = fill(T(9.0), 3)
        @test_throws r"^DimensionMismatch: mass_solve!: x has length 2, expected 3" mass_solve!(
            y_ok, op_112, T[1, 2])
        @test all(==(T(9.0)), y_ok)
        y_off = _ZeroBasedVec(fill(T(9.0), 3))
        @test_throws r"^ArgumentError: offset arrays are not supported" mass_solve!(
            y_off, op_112, rhs_112)
        @test all(==(T(9.0)), y_off.data)
        @test_throws r"^ArgumentError: offset arrays are not supported" mass_solve!(
            y_ok, op_112, _ZeroBasedVec(copy(rhs_112)))
        @test all(==(T(9.0)), y_ok)

        # Kernel-vector and matrix-shape guards on FactorizedMass(:project)
        @test_throws r"^DimensionMismatch: kernel = :project requires a square matrix" FactorizedMass(
            zeros(T, 2, 3); kernel = :project)
        @test_throws r"^ArgumentError: kernel = :project requires at least a 2×2 matrix" FactorizedMass(
            zeros(T, 1, 1); kernel = :project)
        @test_throws r"^ArgumentError: kernel = :project deflates the constants" FactorizedMass(
            fill(T(Inf), 3, 3); kernel = :project)
        @test_throws r"^DimensionMismatch: the kernel vector has length 3, expected 4" mass_operator(
            spzeros(T, 4, 4), ms_112; kernel = :project)
        @test_throws r"^ArgumentError: offset arrays are not supported" FactorizedMass(
            SimpleSplines._ProjectKernel(), S_112, _ZeroBasedVec(copy(k_112)))
        @test_throws r"^ArgumentError: offset arrays are not supported" FactorizedMass(
            SimpleSplines._ProjectKernel(), _ZeroBasedMat(Matrix(S_112)), zeros(T, 3))
        @test_throws r"^ArgumentError: the kernel vector must have finite entries" FactorizedMass(
            SimpleSplines._ProjectKernel(), S_112, T[1, NaN, 1])
        @test_throws r"^ArgumentError: the kernel vector must be nonzero" FactorizedMass(
            SimpleSplines._ProjectKernel(), S_112, zeros(T, 3))
        @test_throws r"^ArgumentError: the kernel vector must have a nonzero first entry" FactorizedMass(
            SimpleSplines._ProjectKernel(), sparse(Diagonal(T[1, 0, 1])), T[0, 1, 0])

        # Graded periodic meshes for degrees q = 1:3
        m_gr = GradedMesh(12, zero(T) .. T(2π); amplitude = T(0.3))
        for q_deg in 1:3
            ms_gr = MSplineBasis(m_gr, q_deg, Periodic())
            q_gr = SplineQuadrature(ms_gr)
            S_gr = stiffness_matrix(q_gr)
            op_gr = @inferred _project_ms(S_gr, ms_gr)
            @test op_gr isa CyclicBandedMass{T}
            k_gr = inv.(ms_gr.weights) ./ norm(inv.(ms_gr.weights))
            rhs_gr = randn(rng_m, T, nbasis(ms_gr))
            rhs_gr_proj = rhs_gr .- dot(k_gr, rhs_gr) .* k_gr
            x_gr = op_gr \ rhs_gr
            @test eltype(x_gr) === T
            @test norm(S_gr * x_gr - rhs_gr_proj, Inf) <=
                  tol_m * max(norm(rhs_gr_proj, Inf), one(T))
            @test abs(dot(k_gr, x_gr)) <= tol_m * max(norm(x_gr, Inf), one(T))
            @test isapprox(x_gr, (Matrix(S_gr) + k_gr * k_gr') \ rhs_gr_proj;
                rtol = tol_m, atol = tol_m)
            y_gr = copy(rhs_gr)
            @test isapprox(mass_solve!(y_gr, op_gr, y_gr), x_gr; rtol = tol_m, atol = tol_m)
            @test_throws r"^ArgumentError: kernel = :project deflates the constants" mass_operator(
                mass_matrix(q_gr), ms_gr; kernel = :project)
        end

        # Uniform periodic MSplineBasis still selects CirculantMass for kernel = :project
        m_unif = UniformMesh(12, zero(T) .. T(2π))
        ms_unif = MSplineBasis(m_unif, 2, Periodic())
        S_unif = stiffness_matrix(SplineQuadrature(ms_unif))
        op_unif = @inferred _project_ms(S_unif, ms_unif)
        @test op_unif isa CirculantMass{T}
        rhs_unif = randn(rng_m, T, nbasis(ms_unif))
        rhs_unif_proj = rhs_unif .- sum(rhs_unif) / length(rhs_unif)
        x_unif = op_unif \ rhs_unif
        @test norm(S_unif * x_unif - rhs_unif_proj, Inf) <=
              tol_m * max(norm(rhs_unif_proj, Inf), one(T))
        @test abs(sum(x_unif)) <= tol_m * max(norm(x_unif, Inf), one(T)) * length(x_unif)
        # Uniform, graded, random, and general periodic meshes for degrees p = 1:4
        for m_all in (UniformMesh(10, zero(T) .. T(2π)),
            GradedMesh(10, zero(T) .. T(2π); amplitude = T(0.3)),
            RandomMesh(10, zero(T) .. T(2π); seed = 42),
            GeneralMesh(T[0, 1, 2, 4, 5, 7]))
            for p_all in 1:4
                for b_all in (PeriodicBSplineBasis(m_all, p_all),
                    MSplineBasis(m_all, p_all, Periodic()))
                    S_all = stiffness_matrix(SplineQuadrature(b_all))
                    op_all = mass_operator(S_all, b_all; kernel = :project)
                    @test op_all isa
                          (m_all isa UniformMesh ? CirculantMass{T} : CyclicBandedMass{T})
                end
            end
        end
    end
end

@testset "Inter-basis 1D and ND mixed_matrix, weighted_matrix, and KroneckerMass" begin
    rng = Xoshiro(20261203)
    for T in (Float64, Float32)
        for mkind in (:uniform, :graded)
            mx = mkind === :uniform ?
                 UniformMesh(5, zero(T) .. T(1.4)) :
                 GradedMesh(5, zero(T) .. T(1.4); amplitude = T(0.25))
            my = mkind === :uniform ?
                 UniformMesh(4, T(-0.3) .. T(0.9)) :
                 GradedMesh(4, T(-0.3) .. T(0.9); amplitude = T(0.2))

            # 1D inter-basis mixed_matrix and weighted_matrix
            bx = BSplineBasis(mx, 2, Periodic())
            mx_sp = MSplineBasis(bx)
            nq1 = quadrature_order(degree(bx))
            qx0 = SplineQuadrature(bx; nq = nq1, dmax = 2)
            qx1 = SplineQuadrature(mx_sp; nq = nq1, dmax = 2)

            A01 = mixed_matrix(qx0, qx1, 1, 0)
            @test A01 isa SparseMatrixCSC{T, Int}
            @test size(A01) == (nbasis(bx), nbasis(mx_sp))
            A01_ref = _direct_1d_weighted(qx0, qx1, ones(T, length(qx0.x)), 1, 0)
            @test norm(Matrix(A01) - A01_ref) <= T(64) * eps(T) * max(norm(A01_ref), one(T))

            # Default a = 0, b = 0
            A00 = mixed_matrix(qx0, qx1)
            @test A00 isa SparseMatrixCSC{T, Int}
            A00_ref = _direct_1d_weighted(qx0, qx1, ones(T, length(qx0.x)), 0, 0)
            @test norm(Matrix(A00) - A00_ref) <= T(64) * eps(T) * max(norm(A00_ref), one(T))

            # Single-basis identity
            @test mixed_matrix(qx0, qx0, 0, 0) == mixed_matrix(qx0, 0, 0)

            # Real and complex weighted_matrix (callable, functor, and vector forms)
            f_real = _Trig1D(zero(T), T(2), zero(T), T(0.7), T(1.3))
            f_cplx = _ComplexWeight1D(f_real, _Trig1D(
                zero(T), T(3), T(0.4), zero(T), zero(T)))
            W_r_fn = weighted_matrix(qx0, qx1, f_real, 1, 0)
            W_r_vec = weighted_matrix(qx0, qx1, f_real.(qx0.x), 1, 0)
            W_r_ref = _direct_1d_weighted(qx0, qx1, f_real.(qx0.x), 1, 0)
            @test W_r_fn isa SparseMatrixCSC{T, Int}
            @test norm(Matrix(W_r_fn) - W_r_ref) <=
                  T(64) * eps(T) * max(norm(W_r_ref), one(T))
            @test norm(Matrix(W_r_vec) - W_r_ref) <=
                  T(64) * eps(T) * max(norm(W_r_ref), one(T))

            # 3-arg and 4-arg default forms of 1D inter-basis weighted_matrix
            @test weighted_matrix(qx0, qx1, f_real) ==
                  weighted_matrix(qx0, qx1, f_real, 0, 0)
            @test weighted_matrix(qx0, qx1, f_real, 1) ==
                  weighted_matrix(qx0, qx1, f_real, 1, 0)
            @test weighted_matrix(qx0, qx1, f_real.(qx0.x)) ==
                  weighted_matrix(qx0, qx1, f_real.(qx0.x), 0, 0)
            @test weighted_matrix(qx0, qx1, f_real.(qx0.x), 1) ==
                  weighted_matrix(qx0, qx1, f_real.(qx0.x), 1, 0)

            W_c_fn = weighted_matrix(qx0, qx1, f_cplx, 0, 1)
            W_c_ref = _direct_1d_weighted(qx0, qx1, f_cplx.(qx0.x), 0, 1)
            @test W_c_fn isa SparseMatrixCSC{Complex{T}, Int}
            @test norm(Matrix(W_c_fn) - W_c_ref) <=
                  T(64) * eps(T) * max(norm(W_c_ref), one(T))

            # 1D TensorProductQuadrature (D = 1 branch)
            if T === Float64 && mkind === :uniform
                Q1d_a = TensorProductQuadrature(
                    TensorProductBasis(bx); nq = (nq1,), dmax = (1,))
                Q1d_b = TensorProductQuadrature(
                    TensorProductBasis(mx_sp); nq = (nq1,), dmax = (1,))
                @test mixed_matrix(Q1d_a, Q1d_b, (1,), (0,)) ≈ A01
                @test weighted_matrix(Q1d_a, Q1d_b, pt -> f_real(pt[1]), (1,), (0,)) ≈
                      W_r_fn
            end

            # 2D TensorProductQuadrature via DeRhamComplex spaces (V0, V1, V2)
            by = BSplineBasis(my, 3, Dirichlet())
            V0 = bx ⊗ by
            dr = DeRhamComplex(V0; form = :curl, dmax = 1)

            # Single-basis mixed_matrix ≈ mass_matrix
            M0_mixed = mixed_matrix(dr.Q0, (0, 0), (0, 0))
            @test M0_mixed isa SparseMatrixCSC{T, Int}
            @test norm(Matrix(M0_mixed) - Matrix(mass_matrix(dr.Q0))) <=
                  T(64) * eps(T) * norm(Matrix(mass_matrix(dr.Q0)))
            @test mixed_matrix(dr.Q0, dr.Q0, (0, 0), (0, 0)) == M0_mixed

            # Weak-derivative identities: mixed_matrix(Q1[1], Q0, (0,0), (1,0)) ≈ M1_1 * G_1
            n1_1 = nbasis(dr.V1[1])
            G1 = dr.G[1:n1_1, :]
            G2 = dr.G[(n1_1 + 1):end, :]
            W_10 = mixed_matrix(dr.Q1[1], dr.Q0, (0, 0), (1, 0))
            W_20 = mixed_matrix(dr.Q1[2], dr.Q0, (0, 0), (0, 1))
            @test W_10 isa SparseMatrixCSC{T, Int}
            @test W_20 isa SparseMatrixCSC{T, Int}
            ref_10 = mass_matrix(dr.Q1[1]) * G1
            ref_20 = mass_matrix(dr.Q1[2]) * G2
            @test norm(Matrix(W_10) - Matrix(ref_10)) <=
                  T(64) * eps(T) * max(norm(Matrix(ref_10)), one(T))
            @test norm(Matrix(W_20) - Matrix(ref_20)) <=
                  T(64) * eps(T) * max(norm(Matrix(ref_20)), one(T))

            # Direct 2D weighted_matrix check (callable, 2D array, flat vector; real and complex)
            g_real = _Weight2D{T}()
            g_cplx = _ComplexWeight2D{T}()
            F_r = quadrature_sample(dr.Q1[1], g_real)
            F_c = quadrature_sample(dr.Q1[1], g_cplx)

            W2_fn = weighted_matrix(dr.Q1[1], dr.Q2, g_real, (0, 1), (0, 0))
            W2_arr = weighted_matrix(dr.Q1[1], dr.Q2, F_r, (0, 1), (0, 0))
            W2_vec = weighted_matrix(dr.Q1[1], dr.Q2, vec(F_r), (0, 1), (0, 0))
            W2_ref = _direct_2d_weighted(dr.Q1[1], dr.Q2, F_r, (0, 1), (0, 0))
            @test W2_fn isa SparseMatrixCSC{T, Int}
            @test norm(Matrix(W2_fn) - W2_ref) <= T(64) * eps(T) * max(norm(W2_ref), one(T))
            @test norm(Matrix(W2_arr) - W2_ref) <=
                  T(64) * eps(T) * max(norm(W2_ref), one(T))
            @test norm(Matrix(W2_vec) - W2_ref) <=
                  T(64) * eps(T) * max(norm(W2_ref), one(T))

            W2_c = weighted_matrix(dr.Q1[1], dr.Q2, g_cplx, (0, 0), (0, 0))
            W2_c_ref = _direct_2d_weighted(dr.Q1[1], dr.Q2, F_c, (0, 0), (0, 0))
            @test W2_c isa SparseMatrixCSC{Complex{T}, Int}
            @test norm(Matrix(W2_c) - W2_c_ref) <=
                  T(64) * eps(T) * max(norm(W2_c_ref), one(T))

            # Single-basis 2D weighted_matrix matches inter-basis with q1 === q2
            @test weighted_matrix(dr.Q0, g_real, (1, 0), (0, 1)) ≈
                  weighted_matrix(dr.Q0, dr.Q0, g_real, (1, 0), (0, 1))

            # KroneckerMass ldiv! on all four spaces in Float64 and Float32
            for Q in (dr.Q0, dr.Q1[1], dr.Q1[2], dr.Q2)
                op = Q.mass
                @test op isa KroneckerMass{T, 2}
                rhs = randn(rng, T, size(basis(Q))...)
                sol = similar(rhs)
                ldiv!(sol, op, rhs)
                @test eltype(sol) === T
                @test norm(op * sol - rhs) <= T(64) * eps(T) * max(norm(rhs), one(T))

                v_rhs = vec(copy(rhs))
                v_sol = similar(v_rhs)
                ldiv!(v_sol, op, v_rhs)
                @test eltype(v_sol) === T
                @test norm(v_sol - vec(sol)) <= T(64) * eps(T) * max(norm(v_sol), one(T))
            end
        end
    end

    # Compatibility, non-callable/non-vector, 1-based indexing, and derivative-order error guards (1D and 2D)
    m1 = UniformMesh(5, 0.0 .. 1.0)
    m2 = UniformMesh(6, 0.0 .. 1.0)
    b1 = BSplineBasis(m1, 2)
    b1_ms = MSplineBasis(b1)
    b2 = BSplineBasis(m2, 2)
    q_a = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_ms = SplineQuadrature(b1_ms; nq = 3, dmax = 1)
    q_b_mesh = SplineQuadrature(b2; nq = 3, dmax = 1)
    q_b_nq = SplineQuadrature(b1; nq = 4, dmax = 1)
    w_1d = ones(length(q_a.x))

    @test_throws r"^ArgumentError: quadratures must share the same mesh" mixed_matrix(q_a, q_b_mesh, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" mixed_matrix(
        q_a, q_b_nq, 0, 0)
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(q_a, q_a, -1, 0)
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(q_a, q_a, 0, 2)
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        q_a, q_b_mesh, sin, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        q_a, q_b_nq, sin, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        q_a, q_b_mesh, w_1d, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        q_a, q_b_nq, w_1d, 0, 0)
    @test_throws r"^DimensionMismatch: the coefficient was sampled at" weighted_matrix(
        q_a, q_a, ones(3), 0, 0)

    # Equal total quadrature length (24) with incompatible mesh/nq (1D)
    q_6x4 = SplineQuadrature(BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2); nq = 4, dmax = 1)
    q_8x3 = SplineQuadrature(MSplineBasis(UniformMesh(8, 0.0 .. 1.0), 1); nq = 3, dmax = 1)
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        q_6x4, q_8x3, ones(24), 0, 0)

    # 1D non-callable / non-vector weight guards across all arities
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, 1, 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, 1.0, 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, 1.0 + 0im, 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, ones(2, 2), 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, nothing, 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, 1)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, 1, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, 1, 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, 1.0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, 1.0 + 0im, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, ones(2, 2), 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_ms, :sym)

    # 1D 1-based indexing guard on vector weights
    @test_throws r"^ArgumentError: offset arrays are not supported" weighted_matrix(
        q_a, _ZeroBasedVec(w_1d), 0, 0)
    @test_throws r"^ArgumentError: offset arrays are not supported" weighted_matrix(
        q_a, q_ms, _ZeroBasedVec(w_1d), 0, 0)

    # Mismatched node/weight arrays on same mesh and nq (1D mixed_matrix and weighted_matrix)
    q_bad_x = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_bad_x.x[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" mixed_matrix(
        q_a, q_bad_x, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" weighted_matrix(
        q_a, q_bad_x, sin, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" weighted_matrix(
        q_a, q_bad_x, w_1d, 0, 0)
    q_bad_w = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_bad_w.w[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" mixed_matrix(
        q_a, q_bad_w, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" weighted_matrix(
        q_a, q_bad_w, sin, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" weighted_matrix(
        q_a, q_bad_w, w_1d, 0, 0)

    # 2D error guards
    Q_a = TensorProductQuadrature(b1 ⊗ b1; nq = (3, 3), dmax = (1, 1))
    Q_ms = TensorProductQuadrature(b1_ms ⊗ b1; nq = (3, 3), dmax = (1, 1))
    Q_b_mesh = TensorProductQuadrature(b2 ⊗ b1; nq = (3, 3), dmax = (1, 1))
    Q_b_nq = TensorProductQuadrature(b1 ⊗ b1; nq = (3, 4), dmax = (1, 1))
    W_2d_mat = ones(quadrature_grid_size(Q_a)...)
    W_2d_vec = vec(W_2d_mat)
    f_const_2d = pt -> 1.0

    @test_throws r"^ArgumentError: quadratures must share the same mesh" mixed_matrix(
        Q_a, Q_b_mesh, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" mixed_matrix(
        Q_a, Q_b_nq, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(Q_a, Q_a, (2, 0), (
        0, 0))
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(Q_a, Q_a, (0, 0), (
        0, -1))
    @test_throws r"^DimensionMismatch: weighted_matrix weight array has size" weighted_matrix(
        Q_a, Q_a, ones(2, 2), (0, 0), (0, 0))
    @test_throws r"^DimensionMismatch: weighted_matrix weight array has size" weighted_matrix(
        Q_a, Q_a, ones(5), (0, 0), (0, 0))

    # 2D weighted_matrix incompatible-quadrature guards (mesh, nq, equal grid size, nodes, weights)
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_a, Q_b_mesh, W_2d_mat, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_a, Q_b_mesh, W_2d_vec, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_a, Q_b_mesh, f_const_2d, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        Q_a, Q_b_nq, W_2d_mat, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        Q_a, Q_b_nq, W_2d_vec, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        Q_a, Q_b_nq, f_const_2d, (0, 0), (0, 0))

    Q_6x4 = TensorProductQuadrature(
        BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2) ⊗
        BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2); nq = (4, 4))
    Q_8x3 = TensorProductQuadrature(
        MSplineBasis(UniformMesh(8, 0.0 .. 1.0), 1) ⊗
        MSplineBasis(UniformMesh(8, 0.0 .. 1.0), 1); nq = (3, 3))
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_6x4, Q_8x3, ones(24, 24), (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_6x4, Q_8x3, ones(24 * 24), (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        Q_6x4, Q_8x3, f_const_2d, (0, 0), (0, 0))

    Q_bad_x = TensorProductQuadrature(b1_ms ⊗ b1; nq = (3, 3), dmax = (1, 1))
    quadratures(Q_bad_x)[2].x[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" weighted_matrix(
        Q_a, Q_bad_x, W_2d_mat, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" weighted_matrix(
        Q_a, Q_bad_x, W_2d_vec, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" weighted_matrix(
        Q_a, Q_bad_x, f_const_2d, (0, 0), (0, 0))

    Q_bad_w = TensorProductQuadrature(b1_ms ⊗ b1; nq = (3, 3), dmax = (1, 1))
    quadratures(Q_bad_w)[1].w[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" weighted_matrix(
        Q_a, Q_bad_w, W_2d_mat, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" weighted_matrix(
        Q_a, Q_bad_w, W_2d_vec, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" weighted_matrix(
        Q_a, Q_bad_w, f_const_2d, (0, 0), (0, 0))

    # 2D non-callable weight guards across all arities
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, 1)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, 1.0, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, Q_ms, 1)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, Q_ms, 1.0, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, Q_ms, 1.0 + 0im, (0, 0), (0, 0))
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_a, Q_ms, nothing)

    # 2D 1-based indexing guard on array weights
    @test_throws r"^ArgumentError: offset arrays are not supported" weighted_matrix(
        Q_a, Q_ms, _ZeroBasedMat(W_2d_mat), (0, 0), (0, 0))
    @test_throws r"^ArgumentError: offset arrays are not supported" weighted_matrix(
        Q_a, Q_ms, _ZeroBasedVec(W_2d_vec), (0, 0), (0, 0))

    # Mixed-precision Float32 × Float64 TensorProductQuadrature callable weight guard
    bx_f32 = BSplineBasis(UniformMesh(4, 0.0f0 .. 1.0f0), 2)
    by_f64 = BSplineBasis(UniformMesh(4, 0.0 .. 1.0), 2)
    Q_mix = TensorProductQuadrature(bx_f32 ⊗ by_f64; nq = (3, 3), dmax = (1, 1))
    Q_mix_ms = TensorProductQuadrature(
        MSplineBasis(bx_f32) ⊗ MSplineBasis(by_f64); nq = (3, 3), dmax = (1, 1))
    f_mix_typed(pt::Tuple{Float32, Float64}) = 1.0 + Float64(pt[1]) * pt[2]
    f_wrong_typed(pt::Tuple{Float64, Float64}) = pt[1] + pt[2]
    W_mix = weighted_matrix(Q_mix, f_mix_typed)
    W_mix_ref = weighted_matrix(Q_mix, quadrature_sample(Q_mix, f_mix_typed))
    @test W_mix isa SparseMatrixCSC{Float64, Int}
    @test W_mix == W_mix_ref
    W_mix_d = weighted_matrix(Q_mix, Q_mix_ms, f_mix_typed, (1, 0), (0, 1))
    W_mix_d_ref = weighted_matrix(
        Q_mix, Q_mix_ms, quadrature_sample(Q_mix, f_mix_typed), (1, 0), (0, 1))
    @test W_mix_d isa SparseMatrixCSC{Float64, Int}
    @test W_mix_d == W_mix_d_ref
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_mix, f_wrong_typed)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_mix, 2.5)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable f\(pt::NTuple\{2\}\) or array weight" weighted_matrix(
        Q_mix, "bad")
end

@testset "2D DeRhamComplex exact sequence, strong differentiation, and commuting projectors" begin
    rng = Xoshiro(20261204)

    # Compatible smooth test functions and derivatives per boundary condition
    function _axis_fn(bc, a::T, b::T, freq::Int) where {T}
        L = b - a
        if bc isa Periodic
            k = T(2π) * freq / L
            return (_Trig1D(a, k, one(T), T(0.4), zero(T)),
                _Trig1D(a, k, -T(0.4) * k, k, zero(T)))
        elseif bc == (Dirichlet(), Dirichlet())
            k = T(π) * freq / L
            return (_Trig1D(a, k, one(T), zero(T), zero(T)),
                _Trig1D(a, k, zero(T), k, zero(T)))
        elseif bc == (Dirichlet(), Free())
            k = T(π) * (freq - T(0.5)) / L
            return (_Trig1D(a, k, one(T), zero(T), zero(T)),
                _Trig1D(a, k, zero(T), k, zero(T)))
        elseif bc == (Free(), Dirichlet())
            k = T(π) * (freq - T(0.5)) / L
            return (_Trig1D(a, k, zero(T), one(T), zero(T)),
                _Trig1D(a, k, -k, zero(T), zero(T)))
        else # (Free(), Free())
            k = T(π) * freq / L
            return (_Trig1D(a, k, T(0.3), one(T), T(0.5)),
                _Trig1D(a, k, -k, T(0.3) * k, zero(T)))
        end
    end

    # Factored sweep covering Float64/Float32, UniformMesh/GradedMesh, all six BC pairs
    # (including one-sided and cross-axis mixed), degrees p = 1..4, and :curl / :div.
    sweep_cases = (
        # Float64, UniformMesh: all 6 BC pairs
        (Float64, :uniform, (Periodic(), Periodic()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        (Float64, :uniform, (Free(), Free()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        (Float64, :uniform, (Dirichlet(), Dirichlet()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        (Float64, :uniform, ((Dirichlet(), Free()), (Free(), Dirichlet())),
            ((1, 2), (3, 2))),
        (Float64, :uniform, (Periodic(), Dirichlet()), ((1, 2), (3, 2))),
        (Float64, :uniform, (Free(), Periodic()), ((1, 2), (3, 2))),
        # Float64, GradedMesh: mixed Periodic/Dirichlet (p = 1..4)
        (Float64, :graded, (Periodic(), Dirichlet()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        # Float32, UniformMesh: Periodic/Dirichlet (p = 1..4) and Free (p = 1..4)
        (Float32, :uniform, (Periodic(), Dirichlet()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        (Float32, :uniform, (Free(), Free()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        # Float32, GradedMesh: mixed Periodic/Dirichlet (p = 1..4) and one-sided Dirichlet/Free
        (Float32, :graded, (Periodic(), Dirichlet()), ((1, 1), (2, 2), (3, 3), (4, 4))),
        (Float32, :graded, ((Dirichlet(), Free()), (Free(), Dirichlet())),
            ((1, 2), (3, 2)))
    )

    for (T, mkind, (bcx, bcy), deg_pairs) in sweep_cases
        mx = mkind === :uniform ?
             UniformMesh(5, zero(T) .. T(1.3)) :
             GradedMesh(5, zero(T) .. T(1.3); amplitude = T(0.25))
        my = mkind === :uniform ?
             UniformMesh(4, T(-0.4) .. T(1.1)) :
             GradedMesh(4, T(-0.4) .. T(1.1); amplitude = T(0.2))
        ax, bx_end = leftendpoint(domain(mx)), rightendpoint(domain(mx))
        ay, by_end = leftendpoint(domain(my)), rightendpoint(domain(my))
        eval_pts = [(ax + T(0.19) * (bx_end - ax), ay + T(0.27) * (by_end - ay)),
            (ax + T(0.63) * (bx_end - ax), ay + T(0.71) * (by_end - ay)),
            (ax + T(0.84) * (bx_end - ax), ay + T(0.41) * (by_end - ay))]

        for (px, py) in deg_pairs
            # Periodic needs ncells > p; refine locally when needed
            mx_use = (bcx isa Periodic && ncells(mx) <= px) ?
                     (mkind === :uniform ? UniformMesh(px + 2, domain(mx)) :
                      GradedMesh(px + 2, domain(mx); amplitude = T(0.25))) : mx
            my_use = (bcy isa Periodic && ncells(my) <= py) ?
                     (mkind === :uniform ? UniformMesh(py + 2, domain(my)) :
                      GradedMesh(py + 2, domain(my); amplitude = T(0.2))) : my

            b0x = BSplineBasis(mx_use, px, bcx)
            b0y = BSplineBasis(my_use, py, bcy)
            V0 = b0x ⊗ b0y

            for form in (:curl, :div)
                dr = DeRhamComplex(V0; form = form)
                @test dr.form === form
                @test eltype(dr) === T
                @test eltype(typeof(dr)) === T
                @test dr.V0 == V0
                @test dr.Dx isa SparseMatrixCSC{T, Int}
                @test dr.Dy isa SparseMatrixCSC{T, Int}
                @test dr.G isa SparseMatrixCSC{T, Int}
                @test dr.C isa SparseMatrixCSC{T, Int}
                @test all(v -> v == one(T) || v == -one(T), nonzeros(dr.Dx))
                @test all(v -> v == one(T) || v == -one(T), nonzeros(dr.Dy))
                @test all(v -> v == one(T) || v == -one(T), nonzeros(dr.G))
                @test all(v -> v == one(T) || v == -one(T), nonzeros(dr.C))
                @test nnz(dropzeros(dr.C * dr.G)) == 0
                @test occursin("DeRhamComplex", sprint(show, dr))

                # Shared quadrature across V0, V1[1], V1[2], V2
                for Q in (dr.Q1[1], dr.Q1[2], dr.Q2)
                    @test quadrature_nodes(Q) == quadrature_nodes(dr.Q0)
                    @test quadrature_weights(Q) == quadrature_weights(dr.Q0)
                end

                # Strong differentiation on random discrete 0-form and 1-form
                u0 = randn(rng, T, nbasis(dr.V0))
                U0 = reshape(u0, size(dr.V0))
                Gu = dr.G * u0
                n1_1 = nbasis(dr.V1[1])
                Gu1 = reshape(Gu[1:n1_1], size(dr.V1[1]))
                Gu2 = reshape(Gu[(n1_1 + 1):end], size(dr.V1[2]))

                v1 = randn(rng, T, n1_1 + nbasis(dr.V1[2]))
                V1_1 = reshape(v1[1:n1_1], size(dr.V1[1]))
                V1_2 = reshape(v1[(n1_1 + 1):end], size(dr.V1[2]))
                Cv = reshape(dr.C * v1, size(dr.V2))

                for pt in eval_pts
                    dux = evaluate(dr.V0, U0, pt, (1, 0))
                    duy = evaluate(dr.V0, U0, pt, (0, 1))
                    g1 = evaluate(dr.V1[1], Gu1, pt)
                    g2 = evaluate(dr.V1[2], Gu2, pt)
                    c_val = evaluate(dr.V2, Cv, pt)
                    @test typeof(g1) === T && typeof(g2) === T &&
                          typeof(c_val) === T
                    if form === :curl
                        @test abs(dux - g1) <=
                              T(128) * eps(T) * max(abs(dux), one(T))
                        @test abs(duy - g2) <=
                              T(128) * eps(T) * max(abs(duy), one(T))
                        rot_v = evaluate(dr.V1[2], V1_2, pt, (1, 0)) -
                                evaluate(dr.V1[1], V1_1, pt, (0, 1))
                        @test abs(rot_v - c_val) <=
                              T(128) * eps(T) * max(abs(rot_v), one(T))
                    else
                        @test abs(duy - g1) <=
                              T(128) * eps(T) * max(abs(duy), one(T))
                        @test abs(-dux - g2) <=
                              T(128) * eps(T) * max(abs(dux), one(T))
                        div_v = evaluate(dr.V1[1], V1_1, pt, (1, 0)) +
                                evaluate(dr.V1[2], V1_2, pt, (0, 1))
                        @test abs(div_v - c_val) <=
                              T(128) * eps(T) * max(abs(div_v), one(T))
                    end
                end

                # Idempotence of project_0form, project_1form, project_2form
                bufs0 = (Vector{T}(undef, local_width(b0x)),
                    Vector{T}(undef, local_width(b0y)))
                p0 = project_0form(dr, _BasisEval2D{T}(bufs0, dr.V0, U0))
                @test p0 isa Vector{T}
                @test norm(p0 - u0) <= T(64) * eps(T) * max(norm(u0), one(T))

                bufs1_1 = (Vector{T}(undef, local_width(bases(dr.V1[1])[1])),
                    Vector{T}(undef, local_width(bases(dr.V1[1])[2])))
                bufs1_2 = (Vector{T}(undef, local_width(bases(dr.V1[2])[1])),
                    Vector{T}(undef, local_width(bases(dr.V1[2])[2])))
                p1 = project_1form(dr,
                    _BasisEval2D{T}(bufs1_1, dr.V1[1], V1_1),
                    _BasisEval2D{T}(bufs1_2, dr.V1[2], V1_2))
                @test p1 isa Vector{T}
                @test norm(p1 - v1) <= T(64) * eps(T) * max(norm(v1), one(T))

                w2 = randn(rng, T, nbasis(dr.V2))
                W2 = reshape(w2, size(dr.V2))
                bufs2 = (Vector{T}(undef, local_width(bases(dr.V2)[1])),
                    Vector{T}(undef, local_width(bases(dr.V2)[2])))
                p2 = project_2form(dr, _BasisEval2D{T}(bufs2, dr.V2, W2))
                @test p2 isa Vector{T}
                @test norm(p2 - w2) <= T(64) * eps(T) * max(norm(w2), one(T))

                # Commuting diagrams on compatible smooth functions
                fx, dfx = _axis_fn(boundary(b0x), ax, bx_end, 1)
                fy, dfy = _axis_fn(boundary(b0y), ay, by_end, 2)
                pi0 = project_0form(dr, _Prod2D(fx, fy, one(T)))
                @test pi0 isa Vector{T}

                gx, dgx = _axis_fn(boundary(b0x), ax, bx_end, 2)
                gy, dgy = _axis_fn(boundary(b0y), ay, by_end, 1)
                hx = _Trig1D(ax, T(2π) / (bx_end - ax), zero(T), one(T), T(0.7))
                hy = _Trig1D(ay, T(2π) / (by_end - ay), one(T), zero(T), T(0.6))

                if form === :curl
                    pi1_grad = project_1form(dr,
                        _Prod2D(dfx, fy, one(T)),
                        _Prod2D(fx, dfy, one(T)))
                    @test pi1_grad isa Vector{T}
                    Gpi0 = dr.G * pi0
                    @test norm(pi1_grad - Gpi0) <=
                          T(64) * eps(T) * max(norm(Gpi0), one(T))

                    # Compatible 1-form v = (vx, vy) with vx vanishing on Dirichlet y, vy on Dirichlet x
                    pi1_v = project_1form(dr,
                        _Prod2D(hx, gy, one(T)),
                        _Prod2D(gx, hy, one(T)))
                    pi2_rot = project_2form(dr,
                        _SumProd2D(dgx, hy, hx, dgy, -one(T)))
                    @test pi2_rot isa Vector{T}
                    Cpi1 = dr.C * pi1_v
                    @test norm(pi2_rot - Cpi1) <=
                          T(64) * eps(T) * max(norm(Cpi1), one(T))
                else
                    pi1_curl = project_1form(dr,
                        _Prod2D(fx, dfy, one(T)),
                        _Prod2D(dfx, fy, -one(T)))
                    @test pi1_curl isa Vector{T}
                    Gpi0 = dr.G * pi0
                    @test norm(pi1_curl - Gpi0) <=
                          T(64) * eps(T) * max(norm(Gpi0), one(T))

                    # Compatible 1-form v = (vx, vy) with vx vanishing on Dirichlet x, vy on Dirichlet y
                    pi1_v = project_1form(dr,
                        _Prod2D(gx, hy, one(T)),
                        _Prod2D(hx, gy, one(T)))
                    pi2_div = project_2form(dr,
                        _SumProd2D(dgx, hy, hx, dgy, one(T)))
                    @test pi2_div isa Vector{T}
                    Cpi1 = dr.C * pi1_v
                    @test norm(pi2_div - Cpi1) <=
                          T(64) * eps(T) * max(norm(Cpi1), one(T))
                end
            end
        end
    end

    # Keyword argument effects (nq, dmax, nq_proj)
    V_kw = BSplineBasis(UniformMesh(5, 0.0 .. 1.0), 2) ⊗
           BSplineBasis(UniformMesh(4, 0.0 .. 1.0), 2)
    dr_kw = DeRhamComplex(V_kw; nq = (4, 5), dmax = 2, nq_proj = 10)
    @test quadrature_grid_size(dr_kw.Q0) == (20, 20)
    @test quadrature_grid_size(dr_kw.Q2) == (20, 20)
    @test size(basis_values(quadratures(dr_kw.Q0)[1], 2), 1) == nbasis(bases(V_kw)[1])
    @test length(dr_kw.hx_nodes[1]) == 10
    dr_kw_int = DeRhamComplex(V_kw; nq = 4, dmax = 0)
    @test quadrature_grid_size(dr_kw_int.Q0) == (20, 16)
    @test_throws r"^ArgumentError: derivatives up to order 0 were tabulated" basis_values(
        quadratures(dr_kw_int.Q0)[1], 1)

    # Periodic histopolation wraps all quadrature nodes onto the domain [a, b]
    m_per = UniformMesh(6, 0.2 .. 1.4)
    dr_per = DeRhamComplex(BSplineBasis(m_per, 3, Periodic()) ⊗
                           BSplineBasis(m_per, 3, Periodic()))
    @test all(all(x -> 0.2 ≤ x ≤ 1.4, xs) for xs in dr_per.hx_nodes)
    @test all(all(y -> 0.2 ≤ y ≤ 1.4, ys) for ys in dr_per.hy_nodes)
    guarded_f(x, y) = (0.2 ≤ x ≤ 1.4 && 0.2 ≤ y ≤ 1.4) ?
                      sin(2π * (x - 0.2) / 1.2) * cos(2π * (y - 0.2) / 1.2) :
                      throw(DomainError((x, y), "outside periodic domain"))
    @test length(project_2form(dr_per, guarded_f)) == nbasis(dr_per.V2)

    # Error guards on DeRhamComplex
    m = UniformMesh(6, 0.0 .. 1.0)
    b2 = BSplineBasis(m, 2)
    b0_deg0 = BSplineBasis(m, 0)
    @test_throws r"^ArgumentError: DeRhamComplex form must be :curl or :div" DeRhamComplex(
        b2 ⊗ b2; form = :grad)
    @test_throws r"^ArgumentError: DeRhamComplex requires degree p ≥ 1 on every axis" DeRhamComplex(b0_deg0 ⊗
                                                                                                    b2)
    @test_throws r"^ArgumentError: DeRhamComplex requires degree p ≥ 1 on every axis" DeRhamComplex(b2 ⊗
                                                                                                    b0_deg0)
    @test_throws r"^ArgumentError: MSplineBasis cannot be constructed from another MSplineBasis" DeRhamComplex(MSplineBasis(
        m, 2) ⊗ b2)
    @test_throws r"^ArgumentError: DeRhamComplex supports only Periodic\(\), Free\(\), and Dirichlet\(\)" DeRhamComplex(BSplineBasis(
        m, 3, Neumann()) ⊗ b2)
    @test_throws r"^ArgumentError: DeRhamComplex supports only Periodic\(\), Free\(\), and Dirichlet\(\)" DeRhamComplex(b2 ⊗
                                                                                                                        BSplineBasis(
        m, 3, Natural()))
    @test_throws r"^ArgumentError: DeRhamComplex supports only Periodic\(\), Free\(\), and Dirichlet\(\)" DeRhamComplex(BSplineBasis(
        m, 3, Robin(1.0, 2.0)) ⊗ b2)
    @test_throws r"^ArgumentError: DeRhamComplex supports only Periodic\(\), Free\(\), and Dirichlet\(\)" DeRhamComplex(b2 ⊗
                                                                                                                        BSplineBasis(
        m, 3, Constraint(0.0, 0.0, 0.0, 1.0)))
    @test_throws r"^ArgumentError: DeRhamComplex requires dmax ≥ 0" DeRhamComplex(b2 ⊗ b2; dmax = -1)
    @test_throws r"^ArgumentError: DeRhamComplex requires nq ≥ 1" DeRhamComplex(b2 ⊗ b2; nq = 0)
    @test_throws r"^ArgumentError: DeRhamComplex requires nq ≥ 1 on every axis" DeRhamComplex(
        b2 ⊗ b2; nq = (2, 0))
    @test_throws r"^ArgumentError: DeRhamComplex expects nq to be nothing, an Integer, or a 2-tuple" DeRhamComplex(
        b2 ⊗ b2; nq = (2, 3, 4))
    @test_throws r"^ArgumentError: DeRhamComplex requires nq_proj ≥ 1" DeRhamComplex(
        b2 ⊗
        b2; nq_proj = 0)
    @test_throws r"^ArgumentError: DeRhamComplex expects nq_proj to be nothing or a positive Integer" DeRhamComplex(
        b2 ⊗ b2; nq_proj = 2.5)
end

@testset "Incidence sign-perturbation negative controls" begin
    rng = Xoshiro(20261205)
    V0 = BSplineBasis(UniformMesh(5, 0.0 .. 1.0), 2, Periodic()) ⊗
         BSplineBasis(UniformMesh(4, 0.0 .. 1.0), 3, Dirichlet())
    for form in (:curl, :div)
        dr = DeRhamComplex(V0; form = form)
        n1_1 = nbasis(dr.V1[1])
        G1, G2 = dr.G[1:n1_1, :], dr.G[(n1_1 + 1):end, :]
        C1, C2 = dr.C[:, 1:n1_1], dr.C[:, (n1_1 + 1):end]
        u0 = randn(rng, nbasis(dr.V0))
        U0 = reshape(u0, size(dr.V0))
        v1 = randn(rng, n1_1 + nbasis(dr.V1[2]))
        V1_1 = reshape(v1[1:n1_1], size(dr.V1[1]))
        V1_2 = reshape(v1[(n1_1 + 1):end], size(dr.V1[2]))
        pt = (0.37, 0.61)

        # Perturb each block sign of G and C
        for G_bad in (vcat(-G1, G2), vcat(G1, -G2))
            @test nnz(dropzeros(dr.C * G_bad)) > 0
            gu = G_bad * u0
            g1 = evaluate(dr.V1[1], reshape(gu[1:n1_1], size(dr.V1[1])), pt)
            g2 = evaluate(dr.V1[2], reshape(gu[(n1_1 + 1):end], size(dr.V1[2])), pt)
            dux = evaluate(dr.V0, U0, pt, (1, 0))
            duy = evaluate(dr.V0, U0, pt, (0, 1))
            err = form === :curl ?
                  max(abs(dux - g1), abs(duy - g2)) :
                  max(abs(duy - g1), abs(-dux - g2))
            @test err > 1e-2
        end
        for C_bad in (hcat(-C1, C2), hcat(C1, -C2))
            @test nnz(dropzeros(C_bad * dr.G)) > 0
            cv = evaluate(dr.V2, reshape(C_bad * v1, size(dr.V2)), pt)
            exact = form === :curl ?
                    evaluate(dr.V1[2], V1_2, pt, (1, 0)) -
                    evaluate(dr.V1[1], V1_1, pt, (0, 1)) :
                    evaluate(dr.V1[1], V1_1, pt, (1, 0)) +
                    evaluate(dr.V1[2], V1_2, pt, (0, 1))
            @test abs(exact - cv) > 1e-2
        end
    end
end

@testset "Asymmetric Dirichlet p ≥ 3 must-fail transposed-grid control" begin
    for T in (Float64, Float32)
        u_exact(x, y) = x * (one(T) - x) * y^2 * (one(T) - y)
        dux_exact(x, y) = (one(T) - T(2) * x) * y^2 * (one(T) - y)
        duy_exact(x, y) = x * (one(T) - x) * (T(2) * y - T(3) * y^2)

        # Asymmetric mesh nx != ny with Dirichlet() and degree p = 3
        bx = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 3, Dirichlet())
        by = BSplineBasis(UniformMesh(7, zero(T) .. one(T)), 3, Dirichlet())
        V0 = bx ⊗ by
        V0_T = by ⊗ bx  # transposed axes

        for form in (:curl, :div)
            dr = DeRhamComplex(V0; form = form)
            c0 = project_0form(dr, u_exact)
            @test eltype(c0) === T
            C0 = reshape(c0, size(dr.V0))
            Gu = dr.G * c0
            n1_1 = nbasis(dr.V1[1])
            Gu1 = reshape(Gu[1:n1_1], size(dr.V1[1]))
            Gu2 = reshape(Gu[(n1_1 + 1):end], size(dr.V1[2]))

            # True grid reproduces exact polynomial u and its derivatives to machine precision
            max_err = zero(T)
            max_err_transposed = zero(T)
            C0_T = permutedims(C0)
            for (x, y) in ((T(0.23), T(0.71)), (T(0.67), T(0.31)), (T(0.19), T(0.83)))
                val = evaluate(dr.V0, C0, (x, y))
                max_err = max(max_err, abs(val - u_exact(x, y)))
                g1 = evaluate(dr.V1[1], Gu1, (x, y))
                g2 = evaluate(dr.V1[2], Gu2, (x, y))
                if form === :curl
                    max_err = max(max_err, abs(g1 - dux_exact(x, y)), abs(g2 -
                                                                          duy_exact(x, y)))
                else
                    max_err = max(max_err, abs(g1 - duy_exact(x, y)), abs(g2 +
                                                                          dux_exact(x, y)))
                end

                # Must-fail control: transposed coefficient matrix on transposed grid
                val_T = evaluate(V0_T, C0_T, (x, y))
                max_err_transposed = max(max_err_transposed, abs(val_T - u_exact(x, y)))
            end
            tol = T(64) * eps(T)
            @test max_err <= tol
            @test max_err_transposed > T(1e-2)
        end
    end
end
