using LinearAlgebra
using QuadratureRules
using Random
using SimpleSplines
using SparseArrays
using Test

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
            bcs = (
                Periodic(),
                Free(),
                Dirichlet(),
                (Dirichlet(), Free()),
                (Free(), Dirichlet())
            )
            for bc in bcs, p in 1:4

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
                    @test op isa FactorizedMass{T}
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

    # Result-type rules on MSplineBasis.evaluate
    ms64 = MSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2)
    ms32 = MSplineBasis(UniformMesh(6, 0.0f0 .. 1.0f0), 2)
    @test typeof(evaluate(ms64, 1, 0.25f0, 0)) === Float32
    @test typeof(evaluate(ms32, 1, 0.25, 0)) === Float64
    @test typeof(evaluate(ms32, 1, 0, 0)) === Float32
    @test_throws BoundsError(ms64, 0) evaluate(ms64, 0, 0.25, 0)
    @test_throws BoundsError(ms64, nbasis(ms64) + 1) evaluate(ms64, nbasis(ms64) + 1, 0.25, 0)
    @test_throws r"^ArgumentError: the derivative order must be non-negative" evaluate(ms64, 1, 0.25, -1)

    # Zero-allocation evaluate_all! check (skipped where a run forces --check-bounds=yes)
    if Base.JLOptions().check_bounds != 1
        for ms_a in (MSplineBasis(UniformMesh(16, 0.0 .. 1.0), 2),
            MSplineBasis(UniformMesh(16, 0.0 .. 1.0), 2, Periodic()))
            buf = Vector{Float64}(undef, local_width(ms_a))
            @test _alloc_control(buf) > 0
            @test _eval_all_allocs(buf, ms_a, 0.37, 0) == 0
            @test _eval_all_allocs(buf, ms_a, 0.37, 1) == 0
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
            bx = BSplineBasis(mx, 2, Dirichlet())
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

            # Real and complex weighted_matrix (callable and vector forms)
            f_real(x) = T(1.3) + T(0.7) * cos(T(2) * x)
            f_cplx(x) = Complex{T}(f_real(x), T(0.4) * sin(T(3) * x))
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
            Q1d_a = TensorProductQuadrature(TensorProductBasis(bx); nq = (nq1,), dmax = (1,))
            Q1d_b = TensorProductQuadrature(TensorProductBasis(mx_sp); nq = (nq1,), dmax = (1,))
            @test mixed_matrix(Q1d_a, Q1d_b, (1,), (0,)) ≈ A01
            @test weighted_matrix(Q1d_a, Q1d_b, pt -> f_real(pt[1]), (1,), (0,)) ≈ W_r_fn

            # 2D TensorProductQuadrature via DeRhamComplex spaces (V0, V1, V2)
            by = BSplineBasis(my, 3, Periodic())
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
            g_real(pt) = T(0.8) + T(0.5) * sin(T(2) * pt[1]) * cos(T(3) * pt[2])
            g_cplx(pt) = Complex{T}(g_real(pt), T(0.3) * pt[1] - T(0.2) * pt[2])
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

    # Compatibility and derivative-order error guards (1D and 2D)
    m1 = UniformMesh(5, 0.0 .. 1.0)
    m2 = UniformMesh(6, 0.0 .. 1.0)
    b1 = BSplineBasis(m1, 2)
    b2 = BSplineBasis(m2, 2)
    q_a = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_b_mesh = SplineQuadrature(b2; nq = 3, dmax = 1)
    q_b_nq = SplineQuadrature(b1; nq = 4, dmax = 1)

    @test_throws r"^ArgumentError: quadratures must share the same mesh" mixed_matrix(q_a, q_b_mesh, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" mixed_matrix(
        q_a, q_b_nq, 0, 0)
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(q_a, q_a, -1, 0)
    @test_throws r"^ArgumentError: derivatives up to order" mixed_matrix(q_a, q_a, 0, 2)
    @test_throws r"^ArgumentError: quadratures must share the same mesh" weighted_matrix(
        q_a, q_b_mesh, sin, 0, 0)
    @test_throws r"^ArgumentError: quadratures must share the same quadrature order nq" weighted_matrix(
        q_a, q_b_nq, sin, 0, 0)
    @test_throws r"^DimensionMismatch: the coefficient was sampled at" weighted_matrix(
        q_a, q_a, ones(3), 0, 0)
    @test_throws r"^ArgumentError: weighted_matrix expects a callable or vector weight" weighted_matrix(
        q_a, q_a, 1, 0)

    # Mismatched node/weight arrays on same mesh and nq
    q_bad_x = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_bad_x.x[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature nodes" mixed_matrix(
        q_a, q_bad_x, 0, 0)
    q_bad_w = SplineQuadrature(b1; nq = 3, dmax = 1)
    q_bad_w.w[1] += 1e-3
    @test_throws r"^ArgumentError: quadratures must share the same quadrature weights" mixed_matrix(
        q_a, q_bad_w, 0, 0)

    # 2D error guards
    Q_a = TensorProductQuadrature(b1 ⊗ b1; nq = (3, 3), dmax = (1, 1))
    Q_b_mesh = TensorProductQuadrature(b2 ⊗ b1; nq = (3, 3), dmax = (1, 1))
    Q_b_nq = TensorProductQuadrature(b1 ⊗ b1; nq = (3, 4), dmax = (1, 1))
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

    bc_pairs = (
        (Periodic(), Periodic()),
        (Free(), Free()),
        (Dirichlet(), Dirichlet()),
        ((Dirichlet(), Free()), (Free(), Dirichlet())),
        (Periodic(), Dirichlet()),
        (Free(), Periodic())
    )

    for T in (Float64, Float32)
        for mkind in (:uniform, :graded)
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

            for (bcx, bcy) in bc_pairs
                # Sweep p in 1:4 on the main cases, and asymmetric (2, 3) on mixed BCs
                deg_pairs = (bcx == bcy && !(bcx isa Tuple)) ?
                            ((1, 1), (2, 2), (3, 3), (4, 4)) :
                            ((1, 2), (3, 2))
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
                        p0 = project_0form(dr, (x, y) -> evaluate!(bufs0, dr.V0, U0, (
                            x, y)))
                        @test p0 isa Vector{T}
                        @test norm(p0 - u0) <= T(64) * eps(T) * max(norm(u0), one(T))

                        bufs1_1 = (Vector{T}(undef, local_width(bases(dr.V1[1])[1])),
                            Vector{T}(undef, local_width(bases(dr.V1[1])[2])))
                        bufs1_2 = (Vector{T}(undef, local_width(bases(dr.V1[2])[1])),
                            Vector{T}(undef, local_width(bases(dr.V1[2])[2])))
                        p1 = project_1form(dr,
                            (x, y) -> evaluate!(bufs1_1, dr.V1[1], V1_1, (x, y)),
                            (x, y) -> evaluate!(bufs1_2, dr.V1[2], V1_2, (x, y)))
                        @test p1 isa Vector{T}
                        @test norm(p1 - v1) <= T(64) * eps(T) * max(norm(v1), one(T))

                        w2 = randn(rng, T, nbasis(dr.V2))
                        W2 = reshape(w2, size(dr.V2))
                        bufs2 = (Vector{T}(undef, local_width(bases(dr.V2)[1])),
                            Vector{T}(undef, local_width(bases(dr.V2)[2])))
                        p2 = project_2form(dr, (x, y) -> evaluate!(bufs2, dr.V2, W2, (
                            x, y)))
                        @test p2 isa Vector{T}
                        @test norm(p2 - w2) <= T(64) * eps(T) * max(norm(w2), one(T))

                        # Commuting diagrams on compatible smooth functions
                        fx, dfx = _axis_fn(boundary(b0x), ax, bx_end, 1)
                        fy, dfy = _axis_fn(boundary(b0y), ay, by_end, 2)
                        f0(x, y) = fx(x) * fy(y)
                        pi0 = project_0form(dr, f0)
                        @test pi0 isa Vector{T}

                        gx, dgx = _axis_fn(boundary(b0x), ax, bx_end, 2)
                        gy, dgy = _axis_fn(boundary(b0y), ay, by_end, 1)
                        hx = x -> cos(T(2π) * (x - ax) / (bx_end - ax)) + T(0.7)
                        hy = y -> sin(T(2π) * (y - ay) / (by_end - ay)) + T(0.6)

                        if form === :curl
                            pi1_grad = project_1form(dr,
                                (x, y) -> dfx(x) * fy(y),
                                (x, y) -> fx(x) * dfy(y))
                            @test pi1_grad isa Vector{T}
                            Gpi0 = dr.G * pi0
                            @test norm(pi1_grad - Gpi0) <=
                                  T(64) * eps(T) * max(norm(Gpi0), one(T))

                            # Compatible 1-form v = (vx, vy) with vx vanishing on Dirichlet y, vy on Dirichlet x
                            pi1_v = project_1form(dr, (x, y) -> hx(x) * gy(y), (
                                x, y) -> gx(x) * hy(y))
                            pi2_rot = project_2form(dr, (x, y) -> dgx(x) * hy(y) -
                                                                  hx(x) * dgy(y))
                            @test pi2_rot isa Vector{T}
                            Cpi1 = dr.C * pi1_v
                            @test norm(pi2_rot - Cpi1) <=
                                  T(64) * eps(T) * max(norm(Cpi1), one(T))
                        else
                            pi1_curl = project_1form(dr,
                                (x, y) -> fx(x) * dfy(y),
                                (x, y) -> -dfx(x) * fy(y))
                            @test pi1_curl isa Vector{T}
                            Gpi0 = dr.G * pi0
                            @test norm(pi1_curl - Gpi0) <=
                                  T(64) * eps(T) * max(norm(Gpi0), one(T))

                            # Compatible 1-form v = (vx, vy) with vx vanishing on Dirichlet x, vy on Dirichlet y
                            pi1_v = project_1form(dr, (x, y) -> gx(x) * hy(y), (
                                x, y) -> hx(x) * gy(y))
                            pi2_div = project_2form(dr, (x, y) -> dgx(x) * hy(y) +
                                                                  hx(x) * dgy(y))
                            @test pi2_div isa Vector{T}
                            Cpi1 = dr.C * pi1_v
                            @test norm(pi2_div - Cpi1) <=
                                  T(64) * eps(T) * max(norm(Cpi1), one(T))
                        end
                    end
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
