using JET
using LinearAlgebra
using SimpleSplines
using SparseArrays
using Test

# Static optimisation analysis of the hot paths: every function of `src/` that a test file
# asserts with `@allocated`, at the concrete argument types those tests pass. A runtime
# dispatch on one of these paths is what the allocation tests measure only indirectly.
# Each further element type that a test outside `test/quality/` passes directly to the same
# method gets one line too; an element type that reaches it only through another function
# (`op \ b32` on a `CirculantMass{Float32}`, test/mass.jl) gets none.

if isdefined(JET, :JET_AVAILABLE) ? JET.JET_AVAILABLE : JET.JET_LOADABLE
    # test/integration/basis.jl: evaluate_all! on a free and a Dirichlet bounded basis and a periodic basis
    b = BSplineBasis(UniformMesh(32, -10 .. 10), 3)
    br = BSplineBasis(UniformMesh(32, -10 .. 10), 3, Dirichlet())
    bp = BSplineBasis(UniformMesh(32, 0 .. 2π), 3, Periodic())
    @test isempty(JET.get_reports(JET.report_opt(evaluate_all!,
        (Vector{Float64}, typeof(b), Float64, Int); target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate_all!,
        (Vector{Float64}, typeof(br), Float64, Int); target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate_all!,
        (Vector{Float64}, typeof(bp), Float64, Int); target_modules = (SimpleSplines,))))

    # test/tensorproduct.jl: evaluate on a tensor product of mixed axis types
    B = TensorProductBasis(
        BSplineBasis(UniformMesh(5, 0 .. 1), 1),
        BSplineBasis(UniformMesh(4, -1 .. 1), 2, Periodic()),
        BSplineBasis(UniformMesh(6, 2 .. 5), 3, Dirichlet()))
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(B), Array{Float64, 3}, NTuple{3, Float64});
        target_modules = (SimpleSplines,))))
    # test/integration/basis.jl: complex coefficients on a 2-D tensor product, with a derivative order
    B2 = BSplineBasis(UniformMesh(6, 0 .. 1), 3) ⊗ BSplineBasis(UniformMesh(5, 0 .. 1), 3)
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(B2), Matrix{ComplexF64}, NTuple{2, Float64}, NTuple{2, Int});
        target_modules = (SimpleSplines,))))

    # test/quadrature.jl: basis_integrals and l2_projection! on a uniform periodic basis
    q = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(16), 3))
    @test isempty(JET.get_reports(JET.report_opt(basis_integrals, (typeof(q),);
        target_modules = (SimpleSplines,))))
    q2 = SplineQuadrature(PeriodicBSplineBasis(UniformMesh(32, 2π), 3))
    @test isempty(JET.get_reports(JET.report_opt(l2_projection!,
        (Vector{Float64}, typeof(q2), Vector{Float64}); target_modules = (SimpleSplines,))))
    # test/quadrature.jl: complex samples on a graded periodic quadrature
    qc = SplineQuadrature(PeriodicBSplineBasis(GradedMesh(16, 2π), 3))
    @test isempty(JET.get_reports(JET.report_opt(l2_projection!,
        (Vector{ComplexF64}, typeof(qc), Vector{ComplexF64});
        target_modules = (SimpleSplines,))))

    # test/mass.jl: mass_solve! on a circulant operator; the deflated one of the `:project`
    # kernel has the same type, since the deflation is a stored zero factor, not a type
    opc = mass_operator(q2)
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (Vector{Float64}, typeof(opc), Vector{Float64}); target_modules = (SimpleSplines,))))

    # test/mass.jl: mass_solve! on each banded operator type that the banded testset builds
    banded = unique(typeof(mass_operator(SplineQuadrature(BSplineBasis(m, p, bc))))
    for p in 1:4, bc in (Free(), Dirichlet(), Neumann(), Robin(1.0, 2.0)),
    m in (UniformMesh(24, 0 .. 1), GradedMesh(24, 0 .. 1), RandomMesh(24, 0 .. 1)))
    @testset "$T" for T in banded
        @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
            (Vector{Float64}, T, Vector{Float64}); target_modules = (SimpleSplines,))))
    end

    # test/mass.jl: mass_solve! into a stride-2 view, on a banded and a circulant operator
    S2 = typeof(view(zeros(4), 1:2:4))
    opb = mass_operator(SplineQuadrature(BSplineBasis(UniformMesh(34, 0 .. 1), 3, Dirichlet())))
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (S2, typeof(opb), Vector{Float64}); target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (S2, typeof(opc), Vector{Float64}); target_modules = (SimpleSplines,))))

    # test/mass.jl: mass_solve! on a circulant operator of either precision with a real, a
    # stride-2, a Float32 and a complex argument, and on the cyclic banded operator of a
    # Float16 uniform periodic basis
    for T in (Float32, Float64)
        opT = mass_operator(SplineQuadrature(PeriodicBSplineBasis(
            UniformMesh(16, zero(T) .. one(T)), 3)))
        ST = typeof(view(zeros(T, 4), 1:2:4))
        for (Y, X) in ((Vector{T}, Vector{T}), (ST, ST), (Vector{T}, Vector{Float32}),
            (Vector{Complex{T}}, Vector{Complex{T}}))
            @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
                (Y, typeof(opT), X); target_modules = (SimpleSplines,))))
        end
    end
    op16 = mass_operator(SplineQuadrature(PeriodicBSplineBasis(
        UniformMesh(32, Float16(0) .. Float16(1)), 3)))
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (Vector{Float16}, typeof(op16), Vector{Float16}); target_modules = (SimpleSplines,))))

    # test/spectral.jl: mul! on a spectral operator of either precision, in one and three
    # dimensions, with a real and a complex symbol, at each argument type that the
    # dense-reference testset passes
    for T in (Float32, Float64), dims in ((16,), (4, 3, 5)),
        S in (T, Complex{T})
        N = length(dims)
        opS = SpectralOperator(ones(S, dims[1] ÷ 2 + 1, Base.tail(dims)...), dims)
        A = Array{T, N}
        V = Vector{T}
        SV = typeof(view(zeros(T, 4), 1:2:4))
        SA = typeof(view(zeros(T, ntuple(_ -> 4, N)...), 1:2:4,
            ntuple(_ -> Colon(), N - 1)...))
        AO = Array{T === Float32 ? Float64 : Float32, N}
        AC = Array{Complex{T}, N}
        VC = Vector{Complex{T}}
        AI = Array{Int, N}
        for (Y, X) in ((A, A), (V, V), (A, V), (V, A), (SV, SV), (A, SA), (A, AI), (A, AO),
            (AC, AC), (VC, VC), (AC, A))
            @test isempty(JET.get_reports(JET.report_opt(mul!,
                (Y, typeof(opS), X); target_modules = (SimpleSplines,))))
        end
    end

    # test/integration/workspaces.jl: the caller-held buffers and workspaces, on a periodic ×
    # clamped product, whose axes differ in type
    m8 = UniformMesh(8, 0 .. 1)
    for b1 in (BSplineBasis(m8, 3), BSplineBasis(m8, 3, Periodic()),
        BSplineBasis(m8, 3, Natural()))
        @test isempty(JET.get_reports(JET.report_opt(evaluate!,
            (Vector{Float64}, typeof(b1), Vector{Float64}, Float64, Int);
            target_modules = (SimpleSplines,))))
    end
    Bw = BSplineBasis(m8, 3, Periodic()) ⊗ BSplineBasis(UniformMesh(8, -1 .. 2), 3)
    qw = TensorProductQuadrature(Bw)
    @test isempty(JET.get_reports(JET.report_opt(evaluate!,
        (NTuple{2, Vector{Float64}}, typeof(Bw), Matrix{Float64}, NTuple{2, Float64},
            NTuple{2, Int}); target_modules = (SimpleSplines,))))
    workw = contract_workspace(qw, Float64)
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (Matrix{Float64}, typeof(mass_operator(qw)), Matrix{Float64}, typeof(workw.mass));
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(contract!,
        (Matrix{Float64}, typeof(qw), Matrix{Float64}, typeof(workw), NTuple{2, Int});
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(l2_projection!,
        (Matrix{Float64}, typeof(qw), Matrix{Float64}, typeof(workw));
        target_modules = (SimpleSplines,))))

    # test/derham.jl: MSplineBasis evaluation, KroneckerMass ldiv!, and DeRhamComplex projection helpers
    ms_free = MSplineBasis(m8, 2)
    ms_per = MSplineBasis(m8, 2, Periodic())
    @test isempty(JET.get_reports(JET.report_opt(evaluate_all!,
        (Vector{Float64}, typeof(ms_free), Float64, Int);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate_all!,
        (Vector{Float64}, typeof(ms_per), Float64, Int);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(ms_free), Int, Float64, Int);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(ms_free), Int, Float32, Int);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(ms_per), Int, Float64, Int);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(evaluate,
        (typeof(ms_per), Int, Float32, Int);
        target_modules = (SimpleSplines,))))
    ms_gr = MSplineBasis(GradedMesh(8, 0.0 .. 1.0), 2, Periodic())
    op_ms_proj = mass_operator(
        stiffness_matrix(SplineQuadrature(ms_gr)), ms_gr; kernel = :project)
    @test isempty(JET.get_reports(JET.report_opt(mass_solve!,
        (Vector{Float64}, typeof(op_ms_proj), Vector{Float64});
        target_modules = (SimpleSplines,))))

    V0_dr = BSplineBasis(m8, 2, Periodic()) ⊗ BSplineBasis(m8, 2, Dirichlet())
    dr_jet = DeRhamComplex(V0_dr; form = :curl)
    b_dir_jet = BSplineBasis(m8, 2, Dirichlet())
    m_dir_jet = MSplineBasis(b_dir_jet)
    b_per_jet = BSplineBasis(m8, 2, Periodic())
    m_per_jet = MSplineBasis(b_per_jet)
    # `Core.Typeof(Float64)` is the argument type of a call that passes `Float64`:
    # `Type{Float64}` up to Julia 1.13, `Core.TypeEgal{Float64}` from 1.14 on. A literal
    # `Type{Float64}` on 1.14 names a wider signature that no call compiles.
    @test isempty(JET.get_reports(JET.report_opt(SimpleSplines._build_projector_1d,
        (typeof(b_dir_jet), typeof(m_dir_jet), Int, Core.Typeof(Float64));
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(SimpleSplines._build_projector_1d,
        (typeof(b_per_jet), typeof(m_per_jet), Int, Core.Typeof(Float64));
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(
        (b0, m1, nq) -> SimpleSplines._build_projector_1d(b0, m1, nq, Float64),
        (typeof(b_dir_jet), typeof(m_dir_jet), Int);
        target_modules = (SimpleSplines,))))
    @test !occursin("broadcasted",
        string(only(code_lowered(SimpleSplines._build_projector_1d,
            (typeof(b_dir_jet), typeof(m_dir_jet), Int, Type{Float64})))))
    @test !occursin("broadcasted",
        string(only(code_lowered(SimpleSplines._build_projector_1d,
            (typeof(b_per_jet), typeof(m_per_jet), Int, Type{Float64})))))
    @test isempty(JET.get_reports(JET.report_opt(DeRhamComplex,
        (typeof(V0_dr),);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(V0 -> DeRhamComplex(V0; form = :div),
        (typeof(V0_dr),);
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(ldiv!,
        (Matrix{Float64}, typeof(dr_jet.Q1[1].mass), Matrix{Float64});
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(SimpleSplines._solve_2d_kron!,
        (typeof(dr_jet.I0x_lu), typeof(dr_jet.I0y_lu), Matrix{Float64});
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(project_0form,
        (typeof(dr_jet), typeof((x, y) -> x + y));
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(project_1form,
        (typeof(dr_jet), typeof((x, y) -> x), typeof((x, y) -> y));
        target_modules = (SimpleSplines,))))
    @test isempty(JET.get_reports(JET.report_opt(project_2form,
        (typeof(dr_jet), typeof((x, y) -> x * y));
        target_modules = (SimpleSplines,))))

    # test/cyclic_banded_lu.jl: lu! and ldiv! on CyclicBandedLU, in both complex element types
    for T in (ComplexF32, ComplexF64)
        @test isempty(JET.get_reports(JET.report_opt(lu!,
            (CyclicBandedLU{T}, SparseMatrixCSC{T, Int}); target_modules = (SimpleSplines,))))
        for B in (Vector{T}, Matrix{T})
            @test isempty(JET.get_reports(JET.report_opt(ldiv!,
                (CyclicBandedLU{T}, B); target_modules = (SimpleSplines,))))
        end
    end
else
    @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
end
