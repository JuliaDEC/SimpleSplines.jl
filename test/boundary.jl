using SimpleSplines
using Test

@testset "$(rpad("Boundary Condition Tests",80))" begin
    @testset "$(rpad("coefficients and order",76))" begin
        @test constraint_coefficients(Free()) === nothing
        @test constraint_coefficients(Periodic()) === nothing
        @test constraint_coefficients(Dirichlet()) == (1,)
        @test constraint_coefficients(Neumann()) == (0, 1)
        @test constraint_coefficients(Natural()) == (0, 0, 1)
        @test constraint_coefficients(Robin(2.0, 3.0)) == (2.0, 3.0)
        @test constraint_coefficients(Constraint(1, 0, -2)) == (1, 0, -2)

        @test nconstraints(Free()) == 0
        @test nconstraints(Periodic()) == 0
        @test nconstraints(Dirichlet()) == 1
        @test nconstraints(Neumann()) == 1
        @test nconstraints(Natural()) == 1
        @test nconstraints(Robin(1.0, 1.0)) == 1

        # the order is the highest derivative that actually appears, so a Robin condition
        # with a zero derivative coefficient is a Dirichlet condition and costs the same
        @test constraint_order(Free()) == -1
        @test constraint_order(Periodic()) == -1
        @test constraint_order(Dirichlet()) == 0
        @test constraint_order(Neumann()) == 1
        @test constraint_order(Natural()) == 2
        @test constraint_order(Robin(1.0, 2.0)) == 1
        @test constraint_order(Robin(1.0, 0.0)) == 0
        @test constraint_order(Constraint(0, 0, 0, 1)) == 3
    end

    @testset "$(rpad("construction errors",76))" begin
        @test_throws ArgumentError Robin(0, 0)
        @test_throws ArgumentError Constraint(0, 0)
        @test_throws ArgumentError Constraint(0.0)
        # no coefficients at all: its own method, because `NTuple{0,T}` cannot bind `T`
        @test_throws ArgumentError Constraint()
        @test_throws ArgumentError Constraint(())
    end

    @testset "$(rpad("specification",76))" begin
        @test boundary_conditions(Dirichlet()) == (Dirichlet(), Dirichlet())
        @test boundary_conditions(Free()) == (Free(), Free())
        @test boundary_conditions(Periodic()) === Periodic()
        @test boundary_conditions((Dirichlet(), Neumann())) == (Dirichlet(), Neumann())

        # symbol sugar
        @test boundary_conditions(:dirichlet) == (Dirichlet(), Dirichlet())
        @test boundary_conditions(:periodic) === Periodic()
        @test boundary_conditions((:dirichlet, :neumann)) == (Dirichlet(), Neumann())
        @test boundary_conditions((:free, Natural())) == (Free(), Natural())

        # Periodic identifies the two ends, so it is not a per-end condition
        @test_throws r"^ArgumentError: Periodic identifies the two ends of the domain, so it cannot be given for one end only; pass `Periodic\(\)` for the whole axis$" boundary_conditions((
            Periodic(), Dirichlet()))
        # given for both ends, it is one condition on the axis, not a pair
        @test_throws r"^ArgumentError: Periodic identifies the two ends of the domain, so it is one condition on the axis rather than a pair; pass `Periodic\(\)` instead of `\(Periodic\(\), Periodic\(\)\)`$" boundary_conditions((
            :periodic, :periodic))
    end

    @testset "$(rpad("refused and unknown symbols fail loudly",76))" begin
        # :natural means u'' = 0, and a "natural" basis can also mean the unconstrained clamped
        # one, Free(). The capitalised form is rejected with both spelled out.
        e = try
            BoundaryCondition(:Natural)
        catch err
            err
        end
        @test e isa ArgumentError
        @test occursin("Free()", e.msg)

        @test_throws r"^ArgumentError: boundary condition :nothing is not accepted: " BoundaryCondition(:nothing)
        @test_throws r"^ArgumentError: boundary condition :Dirichlet is not accepted: " BoundaryCondition(:Dirichlet)
        @test_throws r"^ArgumentError: boundary condition :Periodic is not accepted: " BoundaryCondition(:Periodic)
        @test_throws r"^ArgumentError: unknown boundary condition :bogus; " BoundaryCondition(:bogus)

        # the error names the accepted set
        e2 = try
            BoundaryCondition(:bogus)
        catch err
            err
        end
        @test occursin(":dirichlet", e2.msg)
    end

    @testset "$(rpad("which basis a condition selects",76))" begin
        m = UniformMesh(8, 0 .. 1)
        @test BSplineBasis(m, 3) isa BSplineBasis
        @test BSplineBasis(m, 3, Free()) isa BSplineBasis
        @test BSplineBasis(m, 3, (Free(), Free())) isa BSplineBasis
        @test BSplineBasis(m, 3, Periodic()) isa PeriodicBSplineBasis
        @test BSplineBasis(m, 3, :periodic) isa PeriodicBSplineBasis
        @test BSplineBasis(m, 3, Dirichlet()) isa RecombinedBSplineBasis
        @test BSplineBasis(m, 3, (Dirichlet(), Free())) isa RecombinedBSplineBasis
        @test BSplineBasis(m, 3, :dirichlet) isa RecombinedBSplineBasis

        @test boundary(BSplineBasis(m, 3)) == (Free(), Free())
        @test boundary(BSplineBasis(m, 3, Periodic())) === Periodic()
        @test boundary(BSplineBasis(m, 3, (Dirichlet(), Neumann()))) ==
              (Dirichlet(), Neumann())
    end

    @testset "$(rpad("rejected combinations",76))" begin
        # a condition of order above the degree constrains nothing
        @test_throws ArgumentError BSplineBasis(UniformMesh(8, 0 .. 1), 1, Natural())
        @test_throws ArgumentError BSplineBasis(UniformMesh(8, 0 .. 1), 0, Neumann())
        # too few functions for both ends
        @test_throws ArgumentError BSplineBasis(UniformMesh(1, 0 .. 1), 0, Dirichlet())

        # The end blocks are disjoint here, but the constraints still consume every function
        # and leave a basis spanning {0} -- which answered the whole interface silently.
        @test_throws ArgumentError BSplineBasis(UniformMesh(1, 0 .. 1), 1, Dirichlet())
        @test_throws ArgumentError BSplineBasis(UniformMesh(2, 0 .. 1), 0, Dirichlet())
        @test_throws ArgumentError BSplineBasis(UniformMesh(1, 0 .. 1), 0,
            (Dirichlet(), Free()))
        # one function survives, so this is the smallest basis that is still legal
        @test nbasis(BSplineBasis(UniformMesh(3, 0 .. 1), 0, Dirichlet())) == 1

        # Periodic is not a condition on an end. It imposes no local constraint, so without
        # the check it would recombine as Free does and give back the clamped basis under a
        # name saying it is periodic.
        parent = BSplineBasis(UniformMesh(8, 0 .. 1), 3)
        @test_throws ArgumentError RecombinedBSplineBasis(parent, Periodic(), Dirichlet())
        @test_throws ArgumentError RecombinedBSplineBasis(parent, Dirichlet(), Periodic())
        @test_throws ArgumentError RecombinedBSplineBasis(parent, Periodic(), Periodic())
    end

    @testset "$(rpad("show",76))" begin
        @test string(Free()) == "Free()"
        @test string(Dirichlet()) == "Dirichlet()"
        @test string(Robin(1.0, 2.0)) == "Robin(1.0, 2.0)"
        @test string(Constraint(1, 0, 2)) == "Constraint(1, 0, 2)"
    end
end
