using GeometricBase: datatype, parameters, timespan, timestep
using MultisymplecticIntegrators
using MultisymplecticIntegrators: x_boundary
using SimpleSplines: Dirichlet, Free, Periodic
using Test

include("../helpers/testsetup.jl")

@testset "Separable Lagrangian PDE problem" begin
    @testset "the accessors at d = $d, $T" for d in 1:3, T in (Float64, Float32)

        sides = ntuple(μ -> (T(μ - 1) / 2, T(μ)), d)
        problem = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), T(0.9)), timestep = T(0.015), c = 0.5, m = 0.25, β = -1)
        @test problem isa SeparableLagrangianPDEProblem{d, T}
        @test datatype(problem) === T
        @test timespan(problem) === (zero(T), T(0.9))
        @test timestep(problem) === T(0.015)
        @test xspan(problem) === sides
        @test parameters(problem) ===
              (c = T(0.5), m = T(0.25), β = T(-1), trap = ntuple(_ -> zero(T), d))
        assert_no_upcast(timespan(problem)[1], T)
        assert_no_upcast(timestep(problem), T)
        assert_no_upcast(parameters(problem), T)
        foreach(side -> foreach(x -> assert_no_upcast(x, T), side), xspan(problem))
    end

    @testset "the defaults and integer sides" begin
        problem = SeparableLagrangianPDEProblem(; xspan = ((0, 1), (-1, 2)),
            timespan = (0.0, 1.0), timestep = 0.1)
        @test parameters(problem) === (c = 1.0, m = 0.0, β = 0.0, trap = (0.0, 0.0))
        # The edges c = 0 and m = 0 are accepted.
        @test parameters(SeparableLagrangianPDEProblem(; xspan = ((0, 1),),
            timespan = (0.0, 1.0), timestep = 0.1, c = 0, m = 0)) ===
              (c = 0.0, m = 0.0, β = 0.0, trap = (0.0,))
        @test xspan(problem) === ((0.0, 1.0), (-1.0, 2.0))
        # BigFloat is a concrete float, and the problem accepts it.
        big_problem = SeparableLagrangianPDEProblem(; xspan = ((0, 1),),
            timespan = (big"0.0", big"1.0"), timestep = 0.1)
        @test datatype(big_problem) === BigFloat
        # One step exactly fills the span.
        @test timestep(SeparableLagrangianPDEProblem(; xspan = ((0, 1),),
            timespan = (0.0, 0.5), timestep = 0.5)) === 0.5
    end

    @testset "the refused cases" begin
        good = (; xspan = ((0.0, 1.0), (0.0, 1.0)), timespan = (0.0, 1.0), timestep = 0.1)
        refused(r; kw...) = @test_throws r SeparableLagrangianPDEProblem(; good..., kw...)

        # The element type: a concrete float other than Float16.
        refused(r"^ArgumentError: the element type of timespan must be a float, got Int"; timespan = (
            0, 1))
        refused(r"^ArgumentError: the element type of timespan must be a float, got Bool";
            timespan = (false, true))
        refused(
            r"^ArgumentError: the element type of timespan must be concrete, got AbstractFloat";
            timespan = (0.0, 1.0f0))
        refused(r"^ArgumentError: Float16 problems are not supported";
            timespan = (Float16(0), Float16(1)))

        # The box.
        refused(r"^ArgumentError: xspan must hold at least one interval"; xspan = ())
        refused(r"^ArgumentError: xspan must be a tuple of intervals"; xspan = [(0.0, 1.0)])
        refused(r"^ArgumentError: xspan must increase, got 1\.0 to 0\.0"; xspan = (
            (0.0, 1.0), (1.0, 0.0)))
        refused(r"^ArgumentError: xspan must increase, got 0\.5 to 0\.5"; xspan = ((
            0.5, 0.5),))
        refused(r"^ArgumentError: xspan must be finite, got 0\.0 to Inf"; xspan = ((
            0.0, Inf),))
        refused(r"^ArgumentError: xspan must be finite, got NaN to 1\.0"; xspan = ((
            NaN, 1.0),))
        refused(r"^ArgumentError: xspan must hold two values"; xspan = ((0.0, 0.5, 1.0),))

        # The time span and the step.
        refused(r"^ArgumentError: timespan must increase, got 1\.0 to 0\.0"; timespan = (
            1.0, 0.0))
        refused(r"^ArgumentError: timespan must be finite, got 0\.0 to Inf"; timespan = (
            0.0, Inf))
        refused(r"^ArgumentError: timestep must be finite and positive, got 0\.0"; timestep = 0)
        refused(r"^ArgumentError: timestep must be finite and positive, got -0\.1"; timestep = -0.1)
        refused(r"^ArgumentError: timestep must be finite and positive, got Inf"; timestep = Inf)
        refused(r"^ArgumentError: timestep must be finite and positive, got NaN"; timestep = NaN)
        refused(r"^ArgumentError: timestep must be a real number, not a Bool"; timestep = true)
        refused(r"^ArgumentError: timestep must be a real number, got String"; timestep = "0.1")
        refused(r"^ArgumentError: the time span \(0\.0, 1\.0\) holds no step of 2\.0"; timestep = 2.0)
        # A step count that an `Int` cannot hold.
        refused(
            r"^ArgumentError: the time span \(0\.0, 1\.0\) holds more steps of 1\.0e-300 than an Int counts";
            timestep = 1e-300)
        refused(
            r"^ArgumentError: the time span \(0\.0, 1\.0\) holds more steps of 5\.0e-324 than an Int counts";
            timestep = nextfloat(0.0))
        refused(
            r"^ArgumentError: the time span \(0\.0, 1\.7976931348623157e308\) holds more steps of 1\.0 than an Int counts";
            timespan = (0.0, floatmax(Float64)), timestep = 1.0)
        @test_throws r"^ArgumentError: the time span \(0\.0f0, 1\.0f0\) holds more steps of 1\.0e-30 than an Int counts" SeparableLagrangianPDEProblem(;
            good..., timespan = (0.0f0, 1.0f0), timestep = 1.0f-30)
        # The bound is strict: in BigFloat, a span of exactly typemax(Int) steps is refused, and
        # one step fewer is accepted.
        big_kw = (; xspan = ((big"0.0", big"1.0"),), timestep = big"1.0")
        @test_throws r"^ArgumentError: the time span \(0\.0, 9\.223372036854775807e\+?18\) holds more steps of 1\.0 than an Int counts" SeparableLagrangianPDEProblem(;
            big_kw..., timespan = (big"0.0", BigFloat(typemax(Int))))
        @test timespan(SeparableLagrangianPDEProblem(;
            big_kw..., timespan = (big"0.0", BigFloat(typemax(Int)) - 1))) ==
              (big"0.0", BigFloat(typemax(Int)) - 1)

        # The parameters of the density.
        refused(r"^ArgumentError: c must be finite and non-negative, got -1\.0"; c = -1)
        refused(r"^ArgumentError: m must be finite and non-negative, got -0\.5"; m = -0.5)
        refused(r"^ArgumentError: c must be finite and non-negative, got Inf"; c = Inf)
        refused(r"^ArgumentError: m must be finite and non-negative, got NaN"; m = NaN)
        refused(r"^ArgumentError: β must be finite, got Inf"; β = Inf)
        refused(r"^ArgumentError: β must be finite, got NaN"; β = NaN)
        # A parameter that is finite as given but overflows in the element type.
        @test_throws r"^ArgumentError: β must be finite, got Inf" SeparableLagrangianPDEProblem(;
            good..., timespan = (0.0f0, 1.0f0), β = 1e40)
        refused(r"^ArgumentError: c must be a real number, not a Bool"; c = true)
        refused(r"^ArgumentError: β must be a real number, not a Bool"; β = false)
        refused(r"^ArgumentError: m must be a real number, got String"; m = "1")
    end

    @testset "the boundary condition and the trap at d = $d, $T, $bc" for d in 1:3,
        T in (Float64, Float32), bc in (Periodic(), Dirichlet())
        sides = ntuple(μ -> (T(μ - 1) / 2, T(μ)), d)
        # A trap with a distinct value per axis, one of them zero.
        trap = ntuple(μ -> μ == 1 ? 0 : 1.5 * μ, d)
        problem = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), T(0.9)), timestep = T(0.015), c = 0.5, m = 0.25, β = -1,
            x_boundary = bc, trap)
        @test problem isa SeparableLagrangianPDEProblem{d, T}
        @test x_boundary(problem) === bc
        @test parameters(problem) === (c = T(0.5), m = T(0.25), β = T(-1), trap = T.(trap))
        assert_no_upcast(parameters(problem), T)
        @test xspan(problem) === sides
        # The defaults: a periodic box with no trap.
        default = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), T(0.9)), timestep = T(0.015))
        @test x_boundary(default) === Periodic()
        @test parameters(default).trap === ntuple(_ -> zero(T), d)
    end

    @testset "the refused boundary conditions and traps" begin
        good = (; xspan = ((0.0, 1.0), (0.0, 1.0)), timespan = (0.0, 1.0), timestep = 0.1)
        refused(r; kw...) = @test_throws r SeparableLagrangianPDEProblem(; good..., kw...)
        refused(
            r"^ArgumentError: x_boundary must be Periodic\(\) or Dirichlet\(\), got Free\(\)";
            x_boundary = Free())
        # The default trap reads the length of xspan only once xspan is a tuple.
        refused(r"^ArgumentError: xspan must be a tuple of intervals, got nothing";
            xspan = nothing)
        refused(r"^ArgumentError: trap must be a tuple of 2 values, got \(1,\)"; trap = (1,))
        refused(r"^ArgumentError: trap must be a tuple of 2 values, got \(0, 1, 2\)";
            trap = (0, 1, 2))
        refused(r"^ArgumentError: trap must be a tuple of 2 values, got \[0, 4\]";
            trap = [0, 4])
        refused(r"^ArgumentError: trap must be finite and non-negative, got -1\.0";
            trap = (0, -1))
        refused(r"^ArgumentError: trap must be finite and non-negative, got NaN";
            trap = (0, NaN))
        refused(r"^ArgumentError: trap must be finite and non-negative, got Inf";
            trap = (Inf, 0))
        refused(r"^ArgumentError: trap must be a real number, not a Bool"; trap = (0, true))
        refused(r"^ArgumentError: trap must be a real number, got String"; trap = (0, "1"))
        # A trap that is finite as given but overflows in the element type.
        @test_throws r"^ArgumentError: trap must be finite and non-negative, got Inf" SeparableLagrangianPDEProblem(;
            good..., timespan = (0.0f0, 1.0f0), trap = (0, 1e40))
        # The edge ω = 0 and an integer trap are accepted.
        @test parameters(SeparableLagrangianPDEProblem(; good..., trap = (0, 4))).trap ===
              (0.0, 4.0)
    end
end
