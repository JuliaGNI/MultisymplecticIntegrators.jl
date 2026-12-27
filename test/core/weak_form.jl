using MultisymplecticIntegrators
using SimpleSplines: BSplineBasis, GeneralMesh, SplineQuadrature, UniformMesh, (..)
using Test

const M = MultisymplecticIntegrators

@testset "AxisTabulation cell-width validation" begin
    @testset "subnormal cell widths refused, $T" for T in (Float64, Float32)
        hi_sub = T === Float64 ? 4.94e-322 : 1.4f-43
        for hi in (hi_sub, 2 * floatmin(T))
            b = BSplineBasis(UniformMesh(4, zero(T) .. hi), 2)
            @test_throws r"^ArgumentError: AxisTabulation: cell 1 has width " M.AxisTabulation(
                b, 2)
            sq = SplineQuadrature(b; nq = 3)
            @test_throws r"^ArgumentError: AxisTabulation: cell 1 has width " M.AxisTabulation(sq)
        end

        # Non-uniform mesh where cell 1 is normal and cell 2 is subnormal
        b_gen = BSplineBasis(GeneralMesh(T[-1.0, 0.0, floatmin(T) / 2]), 2)
        @test_throws r"^ArgumentError: AxisTabulation: cell 2 has width " M.AxisTabulation(
            b_gen, 2)

        # Positive controls: normal spans construct finite tabulations
        b_ok = BSplineBasis(UniformMesh(4, zero(T) .. one(T)), 2)
        t_direct = M.AxisTabulation(b_ok, 3)
        t_quad = M.AxisTabulation(SplineQuadrature(b_ok; nq = 3))
        @test all(isfinite, t_direct.value) && all(isfinite, t_direct.slope)
        @test all(isfinite, t_quad.value) && all(isfinite, t_quad.slope)
        @test isapprox(t_direct.value, t_quad.value; rtol = 8 * eps(T))
        @test isapprox(t_direct.slope, t_quad.slope; rtol = 8 * eps(T))

        b_small = BSplineBasis(UniformMesh(4, zero(T) .. 8 * floatmin(T)), 2)
        t_small = M.AxisTabulation(b_small, 2)
        @test all(isfinite, t_small.value) && all(isfinite, t_small.slope)
    end
end
