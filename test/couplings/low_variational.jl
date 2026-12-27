using MultisymplecticIntegrators
using Test

@testset "LowVariationalCoupling tol validation" begin
    @test_throws r"^ArgumentError: tol must be a finite positive real or nothing, not Bool$" LowVariationalCoupling(;
        tol = true)
    @test_throws r"^ArgumentError: tol must be a finite positive real or nothing, not Bool$" LowVariationalCoupling(;
        tol = false)
    @test_throws r"^ArgumentError: tol must be a finite positive real or nothing, not Bool$" LowVariationalCoupling(
        :midpoint, true, 40, 0, 1)
    @test_throws r"^ArgumentError: tol must be a finite positive real or nothing, not Bool$" LowVariationalCoupling(
        :midpoint, false, 40, 0, 1)

    @test LowVariationalCoupling(; tol = nothing).tol === nothing
    @test LowVariationalCoupling(; tol = 1.0e-10).tol === 1.0e-10
    @test LowVariationalCoupling(; tol = 1.0f-5).tol === 1.0f-5
    @test LowVariationalCoupling(; tol = 1 // 1000).tol === 1.0e-3
end
