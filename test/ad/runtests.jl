using LogExpFunctions
using Enzyme
using ForwardDiff
using Test

@testset "logit ordinary derivatives" begin
    for T in (Float32, Float64), x in T[1e-8, 0.125, 0.25, 0.5, 0.875]
        dref = inv(x * (one(x) - x))
        @test ForwardDiff.derivative(logit, x) ≈ dref
        df, val = autodiff(ForwardWithPrimal, logit, Duplicated(x, one(x)))
        @test val ≈ logit(x)
        @test df ≈ dref
        (df,), val = autodiff(ReverseWithPrimal, logit, Active, Active(x))
        @test val ≈ logit(x)
        @test df ≈ dref
    end
end

# issue #128
@testset "logsumexp at ties" begin
    # `t` and `2t - 0.37` are exactly equal at `t = 0.37`
    x0 = 0.37
    dref = 1.5
    fs = (
        tuple = t -> logsumexp((t, 2t - 0.37)),
        vector = t -> logsumexp([t, 2t - 0.37]),
        generator = t -> logsumexp(x for x in (t, 2t - 0.37)),
        dims = t -> logsumexp([t 2t - 0.37]; dims=2)[1],
        # abstract eltype and > 1024 elements: combines partial sums
        abstract = t -> logsumexp(Number[fill(t, 1024); fill(2t - 0.37, 1024)]),
    )
    @testset "$name" for (name, f) in pairs(fs)
        y = f(x0)

        @test ForwardDiff.derivative(f, x0) ≈ dref

        df, val = autodiff(ForwardWithPrimal, f, Duplicated(x0, 1.0))
        @test val ≈ y
        @test df ≈ dref
        (df,), val = autodiff(ReverseWithPrimal, f, Active, Active(x0))
        @test val ≈ y
        @test df ≈ dref
    end
end

@testset "logaddexp at ties" begin
    # `t` and `2t - 0.37` are exactly equal at `t = 0.37`
    x0 = 0.37
    fs = (
        two_arguments = (t -> logaddexp(t, 2t - 0.37), 1.5),
        # log(2cosh(t)), whose derivative tanh(t) vanishes at t = 0
        symmetric = (t -> logaddexp(t - 0.37, 0.37 - t), 0.0),
    )
    @testset "$name" for (name, (f, dref)) in pairs(fs)
        y = f(x0)

        @test ForwardDiff.derivative(f, x0) ≈ dref

        df, val = autodiff(ForwardWithPrimal, f, Duplicated(x0, 1.0))
        @test val ≈ y
        @test df ≈ dref
        (df,), val = autodiff(ReverseWithPrimal, f, Active, Active(x0))
        @test val ≈ y
        @test df ≈ dref
    end
end
