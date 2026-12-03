@testset "logit at small positive inputs" begin
    for T in (Float16, Float32, Float64)
        @testset "$T" begin
            tiny = nextfloat(zero(T))
            threshold = inv(floatmax(T))
            xs = unique(T[
                tiny, nextfloat(tiny), 16tiny,
                prevfloat(threshold), threshold, nextfloat(threshold),
                prevfloat(floatmin(T)), floatmin(T), nextfloat(floatmin(T)),
                eps(T), T(0.125), prevfloat(T(0.25)), T(0.25),
                nextfloat(T(0.25)), prevfloat(T(0.5)), T(0.5),
                nextfloat(T(0.5)), T(0.875), prevfloat(one(T)),
            ])
            for x in xs
                ref = setprecision(BigFloat, 256) do
                    b = BigFloat(x)
                    log(b) - log1p(-b)
                end
                y = @inferred logit(x)
                @test y isa T
                @test isfinite(y)
                @test abs(BigFloat(y) - ref) <= 2 * BigFloat(eps(y))
            end
            # The repair does not change endpoints or the domain behavior.
            @test logit(zero(T)) === T(-Inf)
            @test logit(one(T)) === T(Inf)
            @test_throws DomainError logit(-zero(T))
            @test_throws DomainError logit(-tiny)
            @test_throws DomainError logit(nextfloat(one(T)))
            @test isnan(logit(T(NaN)))
        end
    end

    @testset "BigFloat precision $bits" for bits in (128, 256, 512)
        setprecision(BigFloat, bits) do
            for x in (BigFloat(2)^(-2000), BigFloat(2)^(-200), BigFloat(1)/8)
                ref = setprecision(BigFloat, 2bits) do
                    b = BigFloat(x)
                    log(b) - log1p(-b)
                end
                y = logit(x)
                @test precision(y) == bits
                @test isfinite(y)
                @test abs(y - ref) <= 2eps(y)
            end
        end
    end
end
