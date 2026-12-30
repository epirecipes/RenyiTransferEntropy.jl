# Mechanistic epidemic benchmark simulators for ground-truth validation of RTE

"""
    simulate_uncoupled_seasonal_sir(; nweeks=520, N=100_000, seed=42)

Simulate an independent 52-week sinusoidal meteorological series `M` and an independent
seasonally forced stochastic discrete-time SIR incidence series `I`.
True mechanistic causal coupling between `M` and `I` is strictly zero; they share only a 52-week period.
"""
function simulate_uncoupled_seasonal_sir(; nweeks::Int=520, N::Int=100_000, seed::Int=42)
    nweeks >= 10 || throw(ArgumentError("nweeks must be >= 10."))
    N >= 100 || throw(ArgumentError("Population N must be >= 100."))
    rng = MersenneTwister(seed)
    burn = 104
    tot = nweeks + burn

    M = zeros(Float64, tot)
    I_cases = zeros(Float64, tot)

    S = Float64(round(Int, 0.35 * N))
    I = 50.0
    β0 = 1.65
    amp = 0.28
    μ = 1.0 / (52.0 * 4.0)

    for t in 1:tot
        prev_noise = t == 1 ? 0.0 : (M[t - 1] - sin(2π * (t - 1) / 52.0))
        M[t] = sin(2π * t / 52.0) + 0.5 * prev_noise + 0.25 * randn(rng)

        βt = β0 * (1.0 + amp * cos(2π * t / 52.0 + 0.4))
        λ = clamp(βt * (I + 0.5) / N, 0.0, 0.95)
        mean_new = max(0.5, S * (1.0 - exp(-λ)))
        new_I = clamp(round(mean_new + sqrt(mean_new * 1.5) * randn(rng)), 0.0, S)
        S = clamp(S - new_I + μ * (N - S), 1.0, Float64(N))
        I = max(1.0, new_I)
        I_cases[t] = new_I
    end

    idx = (burn + 1):tot
    return (covariate=M[idx], cases=I_cases[idx], period=52)
end

"""
    simulate_forced_tsir(; nweeks=520, lag=4, forcing=:linear, strength=0.45, N=100_000, seed=42)

Simulate a stochastic TSIR epidemic where transmission rate responds to an exogenous
covariate `M` at exact lag `lag`:
- `forcing = :linear`: smooth response `f(m) = m`
- `forcing = :threshold_tail`: extreme-tail trigger `f(m) = m > 1.45 ? 2.4 * (m - 1.45) : 0.0`
- `forcing = :hump`: nonlinear quadratic thermal optimum `f(m) = 0.8 - 0.65 * m^2`
"""
function simulate_forced_tsir(;
    nweeks::Int=520,
    lag::Int=4,
    forcing::Symbol=:linear,
    strength::Real=0.45,
    N::Int=100_000,
    seed::Int=42,
)
    nweeks >= 10 || throw(ArgumentError("nweeks must be >= 10."))
    lag >= 1 || throw(ArgumentError("lag must be >= 1."))
    N >= 100 || throw(ArgumentError("Population N must be >= 100."))
    rng = MersenneTwister(seed)
    burn = 104
    tot = nweeks + burn

    M = zeros(Float64, tot)
    for t in 2:tot
        M[t] = 0.35 * M[t - 1] + sqrt(1 - 0.35^2) * randn(rng)
    end

    I_cases = zeros(Float64, tot)
    S = 0.40 * N
    I = 40.0
    α = 0.94
    β0 = 2.15
    waning = 1.0 / 60.0

    for t in 1:tot
        m_lag = t > lag ? M[t - lag] : 0.0
        fval = if forcing == :linear
            m_lag
        elseif forcing == :threshold_tail
            m_lag > 1.45 ? 2.4 * (m_lag - 1.45) : 0.0
        elseif forcing == :hump
            0.8 - 0.65 * m_lag^2
        else
            throw(ArgumentError("Unknown forcing=$forcing"))
        end

        βt = β0 * exp(Float64(strength) * fval)
        mean_new = clamp(βt * (S / N) * (I^α) + 1.5, 0.5, S)
        new_I = clamp(round(mean_new + sqrt(mean_new * 1.2) * randn(rng)), 0.0, S)
        S = clamp(S - new_I + waning * (N - S), 1.0, Float64(N))
        I = max(1.0, new_I)
        I_cases[t] = new_I
    end

    idx = (burn + 1):tot
    return (covariate=M[idx], cases=I_cases[idx], true_lag=lag, forcing=forcing)
end

"""
    simulate_two_patch_epidemic(; ndays=300, lag=5, coupling=0.12, N=50_000, seed=42)

Simulate an asymmetric two-patch stochastic epidemic where Patch A seeds Patch B
at lag `lag` (`A -> B`), with zero reverse transmission (`B -> A = 0`).
"""
function simulate_two_patch_epidemic(;
    ndays::Int=300,
    lag::Int=5,
    coupling::Real=0.12,
    N::Int=50_000,
    seed::Int=42,
)
    ndays >= 10 || throw(ArgumentError("ndays must be >= 10."))
    lag >= 1 || throw(ArgumentError("lag must be >= 1."))
    Float64(coupling) >= 0.0 || throw(ArgumentError("coupling must be >= 0."))
    N >= 100 || throw(ArgumentError("Population N must be >= 100."))
    rng = MersenneTwister(seed)
    burn = 50
    tot = ndays + burn

    IA = zeros(Float64, tot)
    IB = zeros(Float64, tot)
    SA, SB = 0.5 * N, 0.6 * N
    a_prev, b_prev = 15.0, 2.0
    waning = 1.0 / 90.0

    for t in 1:tot
        burst = rand(rng) < 0.04 ? 2.2 : 1.0
        meanA = clamp(1.05 * burst * (SA / N) * (a_prev^0.92) + 1.0, 0.5, SA)
        newA = clamp(round(meanA + sqrt(meanA * 1.3) * randn(rng)), 0.0, SA)
        SA = clamp(SA - newA + waning * (N - SA), 1.0, Float64(N))
        a_prev = max(1.0, newA)
        IA[t] = newA

        imp = t > lag ? Float64(coupling) * IA[t - lag] : 0.0
        meanB = clamp(0.82 * (SB / N) * (b_prev^0.90) + imp + 0.2, 0.1, SB)
        newB = clamp(round(meanB + sqrt(meanB * 1.2) * randn(rng)), 0.0, SB)
        SB = clamp(SB - newB + waning * (N - SB), 1.0, Float64(N))
        b_prev = max(0.5, newB)
        IB[t] = newB
    end

    idx = (burn + 1):tot
    return (patchA=IA[idx], patchB=IB[idx], true_lag=lag)
end
