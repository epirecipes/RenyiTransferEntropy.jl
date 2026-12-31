# Exact Rényi entropy and fast discrete joint-state histogram engine

const SHANNON_TOL = 1e-10
const NEAR_SHANNON_TOL = 1e-4

"""
    renyi_entropy(counts, n::Int, q::Real; base::Real=2.0) -> Float64

Compute the discrete order-`q` Rényi entropy in logarithmic base `base > 1`:
- For `abs(q - 1) < 1e-10`: Shannon entropy `-∑ p_i log_b(p_i)`.
- For `1e-10 <= abs(q - 1) < 1e-4`: cancellation-resistant `expm1`/`log1p` branch.
- For general `q > 0`: log-sum-exp stabilized `1 / (1 - q) * log_b(∑ p_i^q)` (overflow/underflow-safe
  even at large orders such as `q = 1000`).
"""
function renyi_entropy(counts, n::Int, q::Real; base::Real=2.0)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Rényi order q must be finite and strictly positive (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("Logarithm base must be finite and > 1 (got $base)."))
    n < 0 && throw(ArgumentError("Total count n must be non-negative (got $n)."))
    n == 0 && return NaN

    inv_logb = 1.0 / log(bf)
    inv_n = 1.0 / Float64(n)

    # Validate non-negative counts and check total consistency
    total_c = 0
    for c in values(counts)
        c < 0 && throw(ArgumentError("Histogram counts must be non-negative (got $c)."))
        total_c += c
    end
    total_c == 0 && return NaN
    total_c == n || throw(ArgumentError("Sum of counts ($total_c) does not match n ($n)."))

    if abs(qf - 1.0) < SHANNON_TOL
        h = 0.0
        for c in values(counts)
            if c > 0
                p = c * inv_n
                h -= p * log(p)
            end
        end
        return h * inv_logb
    elseif abs(qf - 1.0) < NEAR_SHANNON_TOL
        # Cancellation-resistant branch: sum(p_i^q) = 1 + sum(p_i * expm1((q - 1) * log(p_i)))
        ϵ = qf - 1.0
        delta = 0.0
        for c in values(counts)
            if c > 0
                p = c * inv_n
                delta += p * expm1(ϵ * log(p))
            end
        end
        return (-log1p(delta) / ϵ) * inv_logb
    else
        # Log-sum-exp stabilized evaluation of log(sum(p_i^q)) for arbitrary q > 0,
        # including extreme q (e.g. q = 1e308) where q * log(p) would otherwise overflow to -Inf.
        max_lp = -Inf
        for c in values(counts)
            if c > 0
                lp = log(c * inv_n)
                if lp > max_lp
                    max_lp = lp
                end
            end
        end
        amax = qf * max_lp
        if isfinite(amax)
            s = 0.0
            for c in values(counts)
                if c > 0
                    s += exp(qf * log(c * inv_n) - amax)
                end
            end
            return ((amax + log(s)) / (1.0 - qf)) * inv_logb
        else
            s = 0.0
            for c in values(counts)
                if c > 0
                    s += exp(qf * (log(c * inv_n) - max_lp))
                end
            end
            return ((-max_lp / (1.0 - 1.0 / qf)) + log(s) / (1.0 - qf)) * inv_logb
        end
    end
end

"""
    _joint_entropy_cols(cols::Vector{Vector{Int}}, q::Float64, logbase::Float64) -> Float64

Compute order-`q` Rényi entropy of the joint discrete rows represented by `cols`
(equal-length `Vector{Int}` columns of positive states). Uses an adaptive fast dense
counter for small state spaces (<= 4096 cells), lossless `UInt64` radix keys for
medium spaces, and `Dict{Vector{Int}, Int}` fallback for high-dimensional spaces.
"""
function _joint_entropy_cols(cols::Vector{Vector{Int}}, q::Float64, logbase::Float64)
    isempty(cols) && return NaN
    n = length(cols[1])
    n == 0 && return NaN
    ncols = length(cols)

    # Check maximum symbol value across columns
    maxsym = 1
    @inbounds for c in cols
        for v in c
            if v > maxsym
                maxsym = v
            end
        end
    end
    radix = UInt64(maxsym) + UInt64(1)
    log2_space = Float64(ncols) * log2(Float64(radix))

    if log2_space <= 12.0
        # Fast dense counter (<= 4096 cells; zero Dict hashing overhead)
        ncells = Int(radix^ncols)
        counts = zeros(Int, ncells)
        @inbounds for i in 1:n
            key = 0
            r_int = Int(radix)
            for j in 1:ncols
                key = key * r_int + cols[j][i]
            end
            counts[key + 1] += 1
        end
        return renyi_entropy(counts, n, q; base=logbase)
    elseif log2_space < 62.0
        counts = Dict{UInt64, Int}()
        sizehint!(counts, min(n, 256))
        @inbounds for i in 1:n
            key = UInt64(0)
            for j in 1:ncols
                key = key * radix + UInt64(cols[j][i])
            end
            counts[key] = get(counts, key, 0) + 1
        end
        return renyi_entropy(counts, n, q; base=logbase)
    else
        counts = Dict{Vector{Int}, Int}()
        sizehint!(counts, min(n, 256))
        @inbounds for i in 1:n
            row = Vector{Int}(undef, ncols)
            for j in 1:ncols
                row[j] = cols[j][i]
            end
            counts[row] = get(counts, row, 0) + 1
        end
        return renyi_entropy(counts, n, q; base=logbase)
    end
end
