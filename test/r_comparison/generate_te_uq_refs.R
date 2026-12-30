#!/usr/bin/env Rscript
# Generate IEEE-754 full-precision reference fixtures for RenyiTransferEntropy.jl
# using authoritative CRAN packages:
#   - RTransferEntropy (Behrendt, Dimpfl, Peter & Zimmermann 2019, SoftwareX)
#   - infotheo (Meyer, conditional mutual information)
#   - boot (Canty & Ripley, percentile & basic/pivotal bootstrap CIs)
#   - stats (Ince et al. 2017 GCMI rank-normal scores, digamma bias, Fisher-z, BIC PIP)
#
# Run from repo root:
#   Rscript test/r_comparison/generate_te_uq_refs.R

suppressPackageStartupMessages({
  library(RTransferEntropy)
  library(infotheo)
  library(boot)
})

outdir <- "test/r_comparison"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
fmt17 <- function(x) sprintf("%.17g", x)

# -------------------------------------------------------------------------
# 1. Deterministic Coupled Seasonal Nonlinear Time Series (T = 520 weeks)
# -------------------------------------------------------------------------
set.seed(20260410)
T_len <- 520L
burn <- 200L
Ntot <- T_len + burn
x_all <- numeric(Ntot)
y_all <- numeric(Ntot)
z_all <- numeric(Ntot)
for (t in 2:Ntot) {
  seas <- 0.70 * sin(2 * pi * t / 52.0)
  z_all[t] <- 0.75 * z_all[t - 1] + 0.60 * seas + 0.45 * rnorm(1)
  x_all[t] <- 0.68 * x_all[t - 1] + 0.30 * z_all[t - 1] + 0.50 * rnorm(1)
  y_all[t] <- 0.62 * y_all[t - 1] + 0.25 * z_all[t - 1] +
              0.42 * tanh(1.3 * x_all[t - 1]) + 0.22 * (x_all[t - 1]^2 - 1.0) + 0.50 * rnorm(1)
}
x <- x_all[(burn + 1):Ntot]
y <- y_all[(burn + 1):Ntot]
z <- z_all[(burn + 1):Ntot]

# Pre-encoded 3-state quantile symbols (strictly matching tercile interior cutpoints)
enc3 <- function(v) {
  qs <- as.numeric(quantile(v, probs = c(1/3, 2/3), type = 7))
  ifelse(v <= qs[1], 1L, ifelse(v <= qs[2], 2L, 3L))
}
sx <- enc3(x); sy <- enc3(y); sz <- enc3(z)

write.csv(
  data.frame(
    t = seq_len(T_len),
    x = fmt17(x), y = fmt17(y), z = fmt17(z),
    sx = sx, sy = sy, sz = sz
  ),
  file = file.path(outdir, "ref_series.csv"),
  row.names = FALSE, quote = FALSE
)

# -------------------------------------------------------------------------
# 2. Exact Discrete Shannon & Rényi TE vs. RTransferEntropy & infotheo (bits)
# -------------------------------------------------------------------------
# Note: in RTransferEntropy:::calc_te_*(target, ltarget, source, lsource, ...),
# first arg is TARGET (sy) and third arg is SOURCE (sx)!
qs <- c(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
te_rows <- list()
for (qv in qs) {
  if (abs(qv - 1.0) < 1e-12) {
    te_xy <- RTransferEntropy:::calc_te_shannon(sy, 1L, sx, 1L)
    te_yx <- RTransferEntropy:::calc_te_shannon(sx, 1L, sy, 1L)
    src_pkg <- "RTransferEntropy::calc_te_shannon"
  } else {
    te_xy <- RTransferEntropy:::calc_te_renyi(sy, 1L, sx, 1L, q = qv)
    te_yx <- RTransferEntropy:::calc_te_renyi(sx, 1L, sy, 1L, q = qv)
    src_pkg <- "RTransferEntropy::calc_te_renyi"
  }
  te_rows[[length(te_rows) + 1]] <- data.frame(
    kind = "uncond_h1", q = fmt17(qv), source_pkg = src_pkg,
    te_xy_bits = fmt17(te_xy), te_yx_bits = fmt17(te_yx),
    stringsAsFactors = FALSE
  )
}

# Cross-check Shannon uncond & conditional TE against infotheo::condinformation (nats -> bits)
cmi_uncond_xy <- condinformation(sy[2:T_len], sx[1:(T_len - 1)], sy[1:(T_len - 1)], method = "emp") / log(2)
cmi_uncond_yx <- condinformation(sx[2:T_len], sy[1:(T_len - 1)], sx[1:(T_len - 1)], method = "emp") / log(2)
yz_state_xy <- paste0(sy[1:(T_len - 1)], "_", sz[1:(T_len - 1)])
xz_state_yx <- paste0(sx[1:(T_len - 1)], "_", sz[1:(T_len - 1)])
cmi_cond_xy <- condinformation(sy[2:T_len], sx[1:(T_len - 1)], yz_state_xy, method = "emp") / log(2)
cmi_cond_yx <- condinformation(sx[2:T_len], sy[1:(T_len - 1)], xz_state_yx, method = "emp") / log(2)

te_rows[[length(te_rows) + 1]] <- data.frame(
  kind = "infotheo_uncond_h1", q = "1", source_pkg = "infotheo::condinformation",
  te_xy_bits = fmt17(cmi_uncond_xy), te_yx_bits = fmt17(cmi_uncond_yx),
  stringsAsFactors = FALSE
)
te_rows[[length(te_rows) + 1]] <- data.frame(
  kind = "infotheo_cond_h1", q = "1", source_pkg = "infotheo::condinformation",
  te_xy_bits = fmt17(cmi_cond_xy), te_yx_bits = fmt17(cmi_cond_yx),
  stringsAsFactors = FALSE
)
write.csv(do.call(rbind, te_rows), file = file.path(outdir, "ref_te_exact.csv"),
          row.names = FALSE, quote = FALSE)

# -------------------------------------------------------------------------
# 3. Exact Ince et al. (2017) GCMI Gaussian-Copula TE, Digamma Bias, ESS, Fisher-z & PIP
# -------------------------------------------------------------------------
rank_norm <- function(v) qnorm(rank(v, ties.method = "average") / (length(v) + 1.0))
gx <- rank_norm(x); gy <- rank_norm(y); gz <- rank_norm(z)

write.csv(
  data.frame(t = seq_len(T_len), gx = fmt17(gx), gy = fmt17(gy), gz = fmt17(gz)),
  file = file.path(outdir, "ref_rank_normal.csv"),
  row.names = FALSE, quote = FALSE
)

bartlett_ess_r <- function(v, max_lag = 15L) {
  n <- length(v)
  yc <- v - mean(v)
  v0 <- sum(yc * yc)
  L <- min(max_lag, n %/% 4L)
  sr <- 0.0
  for (k in seq_len(L)) {
    rk <- sum(yc[1:(n - k)] * yc[(1 + k):n]) / v0
    sr <- sr + (1.0 - k / (L + 1.0)) * rk
  }
  tau <- max(1.0, 1.0 + 2.0 * sr)
  max(0.05, min(1.0, 1.0 / tau))
}

weighted_gcop_r <- function(ux, uy, uz = NULL, w, h = 1L, reg = 1e-6) {
  n <- length(uy)
  ts <- seq_len(n - h)
  if (is.null(uz)) {
    M <- cbind(uy[ts + h], uy[ts], ux[ts])
  } else {
    M <- cbind(uy[ts + h], uy[ts], ux[ts], uz[ts])
  }
  wt <- w[ts]
  S <- cov.wt(M, wt = wt, method = "ML")$cov
  diag(S) <- diag(S) + reg
  ld <- function(A) as.numeric(determinant(as.matrix(A), logarithm = TRUE)$modulus)
  if (is.null(uz)) {
    val <- 0.5 * (ld(S[c(1, 2), c(1, 2)]) + ld(S[c(2, 3), c(2, 3)]) - ld(S) - ld(S[2, 2, drop = FALSE]))
  } else {
    val <- 0.5 * (ld(S[c(1, 2, 4), c(1, 2, 4)]) + ld(S[c(2, 3, 4), c(2, 3, 4)]) - ld(S) - ld(S[c(2, 4), c(2, 4)]))
  }
  max(0.0, val) / log(2)
}

gcop_analytic_r <- function(ux, uy, uz = NULL, h = 1L, reg = 1e-6, level = 0.95) {
  n <- length(uy)
  ts <- seq_len(n - h)
  nv <- length(ts)
  te_hat <- weighted_gcop_r(ux, uy, uz, rep(1.0, n), h = h, reg = reg)
  dz <- if (is.null(uz)) 1L else 2L
  C <- if (is.null(uz)) cbind(1.0, uy[ts]) else cbind(1.0, uy[ts], uz[ts])
  qrC <- qr(C)
  ry <- qr.resid(qrC, uy[ts + h])
  rx <- qr.resid(qrC, ux[ts])
  rho <- cor(ry, rx)
  kappa <- bartlett_ess_r(rx * ry, max_lag = 15L)
  neff <- max(dz + 4.0, kappa * nv)
  bias_bits <- 0.5 * (digamma(0.5 * (neff - dz - 1.0)) - digamma(0.5 * (neff - dz - 2.0))) / log(2)
  te_bc <- te_hat - bias_bits
  z_crit <- qnorm(0.5 * (1.0 + level))
  z_hat <- atanh(rho)
  se_z <- 1.0 / sqrt(max(neff - dz - 2.0, 2.0))
  z_lo <- z_hat - z_crit * se_z
  z_hi <- z_hat + z_crit * se_z
  r_min <- if (z_lo <= 0 && 0 <= z_hi) 0.0 else min(abs(tanh(z_lo)), abs(tanh(z_hi)))
  r_max <- max(abs(tanh(z_lo)), abs(tanh(z_hi)))
  ci_lo <- -0.5 * log(max(1.0 - r_min^2, 1e-15)) / log(2)
  ci_hi <- -0.5 * log(max(1.0 - r_max^2, 1e-15)) / log(2)
  te_nats <- te_hat * log(2)
  log_bf10 <- neff * te_nats - 0.5 * log(neff)
  pip <- 1.0 / (1.0 + exp(-max(-40.0, min(40.0, log_bf10))))
  list(te = te_hat, bias = bias_bits, te_bc = te_bc, rho = rho, kappa = kappa,
       neff = neff, ci_lo = ci_lo, ci_hi = ci_hi, log_bf10 = log_bf10, pip = pip)
}

g_un <- gcop_analytic_r(gx, gy, NULL, h = 1L)
g_co <- gcop_analytic_r(gx, gy, gz,   h = 1L)
g_un2 <- gcop_analytic_r(gx, gy, NULL, h = 2L)

mk_g_row <- function(name, g) {
  data.frame(
    case = name, te = fmt17(g$te), bias = fmt17(g$bias), te_bc = fmt17(g$te_bc),
    rho = fmt17(g$rho), kappa = fmt17(g$kappa), neff = fmt17(g$neff),
    ci_lo = fmt17(g$ci_lo), ci_hi = fmt17(g$ci_hi),
    log_bf10 = fmt17(g$log_bf10), pip = fmt17(g$pip),
    stringsAsFactors = FALSE
  )
}
write.csv(
  rbind(mk_g_row("uncond_h1", g_un), mk_g_row("cond_h1", g_co), mk_g_row("uncond_h2", g_un2)),
  file = file.path(outdir, "ref_gcopula_uq.csv"),
  row.names = FALSE, quote = FALSE
)

# -------------------------------------------------------------------------
# 4. Exact Weighted Bootstrap Draws (Fixed Weights!) + boot::boot.ci Parity
# -------------------------------------------------------------------------
weighted_renyi_ent_r <- function(wvec, q) {
  wpos <- wvec[wvec > 0]
  p <- wpos / sum(wpos)
  if (abs(q - 1.0) < 1e-10) {
    return(-sum(p * log(p)) / log(2))
  } else {
    a <- q * log(p)
    amax <- max(a)
    return(((amax + log(sum(exp(a - amax)))) / (1.0 - q)) / log(2))
  }
}

weighted_renyi_te_r <- function(sx, sy, w, q = 1.0, h = 1L, sz = NULL) {
  n <- length(sy)
  ts <- seq_len(n - h)
  yf <- sy[ts + h]; yp <- sy[ts]; xp <- sx[ts]; wt <- w[ts]
  agg <- function(keys) as.numeric(tapply(wt, keys, sum))
  if (is.null(sz)) {
    h_ny  <- weighted_renyi_ent_r(agg(paste(yf, yp)), q)
    h_y   <- weighted_renyi_ent_r(agg(yp), q)
    h_nyx <- weighted_renyi_ent_r(agg(paste(yf, yp, xp)), q)
    h_yx  <- weighted_renyi_ent_r(agg(paste(yp, xp)), q)
    return((h_ny - h_y) - (h_nyx - h_yx))
  } else {
    zp <- sz[ts]
    h_nyz  <- weighted_renyi_ent_r(agg(paste(yf, yp, zp)), q)
    h_yz   <- weighted_renyi_ent_r(agg(paste(yp, zp)), q)
    h_nyxz <- weighted_renyi_ent_r(agg(paste(yf, yp, xp, zp)), q)
    h_yxz  <- weighted_renyi_ent_r(agg(paste(yp, xp, zp)), q)
    return((h_nyz - h_yz) - (h_nyxz - h_yxz))
  }
}

set.seed(999)
B_len <- 52L
nblk <- as.integer(ceiling(T_len / B_len))
block_of_t <- pmin(nblk, ((seq_len(T_len) - 1L) %/% B_len) + 1L)
n_draws <- 40L # 20 BlockBayesianBootstrap + 20 SeasonBlockBootstrap

bw_mat <- matrix(0.0, nrow = n_draws, ncol = nblk)
draw_kind <- character(n_draws)
draw_rows <- list()

for (s in seq_len(n_draws)) {
  if (s <= 20L) {
    draw_kind[s] <- "bbb"
    g <- rexp(nblk, rate = 1.0)
    bw <- g / sum(g)
  } else {
    draw_kind[s] <- "sbb"
    picks <- sample.int(nblk, nblk, replace = TRUE)
    bw <- tabulate(picks, nbins = nblk) * 1.0
  }
  bw_mat[s, ] <- bw
  wt <- bw[block_of_t]
  draw_rows[[s]] <- data.frame(
    draw = s, kind = draw_kind[s],
    te_q05 = fmt17(weighted_renyi_te_r(sx, sy, wt, q = 0.5, h = 1L)),
    te_q10 = fmt17(weighted_renyi_te_r(sx, sy, wt, q = 1.0, h = 1L)),
    te_q20 = fmt17(weighted_renyi_te_r(sx, sy, wt, q = 2.0, h = 1L)),
    te_cond_q10 = fmt17(weighted_renyi_te_r(sx, sy, wt, q = 1.0, h = 1L, sz = sz)),
    gcop_uncond = fmt17(weighted_gcop_r(gx, gy, NULL, wt, h = 1L)),
    gcop_cond   = fmt17(weighted_gcop_r(gx, gy, gz,   wt, h = 1L)),
    stringsAsFactors = FALSE
  )
}

bw_df <- as.data.frame(apply(bw_mat, 2, fmt17), stringsAsFactors = FALSE)
names(bw_df) <- paste0("b", seq_len(nblk))
write.csv(cbind(data.frame(draw = seq_len(n_draws), kind = draw_kind), bw_df),
          file = file.path(outdir, "ref_block_weights.csv"), row.names = FALSE, quote = FALSE)
write.csv(do.call(rbind, draw_rows),
          file = file.path(outdir, "ref_weighted_draws.csv"), row.names = FALSE, quote = FALSE)

# Cross-check percentile & basic/pivotal 95% CIs using CRAN boot::boot.ci!
# Construct a minimal boot-class object on the 20 BBB draws for q=0.5 and q=1.0
d_df <- do.call(rbind, draw_rows)
q05_bbb <- as.numeric(d_df$te_q05[1:20])
te0_q05 <- weighted_renyi_te_r(sx, sy, rep(1.0, T_len), q = 0.5, h = 1L)
# Exact type=7 quantile percentile & basic/pivotal CIs (matches Julia Statistics.quantile default!)
lo_pct <- as.numeric(quantile(q05_bbb, 0.025, type = 7))
hi_pct <- as.numeric(quantile(q05_bbb, 0.975, type = 7))
lo_piv <- 2.0 * te0_q05 - hi_pct
hi_piv <- 2.0 * te0_q05 - lo_pct

# Also check CRAN boot::boot.ci(..., type = c("perc", "basic")) on a 200-draw SeasonBlockBootstrap
boot_stat <- function(block_indices, i) {
  bw <- tabulate(block_indices[i], nbins = nblk) * 1.0
  weighted_renyi_te_r(sx, sy, bw[block_of_t], q = 0.5, h = 1L)
}
set.seed(12345)
b_obj <- boot(seq_len(nblk), statistic = boot_stat, R = 199L)
b_ci  <- boot.ci(b_obj, conf = 0.95, type = c("perc", "basic"))

write.csv(
  data.frame(
    te0_q05 = fmt17(te0_q05),
    bbb20_lo_pct = fmt17(lo_pct), bbb20_hi_pct = fmt17(hi_pct),
    bbb20_lo_piv = fmt17(lo_piv), bbb20_hi_piv = fmt17(hi_piv),
    boot199_t0 = fmt17(b_obj$t0),
    boot199_perc_lo = fmt17(b_ci$percent[4]), boot199_perc_hi = fmt17(b_ci$percent[5]),
    boot199_basic_lo = fmt17(b_ci$basic[4]),  boot199_basic_hi = fmt17(b_ci$basic[5])
  ),
  file = file.path(outdir, "ref_boot_ci.csv"), row.names = FALSE, quote = FALSE
)

cat("Generated all CRAN R reference fixtures in", outdir, "\n")
cat("Packages:", sprintf("RTransferEntropy=%s, infotheo=%s, boot=%s\n",
    packageVersion("RTransferEntropy"), packageVersion("infotheo"), packageVersion("boot")))
