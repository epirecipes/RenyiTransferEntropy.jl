#!/usr/bin/env Rscript
# Generates 17-digit IEEE-754 reference fixtures directly from the local `arte` R package
# (/Users/sdwfrost/Projects/arte/R/) for cross-language ~1-4 ULP parity tests in
# RenyiTransferEntropy.jl v0.5.0.

args <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) >= 1) args[1] else "test/r_comparison"
arte_r_dir <- if (length(args) >= 2) args[2] else "/Users/sdwfrost/Projects/arte/R"

# Source pure-R arte reference modules directly (no Rcpp compilation needed)
for (f in c("utils.R", "history.R", "entropy_shannon.R", "entropy_arimoto.R",
            "pool.R", "inference.R", "scoring.R", "directional.R", "surrogates.R")) {
  source(file.path(arte_r_dir, f))
}

fmt17 <- function(v) sprintf("%.17g", as.numeric(v))

# -------------------------------------------------------------------------
# 1. Exact Arimoto Conditional Rényi Entropy & ARTE from Paired PMFs
# -------------------------------------------------------------------------
red_pmf <- rbind(
  c(0.50, 0.30, 0.15, 0.05),
  c(0.10, 0.25, 0.40, 0.25),
  c(0.70, 0.20, 0.10, 0.00),
  c(0.05, 0.15, 0.35, 0.45),
  c(0.30, 0.30, 0.20, 0.20)
)
full_pmf <- rbind(
  c(0.80, 0.15, 0.04, 0.01),
  c(0.02, 0.10, 0.58, 0.30),
  c(0.90, 0.08, 0.02, 0.00),
  c(0.00, 0.05, 0.25, 0.70),
  c(0.15, 0.45, 0.30, 0.10)
)
wts_pmf <- c(1.5, 2.25, 0.75, 3.0, 1.0)
alphas <- c(0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0)

pmf_rows <- list()
idx <- 1L
for (use_w in c(FALSE, TRUE)) {
  w <- if (use_w) wts_pmf else NULL
  for (u in c("bits", "nats")) {
    df_a <- arte_from_pmf(red_pmf, full_pmf, alpha = alphas, weights = w, units = u)
    for (r in seq_len(nrow(df_a))) {
      pmf_rows[[idx]] <- data.frame(
        weighted = as.integer(use_w),
        units = u,
        alpha = fmt17(df_a$alpha[r]),
        h_reduced = fmt17(df_a$h_reduced[r]),
        h_full = fmt17(df_a$h_full[r]),
        arte = fmt17(df_a$arte[r]),
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
}
write.csv(do.call(rbind, pmf_rows), file = file.path(outdir, "ref_arte_pmf.csv"),
          row.names = FALSE, quote = FALSE)

# -------------------------------------------------------------------------
# 2. Exact Symmetric Step-Down & Single-Step Max-T (`surrogate_inference`)
# -------------------------------------------------------------------------
set.seed(20260501)
B_mt <- 50L
C_mt <- 6L
obs_mt  <- c(0.18, 0.04, 0.31, 0.11, 0.02, 0.25)
null_mt <- matrix(rnorm(B_mt * C_mt, mean = 0.03, sd = 0.06), nrow = B_mt, ncol = C_mt)
# Give columns widely different scales so symmetric standardization matters!
scales_mt <- c(1.0, 5.0, 0.2, 2.5, 10.0, 0.5)
obs_mt  <- obs_mt * scales_mt
null_mt <- sweep(null_mt, 2L, scales_mt, "*")

# Save input matrix (row 1 = obs, rows 2..B+1 = null)
mt_in <- rbind(obs_mt, null_mt)
mt_in_df <- as.data.frame(apply(mt_in, 2L, fmt17), stringsAsFactors = FALSE)
names(mt_in_df) <- paste0("c", seq_len(C_mt))
write.csv(cbind(data.frame(row = 0:B_mt), mt_in_df),
          file = file.path(outdir, "ref_arte_maxt_input.csv"), row.names = FALSE, quote = FALSE)

inf_std <- surrogate_inference(obs_mt, null_mt, statistic = "standardized")
inf_raw <- surrogate_inference(obs_mt, null_mt, statistic = "raw")
mt_out <- rbind(
  cbind(data.frame(mode = "standardized", cell = seq_len(C_mt)),
        as.data.frame(lapply(inf_std[, c("null_mean", "null_sd", "effective_arte",
                                         "p_value", "p_maxT", "p_stepdown",
                                         "p_holm", "p_bh", "p_by")], fmt17),
                      stringsAsFactors = FALSE)),
  cbind(data.frame(mode = "raw", cell = seq_len(C_mt)),
        as.data.frame(lapply(inf_raw[, c("null_mean", "null_sd", "effective_arte",
                                         "p_value", "p_maxT", "p_stepdown",
                                         "p_holm", "p_bh", "p_by")], fmt17),
                      stringsAsFactors = FALSE))
)
write.csv(mt_out, file = file.path(outdir, "ref_arte_maxt_output.csv"),
          row.names = FALSE, quote = FALSE)

# -------------------------------------------------------------------------
# 3. Exact Mid-PIT, Newey-West HAC Wald Statistic, & Discrete Proper Scores
# -------------------------------------------------------------------------
supp_d <- c(0, 1, 2, 5)
y_d    <- c(0, 2, 1, 5, 3) # note: y=3 is outside support for score_discrete test!
y_mp   <- c(0, 2, 1, 5, 2)
mp_ref <- mid_pit(full_pmf, supp_d, y_mp)
sph_ref <- score_discrete(full_pmf, y_d, support = supp_d, score = "spherical")
bri_ref <- score_discrete(full_pmf, y_d, support = supp_d, score = "brier")

write.csv(
  data.frame(
    row = seq_len(nrow(full_pmf)),
    y_mp = y_mp,
    mid_pit = fmt17(mp_ref),
    y_score = y_d,
    spherical = fmt17(sph_ref),
    brier = fmt17(bri_ref),
    stringsAsFactors = FALSE
  ),
  file = file.path(outdir, "ref_arte_scores_midpit.csv"), row.names = FALSE, quote = FALSE
)

set.seed(20260502)
P_hac <- matrix(rnorm(60 * 3), nrow = 60, ncol = 3)
P_hac[, 1] <- P_hac[, 1] + 0.35
P_hac[, 2] <- 0.5 * P_hac[, 1] + 0.8 * P_hac[, 2] - 0.15
P_df <- as.data.frame(apply(P_hac, 2L, fmt17), stringsAsFactors = FALSE)
names(P_df) <- c("p1", "p2", "p3")
write.csv(P_df, file = file.path(outdir, "ref_arte_hac_input.csv"),
          row.names = FALSE, quote = FALSE)

hac_rows <- lapply(c(0L, 3L, 6L), function(lg) {
  w <- wald_statistic(P_hac, lag = lg)
  data.frame(lag = lg, statistic = fmt17(w[["statistic"]]), df = as.integer(w[["df"]]),
             stringsAsFactors = FALSE)
})
write.csv(do.call(rbind, hac_rows), file = file.path(outdir, "ref_arte_hac_output.csv"),
          row.names = FALSE, quote = FALSE)

# -------------------------------------------------------------------------
# 4. Exact Seasonal Anomaly Surrogate (`surrogate_source(..., "anomaly")`)
# -------------------------------------------------------------------------
set.seed(20260503)
n_an <- 156L # 3 complete 52-week years
seas_an <- ((seq_len(n_an) - 1L) %% 52L) + 1L
x_an <- 10 + 4 * sin(2 * pi * seas_an / 52) + as.numeric(arima.sim(list(ar = 0.6), n = n_an))
shift_an <- 37L
idx_an <- as.integer(((seq_len(n_an) + shift_an - 1L) %% n_an) + 1L)
fn_an <- surrogate_source(matrix(x_an, ncol = 1L), type = "anomaly", season = seas_an)
x_an_surr <- as.numeric(fn_an(idx_an))

write.csv(
  data.frame(
    t = seq_len(n_an),
    season = seas_an,
    idx = idx_an,
    x = fmt17(x_an),
    x_surr = fmt17(x_an_surr),
    stringsAsFactors = FALSE
  ),
  file = file.path(outdir, "ref_arte_anomaly.csv"), row.names = FALSE, quote = FALSE
)

cat("Generated all arte R reference fixtures in", outdir, "\n")
