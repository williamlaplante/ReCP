# R-INLA LGCP fit called from dfdcp/inference/rinla.py
#   Rscript rinla_fit.R <dir> <int_strategy> <num_threads>
# reads  <dir>/data.csv (x, y, count, E; count NA outside the window; optional covariate columns cov1, cov2, ...)
#        and <dir>/mesh.csv (x0, x1, y0, y1, n1, n2)
# writes <dir>/out.csv (linear predictor summaries per bin), <dir>/time.txt, <dir>/hyper.csv, <dir>/cpu.csv,
#        and, with covariates, <dir>/fixed.csv (summaries of the fixed effects)
# Without covariate columns, the model is exactly the one fitted before covariates were added (1 Nov 2026).

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; int_strategy <- args[2]; num_threads <- args[3]
suppressMessages(library(INLA))

d <- read.csv(file.path(dir, "data.csv"))
g <- read.csv(file.path(dir, "mesh.csv"))

# Mesh: regular lattice on the same nodes as hat_basis(n1, n2)
lat  <- inla.mesh.lattice(x = seq(g$x0, g$x1, length.out = g$n1), y = seq(g$y0, g$y1, length.out = g$n2))
mesh <- inla.mesh.create(lattice = lat, refine = FALSE, extend = FALSE)

# SPDE Matérn (alpha = 2) with weakly informative PC priors:  P(range < 0.05) = 0.05,  P(sigma > 2) = 0.05
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.05, 0.05), prior.sigma = c(2, 0.05))

# Projector at bin centroids, and the stack
A   <- inla.spde.make.A(mesh, loc = cbind(d$x, d$y))
idx <- inla.spde.make.index("s", spde$n.spde)
covs <- grep("^cov[0-9]+$", names(d), value = TRUE)          # covariates (none: the model without covariates)
if (length(covs) == 0) {                                      # as before covariates were added
  stk <- inla.stack(data = list(y = d$count, E = d$E), A = list(A, 1),
                    effects = list(idx, list(b0 = rep(1, nrow(d)))), tag = "est")
  # LGCP:  y_k ~ Pois(E_k exp(b0 + s(x_k)))
  form <- y ~ -1 + b0 + f(s, model = spde)
} else {
  stk <- inla.stack(data = list(y = d$count, E = d$E), A = list(A, 1),
                    effects = list(idx, c(list(b0 = rep(1, nrow(d))), as.list(d[covs]))), tag = "est")
  # LGCP with covariates:  y_k ~ Pois(E_k exp(b0 + x_k^T beta + s(x_k)))
  form <- as.formula(paste("y ~ -1 + b0 +", paste(covs, collapse = " + "), "+ f(s, model = spde)"))
}
t <- system.time(
  fit <- inla(form, family = "poisson", data = inla.stack.data(stk), E = inla.stack.data(stk)$E,
              control.predictor = list(A = inla.stack.A(stk), compute = TRUE),
              control.inla = list(int.strategy = int_strategy), num.threads = num_threads)
)

ix <- inla.stack.index(stk, "est")$data
lp <- fit$summary.linear.predictor[ix, ]
write.csv(data.frame(mean = lp$mean, sd = lp$sd, q025 = lp[["0.025quant"]], q50 = lp[["0.5quant"]],
                     q975 = lp[["0.975quant"]]), file.path(dir, "out.csv"), row.names = FALSE)
writeLines(as.character(t[["elapsed"]]), file.path(dir, "time.txt"))
write.csv(fit$summary.hyperpar, file.path(dir, "hyper.csv"))
if (length(covs) > 0) write.csv(fit$summary.fixed, file.path(dir, "fixed.csv"))

# INLA's own timing split: Pre (setup, files), Running (computation), Post, Total
write.csv(as.data.frame(t(fit$cpu.used)), file.path(dir, "cpu.csv"), row.names = FALSE)