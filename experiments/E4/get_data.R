# Export the covariates of bei from spatstat.data to CSV (run once):   Rscript experiments/E4/get_data.R
# Writes experiments/E4/data/bei_covariates.csv: x, y (pixel centres, metres, as bei's coordinates), elev (elevation, m)
# and grad (norm of the elevation gradient, m per m), from spatstat.data::bei.extra (two pixel images on one grid).
# The BCI species of exp4c.py use experiments/E3/data/BCIelev.tsv instead (elevation on a 5 m grid; slope computed
# in covfit.slope as the norm of the gradient, like grad here).
for (p in c("spatstat.data", "spatstat.geom"))
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
suppressMessages({ library(spatstat.data); library(spatstat.geom) })

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
out <- file.path(here, "data")
dir.create(out, showWarnings = FALSE)

e <- as.data.frame(bei.extra$elev)
g <- as.data.frame(bei.extra$grad)
stopifnot(all.equal(e$x, g$x), all.equal(e$y, g$y))
d <- data.frame(x = e$x, y = e$y, elev = e$value, grad = g$value)
write.csv(d, file.path(out, "bei_covariates.csv"), row.names = FALSE)
cat(sprintf("bei.extra: %d pixels, x in [%g, %g], y in [%g, %g]\n", nrow(d), min(d$x), max(d$x), min(d$y), max(d$y)))
