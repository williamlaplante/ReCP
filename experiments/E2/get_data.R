# Export the E2 point patterns from spatstat.data to CSV (run once):   Rscript experiments/E2/get_data.R
# Writes experiments/E2/data/<name>_points.csv (x, y) and <name>_window.csv (ring, x, y: polygon vertices).
#   bei       Beilschmiedia pendula trees, Barro Colorado Island (1000 x 500 m rectangle)
#   clmfires  forest fires in Castilla-La Mancha, Spain (irregular polygon)
for (p in c("spatstat.data", "spatstat.geom"))
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p, repos = "https://cloud.r-project.org")
suppressMessages({ library(spatstat.data); library(spatstat.geom) })

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
out <- file.path(here, "data")
dir.create(out, showWarnings = FALSE)

for (name in c("bei", "clmfires")) {
  X <- get(name)
  write.csv(data.frame(x = X$x, y = X$y), file.path(out, paste0(name, "_points.csv")), row.names = FALSE)
  rings <- as.polygonal(Window(X))$bdry
  w <- do.call(rbind, lapply(seq_along(rings), function(i) data.frame(ring = i, x = rings[[i]]$x, y = rings[[i]]$y)))
  write.csv(w, file.path(out, paste0(name, "_window.csv")), row.names = FALSE)
  cat(sprintf("%-9s %6d points, window with %d ring(s)\n", name, npoints(X), length(rings)))
}
