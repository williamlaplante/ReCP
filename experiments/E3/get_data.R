# Convert the Barro Colorado Island (BCI) 50-ha plot census to CSV (run once):   Rscript experiments/E3/get_data.R
# Input, downloaded by hand into experiments/E3/data/ from Dryad (Condit et al. 2019, doi:10.15146/5xcp-0d46, CC0):
#   bci.tree.zip         the 8 censuses (1982, 1985, 1990, 1995, 2000, 2005, 2010, 2015), one R table per census
#   bci.spptable.rdata   species table
#   BCIelev.tsv          elevation on a 5 m grid (already CSV-like; not converted)
# Writes experiments/E3/data/bci_census<i>.csv (one row per tree) and bci_species.csv.
# Coordinates gx, gy are in metres within the 1000 x 500 m plot; status A = alive, D = dead, P = prior, M = missing.
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
d <- file.path(here, "data")

load_one <- function(path) { e <- new.env(); nm <- load(path, envir = e); get(nm[1], envir = e) }

unzip(file.path(d, "bci.tree.zip"), exdir = d)
for (i in 1:8) {
  t <- load_one(file.path(d, sprintf("bci.tree%d.rdata", i)))
  keep <- intersect(c("treeID", "sp", "gx", "gy", "dbh", "status", "DFstatus", "ExactDate"), names(t))
  write.csv(t[, keep], file.path(d, sprintf("bci_census%d.csv", i)), row.names = FALSE)
  cat(sprintf("census %d: %d trees, %d alive; columns in the R table: %s\n", i, nrow(t), sum(t$status == "A", na.rm = TRUE),
              paste(names(t), collapse = ", ")))
}
s <- load_one(file.path(d, "bci.spptable.rdata"))
write.csv(s, file.path(d, "bci_species.csv"), row.names = FALSE)
cat(sprintf("species table: %d rows; columns: %s\n", nrow(s), paste(names(s), collapse = ", ")))
