# Input contains the full sampled design and an analytical inclusion indicator.
# For multi-year pooling, construct year-specific PSU and stratum identifiers
# and supply weights reflecting the prespecified domain estimand.
suppressPackageStartupMessages(library(survey))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Rscript survey_standardization.R input.csv output.csv")
d <- read.csv(args[1])
needed <- c("year","state","stratum","psu","weight","include","combined","heart","stroke")
stopifnot(all(needed %in% names(d)), all(d$weight > 0))
d$stratum_id <- interaction(d$year,d$state,d$stratum,drop=TRUE)
d$psu_id <- interaction(d$stratum_id,d$psu,drop=TRUE)
design <- svydesign(ids=~psu_id,strata=~stratum_id,weights=~weight,data=d,nest=TRUE)
domain <- subset(design, include == 1)
p <- svyby(~heart+stroke,~year+combined,domain,svymean,na.rm=TRUE,vartype=c("se","ci"))
write.csv(p,args[2],row.names=FALSE)
