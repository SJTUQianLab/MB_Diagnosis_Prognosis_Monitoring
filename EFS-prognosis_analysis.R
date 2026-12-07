source_paths <- lapply(sys.frames(), function(frame) {
  if (is.character(frame$ofile)) {
    if (is.null(frame$owd)) frame$ofile else basename(frame$ofile)
  }
})
script_path <- tail(unlist(source_paths), 1)
if (!length(script_path)) {
  if (interactive() && rstudioapi::isAvailable()) {
    script_path <- rstudioapi::getSourceEditorContext()$path
  } else {
    file_arg <- grep("^--file=", commandArgs(), value = TRUE)[1]
    script_path <- gsub("~+~", " ", sub("^--file=", "", file_arg), fixed = TRUE)
  }
}
script_dir <- dirname(normalizePath(script_path, mustWork = TRUE))
input_file <- file.path(script_dir, "EFS_panel.csv")

if (!requireNamespace("survival", quietly = TRUE)) install.packages("survival")
library(survival)

data_in <- read.csv(input_file, check.names = FALSE, colClasses = "character",
                    stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
col_names <- names(data_in)
if (any(!nzchar(trimws(col_names))) || anyDuplicated(col_names)) {
  stop("Input column names must be nonempty and unique.")
}
keys <- tolower(gsub("[._ -]+", "", trimws(col_names)))
id_idx <- match("patientid", keys, nomatch = match("id", keys))
time_idx <- match("efstime", keys, nomatch = match("time", keys))
event_idx <- match("efs", keys)
if (anyNA(c(time_idx, event_idx))) {
  stop("The input table must include an 'EFS' column and a follow-up time column ('time' or 'EFS time').")
}
group_idx <- match("group", keys)
if (!is.na(group_idx) && any(toupper(trimws(data_in[[group_idx]])) %in% c("HC", "DRT", "ART"))) {
  stop("The input contains HC, DRT, or ART samples. Provide baseline marker data with one row per patient.")
}
ids <- if (is.na(id_idx)) seq_len(nrow(data_in)) else trimws(data_in[[id_idx]])
if (anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
  stop("Provide one row per patient with a unique, nonempty ID.")
}

metadata <- c("id", "patientid", "name", "group", "label", "time", "event",
              "os", "ostime", "efs", "efstime", "pfs", "pfstime")
markers <- col_names[!(keys %in% metadata | startsWith(keys, "cohort"))]
if (!length(markers)) stop("No marker columns were found in the input table.")

read_numeric <- function(column) {
  values <- suppressWarnings(as.numeric(data_in[[column]]))
  if (any(!is.finite(values))) stop("Column ", column, " contains missing or non-finite values.")
  values
}
data_raw <- data.frame(Patient_ID = ids, time = read_numeric(col_names[time_idx]),
                       EFS = read_numeric(col_names[event_idx]))
if (any(data_raw$time < 0) || any(!data_raw$EFS %in% c(0, 1))) {
  stop("EFS must be coded as 0 or 1, and follow-up time must be nonnegative.")
}
feature_cols <- paste0("marker_", seq_along(markers))
for (j in seq_along(markers)) {
  values <- read_numeric(markers[j])
  if (any(values <= -1)) stop("Column ", markers[j], " contains intensities outside the domain of log2(x+1).")
  data_raw[[feature_cols[j]]] <- values
}
cat("Patients:", nrow(data_raw), "| Input markers:", length(markers), "\n")

cat("\n========== Data split ==========\n")
set.seed(57)
n <- nrow(data_raw)
train_idx <- sample(1:n, size = round(n * 2 / 3))
test_idx  <- setdiff(1:n, train_idx)
train_data <- data_raw[train_idx, ]
test_data  <- data_raw[test_idx, ]

cat("Training set:", nrow(train_data), "patients (events:", sum(train_data$EFS), ")\n")
cat("Test set:", nrow(test_data),  "patients (events:", sum(test_data$EFS),  ")\n")

train_features <- log2(as.matrix(train_data[feature_cols]) + 1)
train_means <- colMeans(train_features)
train_sds <- apply(train_features, 2, sd)
invalid_sd <- !is.finite(train_sds) | train_sds == 0
if (any(invalid_sd)) stop("The following markers cannot be standardized in the training set: ", paste(markers[invalid_sd], collapse = ", "))
train_data[feature_cols] <- as.data.frame(scale(train_features, center = train_means, scale = train_sds))

if (!sum(train_data$EFS)) stop("The training set contains no EFS events. The Cox model cannot be fitted.")
final_model <- coxph(Surv(time, EFS) ~ ., data = train_data[c("time", "EFS", feature_cols)],
                     singular.ok = FALSE)
model_summary <- summary(final_model)
cat("\nFinal model:\n")
final_cox <- data.frame(
  metabolite = markers, beta = unname(coef(final_model)), HR = model_summary$conf.int[, 1],
  HR_lower = model_summary$conf.int[, 3], HR_upper = model_summary$conf.int[, 4],
  P_Wald = model_summary$coefficients[, 5], row.names = NULL
)
print(final_cox)
all_features <- log2(as.matrix(data_raw[feature_cols]) + 1)
all_model_data <- as.data.frame(scale(all_features, center = train_means, scale = train_sds))
all_risk <- predict(final_model, newdata = all_model_data, type = "lp")
train_risk <- all_risk[train_idx]
test_risk <- all_risk[test_idx]
risk_cutoff <- median(train_risk)
patient_order <- c(train_idx[order(train_risk)], test_idx[order(test_risk)])
scores <- data.frame(
  id = data_raw$Patient_ID[patient_order],
  cohort = rep(c("train", "test"), times = c(length(train_idx), length(test_idx))),
  time_months = data_raw$time[patient_order],
  event = data_raw$EFS[patient_order],
  risk_score = unname(all_risk[patient_order]),
  risk_cutoff = risk_cutoff,
  risk_group = ifelse(all_risk[patient_order] > risk_cutoff, "High risk", "Low risk"),
  risk_rank = c(seq_along(train_idx), seq_along(test_idx)),
  row.names = NULL
)
score_file <- file.path(script_dir, "EFS_patient_scores.csv")
write.csv(scores, score_file, row.names = FALSE)
cat("EFS patient scores:", score_file, "\n")

cat("\n========== Model evaluation ==========\n")

cindex_train <- summary(final_model)$concordance
cat("Training set C-index:", round(cindex_train[1], 4),
    "(SE:", round(cindex_train[2], 4), ")\n")

cindex_test <- concordance(Surv(test_data$time, test_data$EFS) ~ test_risk, reverse = TRUE)
cat("Test set C-index:", round(cindex_test$concordance, 4),
    "(SE:", round(sqrt(cindex_test$var), 4), ")\n")
