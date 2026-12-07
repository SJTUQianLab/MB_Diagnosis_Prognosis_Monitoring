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
input_file <- file.path(script_dir, "OS_panel.csv")

if (!requireNamespace("survival", quietly = TRUE)) install.packages("survival")
library(survival)

data_raw <- read.csv(input_file, check.names = FALSE, colClasses = "character",
                     fileEncoding = "UTF-8-BOM", stringsAsFactors = FALSE)
headers <- names(data_raw)
if (any(!nzchar(trimws(headers))) || anyDuplicated(headers)) stop("Column names must be nonempty and unique.")
keys <- tolower(gsub("[_.[:space:]-]+", "", headers))
get_column <- function(aliases, description) {
  matches <- headers[keys %in% aliases]
  if (length(matches) != 1L) stop("Provide exactly one ", description, " column.")
  matches
}
time_col <- get_column(c("time", "ostime"), "OS follow-up time")
event_col <- get_column("os", "OS event")
metadata <- keys %in% c("id", "patientid", "name", "label", "group", "time",
                        "os", "ostime", "efs", "efstime", "pfs", "pfstime", "event") |
            startsWith(keys, "cohort")
feature_cols <- headers[!metadata]
if (!length(feature_cols)) stop("No marker columns were found in the input table.")
group_col <- headers[keys == "group"]
if (length(group_col) == 1L && any(toupper(trimws(data_raw[[group_col]])) %in% c("HC", "DRT", "ART"))) {
  stop("The OS input table must contain one baseline row per patient. Remove HC, DRT, and ART samples first.")
}
ids <- if (any(keys %in% c("id", "patientid"))) {
  trimws(data_raw[[get_column(c("id", "patientid"), "patient ID")]])
} else {
  seq_len(nrow(data_raw))
}
if (anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) stop("Each patient must have a nonempty, unique ID.")
as_numeric_column <- function(col) {
  values <- suppressWarnings(as.numeric(data_raw[[col]]))
  if (any(!is.finite(values))) stop("Missing, nonnumeric, or nonfinite values in column ", col)
  values
}
times <- as_numeric_column(time_col)
events <- as_numeric_column(event_col)
if (any(times < 0) || !all(events %in% 0:1)) stop("OS follow-up times must be nonnegative, and OS events must be coded as 0 or 1.")
markers <- lapply(feature_cols, as_numeric_column)
names(markers) <- feature_cols
if (any(vapply(markers, function(x) any(x < 0), logical(1)))) stop("Raw marker intensities must be nonnegative.")
data_raw <- data.frame(id = ids, time = times, OS = events,
                       as.data.frame(markers, check.names = FALSE), check.names = FALSE)
cat("Patients included:", nrow(data_raw), " Selected markers:", length(feature_cols), "\n")

cat("\n========== Data split ==========\n")  
set.seed(143) 
n <- nrow(data_raw)
train_idx <- sample(1:n, size = round(n * 2 / 3))
test_idx  <- setdiff(1:n, train_idx)
train_data <- data_raw[train_idx, ]
test_data  <- data_raw[test_idx, ]

cat("Training set:", nrow(train_data), "patients (events:", sum(train_data$OS), ")\n")
cat("Test set:", nrow(test_data),  "patients (events:", sum(test_data$OS),  ")\n")

cat("\n========== Data preprocessing ==========\n")
train_data[feature_cols] <- log2(train_data[feature_cols] + 1)
test_data[feature_cols]  <- log2(test_data[feature_cols] + 1)

train_means <- colMeans(train_data[feature_cols], na.rm = TRUE)
train_sds   <- apply(train_data[feature_cols], 2, sd, na.rm = TRUE)
if (any(!is.finite(train_sds) | train_sds == 0)) {
  stop("Unable to standardize the following markers in the training set: ", paste(names(train_sds)[!is.finite(train_sds) | train_sds == 0], collapse = ", "))
}

for (col in feature_cols) {
  train_data[[col]] <- (train_data[[col]] - train_means[col]) / train_sds[col]
  test_data[[col]]  <- (test_data[[col]]  - train_means[col]) / train_sds[col]
}
cat("Preprocessing complete: log2(x+1) transformation and z-score standardization\n")

train_model_data <- train_data[feature_cols]
test_model_data <- test_data[feature_cols]
names(train_model_data) <- names(test_model_data) <- paste0("marker_", seq_along(feature_cols))
train_model_data$time <- train_data$time
train_model_data$event <- train_data$OS
final_model <- coxph(Surv(time, event) ~ ., data = train_model_data, singular.ok = FALSE)
model_summary <- summary(final_model)
model_table <- data.frame(
  metabolite = feature_cols,
  beta = unname(coef(final_model)),
  HR = model_summary$conf.int[, "exp(coef)"],
  HR_lower = model_summary$conf.int[, "lower .95"],
  HR_upper = model_summary$conf.int[, "upper .95"],
  P_Wald = model_summary$coefficients[, "Pr(>|z|)"],
  row.names = NULL
)
print(model_table)
train_risk <- predict(final_model, type = "lp")
test_risk <- predict(final_model, newdata = test_model_data, type = "lp")

risk_cutoff <- median(train_risk)
patient_scores <- function(data, score, cohort) {
  idx <- order(score)
  data.frame(
    id = data$id[idx],
    cohort = cohort,
    time_months = data$time[idx],
    event = data$OS[idx],
    risk_score = unname(score[idx]),
    risk_cutoff = risk_cutoff,
    risk_group = ifelse(score[idx] >= risk_cutoff, "High risk", "Low risk"),
    risk_rank = seq_along(idx),
    row.names = NULL
  )
}

scores <- rbind(patient_scores(train_data, train_risk, "train"),
                patient_scores(test_data, test_risk, "test"))

output_file <- file.path(script_dir, "OS_patient_scores.csv")
write.csv(scores, output_file, row.names = FALSE)

cindex_train <- model_summary$concordance
cindex_test <- concordance(Surv(test_data$time, test_data$OS) ~ test_risk, reverse = TRUE)
cat("Training set C-index:", round(cindex_train[1], 4), "(SE:", round(cindex_train[2], 4), ")\n")
cat("Test set C-index:", round(cindex_test$concordance, 4), "(SE:", round(sqrt(cindex_test$var), 4), ")\n")
cat("OS patient scores:", output_file, "\n")
