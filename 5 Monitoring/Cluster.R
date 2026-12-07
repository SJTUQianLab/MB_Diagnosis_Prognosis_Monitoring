packages <- c("tidyverse", "readr", "ggplot2", "ragg", "tibble", "grid")

new_packages <- packages[!(packages %in% installed.packages()[, "Package"])]                          

if (length(new_packages) > 0) install.packages(new_packages)                                          

library(tidyverse)                                                                                    
library(readr)                                                                                         
library(ggplot2)                                                                                      
library(ragg)                                                                                        
library(tibble)                                                                                       
library(grid)                                                                                       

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
output_dir <- dirname(normalizePath(script_path, mustWork = TRUE))
input_file <- file.path(output_dir, "Radiotherapy_panel.csv")

single_fig_width_cm <- 5

single_fig_height_cm <- 3.5

fig_dpi <- 600

base_family <- "Arial"

base_size <- 9

axis_title_size <- 9

axis_text_size <- 9

strip_text_size <- 9

cluster_number <- 3

set_seed <- 57

time_col <- "label"

patient_col <- "Patient id"

time_levels <- c("Before", "During", "After")

time_labels <- c("BRT", "DRT", "ART")

cluster1_main <- "#2B7DAA"

cluster1_light <- "#BFDDF0"

cluster2_main <- "#8B6EAF"

cluster2_light <- "#D9C9EA"

cluster3_main <- "#4E9B6D"

cluster3_light <- "#C9E6D2"

cluster_colors <- c("Cluster 1" = cluster1_main, "Cluster 2" = cluster2_main, "Cluster 3" = cluster3_main)

cluster_light_colors <- c("Cluster 1" = cluster1_light, "Cluster 2" = cluster2_light, "Cluster 3" = cluster3_light)

individual_line_alpha <- 0.38

individual_line_width <- 1.5

mean_line_width <- 1.9

mean_point_size <- 2.2

border_line_width <- 1.2

set.seed(set_seed)

if (!file.exists(input_file)) {
  stop("Input file not found. Check the filename specified in input_file: ", input_file)
}

data_raw <- readr::read_csv(input_file, show_col_types = FALSE)

colnames(data_raw) <- trimws(colnames(data_raw))

if (!time_col %in% colnames(data_raw)) {
  stop("The input file is missing the 'label' column. Check the column names.")
}

if (!patient_col %in% colnames(data_raw)) {
  stop("The input file is missing the 'Patient id' column. Check the column names.")
}

data_raw[[time_col]] <- trimws(as.character(data_raw[[time_col]]))

cat("Input column names:\n")

print(colnames(data_raw))

cat("Observed values in the 'label' column:\n")

print(table(data_raw[[time_col]], useNA = "ifany"))

data_raw[[time_col]] <- dplyr::recode(data_raw[[time_col]], `1` = "Before", `2` = "During", `3` = "After")

if (!setequal(time_levels, unique(data_raw[[time_col]]))) {
  stop("The values in the 'label' column do not match time_levels. Observed values: ", paste(unique(data_raw[[time_col]]), collapse = ", "))
}

feature_cols <- grep("^Feature [0-9]+$", names(data_raw), value = TRUE)

cat("Number of samples:", nrow(data_raw), "\n")

cat("Number of patients:", length(unique(data_raw[[patient_col]])), "\n")

cat("Number of metabolic features:", length(feature_cols), "\n")

data_long <- data_raw %>%
  dplyr::mutate(
    label = factor(.data[[time_col]], levels = time_levels)
  ) %>%
  tidyr::pivot_longer(
    cols = dplyr::all_of(feature_cols),
    names_to = "feature",
    values_to = "intensity"
  ) %>%
  dplyr::mutate(
    feature = as.character(feature),
    intensity = as.numeric(intensity),
    intensity_log2 = log2(intensity + 1)
  )

cat("Dimensions of data_long:\n")

print(dim(data_long))

feature_time_mean <- data_long %>%
  dplyr::group_by(feature, label) %>%
  dplyr::summarise(
    mean_log2 = mean(intensity_log2, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  dplyr::rename(time = label) %>%
  dplyr::group_by(feature) %>%
  dplyr::mutate(
    z_score = as.numeric(scale(mean_log2))
  ) %>%
  dplyr::ungroup()

cluster_input <- feature_time_mean %>%
  dplyr::select(feature, time, z_score) %>%
  tidyr::pivot_wider(
    names_from = time,
    values_from = z_score
  ) %>%
  tibble::column_to_rownames("feature")

cluster_input <- cluster_input[, time_levels]

cluster_input <- as.matrix(cluster_input)

if (any(!is.finite(cluster_input))) {
  stop("The clustering input contains non-finite Z-scores. Check for features with missing values or no variation across the three time points.")
}

km_res <- kmeans(cluster_input, centers = cluster_number, nstart = 100, iter.max = 1000)

cluster_df_raw <- tibble(
  feature = rownames(cluster_input),
  cluster_raw = km_res$cluster
)

cluster_pattern <- feature_time_mean %>%
  dplyr::left_join(cluster_df_raw, by = "feature") %>%
  dplyr::group_by(cluster_raw, time) %>%
  dplyr::summarise(
    mean_z = mean(z_score, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  tidyr::pivot_wider(
    names_from = time,
    values_from = mean_z
  )

cluster_pattern <- cluster_pattern %>%
  dplyr::mutate(
    pattern_score = Before * 1 + During * 2 + After * 3
  ) %>%
  dplyr::arrange(desc(pattern_score))

cluster_map <- tibble(
  cluster_raw = cluster_pattern$cluster_raw,
  cluster = paste0("Cluster ", seq_len(nrow(cluster_pattern)))
)

cluster_df <- cluster_df_raw %>%
  dplyr::left_join(cluster_map, by = "cluster_raw") %>%
  dplyr::mutate(
    cluster = factor(cluster, levels = paste0("Cluster ", 1:cluster_number))
  ) %>%
  dplyr::select(feature, cluster)

plot_data <- feature_time_mean %>%
  dplyr::left_join(cluster_df, by = "feature") %>%
  dplyr::mutate(
    time = factor(time, levels = time_levels, labels = time_labels),
    time_num = as.numeric(time),
    cluster = factor(cluster, levels = paste0("Cluster ", 1:cluster_number))
  )

heatmap_matrix <- plot_data %>%
  dplyr::select(feature, cluster, time, z_score) %>%
  tidyr::pivot_wider(
    names_from = time,
    values_from = z_score
  ) %>%
  dplyr::arrange(cluster, feature)

write_csv(heatmap_matrix, file.path(output_dir, "output.csv"))

make_cluster_plot <- function(cluster_name) {
  
  cluster_data <- plot_data %>%
    dplyr::filter(cluster == cluster_name)
  
  cluster_main_color <- cluster_colors[[cluster_name]]
  
  cluster_light_color <- cluster_light_colors[[cluster_name]]
  
  p <- ggplot(cluster_data, aes(x = time_num, y = z_score, group = feature)) +
    geom_line(
      color = cluster_light_color,
      alpha = individual_line_alpha,
      linewidth = individual_line_width
    ) +
    stat_summary(
      aes(group = 1),
      fun = mean,
      geom = "line",
      color = cluster_main_color,
      linewidth = mean_line_width
    ) +
    stat_summary(
      aes(group = 1),
      fun = mean,
      geom = "point",
      color = cluster_main_color,
      fill = "white",
      shape = 21,
      stroke = 0.55,
      size = mean_point_size
    ) +
    scale_x_continuous(
      breaks = 1:3,
      labels = time_labels,
      expand = expansion(mult = c(0.08, 0.08))
    ) +
    scale_y_continuous(
      limits = c(-2.2, 2.2),
      breaks = c(-2, 0, 2),
      expand = expansion(mult = c(0.04, 0.04))
    ) +
    labs(
      title = NULL,
      x = NULL,
      y = "Metabolic changes"
    ) +
    theme_classic(base_family = base_family, base_size = base_size) +
    theme(
      plot.title = element_text(color = cluster_main_color, face = "bold", size = strip_text_size, hjust = 0.5),
      axis.title.y = element_text(color = "black", face = "bold", size = axis_title_size),
      axis.text.x = element_text(color = "black", face = "bold", size = axis_text_size),
      axis.text.y = element_text(color = "black", face = "bold", size = axis_text_size),
      axis.line = element_blank(),
      axis.ticks = element_line(color = "black", linewidth = 0.35),
      axis.ticks.length = unit(0.08, "cm"),
      panel.border = element_rect(color = "black", fill = NA, linewidth = border_line_width),
      panel.background = element_rect(fill = "white", color = NA),
      plot.background = element_rect(fill = "white", color = NA),
      plot.margin = margin(4, 4, 4, 4)
    )
  
  return(p)
}

for (cluster_name in levels(cluster_df$cluster)) {
  plot_name <- gsub(" ", "_", cluster_name)
  ragg::agg_tiff(
    filename = file.path(output_dir, paste0("RT_", plot_name, "_trend.tiff")),
    width = single_fig_width_cm,
    height = single_fig_height_cm,
    units = "cm",
    res = fig_dpi,
    compression = "lzw"
  )
  print(make_cluster_plot(cluster_name))
  dev.off()
}

message("Analysis complete.")

message("Number of samples: ", nrow(data_raw))

message("Number of patients: ", length(unique(data_raw[[patient_col]])))

message("Number of metabolic features: ", length(feature_cols))

message("Results exported to: ", output_dir)