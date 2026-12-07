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
input_file <- file.path(script_dir, "1 MB_SMFs.csv")
output_plot_file <- file.path(script_dir, "Volcano_plot.tiff")
output_result_file <- file.path(script_dir, "Volcano_output.csv")

exp_group <- "1"
ctrl_group <- "0"
paired <- FALSE
p_adjust <- TRUE
q_value_threshold <- 0.05
fold_change_threshold <- 2.0

plot_width_cm <- 9.3
plot_height_cm <- 7
dpi_value <- 600
font_family <- "Arial"
font_size_pt <- 11

panel_line_width <- 0.70
tick_line_width <- 0.70
threshold_line_width <- 0.55
point_alpha <- 1.00
point_size_range <- c(0.01, 5)
tick_length_cm <- 0.10
legend_box_spacing_cm <- 0.20

x_limits <- c(-2.5, 2.5)
y_limits <- c(-5, 50)
x_breaks <- c(-2.5, 0, 2.5)
y_breaks <- c(0, 20, 40)
x_label <- "<b>Log<sub>2</sub>FC</b>"
y_label <- "<b>-Lg (q-value)</b>"

show_labels <- FALSE
label_top_n <- 5

shade_alpha <- 0.10
shade_down_color <- "#3288bdff"
shade_up_color <- "#d53e4fff"
y_arrow <- -3

# ==============================
# ==============================

packages_needed <- c("ggplot2", "cowplot", "dplyr", "ggrepel", "readr", "ggtext")
new_packages <- packages_needed[!(packages_needed %in% installed.packages()[, "Package"])]
if (length(new_packages) > 0) install.packages(new_packages)

library(ggplot2)
library(cowplot)
library(dplyr)
library(ggrepel)
library(readr)
library(ggtext)
library(grid)

data_ori <- read.csv(input_file, check.names = FALSE)
feature_cols <- grep("^Feature [0-9]+$", names(data_ori), value = TRUE)
data_ori <- data_ori[which(data_ori$cohort == "train"), c("label", "cohort", feature_cols), drop = FALSE]

data <- subset(data_ori, label %in% c(exp_group, ctrl_group))
if (nrow(data) == 0) {
  stop("No samples remain after filtering. Check the label column and the exp_group and ctrl_group settings.")
}

labels <- as.character(data$label)
metabolite_data <- data[, -c(1:2), drop = FALSE]
metabolite_data <- as.data.frame(lapply(metabolite_data, as.numeric))
colnames(metabolite_data) <- colnames(data)[-c(1:2)]
if (ncol(metabolite_data) == 0) {
  stop("No metabolic feature columns were found. Check the input file.")
}

p_values_raw <- numeric(ncol(metabolite_data))
fold_changes <- numeric(ncol(metabolite_data))

for (i in seq_along(p_values_raw)) {
  group_exp <- metabolite_data[[i]][labels == exp_group]
  group_ctrl <- metabolite_data[[i]][labels == ctrl_group]
  group_exp <- group_exp[!is.na(group_exp)]
  group_ctrl <- group_ctrl[!is.na(group_ctrl)]

  if (length(group_exp) < 2 || length(group_ctrl) < 2) {
    p_values_raw[i] <- NA_real_
    fold_changes[i] <- NA_real_
    next
  }

  var_equal <- FALSE
  var_test_result <- try(var.test(group_exp, group_ctrl), silent = TRUE)
  if (!inherits(var_test_result, "try-error")) {
    var_equal <- isTRUE(var_test_result$p.value >= 0.05)
  }

  t_test_result <- try(
    t.test(x = group_exp, y = group_ctrl, paired = paired, var.equal = var_equal),
    silent = TRUE
  )
  p_values_raw[i] <- if (inherits(t_test_result, "try-error")) NA_real_ else t_test_result$p.value

  mean_ctrl <- mean(group_ctrl)
  fold_changes[i] <- if (is.na(mean_ctrl) || mean_ctrl == 0) NA_real_ else mean(group_exp) / mean_ctrl
}

q_values <- if (p_adjust) p.adjust(p_values_raw, method = "BH") else p_values_raw

plot_data <- data.frame(
  Metabolite = names(metabolite_data),
  Fold_change = fold_changes,
  Log2_fold_change = log2(fold_changes),
  p_value_raw = p_values_raw,
  q_value = q_values
)
plot_data$Log2_fold_change[!is.finite(plot_data$Log2_fold_change)] <- NA_real_

min_nonzero_q <- suppressWarnings(min(plot_data$q_value[plot_data$q_value > 0], na.rm = TRUE))
if (!is.finite(min_nonzero_q)) min_nonzero_q <- 1e-300
q_for_plot <- ifelse(plot_data$q_value == 0, min_nonzero_q / 10, plot_data$q_value)
plot_data$Neg_log10_qvalue <- -log10(q_for_plot)
plot_data$Neg_log10_qvalue[!is.finite(plot_data$Neg_log10_qvalue)] <- NA_real_

plot_data$Significance <- !is.na(plot_data$q_value) & (plot_data$q_value < q_value_threshold)
plot_data$Regulation <- ifelse(
  plot_data$Significance & !is.na(plot_data$Fold_change) & (plot_data$Fold_change > fold_change_threshold),
  "Up",
  ifelse(
    plot_data$Significance & !is.na(plot_data$Fold_change) & (plot_data$Fold_change < 1 / fold_change_threshold),
    "Down",
    "N.S."
  )
)

up_n <- sum(plot_data$Regulation == "Up", na.rm = TRUE)
down_n <- sum(plot_data$Regulation == "Down", na.rm = TRUE)

volcano_plot <- ggplot(plot_data, aes(x = Log2_fold_change, y = Neg_log10_qvalue)) +
  annotate("rect",
           xmin = x_limits[1], xmax = -log2(fold_change_threshold),
           ymin = -log10(q_value_threshold), ymax = y_limits[2],
           fill = shade_down_color, alpha = shade_alpha) +
  annotate("rect",
           xmin = log2(fold_change_threshold), xmax = x_limits[2],
           ymin = -log10(q_value_threshold), ymax = y_limits[2],
           fill = shade_up_color, alpha = shade_alpha) +
  geom_point(aes(color = Log2_fold_change, size = Neg_log10_qvalue),
             alpha = point_alpha, na.rm = TRUE) +
  scale_colour_gradientn(
    colours = c("#3288bdff", "#abdda4ff", "#fee08bff", "#d53e4fff"),
    values = c(0, 0.4, 0.7, 1),
    guide = guide_colorbar(title = "<b>Log<sub>2</sub>FC </b>")
  ) +
  scale_size_continuous(
    range = point_size_range,
    name = "<b>-Lg (q-value)</b>",
    breaks = pretty(range(plot_data$Neg_log10_qvalue, na.rm = TRUE), n = 3)
  ) +
  labs(x = x_label, y = y_label) +
  theme_cowplot() +
  theme(
    legend.position = "right",
    legend.justification = c(0.5, 0.5),
    legend.box.spacing = unit(legend_box_spacing_cm, "cm"),
    plot.margin = margin(3, 5, 5, 5),
    axis.text = element_text(family = font_family, size = font_size_pt, color = "black", face = "bold"),
    axis.title.x = element_markdown(family = font_family, size = font_size_pt, color = "black"),
    axis.title.y = element_markdown(family = font_family, size = font_size_pt, color = "black"),
    legend.title = element_markdown(family = font_family, size = font_size_pt, color = "black"),
    legend.text = element_text(family = font_family, size = font_size_pt, color = "black", face = "bold"),
    legend.background = element_rect(fill = "transparent", color = NA),
    legend.key = element_rect(fill = "transparent", color = NA),
    panel.border = element_rect(color = "black", fill = NA, linewidth = panel_line_width),
    axis.line = element_blank(),
    axis.ticks = element_line(color = "black", linewidth = tick_line_width),
    axis.ticks.length = unit(tick_length_cm, "cm"),
    text = element_text(family = font_family, size = font_size_pt, face = "bold", color = "black")
  ) +
  coord_cartesian(xlim = x_limits, ylim = y_limits, clip = "off") +
  scale_x_continuous(breaks = x_breaks, expand = c(0, 0)) +
  scale_y_continuous(breaks = y_breaks, expand = c(0, 0)) +
  geom_vline(xintercept = c(-log2(fold_change_threshold), log2(fold_change_threshold)),
             linetype = "dotdash", color = "black", linewidth = threshold_line_width) +
  geom_hline(yintercept = -log10(q_value_threshold),
             linetype = "dotdash", color = "black", linewidth = threshold_line_width) +
  annotate("segment",
           x = -log2(fold_change_threshold), xend = -log2(fold_change_threshold) - 1.35,
           y = y_arrow, yend = y_arrow,
           arrow = arrow(length = unit(0.25, "cm")),
           colour = "#71C6D4", linewidth = panel_line_width + 0.15) +
  annotate("text",
           x = mean(c(-log2(fold_change_threshold), -log2(fold_change_threshold) - 1.27)),
           y = y_arrow + 2.2, label = paste0("Down(", down_n, ")"),
           colour = "#71C6D4", fontface = "bold", family = font_family, size = 3) +
  annotate("segment",
           x = log2(fold_change_threshold), xend = log2(fold_change_threshold) + 1.35,
           y = y_arrow, yend = y_arrow,
           arrow = arrow(length = unit(0.25, "cm")),
           colour = "#DC5776", linewidth = panel_line_width + 0.15) +
  annotate("text",
           x = mean(c(log2(fold_change_threshold), log2(fold_change_threshold) + 1.0)),
           y = y_arrow + 2.2, label = paste0("Up(", up_n, ")"),
           colour = "#DC5776", fontface = "bold", family = font_family, size = 3)

if (show_labels) {
  annotation_data <- bind_rows(
    plot_data %>% filter(Regulation == "Up") %>% arrange(q_value, p_value_raw) %>% head(label_top_n),
    plot_data %>% filter(Regulation == "Down") %>% arrange(q_value, p_value_raw) %>% head(label_top_n)
  )
  volcano_plot <- volcano_plot +
    geom_text_repel(data = annotation_data, aes(label = Metabolite),
                    family = font_family, fontface = "bold",
                    size = font_size_pt / ggplot2::.pt * 2.8,
                    box.padding = 1.0, point.padding = 0.8,
                    segment.color = "black", max.overlaps = Inf)
}

ggsave(filename = output_plot_file, plot = volcano_plot,
       width = plot_width_cm, height = plot_height_cm, units = "cm",
       dpi = dpi_value, compression = "lzw", device = "tiff", bg = "transparent")

plot_data_export <- plot_data %>%
  select(Metabolite, Fold_change, Log2_fold_change,
         p_value = p_value_raw, q_value, Neg_log10_qvalue, Significance, Regulation)
write_excel_csv(plot_data_export, output_result_file)

cat("Volcano plot complete. q < ", q_value_threshold, ", FC > ", fold_change_threshold, "\n", sep = "")
cat("Upregulated: ", up_n, ", downregulated: ", down_n, "\n", sep = "")
cat("Files created: ", output_plot_file, ", ", output_result_file, "\n", sep = "")
