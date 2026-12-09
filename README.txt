Serum Metabolic Fingerprints Decode Diagnostic, Prognostic, and Longitudinal Monitoring Signatures in Medulloblastoma

This project uses serum metabolic fingerprints to distinguish children with medulloblastoma (MB) from healthy controls (HCs). It also builds serum metabolic risk scores for overall and event-free survival and tracks how metabolic profiles change during radiotherapy.

Requirements: Python with numpy, pandas, scipy and scikit-learn. R with survival, tidyverse, ggplot2, cowplot, ggrepel, ggtext and ragg.

1 MB_SMFs.csv
  Full-spectrum data for 358 baseline samples (185 MBs, 173 HCs).
  Columns are label (1 = MB, 0 = HC), cohort (train or test), and Feature 1 through Feature 1213.

2 Volcano plot.R
  Reads 1 MB_SMFs.csv and compares MB with HCs in the train cohort.
  Writes Volcano_plot.tiff and Volcano_output.csv (fold changes, p-values, BH-adjusted q values and up/down classifications).

3 Diagnose
  blind_test.py trains and tests a diagnostic classifier using Diagnosis_panel.csv (358 samples, label, cohort and five metabolite intensities). 
  For full-spectrum analysis, set data_path to 1 MB_SMFs.csv.
  Run from this folder. The default model writes LR_blind_test/train_results/ and LR_blind_test/test_results/ with predicted probabilities, ROC and precision-recall curves, and training cross-validation results.
  blind_test_utils_v4.py loads the data and computes cross-validation metrics.
  compare_auc_delong.py computes DeLong ROC-AUC variance from labels and scores.

4 Prognosis
  OS-prognosis_analysis.R reads OS_panel.csv (overall survival time, event and three-feature intensities) and writes OS_patient_scores.csv.
  EFS-prognosis_analysis.R reads EFS_panel.csv (event-free survival time, event and four-feature intensities) and writes
  EFS_patient_scores.csv.
  Both outputs are saved in this folder.

5 Monitoring
  Cluster.R reads Radiotherapy_panel.csv (29 features in 237 samples from 79 patients). 
  Each row has a patient ID and a label for the sampling time (1 = BRT, 2 = DRT, 3 = ART).
  It groups features by their trends across the three time points and writes output.csv (cluster and three time-point Z-scores per feature) and RT_Cluster_1_trend.tiff, RT_Cluster_2_trend.tiff and RT_Cluster_3_trend.tiff in this folder.

License and citation
  The R and Python scripts in this repository are licensed under the MIT License. The data files (.csv) in this repository are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).
  If you use the data or code for non-commercial research, please cite the associated article.
