# -*- coding: utf-8 -*-
# @Date    : 2026-03-10
# @Author  : Xinyan Pang (xinyan_pang@sjtu.edu.cn)

import os
import shutil
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, confusion_matrix, precision_recall_curve, average_precision_score
import time  # used by blind_test_v4.py through "from blind_test_utils_v4 import *"
import compare_auc_delong
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def mkdirs(file_dir):
    if os.path.exists(file_dir):
        shutil.rmtree(file_dir)  # remove the existing directory
        os.makedirs(file_dir)
    else:
        os.makedirs(file_dir)


def load_data(data_df_buffer, standardization, validation_flag):
    data_df = data_df_buffer.copy()
    train_marker = "train"
    test_marker = "test"
    validation_marker = "validation"

    ys = data_df.pop("label").values.astype(np.int64)
    cohorts = data_df.pop("cohort").values
    features = list(data_df.columns)
    xs = data_df.values.astype(np.float64)
    xs = np.log2(xs)

    train_mask = np.where(np.array(cohorts) == str(train_marker))
    test_mask = np.where(np.array(cohorts) == str(test_marker))
    if validation_flag:
        validation_mask = np.where(np.array(cohorts) == str(validation_marker))

    #   normalize the data
    if standardization:
        x_train = pd.DataFrame(xs[train_mask])
        x_test = pd.DataFrame(xs[test_mask])
        if validation_flag:
            x_validation = pd.DataFrame(xs[validation_mask])
        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)
        if validation_flag:
            x_validation = scaler.transform(x_validation)
    else:
        x_train = xs[train_mask]
        x_test = xs[test_mask]
        if validation_flag:
            x_validation = xs[validation_mask]
    if validation_flag:
        return x_train, ys[train_mask], x_test, ys[test_mask], x_validation, ys[validation_mask], features
    else:
        return x_train, ys[train_mask], x_test, ys[test_mask], features


def compute_results(trues_ori, preds_ori, cutoff):
    """
    Compute various metrics including AUC and AUPRC with their confidence intervals.
    """
    trues = trues_ori.copy()
    preds = preds_ori.copy()

    # Classify predictions based on cutoff
    pred_cla = (np.array(preds) > cutoff).astype(int)

    # Compute AUC and its 95% CI using DeLong method
    alpha = 0.05
    auc, auc_cov = compare_auc_delong.delong_roc_variance(trues, preds)
    auc_std = np.sqrt(auc_cov)
    if auc_std == 0:
        auc_ci = [auc, auc]
    else:
        lower_upper_q = [alpha / 2, 1 - alpha / 2]
        auc_ci = stats.norm.ppf(lower_upper_q, loc=auc, scale=auc_std)
        auc_ci[auc_ci > 1] = 1

    # Compute AUPRC and its 95% CI using bootstrap method
    ap, ap_ci = bootstrap_auprc_ci(trues, preds, n_bootstraps=200, alpha=0.05)

    # Compute other metrics from confusion matrix
    con_mat = confusion_matrix(trues, pred_cla)
    sen = float(con_mat[1, 1]) / (con_mat[1, 0] + con_mat[1, 1])
    spe = float(con_mat[0, 0]) / (con_mat[0, 0] + con_mat[0, 1])
    pre = float(con_mat[1, 1]) / (con_mat[1, 1] + con_mat[0, 1])
    rec = float(con_mat[1, 1]) / (con_mat[1, 1] + con_mat[1, 0])
    acc = float(con_mat[0, 0] + con_mat[1, 1]) / (con_mat[0, 0] + con_mat[0, 1] + con_mat[1, 0] + con_mat[1, 1])

    return auc, auc_ci, sen, spe, pre, rec, acc, ap, ap_ci


def bootstrap_auprc_ci(y_true, y_pred, n_bootstraps=200, alpha=0.05):
    """
    Calculate AUPRC confidence interval using bootstrapping.

    Args:
        y_true: array-like of shape (n_samples,), true binary labels
        y_pred: array-like of shape (n_samples,), predicted probabilities
        n_bootstraps: int, number of bootstrap samples
        alpha: float, confidence level

    Returns:
        auprc: float, average precision score
        ci: tuple of (lower, upper) bounds of confidence interval
    """
    # Calculate the base AUPRC
    base_auprc = average_precision_score(y_true, y_pred, pos_label=1)

    # Generate bootstrap indices
    rng = np.random.RandomState(42)
    bootstrap_scores = []

    # Perform bootstrapping
    n_samples = len(y_true)
    for i in range(n_bootstraps):
        # Sample with replacement
        indices = rng.randint(0, n_samples, n_samples)
        sample_true = y_true[indices]
        sample_pred = y_pred[indices]

        # Calculate score for this bootstrap sample
        score = average_precision_score(sample_true, sample_pred, pos_label=1)
        bootstrap_scores.append(score)

    # Calculate confidence interval
    ci_lower = np.percentile(bootstrap_scores, (alpha) / 2 * 100)
    ci_upper = np.percentile(bootstrap_scores, (1 - alpha / 2) * 100)

    return base_auprc, (ci_lower, ci_upper)


def roc_curve_plot(true_y, pred_y):
    fpr, tpr, thresholds = roc_curve(true_y, pred_y)
    roc_x = np.linspace(0, 1, 2000)
    roc_y = np.interp(roc_x, fpr, tpr)
    roc_y[0] = 0.0
    roc_y[-1] = 1.0

    youden_index = np.argmax(tpr - fpr)
    best_threshold = thresholds[youden_index]

    return roc_x, roc_y, best_threshold


def pre_rec_curve_plot(true_y, pred_y):
    pre, rec, thresholds = precision_recall_curve(true_y, pred_y)
    pre = np.flipud(pre)
    rec = np.flipud(rec)

    pr_x = np.linspace(0, 1, 2000)
    pr_y = np.interp(pr_x, rec, pre)
    pr_y[0] = pr_y[1]
    pr_y[-1] = pr_y[-2]

    return pr_x, pr_y


def cross_validation(all_xs_buffer, all_ys_buffer, best_model, folds=5, repeat_num=20, cutoff=0.5):
    all_xs = all_xs_buffer.copy()
    all_ys = all_ys_buffer.copy()

    probs = []
    roc_ys = []
    roc_best_thresholds = []
    pr_ys = []

    aucs = []
    auc_cis = []
    sens = []
    spes = []
    pres = []
    recs = []
    accs = []
    aps = []
    ap_cis = []

    for i in range(repeat_num):
        sfolder = StratifiedKFold(n_splits=folds, shuffle=True, random_state=i + 1)
        probs_buffer = np.zeros(len(all_ys), dtype=float)

        for train_label, test_label in sfolder.split(all_xs, all_ys):

            train_x, val_x = all_xs[train_label], all_xs[test_label]
            train_y, val_y = all_ys[train_label], all_ys[test_label]

            best_model.fit(train_x, train_y)
            val_pred = best_model.predict_proba(val_x)[:, 1]
            probs_buffer[test_label] = val_pred

            val_auc, val_auc_ci, val_sen, val_spe, val_pre, val_rec, val_acc, val_ap, val_ap_ci = compute_results(val_y,
                                                                                                                  val_pred,
                                                                                                                  cutoff)
            aucs.append(val_auc)
            auc_cis.append(val_auc_ci)
            sens.append(val_sen)
            spes.append(val_spe)
            pres.append(val_pre)
            recs.append(val_rec)
            accs.append(val_acc)
            aps.append(val_ap)
            ap_cis.append(val_ap_ci)

            #   for roc curve plot
            roc_x, roc_y, best_threshold = roc_curve_plot(val_y, val_pred)
            roc_ys.append(roc_y)
            roc_best_thresholds.append(best_threshold)

            #   for pr curve plot
            pr_x, pr_y = pre_rec_curve_plot(val_y, val_pred)
            pr_ys.append(pr_y)
        probs.append(probs_buffer)

    probs = np.array(probs)

    aucs = np.array(aucs)
    auc_cis = np.array(auc_cis)
    sens = np.array(sens)
    spes = np.array(spes)
    pres = np.array(pres)
    recs = np.array(recs)
    accs = np.array(accs)
    aps = np.array(aps)
    ap_cis = np.array(ap_cis)

    outs = {
        "probs": probs.mean(axis=0),
        "rocx": roc_x,
        "rocys": roc_ys,
        "roc_best_thresholds": np.array(roc_best_thresholds),
        "prx": pr_x,
        "prys": pr_ys,
        "aucs": np.array(aucs),
        "auc_cis": np.array(auc_cis),
        "aps": np.array(aps),
        "ap_cis": np.array(ap_cis),
        "sens": np.array(sens),
        "spes": np.array(spes),
        "pres": np.array(pres),
        "recs": np.array(recs),
        "accs": np.array(accs)
    }

    print(
        f"Train: {aucs.mean():.3f} "
        f"({np.mean([ci[0] for ci in auc_cis]):.3f}, {np.mean([ci[1] for ci in auc_cis]):.3f}) "
        f"{sens.mean():.3f} {spes.mean():.3f} {pres.mean():.3f} {recs.mean():.3f} "
        f"{accs.mean():.3f} {aps.mean():.3f} "
        f"({np.mean([ci[0] for ci in ap_cis]):.3f}, {np.mean([ci[1] for ci in ap_cis]):.3f})"
    )

    return outs
