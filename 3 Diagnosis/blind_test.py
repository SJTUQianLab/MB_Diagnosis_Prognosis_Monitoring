# -*- coding: utf-8 -*-
# @Date    : 2026-03-10
# @Author  : Xinyan Pang (xinyan_pang@sjtu.edu.cn)

"""

Input: table in csv, one sample per row, with the columns
       label (1 for positive and 0 for negative)
       cohort ("train", "test", or "validation" (optional))
       followed by one column per feature

Function: machine learning (LR, LASSO regression; RR, ridge regression; RF, random forest;
          NN, neural network; EN, elastic net)

Output: result for train, test, and validation (optional) cohort

"""

from blind_test_utils_v4 import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
import warnings

warnings.filterwarnings('ignore')

# parameter for machine learning
clf_name = "LR"  # LR (LASSO), RR (ridge), RF, NN, EN
score_method = 'roc_auc'  # 'roc_auc' for AUC, 'accuracy' for accuracy, 'f1' for F1 score, 'precision' for precision, and 'recall' for recall in grid search
validation_flag = False
standardization = True
folds = 5  # number of folds for cross validation, 5 for default, can be changed to other values
repeat_num = 20  # number of repeats for cross validation, 20 for default, can be changed to other values
cutoff = 0.50  # cutoff for classification, 0.5 for default, can be changed to other values
data_path = "/Users/pangxinyan/Desktop/Available data and code/3 Diagnose/Diagnosis_panel.csv"


def get_param_grid(clf_name):
    """Parameter grid for each classifier"""
    param_grids = {
        'EN': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
        },
        'LR': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
        },
        'RR': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
        },
        'RF': {
            'n_estimators': [10, 20, 50, 100],
            'max_depth': [5, 10],
            'min_samples_split': [5]
        },
        'NN': {
            'hidden_layer_sizes': [(100, 50), (50, 100), (50, 50)],
            'alpha': [0.01, 0.1, 1, 10, 100]
        }
    }
    return param_grids.get(clf_name, {})


def create_base_classifier(clf_name):
    """Base classifier before hyperparameter tuning"""
    if clf_name == "EN":
        return LogisticRegression(penalty='elasticnet', solver='saga', tol=0.01,
                                  class_weight="balanced", random_state=1, max_iter=1000)
    elif clf_name == "LR":
        return LogisticRegression(penalty='l1', tol=0.01, solver='liblinear',
                                  class_weight="balanced", random_state=1, max_iter=1000)
    elif clf_name == "RR":
        return LogisticRegression(penalty='l2', tol=0.01, solver='lbfgs',
                                  class_weight="balanced", random_state=1, max_iter=1000)
    elif clf_name == "RF":
        return RandomForestClassifier(class_weight="balanced", random_state=1)
    elif clf_name == "NN":
        return MLPClassifier(solver='adam', activation="relu", random_state=1, max_iter=1000)


def grid_search_optimization(train_xs_buffer, train_ys_buffer, clf_name, cv_folds=5, scoring='roc_auc'):
    """Grid search for hyperparameter tuning"""
    train_xs = train_xs_buffer.copy()
    train_ys = train_ys_buffer.copy()

    print(f"\nRunning grid search for {clf_name}...")
    start_time = time.time()

    param_grid = get_param_grid(clf_name)
    if not param_grid:
        print(f"No parameter grid defined for {clf_name}, using default parameters")
        return create_base_classifier(clf_name), {}, 0, {}

    print(f"Parameter grid for {clf_name}: {param_grid}")
    base_clf = create_base_classifier(clf_name)
    grid_search = GridSearchCV(
        estimator=base_clf,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        scoring=scoring,
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(train_xs, train_ys)

    end_time = time.time()
    print(f"Grid search completed in {end_time - start_time:.2f} seconds")

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_, grid_search.cv_results_


# create output path
base_path = os.getcwd()
out_dir = os.path.join(base_path, clf_name + "_blind_test")
mkdirs(out_dir)

if validation_flag:
    print(clf_name + " for model building, internal test, and external validation is selected")
else:
    print(clf_name + " for model building and internal test is selected")

#   load dataset for machine learning
data_df = pd.read_csv(data_path)
data_df = data_df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle the dataset

if validation_flag:
    train_xs, train_ys, test_xs, test_ys, validation_xs, validation_ys, features = load_data(
        data_df, standardization, validation_flag)
    print("The feature number of the dataset is:", len(features))
    print("The sample number of all dataset is:", len(train_xs) + len(test_xs) + len(validation_xs),
          "train dataset is:",
          len(train_xs), "internal test dataset is:", len(test_xs), "and external validation dataset is:",
          len(validation_xs))
else:
    train_xs, train_ys, test_xs, test_ys, features = load_data(
        data_df, standardization, validation_flag)
    print("The feature number of the dataset is:", len(features))
    print("The sample number of all dataset is:", len(train_xs) + len(test_xs), "train dataset is:",
          len(train_xs), "and internal test dataset is:", len(test_xs))

#   grid search for hyperparameter optimization
best_model, best_params, best_cv_score, cv_results_ = grid_search_optimization(train_xs, train_ys, clf_name,
                                                                               cv_folds=folds, scoring=score_method)

#   collect the results of all the trained parameters
all_train_paras = cv_results_['params']
all_train_mean_scores = cv_results_['mean_test_score']
all_train_std_scores = cv_results_['std_test_score']

print(f"Best parameters found: {best_params}")
print(f"Best {score_method} score: {best_cv_score:.4f}\n")

#   evaluate the best model using cross-validation in the training set
print(f"Evaluating the best model with {folds}-fold cross-validation in the training set...")
outs = cross_validation(train_xs, train_ys, best_model, folds, repeat_num=repeat_num, cutoff=cutoff)
best_probs_val = outs["probs"]
best_aucs_val = outs["aucs"]
best_rocx_val = outs["rocx"]
best_rocys_val = outs["rocys"]
roc_best_thresholds_train = outs["roc_best_thresholds"]
best_prx_val = outs["prx"]
best_prys_val = outs["prys"]

#   retrain the best model, do the internal test and external validation (optional)
print(f"\nRetraining the best model on the entire training set and evaluating on the test and validation sets...")
best_model.fit(train_xs, train_ys)
test_pre_prob = best_model.predict_proba(test_xs)[:, 1]
test_auc, test_auc_ci, test_sen, test_spe, test_pre, test_rec, test_acc, test_ap, test_ap_ci = compute_results(test_ys,
                                                                                                               test_pre_prob,
                                                                                                               cutoff)
print(
    f"Test: {test_auc:.3f} ({test_auc_ci[0]:.3f}, {test_auc_ci[1]:.3f}) "
    f"{test_sen:.3f} {test_spe:.3f} {test_pre:.3f} {test_rec:.3f} "
    f"{test_acc:.3f} {test_ap:.3f} ({test_ap_ci[0]:.3f}, {test_ap_ci[1]:.3f})"
)

if validation_flag:
    validation_pre_prob = best_model.predict_proba(validation_xs)[:, 1]
    validation_auc, validation_auc_ci, validation_sen, validation_spe, validation_pre, validation_rec, validation_acc, validation_ap, validation_ap_ci = compute_results(
        validation_ys,
        validation_pre_prob, cutoff)
    print(
        f"validation: {validation_auc:.3f} ({validation_auc_ci[0]:.3f}, {validation_auc_ci[1]:.3f}) "
        f"{validation_sen:.3f} {validation_spe:.3f} {validation_pre:.3f} {validation_rec:.3f} "
        f"{validation_acc:.3f} {validation_ap:.3f} ({validation_ap_ci[0]:.3f}, {validation_ap_ci[1]:.3f})"
    )

#   roc_curve and pr_curve for internal test
test_roc_x, test_roc_y, _ = roc_curve_plot(test_ys, test_pre_prob)
test_pr_x, test_pr_y = pre_rec_curve_plot(test_ys, test_pre_prob)

#   roc_curve for external validation
if validation_flag:
    validation_roc_x, validation_roc_y, _ = roc_curve_plot(validation_ys, validation_pre_prob)
    validation_pr_x, validation_pr_y = pre_rec_curve_plot(validation_ys, validation_pre_prob)

#   output for all the train results
train_dir = os.path.join(out_dir, "train_results")
mkdirs(train_dir)

#   output the performance for all the trained parameters
out_df_all_models = pd.DataFrame()
out_df_all_models["paras"] = np.array(all_train_paras)
out_df_all_models["mean_scores"] = np.array(all_train_mean_scores)
out_df_all_models["std_scores"] = np.array(all_train_std_scores)
out_df_all_models.to_csv(os.path.join(train_dir, "all_trained_result.csv"), index=False)

#   output for train prob of the best model
out_df_train = pd.DataFrame()
out_df_train["label"] = train_ys
out_df_train["prob"] = best_probs_val
out_df_train.to_csv(os.path.join(train_dir, "train_best_prob.csv"), index=False)

#   output for train roc value of the best model
out_rocvalue_val = pd.DataFrame()
out_rocvalue_val["roc_value"] = best_aucs_val
out_rocvalue_val.to_csv(os.path.join(train_dir, "train_best_val_roc_value.csv"), index=True)

#   output for train threshold of the best model
out_threshold_val = pd.DataFrame()
out_threshold_val["roc_best_thresholds"] = roc_best_thresholds_train
out_threshold_val.to_csv(os.path.join(train_dir, "train_best_val_roc_threshold.csv"), index=True)

#   output for train roc curve
out_roc_train = pd.DataFrame()
out_roc_train["roc-x"] = best_rocx_val
for i, buffer in enumerate(best_rocys_val):
    out_roc_train["roc-y-fold-" + str(i)] = buffer
out_roc_train["roc-y-mean"] = np.array(best_rocys_val).mean(axis=0)
out_roc_train.to_csv(os.path.join(train_dir, "train_roc.csv"), index=False)

#   output for train pr curve
out_pr_train = pd.DataFrame()
out_pr_train["pr-x"] = best_prx_val
for i, buffer in enumerate(best_prys_val):
    out_pr_train["pr-y-fold-" + str(i)] = buffer
out_pr_train["pr-y-mean"] = np.array(best_prys_val).mean(axis=0)
out_pr_train.to_csv(os.path.join(train_dir, "train_pr.csv"), index=False)

#   output for all the test results
test_dir = os.path.join(out_dir, "test_results")
mkdirs(test_dir)

#   output for test prob of the best model
out_df_test = pd.DataFrame()
out_df_test["label"] = test_ys
out_df_test["prob"] = test_pre_prob
out_df_test.to_csv(os.path.join(test_dir, "test_prob.csv"), index=False)

#   output for test roc curve
out_roc_test = pd.DataFrame()
out_roc_test["x"] = test_roc_x
out_roc_test["y"] = test_roc_y
out_roc_test.to_csv(os.path.join(test_dir, "test_roc.csv"), index=False)

#   output for test pr curve
out_pr_test = pd.DataFrame()
out_pr_test["x"] = test_pr_x
out_pr_test["y"] = test_pr_y
out_pr_test.to_csv(os.path.join(test_dir, "test_pr.csv"), index=False)

#   output for all the validation results
if validation_flag:
    validation_dir = os.path.join(out_dir, "validation_results")
    mkdirs(validation_dir)

#   output for validation prob of the best model
if validation_flag:
    out_df_validation = pd.DataFrame()
    out_df_validation["label"] = validation_ys
    out_df_validation["prob"] = validation_pre_prob
    out_df_validation.to_csv(os.path.join(validation_dir, "validation_prob.csv"), index=False)

    #   output for validation roc curve
    out_roc_val = pd.DataFrame()
    out_roc_val["x"] = validation_roc_x
    out_roc_val["y"] = validation_roc_y
    out_roc_val.to_csv(os.path.join(validation_dir, "validation_roc.csv"), index=False)

    #   output for validation pr curve
    out_pr_val = pd.DataFrame()
    out_pr_val["x"] = validation_pr_x
    out_pr_val["y"] = validation_pr_y
    out_pr_val.to_csv(os.path.join(validation_dir, "validation_pr.csv"), index=False)
