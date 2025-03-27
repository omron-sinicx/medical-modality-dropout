#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data -v /Users/ikoku/Documents/research/osx-multimodal/workspace:/data/docker_home/gu/projects/osx-multimodal/workspace

from typing import Union, Tuple, Literal
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    BinaryROC,
    BinaryPrecisionRecallCurve,
    BinaryStatScores,
    BinaryAccuracy,
)
import matplotlib.pyplot as plt
import scienceplots

from torchmetrics.functional.classification.calibration_error import _binning_bucketize


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_penet_eval'
    output_dir.mkdir(exist_ok=True, parents=True)

    load_dir = Path(
        '/data/docker_home/gu/projects/osx-multimodal/workspace/20241122_stanford_aimi_classification/test/penet/best_auroc/output/results')
    result_df = _load_fold_results(load_dir)
    print(result_df.columns)
    print(len(result_df))

    _draw_curve(
        result_df, output_dir / 'roc_curve.png', 'roc')
    _draw_curve(
        result_df, output_dir / 'pr_curve.png', 'pr')
    _draw_curve(
        result_df, output_dir / 'ec_curve.png', 'ec')

    _draw_prob_hist(result_df, output_dir / 'prob_hist.png')

    _eval_metrics(result_df).write_excel(output_dir / 'eval.xlsx')

    series_df = _load_series_df(
        Path('/data/docker_home/gu/data/stanford_aimi/series_list.csv'))
    aggregated_result_df = _aggregate_patient_result(
        result_df, series_df)

    _draw_curve(
        aggregated_result_df, output_dir / 'patient_wise_roc_curve.png', 'roc')
    _draw_curve(
        aggregated_result_df, output_dir / 'patient_wise_pr_curve.png', 'pr')
    _draw_curve(
        aggregated_result_df, output_dir / 'patient_wise_ec_curve.png', 'ec')

    _draw_prob_hist(aggregated_result_df, output_dir / 'patient_wise_prob_hist.png')
    _eval_metrics(aggregated_result_df).write_excel(output_dir / 'patent_eval.xlsx')

    aggregated_result_df.write_excel(output_dir / 'patient_result.xlsx')
    result_df.write_excel(output_dir / 'result.xlsx')



def _eval_metrics(result_df: pl.DataFrame):

    pred_keys = [
        'pred_label',
        'pred_label_calibrated',
        'pred_tuned_label',
        'pred_tuned_label_calibrated',
    ]
    labels = torch.from_numpy(result_df.select(
        'label').to_series().to_numpy().astype(int))
    result_data = []
    for key in pred_keys:
        pred_labels = torch.from_numpy(result_df.select(
            key).to_series().to_numpy().astype(int))

        state_scores = BinaryStatScores()(pred_labels, labels)
        tp, fp, tn, fn, sup = state_scores
        tp_fp_zero = (tp + fp) == 0
        tp_fn_zero = (tp + fn) == 0
        f1_zero = tp_fp_zero or tp_fn_zero
        result_data.append({
                'key': key,
                'f1':0 if f1_zero else 2 * tp / (2 * tp + fp + fn),
                'acc': (tp + tn) / (tp + tn + fp + fn),
                'prec': 0 if tp_fp_zero else tp / (tp + fp),
                'recall': 0 if tp_fn_zero else tp / (tp + fn),
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn,
                'sup': sup,
                'total': tp + fp + tn + fn,
        })

    for i, data in enumerate(result_data):
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                result_data[i][k] = v.item()
    return pl.DataFrame(result_data)



def _load_series_df(load_path: Path):
    series_df = pl.read_csv(load_path)
    series_df = series_df.select(['study_num', 'is_positive', 'n_pe_idxs'])
    series_df = series_df.with_columns(
        patient_label=pl.col('is_positive'),
        ct_label=pl.col('n_pe_idxs') >= 4)
    n1 = len(series_df)
    series_df = series_df.filter(
        pl.col('patient_label') == pl.col('ct_label'))
    n2 = len(series_df)
    print(f'{n1} -> {n2}')

    series_df = series_df.with_columns(label=pl.col('patient_label'))
    series_df = series_df.select(['study_num', 'label'])
    return series_df


def _aggregate_patient_result(
        result_df: pl.DataFrame, series_df: pl.DataFrame) -> pl.DataFrame:
    # Check ranking
    df1 = result_df.sort(by=['study_num', 'pred_prob'])
    df2 = result_df.sort(by=['study_num', 'pred_prob_calibrated'])

    study_nums1 = df1.select('study_num').to_series().to_numpy()
    study_nums2 = df2.select('study_num').to_series().to_numpy()

    assert np.all(study_nums1 == study_nums2)
    del df1, df2, study_nums1, study_nums2

    sorted_result_df = result_df.sort(
        by=['pred_prob'], descending=True)
    study_nums = result_df.select(
        'study_num').to_series().unique().to_numpy()
    aggregated_result_data = []
    for study_num in study_nums:
        study_df = sorted_result_df.filter(
            pl.col('study_num') == study_num)

        probs = study_df.select('pred_prob').to_series().to_numpy()
        assert np.argmax(probs) == 0
        aggregated_result_data.append(study_df.row(0, named=True))
        assert study_df.row(0, named=True)['pred_prob'] >= study_df.row(0, named=True)['pred_prob']

    aggregated_result_df = pl.DataFrame(aggregated_result_data)
    aggregated_result_df = aggregated_result_df.drop([
        'label',
        'accurate',
        'accurate_calibrated',
        'accurate_tuned',
        'accurate_tuned_calibrated',
    ])
    n1 = len(aggregated_result_df)
    aggregated_result_df = aggregated_result_df.join(
        series_df, on='study_num', how='inner')
    n2 = len(aggregated_result_df)
    print(f'{n1} -> {n2}')
    aggregated_result_df = aggregated_result_df.with_columns(
        accurate=(
                pl.col('pred_label') == pl.col('label')
        ).cast(pl.Int64),
        accurate_calibrated=(
                pl.col('pred_label_calibrated') == pl.col('label')
        ).cast(pl.Int64),
        accurate_tuned=(
                pl.col('pred_tuned_label') == pl.col('label')
        ).cast(pl.Int64),
        accurate_tuned_calibrated=(
                pl.col('pred_tuned_label_calibrated') == pl.col('label')
        ).cast(pl.Int64),
    )
    return aggregated_result_df

@torch.no_grad()
def _draw_prob_hist(
        result_df: pl.DataFrame,
        save_path: Path,
        n_bins: int = 15,
        dpi=300,
):
    pred_probs = result_df.select(
        'pred_prob').to_series().to_numpy()
    pred_probs_calib = result_df.select(
        'pred_prob_calibrated').to_series().to_numpy()

    probs = np.stack([pred_probs, pred_probs_calib], axis=1)

    with plt.style.context('science'):
        fig, ax = plt.subplots(dpi=dpi)

        ax.hist(
            probs, n_bins,
            density=True,
            label=['Default', 'Calibrated'],
        )
        ax.set_title('Probability Density Histogram')
        ax.set_xlabel('Probability')
        ax.set_ylabel('Density')
        ax.legend(loc='upper right')
        fig.savefig(
            save_path, bbox_inches='tight', dpi=dpi)



@torch.no_grad()
def _draw_curve(
        result_df: pl.DataFrame,
        save_path: Path,
        task: Literal['roc', 'pr', 'ec'],
        dpi=300,
        ec_n_bins=10,
):
    accuracies = result_df.select(
        'accurate').to_series().to_numpy()
    accuracies_calib = result_df.select(
        'accurate_calibrated').to_series().to_numpy()
    accuracies_tuned = result_df.select(
        'accurate_tuned').to_series().to_numpy()
    accuracies_tuned_calib = result_df.select(
        'accurate_tuned_calibrated').to_series().to_numpy()
    pred_probs = result_df.select(
        'pred_prob').to_series().to_numpy()
    pred_probs_calib = result_df.select(
        'pred_prob_calibrated').to_series().to_numpy()
    label = result_df.select('label').to_series().to_numpy()
    group_probs = {
        'Default': torch.from_numpy(pred_probs.copy()),
        'Calibrated': torch.from_numpy(pred_probs_calib),
    }
    group_accuracies = {
        'Default': torch.from_numpy(accuracies),
        'Calibrated': torch.from_numpy(accuracies_calib),
        'Default tuned': torch.from_numpy(accuracies_tuned),
        'Calibrated tuned': torch.from_numpy(accuracies_tuned_calib),
    }
    label = torch.from_numpy(label)
    del pred_probs, pred_probs_calib
    del accuracies_tuned, accuracies_tuned_calib

    random_probs = torch.rand_like(group_probs['Default'])

    with plt.style.context('science'):
        fig, ax = plt.subplots(dpi=dpi)

        for name, probs in group_probs.items():
            if task == 'roc':
                auroc = BinaryAUROC()(probs, label)
                fpr, tpr, _ = BinaryROC()(probs, label)
                ax.plot(
                    fpr, tpr
                    , label=f'{name} (AUROC={auroc:.2f})')

            elif task == 'pr':
                auprc = BinaryAveragePrecision()(probs, label)
                precision, recall, _ = BinaryPrecisionRecallCurve()(
                    probs, label)
                ax.plot(
                    recall, precision,
                    label=f'{name} (AUPRC={auprc:.2f})')
            elif task == 'ec':
                conf = torch.abs(probs - 0.5) * 2
                ce, acc_bin, conf_bin, _ = _ce_compute(
                    conf, group_accuracies[f'{name} tuned'], ec_n_bins)
                ax.plot(
                    conf_bin, acc_bin, marker='s',
                    label=f'{name} (ECE={ce:.2f})')
            else:
                raise NotImplementedError(f'Invalid task {task}')

        if task == 'roc':
            # auroc = BinaryAUROC()(random_probs, label)
            # fpr, tpr, _ = BinaryROC()(random_probs, label)
            ax.plot(
                [0, 1], [0, 1], 'k--',
                # label=f'Random (AUROC={0.5:.2f})'
            )
            ax.set_title('ROC Curve')
            ax.set_ylabel('True Positive Rate')
            ax.set_xlabel('False Positive Rate')
            ax.legend(loc='lower right')
        elif task == 'pr':
            auprc = BinaryAveragePrecision()(random_probs, label)
            precision, recall, _ = BinaryPrecisionRecallCurve()(
                random_probs, label)
            ax.plot(
                recall, precision, 'k--',
                label=f'Random (AUPRC={auprc:.2f})')
            ax.set_title('Precision-Recall Curve')
            ax.set_ylabel('Precision')
            ax.set_xlabel('Recall')
            ax.legend(loc='upper right')
        elif task == 'ec':
            ax.plot(
                [0, 1], [0, 1], 'k--',
            )
            ax.set_title('Calibration Curve')
            ax.set_ylabel('Accuracy')
            ax.set_xlabel('Average Confidence')
            ax.legend(loc='lower right')

        else:
            raise NotImplementedError(f'Invalid task {task}')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        fig.savefig(
            save_path, bbox_inches='tight', dpi=dpi)


def _load_fold_results(
        load_dir: Path, folds=None) -> pl.DataFrame:
    if folds is None:
        folds = [0, 1, 2, 3]
    fold_dfs = []
    for fold in folds:
        load_path = load_dir / f'pred_probs_f{fold}.xlsx'
        assert load_path.exists(), load_path
        fold_dfs.append(pl.read_excel(load_path))
    result_df = pl.concat(fold_dfs)
    return result_df


def _ce_compute(
    confidences: torch.Tensor,
    accuracies: torch.Tensor,
    bin_boundaries: Union[torch.Tensor, int],
    norm: str = "l1",
    debias: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute the calibration error given the provided bin boundaries and norm.

    Args:
        confidences: The confidence (i.e. predicted prob) of the top1 prediction.
        accuracies: 1.0 if the top-1 prediction was correct, 0.0 otherwise.
        bin_boundaries: Bin boundaries separating the ``linspace`` from 0 to 1.
        norm: Norm function to use when computing calibration error. Defaults to "l1".
        debias: Apply debiasing to L2 norm computation as in
            `Verified Uncertainty Calibration`_. Defaults to False.

    Raises:
        ValueError: If an unsupported norm function is provided.

    Returns:
        Tensor: Calibration error scalar.

    """
    if isinstance(bin_boundaries, int):
        bin_boundaries = torch.linspace(0, 1, bin_boundaries + 1, dtype=confidences.dtype, device=confidences.device)

    if norm not in {"l1", "l2", "max"}:
        raise ValueError(f"Argument `norm` is expected to be one of 'l1', 'l2', 'max' but got {norm}")

    with torch.no_grad():
        acc_bin, conf_bin, prop_bin = _binning_bucketize(confidences, accuracies, bin_boundaries)

    if norm == "l1":
        ce = torch.sum(torch.abs(acc_bin - conf_bin) * prop_bin)
    elif norm == "max":
        ce = torch.max(torch.abs(acc_bin - conf_bin))
    elif norm == "l2":
        ce = torch.sum(torch.pow(acc_bin - conf_bin, 2) * prop_bin)
        # NOTE: debiasing is disabled in the wrapper functions. This implementation differs from that in sklearn.
        if debias:
            # the order here (acc_bin - 1 ) vs (1 - acc_bin) is flipped from
            # the equation in Verified Uncertainty Prediction (Kumar et al 2019)/
            debias_bins = (acc_bin * (acc_bin - 1) * prop_bin) / (prop_bin * accuracies.size()[0] - 1)
            ce += torch.sum(torch.nan_to_num(debias_bins))  # replace nans with zeros if nothing appeared in a bin
        ce = torch.sqrt(ce) if ce > 0 else torch.tensor(0)
    else:
        raise NotImplementedError(
            f"Unsupported norm function: {norm}")

    idx_take = torch.argsort(conf_bin, descending=False)
    acc_bin = acc_bin[idx_take]
    conf_bin = conf_bin[idx_take]
    prop_bin = prop_bin[idx_take]
    return ce, acc_bin, conf_bin, prop_bin

if __name__ == '__main__':
    main()