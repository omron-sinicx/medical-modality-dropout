#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Tuple

from pathlib import Path
import polars as pl
import matplotlib
import matplotlib.pyplot as plt
import scienceplots


def main():
    this_dir = Path(__file__).parent
    dpi = 300
    output_dir = this_dir / 'out_topk_performance'
    output_dir.mkdir(parents=False, exist_ok=True)
    prob_metric_c2_df = pl.read_excel(
        this_dir / 'prob_metrics_c2.xlsx',
    ).with_columns(mode=pl.lit('c2'))
    prob_metric_c1_df = pl.read_excel(
        this_dir / 'prob_metrics_c1.xlsx',
    ).with_columns(mode=pl.lit('c1'))

    prob_metric_df = pl.concat([prob_metric_c1_df, prob_metric_c2_df])
    del prob_metric_c2_df, prob_metric_c1_df

    prob_metric_df = prob_metric_df.filter(
        pl.col('folds_agg') == 'all',
    ).sort('top_k')

    with plt.style.context('science'):
        for target in ['auroc', 'ap']:
            fig, ax = plt.subplots(dpi=dpi)
            for mode in ['c1', 'c2']:
                mode_df = prob_metric_df.filter(pl.col('mode') == mode)
                tok_ks = mode_df.select(
                    'top_k').to_series().to_numpy()
                y_values = mode_df.select(
                    target).to_series().to_numpy()
                ax.plot(
                    tok_ks, y_values,
                    marker='o', linestyle='-',
                    label=(
                        f'Cancer in '
                        f'{"1 year" if mode == "c1" else "2 years"}'
                    ),
                )

            ax.legend()
            ax.invert_xaxis()
            ax.set_xticks([
                36,
                32,
                28,
                24,
                20,
                16,
                12,
                8,
                4,
            ])
            ax.set_xlabel('Top K features')
            ax.set_ylabel('AUROC' if target == 'auroc' else 'AP')

            fig.savefig(
                output_dir
                / f'{target}.png',
                dpi=dpi, bbox_inches='tight',
            )
            plt.close(fig)


if __name__ == '__main__':
    main()
