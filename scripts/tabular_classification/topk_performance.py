#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data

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

    prob_metric_df = pl.read_excel(this_dir / 'prob_metrics.xlsx')
    # prob_metric_df = prob_metric_df.with_columns(
    #     top_k=pl.col('run').map_elements(
    #         lambda x: int(x.split('_')[-1][3:])).cast(pl.Int32),
    # ).sort('top_k', descending=False)

    prob_metric_df = prob_metric_df.with_columns(
        pl.col('run').map_elements(
            lambda run: dict(
                zip(('top_k', 'n_layers'), _parse_method_name(run))
            )
        ).alias("result")
    ).unnest("result").sort(
        ['n_layers', 'top_k'], descending=False,
    )
    print(prob_metric_df)


    unique_n_layers = prob_metric_df.select(
        'n_layers').to_series().unique().to_numpy()

    with plt.style.context('science'):

        for calib in [True, False]:
            calib_df = prob_metric_df.filter(pl.col('calib') == calib)
            for target in ['auroc', 'ap']:
                fig, ax = plt.subplots(dpi=dpi)
                for n_layers in unique_n_layers:
                    metric_df = calib_df.filter(
                        pl.col('n_layers') == n_layers
                    )
                    tok_ks = metric_df.select(
                        'top_k').to_series().to_numpy()
                    y_values = metric_df.select(
                        target).to_series().to_numpy()
                    ax.plot(
                        tok_ks, y_values,
                        marker='o', linestyle='-',
                        label=f'{n_layers} layers',
                    )

                ax.legend()
                ax.invert_xaxis()
                ax.set_xscale('log', base=2)
                ax.set_xticks([
                    2 ** 10,
                    2 ** 9,
                    2 ** 8,
                    2 ** 7,
                    2 ** 6,
                    2 ** 5,
                    2 ** 4,
                    2 ** 3,
                    2 ** 2,
                    2
                ])
                ax.get_xaxis().set_major_formatter(
                    matplotlib.ticker.ScalarFormatter())
                ax.set_xlabel('Top K features')
                ax.set_ylabel('AUROC' if target == 'auroc' else 'AP')

                fig.savefig(
                    output_dir
                    / f'{target}_{"calib" if calib else "default"}.png',
                    dpi=dpi, bbox_inches='tight',
                )
                plt.close(fig)


def _parse_method_name(method_name: str) -> Tuple[int, int]:
    top_k = int(method_name.split('_')[-1][3:])
    strings = method_name.split('-')
    if len(strings) == 1:
        n_layers = 3
    else:
        assert len(strings) == 2
        n_layers = int (strings[-1].split('_')[0][:-1])
    return top_k, n_layers


if __name__ == '__main__':
    main()