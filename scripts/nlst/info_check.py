#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import polars as pl
from pathlib import Path
from xmodules.utils import os_utils
from scripts.nlst.process_table import _make_embedding_info_df

def main():
    data_root = os_utils.format_path_string(r'/data/docker_home/gu/data/nlst')

    embedding_sample_df = _make_embedding_info_df(data_root)
    print(embedding_sample_df)

    print(
        len(embedding_sample_df),
        'CTs in total.',
    )
    print(
        embedding_sample_df['patient_id'].n_unique(),
        'patients in total.',
    )

    for key in ['cancer_in_2', 'cancer_in_1']:
        print(
            embedding_sample_df[key].sum(),
            'CTs with', key,
        )

pass


if __name__ == '__main__':
    main()