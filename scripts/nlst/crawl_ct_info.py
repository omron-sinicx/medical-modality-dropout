#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
import time

import polars as pl
import numpy as np
from pathlib import Path
from typing import Sequence, Union
import math
import requests
from pathlib import Path
from tqdm import tqdm
from xmodules.utils import os_utils
from xmodules.utils.typing import TypePathLike


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_crawl_ct_info'
    output_dir.mkdir(parents=False, exist_ok=True)
    save_path = output_dir / 'nlst_info.xlsx'

    cookies = {
        '_ga': 'GA1.1.1791723561.1713903287',
        '__utmc': '204232706',
        '_ga_DH6P7T48RF': 'GS1.1.1736494357.6.1.1736494469.0.0.0',
        '__utma': '204232706.1791723561.1713903287.1736494469.1736496822.6',
        '__utmz': '204232706.1736496822.6.5.utmcsr=cancerimagingarchive.net|utmccn=(referral)|utmcmd=referral|utmcct=/',
        '_ga_20PXPQ3WDZ': 'GS1.1.1736496818.8.1.1736496822.0.0.0',
        '_ga_NCPXM3H63D': 'GS1.1.1736523437.4.1.1736523536.0.0.0',
        'NBIA_data': '%7B%22lastAccess%22%3A%7B%22date%22%3A%7B%22day%22%3A11%2C%22month%22%3A1%2C%22year%22%3A2025%7D%7D%2C%22showIntro%22%3Atrue%2C%22cartSortState%22%3A%22%5B0%2C0%2C1%2C0%2C0%2C0%2C0%2C0%2C0%2C0%5D%22%2C%22queryTypeTab%22%3A0%2C%22criteriaQueryShow%22%3A%22%7B%5C%22showQueryAvailable%5C%22%3Afalse%2C%5C%22showQuerySubjectIds%5C%22%3Atrue%2C%5C%22showQueryPhantoms%5C%22%3Afalse%2C%5C%22showQueryThirdParty%5C%22%3Afalse%2C%5C%22showQueryCollections%5C%22%3Atrue%2C%5C%22showQueryImageModality%5C%22%3Atrue%2C%5C%22showQueryAnatomicalSite%5C%22%3Atrue%2C%5C%22showQuerySpecies%5C%22%3Atrue%7D%22%2C%22searchResultSortState%22%3A%22%5B0%2C0%2C1%2C0%2C0%2C0%2C0%2C0%2C0%2C0%5D%22%2C%22search_results_rows_PerPage%22%3A10%2C%22carts_PerPage%22%3A10%2C%22dataDisplayTab%22%3A1%2C%22guest%22%3Atrue%7D',
    }

    headers = {
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9,ja;q=0.8,zh-CN;q=0.7,zh;q=0.6',
        'Authorization': 'Bearer eyJhbGciOiJIUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJkZGFhMGY3YS1kZTBmLTRkYWQtYjM1ZS05MjljYjBiMTY3YjgifQ.eyJleHAiOjE3MzY1Mzc5OTIsImlhdCI6MTczNjUzMDc5MiwianRpIjoiY2E3NGY1MDItNmFiOS00YWRiLTgzMjktYTE2Y2FiNzFmODNlIiwiaXNzIjoiaHR0cHM6Ly9rZXljbG9hay5kYm1pLmNsb3VkL2F1dGgvcmVhbG1zL1RDSUEiLCJhdWQiOiJhY2NvdW50Iiwic3ViIjoiZjowMTliNTYzNC1kYWJkLTQyMTEtYTQxZC03MjNjNDRhZmNmZmQ6bmJpYV9ndWVzdCIsInR5cCI6IkJlYXJlciIsImF6cCI6Im5iaWEiLCJzZXNzaW9uX3N0YXRlIjoiZGJlYTFjYWMtODJhOS00N2FiLTgzNzUtNzRlNjg4ZGJlYzJjIiwiYWNyIjoiMSIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL3NlcnZpY2VzLmNhbmNlcmltYWdpbmdlYXJjaGl2ZS5uZXQiLCJodHRwczovL25iaWEuY2FuY2VyaW1hZ2luZ2VhcmNoaXZlLm5ldCIsImh0dHBzOi8vd3d3LmNhbmNlcmltYWdpbmdlYXJjaGl2ZS5uZXQiLCIqIiwiaHR0cDovL3RjaWEtbmJpYS0yLmFkLnVhbXMuZWR1OjQ1MjEwIiwiaHR0cHM6Ly9jYW5jZXJpbWFnaW5nZWFyY2hpdmUubmV0IiwiaHR0cDovL3RjaWEtbmJpYS0xLmFkLnVhbXMuZWR1OjQ1MjEwIiwiaHR0cHM6Ly9wdWJsaWMuY2FuY2VyaW1hZ2luZ2VhcmNoaXZlLm5ldCJdLCJyZWFsbV9hY2Nlc3MiOnsicm9sZXMiOlsib2ZmbGluZV9hY2Nlc3MiLCJkZWZhdWx0LXJvbGVzLXRjaWEiLCJ1bWFfYXV0aG9yaXphdGlvbiJdfSwicmVzb3VyY2VfYWNjZXNzIjp7ImFjY291bnQiOnsicm9sZXMiOlsibWFuYWdlLWFjY291bnQiLCJtYW5hZ2UtYWNjb3VudC1saW5rcyIsInZpZXctcHJvZmlsZSJdfX0sInNjb3BlIjoib3BlbmlkIHByb2ZpbGUgZW1haWwiLCJzaWQiOiJkYmVhMWNhYy04MmE5LTQ3YWItODM3NS03NGU2ODhkYmVjMmMiLCJlbWFpbF92ZXJpZmllZCI6dHJ1ZSwibmFtZSI6Ik5CSUEgR3Vlc3QiLCJwcmVmZXJyZWRfdXNlcm5hbWUiOiJuYmlhX2d1ZXN0IiwiZ2l2ZW5fbmFtZSI6Ik5CSUEiLCJmYW1pbHlfbmFtZSI6Ikd1ZXN0IiwiZW1haWwiOiJuYmlhX2d1ZXN0QGNhbmNlcmltYWdpbmdhcmNoaXZlLm5ldCJ9.gOnT6Qx2UtgO6F877Jby7UpE2kBhKmH6E1yoTM23Thw',
        'Connection': 'keep-alive',
        'Content-Type': 'application/x-www-form-urlencoded',
        # 'Cookie': '_ga=GA1.1.1791723561.1713903287; __utmc=204232706; _ga_DH6P7T48RF=GS1.1.1736494357.6.1.1736494469.0.0.0; __utma=204232706.1791723561.1713903287.1736494469.1736496822.6; __utmz=204232706.1736496822.6.5.utmcsr=cancerimagingarchive.net|utmccn=(referral)|utmcmd=referral|utmcct=/; _ga_20PXPQ3WDZ=GS1.1.1736496818.8.1.1736496822.0.0.0; _ga_NCPXM3H63D=GS1.1.1736523437.4.1.1736523536.0.0.0; NBIA_data=%7B%22lastAccess%22%3A%7B%22date%22%3A%7B%22day%22%3A11%2C%22month%22%3A1%2C%22year%22%3A2025%7D%7D%2C%22showIntro%22%3Atrue%2C%22cartSortState%22%3A%22%5B0%2C0%2C1%2C0%2C0%2C0%2C0%2C0%2C0%2C0%5D%22%2C%22queryTypeTab%22%3A0%2C%22criteriaQueryShow%22%3A%22%7B%5C%22showQueryAvailable%5C%22%3Afalse%2C%5C%22showQuerySubjectIds%5C%22%3Atrue%2C%5C%22showQueryPhantoms%5C%22%3Afalse%2C%5C%22showQueryThirdParty%5C%22%3Afalse%2C%5C%22showQueryCollections%5C%22%3Atrue%2C%5C%22showQueryImageModality%5C%22%3Atrue%2C%5C%22showQueryAnatomicalSite%5C%22%3Atrue%2C%5C%22showQuerySpecies%5C%22%3Atrue%7D%22%2C%22searchResultSortState%22%3A%22%5B0%2C0%2C1%2C0%2C0%2C0%2C0%2C0%2C0%2C0%5D%22%2C%22search_results_rows_PerPage%22%3A10%2C%22carts_PerPage%22%3A10%2C%22dataDisplayTab%22%3A1%2C%22guest%22%3Atrue%7D',
        'Origin': 'https://nlst.cancerimagingarchive.net',
        'Referer': 'https://nlst.cancerimagingarchive.net/nbia-search/',
        'Sec-Fetch-Dest': 'empty',
        'Sec-Fetch-Mode': 'cors',
        'Sec-Fetch-Site': 'same-origin',
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        'sec-ch-ua': '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        'sec-ch-ua-mobile': '?0',
        'sec-ch-ua-platform': '"macOS"',
    }

    subject_response = requests.post(
        'https://nlst.cancerimagingarchive.net/nbia-api/services/getSimpleSearchWithModalityAndBodyPartPaged',
        cookies=cookies,
        headers=headers,
        data={
            'criteriaType0': 'CollectionCriteria',
            'value0': 'NLST',
            'criteriaType1': 'ImageModalityCriteria',
            'value1': 'CT',
            'tool': 'nbiaclient',
            'sortField': 'subject',
            'sortDirection': 'ascending',
            'start': '0',
            'size': '100000',
        },
    )
    assert subject_response.status_code == 200, subject_response.status_code
    subject_response = subject_response.json()

    series_identifiers = []
    for subject_result in tqdm(
            subject_response['resultSet'],
            'Scanning subjects',
            total=len(subject_response['resultSet'])
    ):
        for study_result in subject_result['studyIdentifiers']:
            series_identifiers.extend(study_result['seriesIdentifiers'])
    print(f'Found {len(series_identifiers)} series identifiers.')

    chunk_size = 10000
    n_chunks = math.ceil(len(series_identifiers) / chunk_size)

    result_dfs = []
    for i in tqdm(range(n_chunks), 'Crawling chunks', total=n_chunks):
        chunk_series_identifiers = (
            series_identifiers[i * chunk_size:(i + 1) * chunk_size])
        result_df = _crawl_series(
            chunk_series_identifiers, cookies, headers)
        result_dfs.append(result_df)
    result_df = pl.concat(result_dfs)
    print('Series:', len(result_df))
    result_df = result_df.unique(
        subset=["patient_id", "study_id", "series_id"],
        maintain_order=True,
    )
    del result_dfs
    print('Unique series:', len(result_df))
    print('Saving to', save_path)
    result_df.write_excel(save_path)



def _crawl_series(series_identifiers: Sequence[str], cookies, headers):
    time.sleep(1)
    series_response = requests.post(
        'https://nlst.cancerimagingarchive.net/nbia-api/services/getStudyDrillDown',
        cookies=cookies,
        headers=headers,
        data={'list': series_identifiers},
    )
    assert series_response.status_code == 200, series_response.status_code
    series_response = series_response.json()
    result_table_data = []
    for study_result in series_response:
        study_date = int(study_result['date'])
        for series_data in study_result['seriesList']:
            seriesNumber = int(series_data['seriesNumber'])
            seriesUID = series_data['seriesUID']
            numberImages = int(series_data['numberImages'])
            modality = series_data['modality']
            manufacturer = series_data['manufacturer']
            annotationsFlag = series_data['annotationsFlag']
            annotationsSize = int(series_data['annotationsSize'])
            patientId = int(series_data['patientId'])
            patientPkId = int(series_data['patientPkId'])
            studyId = series_data['studyId']
            studyPkId = int(series_data['studyPkId'])
            totalSizeForAllImagesInSeries = int(series_data['totalSizeForAllImagesInSeries'])
            project = series_data['project']
            description = series_data['description']
            dataProvenanceSiteName = series_data['dataProvenanceSiteName']
            manufacturerModelName = series_data['manufacturerModelName']
            softwareVersion = series_data['softwareVersion']
            maxFrameCount = int(series_data['maxFrameCount'])
            bodyPartExamined = series_data['bodyPartExamined']
            descriptionURI = series_data['descriptionURI']
            sopClassUID = series_data['sopClassUID']
            licenseName = series_data['licenseName']
            licenseUrl = series_data['licenseUrl']
            commercialRestrictions = series_data['commercialRestrictions']
            seriesId = series_data['seriesId']
            seriesPkId = int(series_data['seriesPkId'])
            exactSize = series_data['exactSize']

            data = {
                'project': project,
                'patient_id': patientId,
                'study_id': studyId,
                'series_id': seriesId,
                'series_uid': seriesUID,
                'sop_class_uid': sopClassUID,
                'study_date': study_date,
                'modality': modality,
                'body_part_examined': bodyPartExamined,
                'number_images': numberImages,
                'manufacturer': manufacturer,
                # 'manufacturer_model_name': manufacturerModelName,
                'exact_size': exactSize,
                # 'series_number': seriesNumber,
                # 'total_size_for_all_images_in_series': totalSizeForAllImagesInSeries,
                # 'description': description,
                # 'description_url': descriptionURI,
                # 'annotations_flag': annotationsFlag,
                # 'annotations_size': annotationsSize,
                # 'data_provenance_site_name': dataProvenanceSiteName,
                # 'max_frame_count': maxFrameCount,
                # 'commercial_restrictions': commercialRestrictions,
                # 'license_name': licenseName,
                # 'license_url': licenseUrl,
                # 'patient_pkid': patientPkId,
                # 'study_pkid': studyPkId,
                # 'series_pkid': seriesPkId,
                # 'software_ersion': softwareVersion,
            }
            result_table_data.append(data)
    result_table = pl.DataFrame(result_table_data)
    del result_table_data
    return result_table


def _load_ct_feats(load_path: Union[TypePathLike, Sequence[TypePathLike]]):
    if isinstance(load_path, str):
        load_path = os_utils.format_path_string(load_path)
    if not isinstance(load_path, Sequence):
        load_path = [load_path]
    load_path = [os_utils.format_path_string(p) for p in load_path]
    load_paths = load_path
    del load_path

    res = {}
    for load_path in load_paths:
        feats_data = np.load(load_path, allow_pickle=True)['arr_0'].item()

        """
        {
            filename: {
                'embedding': np.ndarray,
                'cancer_in_2': int,
                'cancer_in_1': int,
            }
        }
        """


        res.update(feats_data)
    return res

if __name__ == '__main__':
    main()