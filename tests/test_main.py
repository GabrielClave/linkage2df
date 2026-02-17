import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from linkage2df.segments import linkage_to_segments, propagate_clusters, merge_horizontal_segments

# Dummy fixture linkage and cluster array
@pytest.fixture
def simple_linkage():
    # Example linkage: 5 leaves -> 4 merges
    linkage = np.array([
        [0, 1, 0.1, 2],  # merge 0 and 1
        [3, 4, 0.1, 2],  # merge 3 and 4
        [2, 5, 0.2, 3],  # merge 2 and 1rst merge
        [6, 7, 0.4, 5]   # final merge of the two previous merges
    ])

    return linkage

@pytest.fixture
def simple_clusters():

    # example clusters for the leaves
    clusters = np.array([1, 1, 1, 2, 2])
    
    return clusters


def test_linkage_to_segments(simple_linkage, simple_clusters):

    df = linkage_to_segments(simple_linkage, simple_clusters)

    expected_df = pd.DataFrame({
    'x_start': {
        0: 5.0, 1: 15.0, 2: 35.0, 3: 45.0, 4: 25.0, 5: 40.0,
        6: 10.0, 7: 32.5, 8: 5.0, 9: 35.0, 10: 25.0, 11: 10.0
    },
    'x_end': {
        0: 5.0, 1: 15.0, 2: 35.0, 3: 45.0, 4: 25.0, 5: 40.0,
        6: 10.0, 7: 32.5, 8: 15.0, 9: 45.0, 10: 40.0, 11: 32.5
    },
    'y_start': {
        0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.1,
        6: 0.1, 7: 0.2, 8: 0.1, 9: 0.1, 10: 0.2, 11: 0.4
    },
    'y_end': {
        0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1, 4: 0.2, 5: 0.2,
        6: 0.4, 7: 0.4, 8: 0.1, 9: 0.1, 10: 0.2, 11: 0.4
    },
    'merge_id': {
        0: 6, 1: 6, 2: 5, 3: 5, 4: 7, 5: 7,
        6: 8, 7: 8, 8: 6, 9: 6, 10: 7, 11: 8
    },
    'clusters': {
        0: '2', 1: '2', 2: '1', 3: '1', 4: '1', 5: '1',
        6: '0', 7: '0', 8: '2', 9: '1', 10: '1', 11: '0'
    },
    'type': {
        0: 'vertical', 1: 'vertical', 2: 'vertical', 3: 'vertical',
        4: 'vertical', 5: 'vertical', 6: 'vertical', 7: 'vertical',
        8: 'horizontal', 9: 'horizontal', 10: 'horizontal', 11: 'horizontal'
    },
    'is_leaf': {
        0: True, 1: True, 2: True, 3: True, 4: True, 5: False,
        6: False, 7: False, 8: False, 9: False, 10: False, 11: False
    },
    'rank': {
        0: 0.0, 1: 1.0, 2: 3.0, 3: 4.0, 4: 2.0, 5: np.nan,
        6: np.nan, 7: np.nan, 8: np.nan,
        9: np.nan, 10: np.nan, 11: np.nan
    },
    'label': {
        0: '3', 1: '4', 2: '0', 3: '1', 4: '2', 5: pd.NA,
        6: pd.NA, 7: pd.NA, 8: pd.NA, 9: pd.NA, 10: pd.NA, 11: pd.NA
    }
    }
    )

    assert_frame_equal(df, expected_df, check_dtype=False)

def test_merge_horizontal_segments_example():

    df = pd.DataFrame({
        'x_start': [0, 0.5, 2, 4, 1], # merge the first 3, not the last 2
        'x_end': [1, 2, 3, 6, 2],
        'y_start': [5, 5, 5, 5, 4],
        'y_end': [5, 5, 5, 5, 4],
        'type': ['horizontal', 'horizontal', 'horizontal', 'horizontal', 'horizontal'],
        'merge_id': [1, 1, 1, 2, 2],
        'clusters': ['1', '1', '1', '2', '2']
    })

    merged = merge_horizontal_segments(df)

    expected = pd.DataFrame({'x_start': {0: 1.0, 1: 0.0, 2: 4.0}, #line 1 is group with y = 4, then merged line and not merged line
                            'x_end': {0: 2, 1: 3, 2: 6},
                            'y_start': {0: 4, 1: 5, 2: 5},
                            'y_end': {0: 4, 1: 5, 2: 5},
                            'type': {0: 'horizontal', 1: 'horizontal', 2: 'horizontal'},
                            'merge_id': {0: 2, 1: 1, 2: 1},
                            'clusters': {0: '2', 1: '1', 2: '2'}})

    assert_frame_equal(merged, expected)

def test_propagate_clusters_output(simple_linkage, simple_clusters):

    cluster_map = propagate_clusters(simple_linkage, simple_clusters, default_cluster="0")

    expected = {
        0: "1",
        1: "1",
        2: "1",
        3: "2",
        4: "2",
        5: "1",   # merge of leaf 0 and 1
        6: "2",   # merge of leaf 3 and 4
        7: "1",   # merge of 2 and 5
        8: "0",   # merge of 6 and 6 -> default cluster
    }

    assert cluster_map == expected