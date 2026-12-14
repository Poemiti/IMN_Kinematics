# src/DopaMouv/Statistics.py

from src.Base.Statistics import Statistics as BaseStat

from pathlib import Path
import pandas as pd
import numpy as np

from scipy import stats
from statsmodels.stats.multitest import multipletests


class Statistics(BaseStat):
    """Class to compute statistic on scalar metrics computed for several trials
    Dataframe must contain the following columns : 
    trial_name, metric1, metric2, metric3, laser_type, laser_state, laser_intensity,"""

    def __init__(self,data: pd.DataFrame, metric: str):
        super().__init__(data, metric)

        self.data["laser_group"] = data["laser_cond"] + "." + data["pulse_type"]


    def compute_statistics(self, comparisons, data = None):
        return super().compute_statistics(comparisons, data, group_by=["laser_cond", "pulse_type"])


    def compute_permutation_effect_size(self, data: pd.DataFrame, n_perm: int) -> dict : 
        # TODO
        pass