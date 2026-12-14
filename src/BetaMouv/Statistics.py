# src/BetaMouv/Statistics.py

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

        self.data["laser_group"] = data["laser_cond"] + "." + data["laser_intensity"]


    def compute_statistics(self, comparisons, data = None):
        return super().compute_statistics(comparisons, data, group_by=["laser_cond", "laser_intensity"])


    def compute_permutation_effect_size(self, data: pd.DataFrame, n_perm: int) -> dict : 
        if data is None:
            data = self.data

        beta_on = data[
            (data["laser_type"] == "Beta") &
            (data["laser_state"] == "LaserOn")
        ]

        conti_on = data[
            (data["laser_type"] == "Conti") &
            (data["laser_state"] == "LaserOn")
        ]

        off = data[data["laser_state"] == "LaserOff"]

        # beta_on = data[
        #     (data["condition"] == "Beta") &
        #     (data["laser_state"] == "LaserOn")
        # ]
        # beta_off = data[
        #     (data["condition"] == "Beta") &
        #     (data["laser_state"] == "LaserOff")
        # ]

        # conti_on = data[
        #     (data["condition"] == "Conti") &
        #     (data["laser_state"] == "LaserOn")
        # ]
        # conti_off = data[
        #     (data["condition"] == "Conti") &
        #     (data["laser_state"] == "LaserOff")
        # ]


        # Permutation test 
        b_observed_diff, b_perm_diff, b_pval = self.permutation_test(beta_on, off, n_perm)
        c_observed_diff, c_perm_diff, c_pval = self.permutation_test(conti_on, off, n_perm)
        bc_observed_diff, bc_perm_diff, bc_pval = self.permutation_test(conti_on, beta_on, n_perm)

        print("Beta vs OFF", b_pval)
        print("Conti vs OFF", c_pval)
        print("Beta vs Conti", bc_pval)

        results = [
            {
                "Condition" : "Beta vs OFF",
                "observed mean difference" : b_observed_diff,
                "permutation differences" : b_perm_diff,
                "p_value" : b_pval,
            },
            {
                "Condition" : "Conti vs OFF",
                "observed mean difference" : c_observed_diff,
                "permutation differences" : c_perm_diff,
                "p_value" : c_pval,
            },
            {
                "Condition" : "Beta vs Conti",
                "observed mean difference" : bc_observed_diff,
                "permutation differences" : bc_perm_diff,
                "p_value" : bc_pval,
            }
        ]

        res = pd.DataFrame(results)
        df = res.set_index("Condition")
        print(df[["observed mean difference", "p_value"]].T)

        return results