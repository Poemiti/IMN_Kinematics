# src/DopaMouv/TrialGroup.py


from src.Base.TrialGroup import TrialGroup as BaseTrialGroup
from src.BetaMouv.Statistics import Statistics

from .Trial import Trial
from .Trajectory import TrajectoryDLC, DLCTracking
from .Behavior import Behavior

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np 
from pathlib import Path
from datetime import datetime


class TrialGroup(BaseTrialGroup): 

    trial_cls = Trial

    def __init__(self, filenames, condition):
        super().__init__(filenames, condition)

        self.crop_laser_period = False


    def clean_df(self, df: pd.DataFrame) -> pd.DataFrame: 
        """Check 'crop_laser_period' flag
        crop_laser_period : crop trial timeseries around the laser period 
        (0.1 sec before pad off --> 0.1 after end of the opto stim)"""

        has_2_levels = df.columns.nlevels == 2

        if self.crop_laser_period :
            if has_2_levels :
                if ("trial", "t") in df.columns :
                    t = df["trial"]["t"]
                    pad_off = df["trial"]["time_pad_off"]
                else:
                    return df
                
            else: 
                t = df["t"]
                pad_off = df["time_pad_off"]

            df = df[
                (t >= pad_off - 0.1) &
                (t <= pad_off + 0.4)
            ]
            
        return df


    def behavior_df(self): 
        pass

    def kinematics_df(self): 
        """Many rows per trial (one per frame/timestamp) : for plots over time."""

        if self._kinematics_df is not None:
            return self.clean_df(self._kinematics_df)
            
        trial_dfs = []

        for trial in tqdm(self.trials, desc="Building kinematics_df"):
            if not trial.is_valid() :
                continue

            bodyparts = list(trial.trajs_success.keys())
            traj_set = self.load_valid_tracking(trial, bodyparts, True)

            if traj_set is None: # = no valid trajectories
                continue

            per_bp = {}
            for bp in traj_set: 
                traj: TrajectoryDLC = traj_set[bp]
                df = traj._apply_shift(trial.camera_shift) # shift in pixel
                df = traj._array_to_scaled_cartesian(df)  # put to cm and cartesian plane
                df = traj.compute_instant_metrics(df) # in cm system

                if self.crop_laser_period: 
                    df = df.crop_xy(df, trial.time_pad_off - 0.1, trial.time_pad_off + 0.4)
                
                per_bp[bp] = df.reset_index(drop=True)

            # shared time axis (assumes all bodyparts share the same frames)
            t = next(iter(per_bp.values()))["t"]
            assert all(len(d) == len(t) for d in per_bp.values()), f"length mismatch in {trial.name}"

            meta = pd.DataFrame({("trial", col): [val] * len(t)
                                for col, val in trial.identity().items()})
            meta[("trial", "t")] = t.values
            meta[("trial", "relative_t")] = (t - trial.time_pad_off).round(3).values
            meta[("trial", "index_order")] = range(len(t))

            metrics = pd.concat({bp: d.drop(columns="t") for bp, d in per_bp.items()}, axis=1)
            trial_dfs.append(pd.concat([meta, metrics], axis=1))

        res = pd.concat(trial_dfs, axis=0, ignore_index=True)
        res.columns.names = ["bodypart", "metric"]
        self._kinematics_df = res

        return res

    def scalar_df(self) -> pd.DataFrame: 
        if self._scalar_df is not None:
            return self.clean_df(self._scalar_df)
    
        trial_dfs = []

        for trial in tqdm(self.trials, desc="Building scalar_df"):
            if not trial.is_valid() or trial.time_pad_off is None:
                continue

            bodyparts = list(trial.trajectories.keys())
            traj_set = self.load_valid_tracking(trial, bodyparts)

            if traj_set is None: # = no valid trajectories
                continue

            per_bp = {}
            for bp in traj_set: 
                traj: TrajectoryDLC = traj_set[bp]
                d: dict[str, float] = traj.compute_scalar_metrics()
                
                if self.crop_laser_period:
                    traj = traj.crop_xy(trial.time_pad_off - 0.1, trial.time_pad_off + 0.4)  # adapt to your API
                
                per_bp[bp] = pd.DataFrame([d]) 

            meta = pd.DataFrame({("trial", col): [val] for col, val in trial.identity().items()})
            metrics = pd.concat(per_bp, axis=1)

            trial_dfs.append(pd.concat([meta, metrics], axis=1))

        res = pd.concat(trial_dfs, axis=0, ignore_index=True)
        res.columns.names = ["bodypart", "metric"]
        self._scalar_df = res

        return res



    #################### plotting ##########################



    def trial_success_rate(self, save_as, show: bool = False): 
        return self._countplot_success_rate(self.trial_success_df(), None, save_as, show)

    def trajectories_success_rate(self, save_as, show: bool = False): 
        return self._countplot_success_rate(self.bodypart_success_df(), "bodypart", save_as, show)

    def tracking_success_rate(self, save_as, show: bool = False): 
        return self._countplot_success_rate(self.tracking_success_df(), None, save_as, show)

