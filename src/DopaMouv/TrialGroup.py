# src/DopaMouv/TrialGroup.py


from src.Base.TrialGroup import TrialGroup as BaseTrialGroup
from .Statistics import Statistics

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
import src.utils as u

cfg = u.load_config("./config/DopaMouv/project_info.yaml")
BODYPARTS_TO_USE = cfg["bodyparts"]

LASER_STATE_PALETTE = {
    "LaserOff" :"slategray",
    "LaserOn" : "tomato"
}
LASER_STATE_HATCH = {          
    "LaserOff": "oo",
    "LaserOn": "",
}
LASER_STATE_DASH = {
    "LaserOff" : (4,2),
    "LaserOn" : ""
}

class TrialGroup(BaseTrialGroup): 

    trial_cls = Trial
    stat_cls = Statistics


    def __init__(self, filenames, condition):
        super().__init__(filenames, condition)

        self.crop_laser_period = False


    def load_valid_tracking(self, trial, bodyparts, only_valid=True): 
        tracking = DLCTracking(path=trial.clean_pred_path,
                                view=trial.camera_view, 
                                bodyparts_to_use=bodyparts,
                                time_pad_off=trial.time_pad_off,
                                cm_per_pixel=trial.cm_per_pixel,
                                status=trial.trajs_success, 
                                outcomes=trial.tracking_success)

        if not tracking.is_valid(): 
            return None
        return tracking.load(only_valid=only_valid)

    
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

            traj_set = self.load_valid_tracking(trial, BODYPARTS_TO_USE, False)

            if traj_set is None: # = no valid trajectories
                continue

            per_bp = {}
            for bp in BODYPARTS_TO_USE: 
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

            traj_set = self.load_valid_tracking(trial, BODYPARTS_TO_USE, False)

            if traj_set is None: # = no valid trajectories
                continue

            per_bp = {}
            for bp in BODYPARTS_TO_USE: 
                traj: TrajectoryDLC = traj_set[bp]
                df = traj._apply_shift(trial.camera_shift) # shift in pixel
                df = traj._array_to_scaled_cartesian(df)  # put to cm and cartesian plane
                df: dict[str, float] = traj.compute_scalar_metrics(df)

                per_bp[bp] = pd.DataFrame([df]) 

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

    def plot_tendency_metrics(self, value , save_as, bodypart: str = "finger_3", show_units: bool=False, show_beha: str = "spatial_behavior"): 
        data = self.kinematics_df()
        data = self.extract_bodypart_data(data, bodypart)
        return self._lineplot_tendency(data=data, save_as=save_as, 
                                    x='relative_t', y=value, 
                                    hue="laser_state", hue_palette=LASER_STATE_PALETTE, hue_dashes=LASER_STATE_DASH,
                                    row="pulse_type", col="task",
                                    show_units=show_units,
                                    title=f"{value} over time\n bodypart= {bodypart}, n trials: {len(data.groupby('name'))}",)

    def violin_statistic(self, comparisons, metric, save_as, 
                         bodypart = "finger_3", strip = True, 
                         condition_name = "task", 
                         order = ["Conti_LaserOff", "Beta_LaserOff", "Conti_LaserOn", "Beta_LaserOn"], 
                         merge_Off = False, 
                         hue="pulse_type", hue_palette = None):
        
        return super().violin_statistic(comparisons, metric, 
                                        save_as, bodypart, strip, 
                                        condition_name, order, 
                                        merge_Off, hue, hue_palette)