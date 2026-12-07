# src/Base/TrialGroup.py

from .Trial import Trial as BaseTrial
from .Trajectory import DLCTracking
import joblib, os, shutil
from pathlib import Path
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt



custom_params = {"axes.spines.right": False, "axes.spines.top": False}
sns.set_theme("talk", style="ticks", rc=custom_params, palette="pastel")

BOOL_PALETTE = {True: "yellowgreen", False: "tomato"}



class TrialGroup:
    """Manager to filter trials to use by their group name"""

    trial_cls = BaseTrial  

    def __init__(self, filenames: list[Path], condition: dict):
        self.filenames = filenames
        self.condition = condition

        self.keep_val = []
        for cond, criteria in self.condition.items():
            self.keep_val.extend(value for value, keep in criteria.items() if keep)
        self.group_name = "_".join(self.keep_val)
        print("\n",self.group_name)

        self.keep_joblib: list[str] = None
        self.trials: list[BaseTrial] = None

        self._trial_success_df = None
        self._tracking_success_df = None
        self._bodypart_success_df = None
        self._scalar_df = None
        self._kinematics_df = None
        self._behavior_df = None

        

    def load_trials(self) -> None : 
        """Read joblib files and save trials in self.trials.
        Display the number of joblib open and total number of trials"""
        if self.trials is not None: 
            return
        self.keep_joblib = []
        self.trials = self._filter_joblib()


    def _filter_joblib(self) -> list[dict]:
        trials = []

        for filename in tqdm(self.filenames, desc="Loading joblib"):
            if self._keep_file(filename):

                self.keep_joblib.append(filename)
                records: list = joblib.load(filename)   # list of Trial objects
                # print(f"{len(records)} added - {filename.stem}")

                trials.extend(records)
            # else:
            #     print(f"Not Keep: {filename.name}")

        return trials

    def _keep_file(self, filename: Path) -> bool:
        name = filename.name

        for condition, criteria in self.condition.items():
            val_to_keep = [value for value, keep in criteria.items() if keep]

            if val_to_keep and not any(value in name for value in val_to_keep):
                return False

            not_keep_val = [value for value, keep in criteria.items() if not keep]
            if any(value in name for value in not_keep_val):
                return False

        return True

    def save(self, output_dir: Path, trial_list: list = None):
        by_group = {}

        if trial_list is None : 
            print("Saving trials from trialgroup")
            trial_list = self.trials

        for trial in trial_list:
            by_group.setdefault(trial.group, []).append(trial)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for group, records in by_group.items():
            path = output_dir / f"{group}.joblib"
            tmp = path.with_name(path.name + ".tmp")
            try:
                joblib.dump(records, tmp)
                if tmp.stat().st_size == 0:
                    raise IOError(f"Refusing to write empty file: {path}")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)


    def save_backup(self, dir_to_copy: Path, output_dir: Path, step: str) -> None:
        """Save trial metadata backup""" 
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = output_dir / f"{step}_{stamp}"
        shutil.copytree(dir_to_copy, backup)
        print(f"Backup: {backup}")


    ####################### data preprocess before plotting #############################


    def build_df(self, output_dir: Path, kind: str) -> pd.DataFrame:
        """
        Build a dataframe of all valid trials, or load it if already saved.
            - trial_success
            - tracking_success
            - bodypart_success
            - behavior
            - kinematics
            - scalar
        """
        # Map each kind to the method (NO parentheses -> nothing is executed here)
        builders = {
            "trial_success": self.trial_success_df,
            "bodypart_success": self.bodypart_success_df,
            "tracking_success": self.tracking_success_df,
            "behavior": self.behavior_df,
            "kinematics": self.kinematics_df,
            "scalar": self.scalar_df,
        }

        if kind not in builders:
            raise ValueError(f"Unknown kind '{kind}'. Choose from {list(builders)}")

        output_dir = Path(output_dir)
        output_path = output_dir / f"{kind}.csv"

        # If it exists, load it
        if output_path.exists():
            print(f"\n'{kind}' already exist: '{output_path}'")
            print("Loading...")

            if kind in ["kinematics", "scalar"]: 
                df = pd.read_csv(output_path, header=[0, 1])
            else : 
                df = pd.read_csv(output_path)

            setattr(self, f"_{kind}_df", df)
            return df

        # or compute it
        print(f"\nComputing '{kind}'")
        self.load_trials()
        df = builders[kind]()
        df.to_csv(output_path, index=False)
        setattr(self, f"_{kind}_df", df)

        # Backup
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = output_dir / "backup"
        backup_dir.mkdir(exist_ok=True)
        backup = backup_dir / f"{kind}_{stamp}.csv"
        df.to_csv(backup, index=False)

        print(f"\nSaved '{kind}': {output_path}\nbackup: {backup}")
        return df



    def extract_bodypart_data(self, df: pd.MultiIndex, bodypart) -> pd.DataFrame: 
        """Take a Multindex and return a clean dataframe for the specified bodypart"""
        if bodypart not in df.columns.get_level_values(0):
            raise KeyError(f"Body part '{bodypart}' not found in DataFrame")
        
        bodypart_data = df[bodypart]
        mask = bodypart_data.notna().all(axis=1)

        return pd.concat([df["trial"], bodypart_data], axis=1).loc[mask]


    def trial_success_df(self) -> pd.DataFrame:
        """One row per trial, including failures — for QC / yield figures
        (e.g. success rate by condition, why trials were excluded)."""

        if self._trial_success_df is not None:
            return self._trial_success_df
        
        records = []

        for trial in self.trials:

            if trial.tracking_success is not None: 
                tracking_success = trial.tracking_success["validation"].success
                tracking_reason = trial.tracking_success["validation"].reason
            else : 
                tracking_success = False
                tracking_reason = "No prediction"

            for stage, outcome in trial.trial_outcomes.items():
                records.append(trial.identity() | {
                        "stage": stage,
                        "success": outcome.success,
                        "reason": outcome.reason,
                        "is_valid": "valid" if trial.is_valid() else "not_valid",
                        "failing_step": trial.failure(), 
                        "reward" : "rewarded" if trial.time_reward is not None else "no reward", 
                        "pad_off": "pad off" if trial.time_pad_off is not None else "no pad off", 
                        "tracking_success": "track\nsuccessful" if tracking_success else "track\nreject", 
                        "tracking_reason" : tracking_reason,
                        })

        res = pd.DataFrame(records)
        self._success_df = res

        return res


    def bodypart_success_df(self) -> pd.DataFrame:
        """One row per (trial, bodypart, stage) — for per-bodypart QC figures."""

        if self._bodypart_success_df is not None:
            return self._bodypart_success_df

        records = []
        for trial in self.trials:

            for bodypart, stat in trial.trajs_success.items():
                    for stage, outcome in stat["stage_outcomes"].items():

                        records.append(trial.identity() | {
                            "bodypart": bodypart,
                            "stage": stage,
                            "success": outcome["success"],
                            "reason": outcome["reason"],
                            "state": stat["state"],
                            "n_raw_outlier": stat["n_raw_outlier"],
                            "n_inter_nan": stat["n_inter_nan"],
                            "longest_cons_outlier": stat["longest_cons_outlier"], 
                            "longest_cons_nan": stat["longest_cons_nan"],
                            "is_valid": stat["is_valid"], 
                        })

        res = pd.DataFrame(records)
        self._bodypart_success_df = res
            
        return res


    def tracking_success_df(self) -> pd.DataFrame:
        """One row per (trial, bodypart, stage) — for per-bodypart QC figures."""

        if self._tracking_success_df is not None:
            return self._tracking_success_df

        records = []
        for trial in self.trials:
            if trial.tracking_success is None : 
                continue

            for stage, outcome in trial.tracking_success.items():
                        records.append(trial.identity() | {
                            "stage": stage,
                            "success": outcome["success"],
                            "reason": outcome["reason"],
                        })

        res = pd.DataFrame(records)

        if len(res[res["reason"] == "not_run"]) == len(res[res["stage"] == "validation"]):
            print("Validation has not been done, removed")
            res = res[res["reason"] != "not_run"]

        self._tracking_success_df = res
            
        return res



    def load_valid_tracking(self, trial, bodyparts, only_valid=True): 
        tracking = DLCTracking(path=trial.clean_pred_path,
                                view=trial.camera_view, 
                                bodyparts=bodyparts,
                                time_pad_off=trial.time_pad_off,
                                cm_per_pixel=trial.cm_per_pixel,
                                status=trial.trajs_success, 
                                outcomes=trial.tracking_success)
        return tracking.load(only_valid=only_valid)

    ####################### plotting ###################################################



    def _countplot_success_rate(self, df, col, save_as, show: bool = False,):
        """Display success rate and failure reasons per stage, and save the report.
        y='reason', row='stage'"""

        g = sns.catplot(
            data=df, kind="count",
            y="reason",
            row="stage", col=col,
            hue="success", palette=BOOL_PALETTE,
            sharey=False, # height=4, aspect=3,
        )

        # add count on bars
        for ax in g.axes.flat: 
            for container in ax.containers: 
                ax.bar_label(container, fmt="%d", padding=3)
        
        # g.set_xticklabels(rotation=45, ha="right")
        g.set_axis_labels("Number of trials", "")
        g.set_titles(row_template="{row_name}")
        if col: 
            g.set_titles(col_template="{col_name}")

        g.figure.suptitle(f"Success rate by stage - n_trials: {len(df['name'].unique())}\n{self.group_name}")
        g.figure.subplots_adjust(top=0.90)

        g.figure.savefig(save_as, bbox_inches="tight")
        if show: 
            plt.show()
        plt.close()

        print(f"Report saved to: {save_as}")




    def _lineplot_traj(self, data, save_as, title: str, Beha = None):

        fig, ax = plt.subplots()

        # Individual trajectories
        sns.lineplot(
            data=data,
            x="x", y="y",
            units="name",
            estimator=None,
            sort=False,
            color="gray",
            alpha=0.2,
            legend=False, ax=ax, zorder=-1
        )

        mean_data =(data
                    .groupby("relative_t", as_index=False)[["x", "y"]]
                    .mean())

        sns.lineplot(
            data=mean_data,
            x="x", y="y",
            color="red",
            linewidth=3,
            sort=False,
            label="Mean trajectory", estimator=None, 
        )

        # plot lever + pad

        XL, YL = (55, 282)   # lever position (px)
        XP, YP = (250, 164)  # pad position (px)
        
        frame_width_px = 512
        frame_width_cm = 8.7
        cm_per_pixel = frame_width_cm / frame_width_px

        ax.scatter(x=XL*cm_per_pixel, y=YL*cm_per_pixel, color="k", zorder=1, lw=5)
        ax.hlines(y=YP*cm_per_pixel, xmin=90*cm_per_pixel, xmax=XP*cm_per_pixel, color="k", lw=5)

        if Beha is not None: 
            Beha.draw_boxes(ax)
            # ax.set_xlim(0, 6)
            ax.set_ylim(2, 6)

        plt.title(title)
        plt.xlabel("x (cm)")
        plt.ylabel("y (cm)")

        plt.savefig(save_as)
        plt.close()



    def sunburst(self, data, output_dir: Path, title: str,
            subfig_group: str = None,
            groups: list[str] = ["subject", "view"], rm_duplicate: bool=True,
            show_total: bool = True) : 
        import plotly.express as px
        from plotly.subplots import make_subplots


        filename = "_".join(groups)
        if subfig_group: 
            filename = subfig_group.upper() + "_" + filename
        save_as = output_dir / filename 
        print(save_as)


        # ---------------- CASE 1: no subfig_groups

        if subfig_group is None:
            counts = (
                data
                .groupby(groups)
                .size()
                .reset_index(name="count")
            )

            fig = px.sunburst(
                counts,
                path=groups,
                values="count",
                color=groups[0],
                color_discrete_sequence=px.colors.qualitative.D3   
            )

            fig.update_layout(title=title)

            fig.update_traces(
                branchvalues="total" if show_total else "remainder",
                texttemplate="<b>%{label}</b><br>%{value} (%{percentParent:.0%})",
                textfont_size=25
            )

            fig.write_html(str(save_as.with_suffix(".html")))
            return

        # ---------------- CASE 2: subfig_groups

        subgroups = sorted(data[subfig_group].dropna().unique())

        fig = make_subplots(
            rows=1,
            cols=len(subgroups),
            specs=[[{"type": "domain"}] * len(subgroups)],
            subplot_titles=subgroups
        )

        for i, g in enumerate(subgroups, start=1):

            tmp = data[data[subfig_group] == g]

            counts = (
                tmp
                .groupby(groups)
                .size()
                .reset_index(name="count")
            )

            pie = px.sunburst(
                counts,
                path=groups,
                values="count",
                color=groups[0],
                color_discrete_sequence=px.colors.qualitative.D3     
            )

            fig.add_trace(
                pie.data[0],
                row=1,
                col=i
            )

        fig.update_traces(
            branchvalues="total",
            texttemplate="<b>%{label}</b><br>%{value} (%{percentParent:.0%})",
            textfont_size=25
        )

        fig.update_layout(title=title)

        fig.write_html(str(save_as.with_suffix(".html")))


    def sunburst_metadata(self, output_dir: Path, title: str,
                        subfig_group: str = None,
                        groups: list[str] = ["subject", "view"], rm_duplicate: bool=True,
                        show_total: bool = True):
        """Generate a sunburst figure in the order of the groups given. 
        If a subfig_group is given, it will split into has many sunburst as they are subfig.
        The outpath will follow the groups order."""

        data = self.trial_success_df()
        if rm_duplicate :
            data = data.drop_duplicates(subset="name", keep="first")

        return self.sunburst(data, output_dir, title, subfig_group, groups, rm_duplicate, show_total)

