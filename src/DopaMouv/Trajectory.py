# src/DopaMouv/Trajectory.py


from src.Base.Trajectory import TrajectoryDLC as BaseTrajectory
from src.Base.Trajectory import DLCTracking as BaseDLCTracking
from .File import File

import pandas as pd
import numpy as np
from scipy.interpolate import make_splrep, splev

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from pathlib import Path

import src.utils as u


custom_params = {"axes.spines.right": False, "axes.spines.top": False}
sns.set_theme("talk", style="ticks", rc=custom_params, palette="pastel")


# load project_info.yaml to get constant related to the protocole
cfg = u.load_config("./config/BetaMouv/project_info.yaml")


hand_parts = {
    "Hand_base": "firebrick", 
    "Base_finger_2": "sienna", 
    "Base_finger_3": "darkolivegreen",
    "Phalanx_1_finger_2": "goldenrod", 
    "Phalanx_1_finger_3": "olive",
    "finger_1": "salmon", 
    "finger_2": "gold", 
    "finger_3": "darkkhaki", 
    "soft_pad": "orchid",
}
lever_parts = {
    "Lever_ball": "cornflowerblue",
    "Lever_base": "navy",
    "Lever_corner": "darkturquoise",
}
pad_parts = {
    "Front_PAD_corner": "olive",
    "Back_PAD_corner": "olivedrab",
}
bones = {
    'Hand_base-Base_finger_2': "darkcyan", 
    'Base_finger_2-Phalanx_1_finger_2': "c" , 
    'Phalanx_1_finger_2-finger_2': "cyan", 
    'Hand_base-Base_finger_3': "royalblue", 
    'Base_finger_3-Phalanx_1_finger_3': "cornflowerblue", 
    'Phalanx_1_finger_3-finger_3': "lightskyblue", 
    'Hand_base-soft_pad': "powderblue", 
    'Lever_base-Lever_corner': "orangered", 
    "Front_PAD_corner_Back_PAD_corner": "olivedrab" 
}
bodyparts_pal = hand_parts | lever_parts | pad_parts


class TrajectoryDLC(BaseTrajectory): 

    file_cls = File 
    STAGES = ("outlier", "validation")

    def __init__(self, 
                 coords: pd.DataFrame,
                view: str,
                bodypart: str,
                cm_per_pixel: float,
                time_pad_off: float,):
        super().__init__(coords, view, bodypart, cm_per_pixel, time_pad_off, 
                         cfg["fps"], cfg["frame_height_px"], cfg["frame_width_px"])

        # some constants from cfg
        self.dt = 1 / cfg["fps"]
        self.LEVER_POS = self._point_to_scaled_cartesian(cfg["lever_position"][0], cfg["lever_position"][1])
        self.PAD_POS = self._point_to_scaled_cartesian(cfg["pad_position"][0], cfg["pad_position"][0])
        self.FRAME_WIDTH_CM =  cfg["frame_width_px"] * self.cm_per_pixel
        self.FRAME_HEIGHT_CM =  cfg["frame_height_px"] * self.cm_per_pixel

    # ----------- metrics computation -----------

    def compute_instant_metrics(self, coords: pd.DataFrame | None = None) -> pd.DataFrame:
        if coords is None:
            coords = self.coords

        coords = coords.copy()
        coords["instant_velocity"] = self.instant_velocity(coords)
        coords["instant_speed"] = self.instant_speed(coords)
        coords["angle"] = self.angle(coords)
        coords["lever_distance"] = self.obj_bodypart_distance(coords, self.LEVER_POS)
        coords["distances"] = self.distances(coords)
        coords["acc"] = self.acceleration(coords)
        coords["signed_acc"] = self.signed_acceleration(coords)

        return coords


    def compute_scalar_metrics(self, coords: pd.DataFrame | None = None) -> dict: 
        if coords is None:
            coords = self.coords
        
        scalar_metrics = {}
        scalar_metrics["avg_velocity_laser_period"] = self.avg_velocity(coords, start=self.time_pad_off, end=self.time_pad_off + 0.325)
        scalar_metrics["tortuosity_laser_period"] = self.tortuosity_fixed_period(coords, start=self.time_pad_off, end=self.time_pad_off + 0.325)
        scalar_metrics["tortuosity_pad_to_lever"] = self.tortuosity_from_obj(coords, obj_coords=self.LEVER_POS, time_pad_off=self.time_pad_off)

        return scalar_metrics


    def plot_tendency(self, coords: pd.DataFrame, value , save_as, group, 
                      laser_state: str= "LaserOff", show_angle: bool=False):
        """
        Plot velocity tendency with error span around the average.
        Custome error functions available : 
            - "sem" : Standard Error of the Mean (https://statisticsbyjim.com/hypothesis-testing/standard-error-mean/)
            How to interprete SEM : 'For a SEM of 3, we know that the typical 
            difference between a sample mean and the population mean is 3'
        """
        from scipy.stats import sem

        if coords is None: 
            coords = self.coords.copy()

        coords["relative_t"] = (coords["t"] - self.time_pad_off).round(3)

        fig, ax = plt.subplots(figsize=[8, 8])
        
        ax.plot(coords["relative_t"], coords[value], color="k", marker=".")
        
        ax.axvline(x=0, color="k", label="time pad off", linestyle="--", lw=1)
        ax.axhline(y=0, color="k", linestyle="--", lw=1)
        if show_angle: 
            ax.axhline(y=90, color="red", linestyle="--", lw=1)
            ax.axhline(y=-90, color="red", linestyle="--", lw=1)
            ax.axhline(y=0, color="red", linestyle="--", lw=1)

        if laser_state == "LaserOn":
            ax.axvspan(xmin=0.025, xmax=0.3, label="laser period", color="tomato", alpha=0.3)
        else: 
            ax.axvspan(xmin=0.025, xmax=0.3, label="laser period", color="gray", alpha=0.3)

        ax.set_xlabel("Time (sec)")
        ax.set_ylabel(value)
        ax.legend(loc="upper right")

        title = group[:len(group)//2] + "\n" + group[len(group)//2:]
        ax.figure.suptitle(f"{title}\n {value} - {self.bodypart} - {laser_state}", ha='center')
        ax.figure.subplots_adjust(top=0.8)

        fig.savefig(save_as)
        
        # plt.show()
        plt.close()




class DLCTracking(BaseDLCTracking): 

    file_cls = File
    trajectory_cls = TrajectoryDLC

    def __init__(self, 
                 path: Path,
                 view: str, 
                 bodyparts_to_use: list[str], 
                 cm_per_pixel: float, 
                 time_pad_off: float, 
                 status: dict | None = None, 
                 shift: tuple[int] | None = None,
                 outcomes: dict[str, dict] | None = None,):
        
        super().__init__(path, view, bodyparts_to_use, cm_per_pixel, time_pad_off, status, outcomes, shift,
                         cfg["fps"], cfg["frame_height_px"], cfg["frame_width_px"])

        # some constants from cfg
        self.dt = 1 / cfg["fps"]
        random_traj = TrajectoryDLC(pd.DataFrame({"t": [0, 0], "x": [0, 0], "y": [0, 0]}), view, bodyparts_to_use[0], cm_per_pixel, time_pad_off)
        self.LEVER_POS = random_traj._point_to_scaled_cartesian(cfg["lever_position"][0], cfg["lever_position"][1])
        self.PAD_POS = random_traj._point_to_scaled_cartesian(cfg["pad_position"][0], cfg["pad_position"][0])
        self.FRAME_WIDTH_CM =  cfg["frame_width_px"] * self.cm_per_pixel
        self.FRAME_HEIGHT_CM =  cfg["frame_height_px"] * self.cm_per_pixel

    def plot_preprocess(self, raw, interpol, outliers_masks, scores, save_as): 

        rows = []
        trajectories = {}
        raw_trajectories = {}

        offset = 120 # px
        i = 0
        rem = scores[scores.removed]
        metrics = ["edge", "angle", "spike", "low_lik"]

        if rem.empty:
            mean_rem = pd.DataFrame(0.0, index=outliers_masks.keys(), columns=metrics)
        else:
            mean_rem = (rem.groupby("bodypart")[metrics].mean()
                        .reindex(outliers_masks.keys(), fill_value=0)
                        .fillna(0))
            
        for p, mask in outliers_masks.items():       # columns = bodyparts
            rows.append({"bodypart": p, "kind": "outlier", "n": int(mask.sum())})
        for p, df in interpol.items():
            rows.append({"bodypart": p, "kind": "nan", "n": int(df["x"].isna().sum())})
        for p, values in mean_rem.iterrows():
            for kind, value in values.items():
                rows.append({"bodypart": p, "kind": kind, "n": value})
        

        bodypart_offset = {"Lever_base": 0, "Lever_corner": 30, "Lever_ball": 0, 
                            "Hand_base": 50, "finger_1": 200, 
                            "Base_finger_2": 300, "Phalanx_1_finger_2": 400,  
                            "finger_2": 500,  "Base_finger_3": 600, "Phalanx_1_finger_3": 700,
                            "finger_3": 800,  "soft_pad": 900,}
        

        for p, df in interpol.items():
            temp = df.copy()
            temp["x"] += bodypart_offset[p]
            temp["bodypart"] = p
            trajectories[p] = temp

        trajectories_df = pd.concat(trajectories.values(), ignore_index=True)
        trajectories_df = trajectories_df.sort_values(["bodypart", "t"])

        for p, df in raw.items():
            temp = df.copy()
            temp["x"] += bodypart_offset[p]
            temp["bodypart"] = p
            raw_trajectories[p] = temp

        data = pd.DataFrame(rows)
        raw_trajectories_df = pd.concat(raw_trajectories.values(), ignore_index=True)
        raw_trajectories_df = raw_trajectories_df.sort_values(["bodypart", "t"])
        
        bodypart_order = bodypart_offset.keys()

        # Create two matrices
        count_data = data[data["kind"].isin(["outlier", "nan"])]
        score_data = data[data["kind"].isin(["edge", "angle", "spike", "low_lik"])]

        heatmap_counts = count_data.pivot_table(index="bodypart", columns="kind", values="n")
        heatmap_scores = score_data.pivot_table(index="bodypart", columns="kind", values="n")

        # Define order
        heatmap_counts = heatmap_counts.reindex(index=bodypart_order)
        heatmap_scores = heatmap_scores.reindex(index=bodypart_order)

        # Plot
        fig = plt.figure(figsize=(16, 12))

        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5], width_ratios=[2, 4], )

        # --- Heatmap: counts ---
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1],) #sharey=ax1)
        ax3 = fig.add_subplot(gs[1, :])

        sns.heatmap(
            data=heatmap_counts,
            annot=True,
            fmt=".1f",
            cmap="Reds",
            ax=ax1,
            yticklabels=True,
            cbar_kws={"label": "Count"}, 
        )

        ax1.set_title("Outliers and NaNs")
        ax1.set_xlabel("")
        ax1.set_ylabel("Bodypart")
        for tick in ax1.get_yticklabels():
            bodypart = tick.get_text()
            tick.set_color(bodyparts_pal[bodypart])

        # --- Heatmap: scores ---

        sns.heatmap(
            data=heatmap_scores,
            annot=True,
            fmt=".1f",
            cmap="Reds",
            ax=ax2,
            yticklabels=False,
            cbar_kws={"label": "Mean score"}
        )

        ax2.set_title("Removal causes",)
        ax2.set_xlabel("")
        ax2.set_ylabel("")

        # --- Trajectories ---

        sns.lineplot(
            data=trajectories_df,
            x="x",
            y="y",
            hue="bodypart",
            units="bodypart",
            estimator=None,
            sort=False,
            ax=ax3, 
            legend=False, palette=bodyparts_pal, hue_order=list(bodypart_offset.keys())
        )

        sns.lineplot(
            data=raw_trajectories_df,
            x="x",
            y="y",
            hue="bodypart",
            units="bodypart",
            estimator=None,
            sort=False, alpha=0.3,
            ax=ax3, 
            legend=False, palette=bodyparts_pal, hue_order=list(bodypart_offset.keys())
        )

        ax3.set_title("Trajectories", )
        ax3.set_xlabel("X (px)")
        ax3.set_ylabel("Y (px)")
        ax3.invert_yaxis()  # Optional: image coordinates have origin at top-left

        interpolated_points = []
        nans_points = []

        for p, mask in outliers_masks.items():
            df = interpol[p]
            raw_df = raw[p]

            # Select points corresponding to the outlier mask
            points = df.loc[mask, ["t", "x", "y"]].copy()
            points["x"] += bodypart_offset[p]
            points["bodypart"] = p
            interpolated_points.append(points)

            # NaN points from the raw trajectory
            nan_mask = df[["x", "y"]].isna().any(axis=1)
            nan_p = raw_df.loc[nan_mask, ["t", "x", "y"]].copy()
            nan_p["x"] += bodypart_offset[p]
            nan_p["bodypart"] = p
            nans_points.append(nan_p)

        interpolated_points = pd.concat(interpolated_points, ignore_index=True)
        nans_points = pd.concat(nans_points, ignore_index=True)

        sns.scatterplot(data=interpolated_points, x="x", y="y", c="green", alpha=0.5, # hue="bodypart", 
                        marker="+", lw=3, legend=False, zorder=5)
        sns.scatterplot(data=nans_points, x="x", y="y", c="red", alpha=0.5, # hue="bodypart", 
                        marker="x", lw=3, legend=False, zorder=5)

        for p, df in trajectories.items(): 
            x1 = df["x"][5]
            text_offset = 5
            x=x1 + text_offset
            y=320
            ax3.text(x=x, y=y, s=p, c=bodyparts_pal[p], rotation=90, va="baseline", ha="left")

        fig.subplots_adjust(left=0.2)
        fig.savefig(save_as)

        plt.close()
        # plt.show()
        # break


    def _make_coord_set(self, df, bps): 
        return {bp: self.trajectory_cls(df[bp].reset_index(), self.view,
                bp, self.cm_per_pixel, self.time_pad_off) 
                for bp in bps}



    def plotly_animation_skeleton(self, trajs: dict[str: pd.DataFrame], skeleton, save_as, auto_open: bool= False): 
        """
        df : must be a dictionnary of {bodypart : {t, x, y}}
        save_as : must be a `.html`
        """
        df_long = (
            pd.concat(trajs, names=["bodyparts"])
            .reset_index(level=0)
            .reset_index(drop=True)
        )
        df_long = df_long[df_long["bodyparts"] != "wrist"]
        df_long = df_long[df_long["bodyparts"] != "hand"]
        
        times = sorted(df_long["t"].unique())
        coords = df_long.set_index(["t", "bodyparts"])[["x", "y"]]

        def frame_data(t):
            sub = coords.loc[t]  # index: bodyparts, columns: x, y

            # Points
            pts = go.Scatter(
                x=sub["x"], y=sub["y"],
                mode="markers",
                text=sub.index,
                hoverinfo="text",
                marker=dict(size=10, 
                            color=[bodyparts_pal[p] for p in sub.index]),
                name="bodyparts",
            )

            # Skeleton: a single trace, bones separated by None
            xs, ys = [], []
            for a, b in skeleton:
                if a in sub.index and b in sub.index:
                    xs += [sub.at[a, "x"], sub.at[b, "x"], None]
                    ys += [sub.at[a, "y"], sub.at[b, "y"], None]
            bones = go.Scatter(
                x=xs, y=ys,
                mode="lines",
                line=dict(width=3, color="black"),
                hoverinfo="skip",
                name="skeleton",
            )
            return [bones, pts]  # bones first so points are drawn on top


        fig = go.Figure(
            data=frame_data(times[0]),
            frames=[go.Frame(data=frame_data(t), name=str(t)) for t in times],
        )

        xrange = [0, 6] if trajs["finger_3"]["x"].max() < 15 else [0, 350]
        yrange= [1, 6] if trajs["finger_3"]["x"].max() < 15  else [400, 150]

        fig.update_layout(
            xaxis=dict(range=xrange, constrain="domain"),
            yaxis=dict(range=yrange, scaleanchor="x",),  # keep aspect ratio 1:1
            updatemenus=[dict(
                type="buttons",
                buttons=[
                    dict(label="Play", method="animate",
                        args=[None, dict(frame=dict(duration=50, redraw=True),
                                        fromcurrent=True)]),
                    dict(label="Pause", method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False),
                                            mode="immediate")]),
                ],
            )],
            sliders=[dict(
                steps=[dict(method="animate",
                            args=[[str(t)], dict(mode="immediate",
                                                frame=dict(duration=0, redraw=True))],
                            label=str(t))
                    for t in times],
            )], template="plotly_white",
        )

        fig.write_html(save_as, auto_open=auto_open)



    def _rolling_median(self, v: np.ndarray, window: int | None = None) -> np.ndarray:
        if window is None:
            return np.nanmedian(v, axis=0)
        mp = max(3, window // 3)
        out = pd.DataFrame(v).rolling(window, center=True, min_periods=mp).median().to_numpy()
        return out.reshape(v.shape)  


    def plot_outliers_measures(self, trajs: dict, measures: dict, params: dict, output_path_base: str): 
        """ 
        Parameters: 
        -----------
        trajs : must be the raw coordinates (not the inteprolated ones), specifically to plot the low likelihood points
        params :  must contain the following paramter (the ones used to filter_outlier): [scale_window, len_floor, angle_floor, z_thresh, ].
        output_path_base : must not contain any suffix (like .png).

        Returns:
        -------
        Make 3 plots based on the measure computed to detect outlier: 
        - distances between bones (edges)
        - angle between joins (angles)
        - low likelihood points (likelihood)"""
        
        scale_win = params["scale_window"]
        z_thresh = params["z_thresh"]
        len_floor = params["len_floor"]
        ang_floor = params["angle_floor"]
        likeli_thresh = params["likelihood_thresh"]
        n_bodyparts = len(self.bodyparts_to_use)

        # ------------------ bones

        bones_names = measures["length"].columns

        fig, axs = plt.subplots(2, len(bones_names), figsize=[30, 10])

        for i, bone in enumerate(bones_names):
            length = measures["length"][bone]
            length_z = measures["length_z"][bone]

            title = bone.split("-")
            axs[0,i].set_title("\n".join(title), size=10)

            idx = length.index
            rolled = self._rolling_median(length.to_numpy(), window=scale_win)
            dev = length.to_numpy() - rolled
            mad = self._rolling_median(np.abs(dev), window=scale_win) * 1.4826
            band = z_thresh * np.fmax(mad, len_floor)          # same formula as _robust_z

            median = np.nanmedian(length.to_numpy(), axis=0)
            # median_dev = length.to_numpy() - median
            # mad_median = _rolling_median(np.abs(median_dev), window=scale_win) * 1.4826
            # median_band = z_thresh * mad_median # np.fmax(mad_median, len_floor)          # same formula as _robust_z

            axs[0, i].plot(idx, length.values, c="black", alpha=0.7)
            axs[0, i].plot(idx, rolled, c="orange", alpha=0.7)
            axs[0, i].axhline(median, c="blue", alpha=0.7, ls="--")
            axs[0, i].fill_between(idx, rolled - band, rolled + band, color="orange", alpha=0.2)
            # axs[0, i].fill_between(idx, median - median_band, median + median_band, color="orange", alpha=0.15)

            # frames where this bone was abnormal
            bad = np.abs(length_z.values) > z_thresh
            axs[0, i].scatter(idx[bad], length.values[bad], c="red", s=12, zorder=3)

            axs[1, i].plot(idx, length_z.values, c="red", alpha=0.7)
            axs[1, i].axhline(z_thresh, c="gray", ls="--")
            axs[1, i].axhline(-z_thresh, c="gray", ls="--")

        for ax in axs.flat:
            ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=8)

        axs[0,0].set_ylabel("dist (px)")
        axs[1,0].set_ylabel("dist (z_scored)")

        fig.savefig(f"{output_path_base}_edges.png")
        plt.close()


        # ---------------------- angles

        angles_names = measures["angle"].columns

        fig, axs = plt.subplots(2, len(angles_names), figsize=[30, 10])

        for i, bone in enumerate(angles_names):
            angle = measures["angle"][bone]
            angle_z = measures["angle_z"][bone]

            title = bone.split("-")
            axs[0,i].set_title("\n".join(title), size=10)

            idx = angle.index
            rolled = self._rolling_median(angle.to_numpy(), window=scale_win)
            dev = angle.to_numpy() - rolled
            mad = self._rolling_median(np.abs(dev), window=scale_win) * 1.4826
            band = z_thresh * np.fmax(mad, ang_floor)          # same formula as _robust_z

            median = np.nanmedian(angle.to_numpy(), axis=0)
            # median_dev = angle.to_numpy() - median
            # mad_median = _rolling_median(np.abs(median_dev), window=scale_win) * 1.4826
            # median_band = z_thresh * mad_median # np.fmax(mad_median, len_floor)          # same formula as _robust_z

            axs[0, i].plot(idx, angle.values, c="black", alpha=0.7)
            axs[0, i].plot(idx, rolled, c="orange", alpha=0.7)
            axs[0, i].axhline(median, c="blue", alpha=0.7, ls="--")
            axs[0, i].fill_between(idx, rolled - band, rolled + band, color="orange", alpha=0.2)
            # axs[0, i].fill_between(idx, median - median_band, median + median_band, color="orange", alpha=0.15)

            # frames where this bone was abnormal
            bad = np.abs(angle_z.values) > z_thresh
            axs[0, i].scatter(idx[bad], angle.values[bad], c="red", s=12, zorder=3)

            axs[1, i].plot(idx, angle_z.values, c="red", alpha=0.7)
            axs[1, i].axhline(z_thresh, c="gray", ls="--")
            # axs[1, i].axhline(-z_thresh, c="gray", ls="--")
        
        for ax in axs.flat:
            ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=8)

        axs[0,0].set_ylabel("angle (px)")
        axs[1,0].set_ylabel("angle (z_scored)")

        fig.savefig(f"{output_path_base}_angles.png")
        plt.close()

        # ---------------------- likelihood

        fig, axs = plt.subplots(1, n_bodyparts, figsize=[30, 5])

        for i, body in enumerate(self.bodyparts_to_use):
            likelihood = trajs[body]["likelihood"]
            time = trajs[body].index

            axs[i].set_title(body, size=10)
            axs[i].plot(time, likelihood, c="black", alpha=0.7)

            # frames where this bone was abnormal
            bad = np.abs(likelihood) < likeli_thresh
            axs[i].scatter(time[bad], likelihood[bad], c="red", s=12, zorder=3)
            axs[i].axhline(likeli_thresh, c="gray", ls="--")
            axs[i].text(299, 0.1, f"n low : {len(likelihood[bad])}", fontsize=12, ha="center", va="center", c="red")
        
        for ax in axs.flat:
            ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=8)
            ax.set_ylim(0, 1)

        axs[0].set_ylabel("likelihood")

        fig.savefig(f"{output_path_base}_likelihood.png")
        plt.close()