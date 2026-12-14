# src/Base/Trajectory.py

from .File import File as BaseFile
import pandas as pd
from pathlib import Path
import numpy as np
from .Outcome import Outcome
from collections import defaultdict, deque
from itertools import combinations
import warnings
from scipy.signal import savgol_filter
from dataclasses import dataclass, field

import matplotlib.pyplot as plt

class Trajectory: 
    """Method only class to compute stuff on coordinates (pd.Dataframes) containing: x, y, t"""

    def __init__(self, coords: pd.DataFrame | None = None):
        self.coords = coords 
        self.dt = coords["t"].iloc[1] 
        self.duration_sec = len(coords) * self.dt
        self.duration_frame = len(coords)


    # ------------- plotting function ------------    

    def plot_traj(self, ax: plt.axes, fig, 
                  color: str = "k", show_time: bool= False, label: str = None, 
                  coords: pd.DataFrame = None) -> plt.axes: 
        if coords is None:
            coords = self.coords

        ax.plot(coords["x"], coords["y"], color=color)
        sc = ax.scatter(coords["x"], coords["y"], 
                        c=coords["t"] if show_time else color, 
                        cmap="viridis" if show_time else None, 
                        label=label)
         
        if show_time: 
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("t")

        return ax


    ############## Compute some metrics ###################

    def crop_xy(self, coords: pd.DataFrame = None, start: float = None, end: float = None) -> pd.DataFrame :  
        """Crop coordinates from [start : end]"""
        if coords is None:
            coords = self.coords
        if start is None : start = 0
        if end is None : end = len(coords)

        return coords.loc[
            (coords["t"] >= start) &
            (coords["t"] <= end)
        ].reset_index(drop=True)
    

    def distances(self, coords: pd.DataFrame | None = None) -> pd.DataFrame:
        """Instantaneous distances between each points"""
        if coords is None:
            coords = self.coords

        v = coords[["x", "y"]].diff()

        return np.hypot(v["x"], v["y"])


    def velocity_vector(self, coords: pd.DataFrame | None = None) -> pd.DataFrame:
        """Instantaneous velocity components."""
        if coords is None:
            coords = self.coords

        v = coords[["x", "y"]].diff() / self.dt

        return pd.DataFrame({
            "t": coords["t"],
            "vx": v["x"],
            "vy": v["y"]
        })

    def instant_speed(self, coords=None):
        """Scalar, >= 0, no direction."""
        v = self.velocity_vector(coords)

        return np.hypot(v["vx"], v["vy"])


    def instant_velocity(self, coords=None,) -> pd.Series:
        """Velocity is a vector composed of a direction (sign) and a norm (distance)
        Return signed speed
        """
        v = self.velocity_vector(coords)

        cond = (v["vx"] < 0) & (v["vy"] > 0)          # upper-left, as in your docstring
        sign = np.where(cond, 1, -1)
        return sign * np.hypot(v["vx"], v["vy"])
        
        # return v["vx"] * u[0] + v["vy"] * u[1]


    def radial_velocity(self, coords=None): 
        
        xl, yl = self._point_to_scaled_cartesian(self.XL, self.YL)

        disp = (xl, yl) - coords[["x", "y"]]
        u = disp.div(np.linalg.norm(disp, axis=1), axis=0)      # unit vector lever -> point
        v = self.velocity_vector(coords)

        return v["vx"] * u["x"] + v["vy"] * u["y"]        



    def acceleration(self, coords: pd.DataFrame | None = None) -> np.array :
        v = self.velocity_vector(coords)[["vx", "vy"]]
        a = v.diff() / self.dt
        return (np.sqrt(a["vx"]**2 + a["vy"]**2))


    def signed_acceleration(self, coords=None) -> pd.Series:
        return self.instant_velocity(coords).diff() / self.dt
    
    
    def signed_jerk(self, coords=None): 
        return self.signed_acceleration(coords).diff() / self.dt


    def obj_bodypart_distance(self, bodypart_coords: pd.DataFrame | None = None, obj_coord: list = [0,0]) -> np.array : 
        """Compute the straight/net distance between an object (obj_coords) and the bodypart choosen"""
        if bodypart_coords is None:
            bodypart_coords = self.coords

        return np.linalg.norm(bodypart_coords[["x", "y"]] - obj_coord, axis=1)


    def angle(self, coords=None):
        """Compute angle over time"""
        if coords is None: 
            coords = self.coords

        dx = coords["x"].diff()
        dy = coords["y"].diff()

        return np.degrees(np.arctan2(dy, -dx))


    ############## Compute averaging metrics ###################


    def net_displacement(self, coords: pd.DataFrame | None = None) -> float:
        """Straight-line distance from start to end."""
        if coords is None:
            coords = self.coords

        start = coords[["x", "y"]].iloc[0]
        end = coords[["x", "y"]].iloc[-1]

        return np.linalg.norm(end - start)


    def path_length(self, coords: pd.DataFrame | None = None) -> float:
        """Total traveled distance (path length). Sum of distance between each points"""
        if coords is None:
            coords = self.coords

        dist = self.distances(coords)
        return dist.sum()

    

    def _get_lever_reaching_time(self, coords: pd.DataFrame, lever_pos: tuple[int, int]) -> float: 
        """Return the time at which the coordinates where as close 
        a possible to the lever position"""

        lever_x, lever_y = lever_pos

        # measure distance between coords and lever
        distances = np.sqrt(
            (coords["x"] - lever_x) ** 2 +
            (coords["y"] - lever_y) ** 2
        )

        # return the time at which the distance was the smallest 
        return coords.loc[distances.idxmin(), "t"]
    

    def tortuosity_from_obj(self, coords: pd.DataFrame, obj_coords: tuple[int, int], time_pad_off):
        """Path length to get to the lever / straight-line distance from pad off to lever.""" 
        # crop at pad off to skip beginning
        pad_off_coords = coords.loc[coords["t"] >= time_pad_off].reset_index(drop=True)

        # crop coordinates from the pad off to the lever reach
        time_reach_lever =  self._get_lever_reaching_time(pad_off_coords, obj_coords)
        cropped_coords = pad_off_coords.loc[pad_off_coords["t"] <= time_reach_lever].reset_index(drop=True)
        
        direct = self.net_displacement(cropped_coords)
        path = self.path_length(cropped_coords)

        # Avoid division by zero
        if direct == 0:
            return 0

        return path / direct
    

    def tortuosity_fixed_period(self, coords: pd.DataFrame | None = None, 
                   lever_pos: tuple[int, int] = [0, 0],
                   start = None, end = None) -> float:
        """Torutosity for the fixed time period. 
        Path lenght during the time period / straight line distance from pad off to lever pos"""
        if coords is None:
            coords = self.coords

        cropped_coords = self.crop_xy(coords, start, end)

        # calculated straigth distance between pad off and lever position
        dist = lever_pos - cropped_coords[["x", "y"]].iloc[0]
        direct = np.linalg.norm(dist)

        return self.path_length(cropped_coords) / direct


    def duration(self, coords: pd.DataFrame | None = None) -> float:
        """Return duration in sec of the dataframe coords"""
        if coords is None:
            coords = self.coords
        return coords["t"].iloc[-1] - coords["t"].iloc[0]


    def avg_velocity(self, coords, start, end): 
        """Path length to get to the lever / straight-line distance from pad off to lever."""
        if coords is None:
            coords = self.coords

        cropped_coords = self.crop_xy(coords, start, end)

        return self.path_length(cropped_coords) / self.duration(cropped_coords)
        






class TrajectoryDLC(Trajectory):

    """Allow to open the DLC output and have more information
    related to the trial"""

    file_cls = BaseFile
    STAGES = ()

    def __init__(self, coords: pd.DataFrame,
                view: str,
                bodypart: str,
                cm_per_pixel: float,
                time_pad_off: float,
                fps: float = 125, 
                frame_height_px: int = 512, 
                frame_width_px: int = 512): 

        self.time_pad_off = time_pad_off
        self.view = view
        self.bodypart = bodypart
        self.cm_per_pixel = cm_per_pixel

        # constants
        self.fps = fps
        self.frame_height_px = frame_height_px
        self.frame_width_px = frame_width_px

        super().__init__(coords)

    def show_traj(self, coords: pd.DataFrame, show: bool=False, crop_coords: bool=True):
        if coords is None:
            coords = self.coords.copy()

        if crop_coords: 
            coords = self.crop_xy(coords, self.time_pad_off - 0.1, self.time_pad_off + 0.4)

        fig, ax = plt.subplots(figsize=(8, 6))

        ax = self.plot_traj(coords, ax, fig)

        name = self.file.name.replace("pred_results_", "")
        title = name[:len(name)//2] + "\n" + name[len(name)//2:]

        ax.set(
            # xlim=(0, self.frame_height * self.cm_per_pixel),
            # ylim=(0, self.frame_height * self.cm_per_pixel),
            title=title,
            xlabel="X position (cm)",
            ylabel="Y position (cm)",
        )

        if show: 
            plt.show()
        plt.close()

        return fig


    def _to_cartesian(self, x: pd.Series, y: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Flip pixel axes (top-left origin) to a bottom-left-origin cartesian plane
        Coordinates must be in pixels"""
        y = self.frame_height_px - y
        if "left" in self.view :   # non-left views are also mirrored horizontally
            x = self.frame_width_px - x
        return x, y


    def _scale(self, x: pd.Series, y: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Convert pixel distances to cm, if a calibration factor is available."""
        if self.cm_per_pixel is None:
            return x, y
        return x * self.cm_per_pixel, y * self.cm_per_pixel


    def _array_to_scaled_cartesian(self, coords: pd.DataFrame = None) -> pd.DataFrame:
        """Full transformation : pixel/top-left -> cartesian/cm, bottom-left origin."""
        if coords is None: 
            coords = self.coords

        coords = coords.copy()
        x, y = self._to_cartesian(coords["x"], coords["y"])
        x, y = self._scale(x, y)
        coords["x"], coords["y"] = x, y
        
        return coords


    def _point_to_scaled_cartesian(self, x: float, y: float) -> tuple[float, float]:
        """Apply the same flip+scale transform to a single (x, y) point, e.g. lever_position."""
        x_series = pd.Series([x])
        y_series = pd.Series([y])
        x_t, y_t = self._to_cartesian(x_series, y_series)
        x_t, y_t = self._scale(x_t, y_t)

        return float(x_t.iloc[0]), float(y_t.iloc[0])


    def _apply_shift(self, shift: tuple[float, float], coords: pd.DataFrame = None) -> pd.DataFrame: 
        if coords is None:
            coords = self.coords
        coords["x"] = coords["x"] + shift[0]
        coords["y"] = coords["y"] + shift[1]

        return coords
        


@dataclass
class BodypartStatus:
    STAGES = ("outlier", "validation")
    bodypart: str
    state: str
    duration_frame: int | None = None
    duration_sec: float | None = None
    n_raw_outlier: int = None
    n_inter_nan: int = None
    longest_cons_outlier: int = None
    longest_cons_nan: int = None

    stage_outcomes: dict = field(default_factory=lambda: {
                                name: Outcome(stage=name, order=i)
                                for i, name in enumerate(BodypartStatus.STAGES)})

    def set_success(self, stage: str, success: bool, reason: str):
        outcome = self.stage_outcomes.get(stage)
        if outcome is None:
            raise ValueError(f"Unknown stage '{stage}' for bodypart '{self.bodypart}'")
        outcome.success = success
        outcome.reason = reason

    def is_valid(self) -> bool:
        """a bodypart is valid if the last stage is successful (in this case, validation)"""
        last_stage = BodypartStatus.STAGES[-1]
        return self.stage_outcomes[last_stage].success

    def failure(self) -> Outcome | None:
        for outcome in sorted(self.stage_outcomes.values()):
            if not outcome.success:
                return outcome
        return "successful"


    def to_dict(self) -> dict:
        return {
            "bodypart": self.bodypart,
            "stage_outcomes": {k: o.to_dict() for k, o in self.stage_outcomes.items()},
            "state": self.state,
            "duration_frame": self.duration_frame,
            "duration_sec": self.duration_sec,
            "n_raw_outlier": self.n_raw_outlier,
            "n_inter_nan": self.n_inter_nan,
            "longest_cons_outlier": self.longest_cons_outlier,
            "longest_cons_nan": self.longest_cons_nan,
            "is_valid": self.is_valid(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BodypartStatus":
        return cls(bodypart=data["bodypart"],
                    state=data["state"],
                    duration_frame=data.get("duration_frame"),
                    duration_sec=data.get("duration_sec"),
                    n_raw_outlier=data.get("n_raw_outlier"),
                    n_inter_nan=data.get("n_inter_nan"),
                    longest_cons_outlier=data.get("longest_cons_outlier"),
                    longest_cons_nan=data.get("longest_cons_nan"),
                    stage_outcomes={k: Outcome.from_dict(v)
                                    for k, v in data.get("stage_outcomes", {}).items()},)




class DLCTracking:
    """Defines a whole tracking and methods to save or load DLC output"""

    file_cls = BaseFile
    trajectory_cls = TrajectoryDLC

    def __init__(self, 
                 path: Path,
                 view: str, 
                 bodyparts_to_use: list[str], 
                 cm_per_pixel: float, 
                 time_pad_off: float, 
                 status: dict[str, dict] | None = None,
                 outcomes: dict[str, dict] | None = None,
                 shift : tuple | None = None,
                 fps=125, frame_h=512, frame_w=512):
        
        self.file = self.file_cls(path)
        self.time_pad_off = time_pad_off
        self.path = path
        self.view = view
        self.cm_per_pixel = cm_per_pixel

        # constants
        self.bodyparts_to_use = bodyparts_to_use
        self.dlc_bodyparts = None
        self.fps = fps
        self.frame_height_px = frame_h
        self.frame_width_px = frame_w


        self.status = status if status else None
        
        self.outcome = outcomes if outcomes is not None else {name: Outcome(stage=name, order=i)
                                                              for i, name in enumerate(BodypartStatus.STAGES)}

        self.coords_set: dict[str, TrajectoryDLC] = None
        self.scorer: str = None
        self.shift: tuple[float, float] = None or shift

    # --- I/O ---

    def save_csv(self, save_as: Path, coords_set=None):
        if coords_set is None: 
            coords_set = self.coords_set
        if save_as is None : 
            raise FileExistsError(f"'{save_as}' is not a correct path")

        if isinstance(coords_set[self.bodyparts_to_use[0]], TrajectoryDLC): 
            data = {bp: traj.coords.set_index("t")
                    for bp, traj in coords_set.items()}
        else: 
            data = {bp: df.set_index("t")
                    for bp, df in coords_set.items()}
        
        df = pd.concat({self.scorer: pd.concat(data, axis=1)}, axis=1, 
                       names=["scorer", "bodyparts", "coords"])

        df.to_csv(save_as)


    def _make_coord_set(self, df, bps): 
        return {bp: self.trajectory_cls(df[bp].reset_index(), self.view,
                bp, self.cm_per_pixel, self.time_pad_off,
                self.fps, self.frame_height_px, self.frame_width_px) 
                for bp in bps}


    def load(self, only_valid=True) -> dict[str, TrajectoryDLC]:
        df = pd.read_csv(self.path, header=[0, 1, 2], index_col=0)
        self.scorer = df.columns[0][0]

        df = df.droplevel(0, axis=1)
        df = df.iloc[1:].reset_index(drop=True)
        df.index = np.arange(len(df)) / self.fps
        df.index.name = "t"
        self.dlc_bodyparts = df.columns.get_level_values(0).unique().tolist()
        if self.status is None : 
            self.status = {bp: BodypartStatus(bp, state="raw") for bp in self.dlc_bodyparts}

        if only_valid: 
            bps = [bp for bp in self.bodyparts_to_use if self.status[bp].is_valid()]
            # print([f"{bp}: {stat}" for bp, stat in self.status.items()]) 
        else:
            bps = self.dlc_bodyparts

        if bps == []: 
            return None

        self.coords_set = self._make_coord_set(df, bps)

        for bp, stat in self.status.items():
            if only_valid and not stat.is_valid() : 
                continue
            stat.duration_frame = self.coords_set[bp].duration_frame
            stat.duration_sec = self.coords_set[bp].duration_sec

        return self.coords_set

    # --- preprocess ---

    def compute_camera_shift(self, ref_coords: dict[str, tuple[float, float]]) -> tuple[float, float] : 
        if self.coords_set is None: 
            self.load(only_valid=False)

        ref_bodypart = next(iter(ref_coords))
        source_pts = self.coords_set[ref_bodypart].coords.loc[0, ["x", "y"]]
        dx = float(ref_coords[ref_bodypart][0] - source_pts["x"])
        dy = float(ref_coords[ref_bodypart][1] - source_pts["y"])

        self.shift = [round(dx, 2), round(dy, 2)]
        return self.shift


    def _rolling_median(self, v: np.ndarray, window: int | None = None) -> np.ndarray:
        if window is None:
            return np.nanmedian(v, axis=0)
        mp = max(3, window // 3)
        out = pd.DataFrame(v).rolling(window, center=True, min_periods=mp).median().to_numpy()
        return out.reshape(v.shape)  


    def _robust_z(self, v: np.ndarray, floor: float, scale_window: int | None = None) -> np.ndarray:
        med = self._rolling_median(v, scale_window)
        dev = v - med
        mad = self._rolling_median(np.abs(dev), scale_window) * 1.4826
        return dev / np.fmax(mad, floor)     # fmax: a NaN scale falls back to the floor
    
    def _angle(self, u: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Unsigned angle between vectors u and w, in [0, pi]. Stable near 0 and pi."""
        cross = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        return np.arctan2(np.abs(cross), (u * w).sum(1))
    
    
    def _spike_flags(self, x, k, floor, window=None):
        r = np.full(len(x), np.nan)
        r[1:-1] = np.linalg.norm(x[1:-1] - 0.5 * (x[:-2] + x[2:]), axis=1)
        med = self._rolling_median(r, window)                       # use the pd.Series version
        mad = self._rolling_median(np.abs(r - med), window) * 1.4826
        thr = med + k * np.fmax(mad, floor)
        prev_r = np.r_[np.nan, r[:-1]]; next_r = np.r_[r[1:], np.nan]
        is_peak = (r >= np.nan_to_num(prev_r, nan=-1)) & (r >= np.nan_to_num(next_r, nan=-1))
        return (r > thr) & is_peak
    
    def _fill_short_gaps(self, s: pd.Series, max_gap: int, max_edge_gap: int | None = None) -> pd.Series:
        """Linear interpolation inside, nearest valid value at the first/last frames.
        Gaps longer than `max_gap` (`max_edge_gap` at the start/end) stay NaN."""
        max_edge_gap = max_gap if max_edge_gap is None else max_edge_gap
        isna = s.isna() # bool mask

        if not isna.any():
            return s

        filled = s.interpolate(limit_area="inside").ffill().bfill() 
        gap_id = (isna != isna.shift()).cumsum()
        gap_len = isna.groupby(gap_id).transform("sum")
        is_edge = pd.Series(False, index=s.index)

        if isna.iloc[0]:
            is_edge |= gap_id == gap_id.iloc[0]

        if isna.iloc[-1]:
            is_edge |= gap_id == gap_id.iloc[-1]

        limit = np.where(is_edge, max_edge_gap, max_gap)
        filled[isna & (gap_len > limit)] = np.nan
        return filled
    
    
    def _skeleton_order(self, skeleton, roots=None):
        """Parent of each keypoint and a root-first order (breadth-first, no recursion).
    
        Without `roots`, the keypoint with most neighbours of each connected part of the
        skeleton is the root (here: Hand_base for the hand).
        """
        adj = defaultdict(list)
        for a, b in skeleton:
            adj[a].append(b)
            adj[b].append(a)
        if roots is None:
            roots, seen_comp = [], set()
            for start in sorted(adj):
                if start in seen_comp:
                    continue
                comp, stack = [], [start]
                seen_comp.add(start)
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for w in adj[u]:
                        if w not in seen_comp:
                            seen_comp.add(w)
                            stack.append(w)
                roots.append(max(sorted(comp), key=lambda u: len(adj[u])))
        parent, order, seen, queue = {}, [], set(roots), deque(roots)
        while queue:
            u = queue.popleft()
            order.append(u)
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    parent[w] = u
                    queue.append(w)
        return order, parent
    
    
    def _fill_skeleton(self, coords, skeleton, max_gap, max_edge_gap=None, roots=None, polar=True):
        """Fill gaps by interpolating each keypoint *relative to its parent* in the skeleton.
    
        Roots are interpolated in time as usual. A child is rebuilt as
        (already filled parent) + (interpolated child-minus-parent vector), so it keeps
        following its parent through the gap instead of sliding along a straight line.
        polar=True interpolates the length and direction of that vector (the bone keeps
        a length between its two known lengths and rotates smoothly); polar=False
        interpolates its x and y. Valid points are never modified.
        """
        order, parent_dict = self._skeleton_order(skeleton, roots)  
        # order: list of bodypart, start with the roots then follow the tree, level by level
        # parent: dict(child: parent)

        out = {}
        for bp in order:
            df = coords[bp]
            res = df.copy()
            if bp not in parent_dict:    # if bp is a root (Hand_base, Lever_base)
                for col in ("x", "y"):
                    res[col] = self._fill_short_gaps(df[col], max_gap, max_edge_gap)
            else:
                parent = parent_dict[bp]
                diff = df[["x", "y"]] - out[parent][["x", "y"]]
                dx, dy = diff["x"], diff["y"]

                if polar:
                    length, angle = np.hypot(dx, dy), np.arctan2(dy, dx)
                    valid_angle = angle.notna()

                    unwrapped_angle = angle.copy() # 
                    unwrapped_angle[valid_angle] = np.unwrap(angle[valid_angle].to_numpy())

                    filled_lenght = self._fill_short_gaps(length, max_gap, max_edge_gap)
                    filled_angle = self._fill_short_gaps(unwrapped_angle, max_gap, max_edge_gap)

                    # back to cartesian coordinates
                    fx = filled_lenght * np.cos(filled_angle)
                    fy = filled_lenght * np.sin(filled_angle)
                else:
                    fx = self._fill_short_gaps(dx, max_gap, max_edge_gap)
                    fy = self._fill_short_gaps(dy, max_gap, max_edge_gap)

                res["x"] = df["x"].where(df["x"].notna(), out[parent_dict[bp]]["x"] + fx)
                res["y"] = df["y"].where(df["y"].notna(), out[parent_dict[bp]]["y"] + fy)

            out[bp] = res

        for bp, df in coords.items():
            out.setdefault(bp, df.copy())
        return out

    
    def remove_outlier(self, 
            coords_dict: dict[str, pd.DataFrame],
            skeleton: list[list[str]] | None = None,
            *,
            z_thresh: float = 3.0,
            likelihood_thresh: float = 0.6,
            spike_k: float = 5.0,
            length_floor: float = 1,
            angle_floor_deg: float = 5.0,
            score_min: float = 1.2,
            interpolate: bool = True,
            use_angle: bool = False,
            max_gap: int = 10,
            root_bodyparts: tuple[str] = ("Hand_base", "Lever_base",), 
            scale_window: int | None = None,
            return_scores: bool = False,
            return_measures: bool = False,
        ):
        """Detect misplaced keypoints using the skeleton and set them to NaN.
    
        Parameters
        ----------
        coords_dict : {bodypart: DataFrame with columns "x", "y", "likelihood"}
            All DataFrames must share the same length / index.
        skeleton : list of [bodypart_a, bodypart_b] edges (defaults to SKELETON).
        z_thresh : robust z-score above which a bone length or joint angle is abnormal.
        likelihood_thresh : likelihood below this adds a small (0.5) suspicion to a keypoint.
        spike_k : how many MADs above the median frame-to-frame step counts as a jump.
        length_floor : minimum scale (pixels) for bone-length deviations.
        angle_floor_deg : minimum scale (degrees) for angle deviations.
        score_min : evidence a keypoint needs to be removed. 1.5 = more than one kind of
            evidence; lower it (e.g. 1.0) to be more aggressive.
        interpolate : linearly fill removed points (and any existing NaNs) in short gaps.
        use_angle : bool to use angle difference for interpolation (defautl set to False)
        max_gap : longest gap (in frames) that gets interpolated.
        scale_window : frames, or None. If set, the MAD used to scale bone-length and angle
            deviations is a rolling MAD over this window instead of one value per clip, so
            noisier phases (e.g. motion blur during a reach) tolerate larger deviations.
            Use a long window (e.g. 31-61) so that a glitch cannot inflate its own scale.
    
        Returns
        -------
        clean : dict of DataFrames (copies) with outliers set to NaN (then interpolated).
        outliers : boolean DataFrame (frames x bodyparts_to_use), True where a point was removed.
        scores : only if return_scores=True. One row per (frame, bodypart) that had any
            evidence, with the contribution of each signal (edge, angle, spike, low_lik),
            their sum (score), whether it was removed, the removal order within the frame
            (step) and a readable `reason` such as "edge+angle".
        measures : only if return_measures=True (last item returned). Dict of frame-indexed
            DataFrames for every frame, outliers or not:
            "length"   : bone lengths in pixels, columns "A-B" (one per skeleton edge)
            "length_z" : their robust z-scores (what is compared with z_thresh)
            "angle"    : joint angles in degrees, columns "A-V-C" (V is the vertex)
            "angle_z"  : their robust z-scores
        """
        parts = self.bodyparts_to_use
    
        # missing = [p for p in parts if p not in skeleton]
        # if missing:
        #     raise KeyError(f"Bodyparts in coords_dict but not in skeleton: {missing}")
        
        index = coords_dict[parts[0]].index
        n = len(index)
        if any(len(coords_dict[p]) != n for p in parts):
            raise ValueError("All DataFrames must have the same number of frames.")
    
        xy = {p: coords_dict[p][["x", "y"]].to_numpy(float) for p in parts}
        low = {p: coords_dict[p]["likelihood"].to_numpy(float) < likelihood_thresh for p in parts}
    
        # ---- evidence 1: bone lengths --------------------------------------------------
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
    
            L = np.stack([np.linalg.norm(xy[a] - xy[b], axis=1) for a, b in skeleton], axis=1)
            z_edge = np.abs(self._robust_z(L, length_floor, scale_window))
            bad_edge = z_edge > z_thresh
    
            # ---- evidence 2: joint angles (every pair of neighbours around a node) ----
            adj = defaultdict(list)
            for a, b in skeleton:
                adj[a].append(b)
                adj[b].append(a)
            triplets = [(a, v, c) for v, nb in adj.items() for a, c in combinations(nb, 2)]

            if triplets:
                A = np.stack([self._angle(xy[a] - xy[v], xy[c] - xy[v]) for a, v, c in triplets], axis=1)
                z_angle = np.abs(self._robust_z(A, np.deg2rad(angle_floor_deg), scale_window)) 
                bad_angle = z_angle > z_thresh
            else:
                A = z_angle = np.zeros((n, 0))
                bad_angle = np.zeros((n, 0), dtype=bool)
    
            # ---- evidence 3: temporal spikes ------------------------------------------
            spike = {p: self._spike_flags(xy[p], spike_k, length_floor, scale_window) for p in parts}
    
        # ---- blame the right keypoint, frame by frame ----------------------------------
        node_edges = {p: [i for i, e in enumerate(skeleton) if p in e] for p in parts}
        node_trip = {p: [i for i, t in enumerate(triplets) if p in t] for p in parts}
    
        rows: list[dict] = []  # one row per (frame, bodypart) with any evidence
    
        def blame(t: int) -> set[str]:
            be = set(np.flatnonzero(bad_edge[t]))
            ba = set(np.flatnonzero(bad_angle[t]))
            removed: set[str] = set()
            step = 0
            while True:
                comps = {}
                for p in parts:
                    if p in removed:
                        continue

                    ie, ia = node_edges[p], node_trip[p]
                    c = {
                        "edge": sum(i in be for i in ie) / len(ie),
                        "angle": sum(i in ba for i in ia) / len(ia) if ia else 0.0,
                        "spike": float(spike[p][t]),
                        "low_lik": 0.5 * float(low[p][t]),
                    }
                    c["score"] = sum(c.values())
                    comps[p] = c

                worst = max(comps, key=lambda p: comps[p]["score"]) if comps else None
                if worst is None or comps[worst]["score"] <= score_min:
                    # keep the near-misses: useful to tune score_min
                    for p, c in comps.items():
                        if c["score"] > 0:
                            rows.append({"frame": t, "bodypart": p, **c,
                                        "removed": False, "step": np.nan})
                    break
                rows.append({"frame": t, "bodypart": worst, **comps[worst],
                            "removed": True, "step": step})
                step += 1
                removed.add(worst)
                be -= set(node_edges[worst])  # evidence now explained by `worst`
                ba -= set(node_trip[worst])
                
            return removed
    
        suspect = bad_edge.any(1) | bad_angle.any(1) | np.any([spike[p] for p in parts], axis=0)
        mask = {p: np.zeros(n, dtype=bool) for p in parts}
        for t in np.flatnonzero(suspect):
            for p in blame(t):
                mask[p][t] = True
    
        cols = ["frame", "bodypart", "edge", "angle", "spike", "low_lik", "score", "removed", "step"]
        scores = pd.DataFrame(rows, columns=cols)
        if len(scores):
            scores.insert(1, "index", index[scores["frame"].to_numpy()])
            scores["reason"] = scores[["edge", "angle", "spike", "low_lik"]].apply(
                lambda r: "+".join(k for k, v in r.items() if v > 0), axis=1)
            scores = scores.set_index(["frame", "bodypart"])
        else:
            scores["index"] = []
            scores["reason"] = []
    
        # ---- clean ----------------------------------------------------------------------
        clean = {p: df.copy() for p, df in coords_dict.items()}
        for p in parts:
            clean[p].loc[mask[p], ["x", "y"]] = np.nan
        if interpolate: 
            clean = self._fill_skeleton(clean, skeleton, max_gap, roots=root_bodyparts, polar=use_angle)
    #         for col in ("x", "y"):
    #             clean[p][col] = _fill_short_gaps(clean[p][col], max_gap)
    
        outliers = pd.DataFrame(mask, index=index)
        result = [clean, outliers]
        if return_scores:
            result.append(scores)
        if return_measures:
            len_cols = [f"{a}-{b}" for a, b in skeleton]
            ang_cols = [f"{a}-{v}-{c}" for a, v, c in triplets]  # vertex in the middle
            result.append({
                "length": pd.DataFrame(L, index=index, columns=len_cols),
                "length_z": pd.DataFrame(z_edge, index=index, columns=len_cols),
                "angle": pd.DataFrame(np.rad2deg(A), index=index, columns=ang_cols),
                "angle_z": pd.DataFrame(z_angle, index=index, columns=ang_cols),
            })
        return tuple(result)



    def interpolate(self, coords_dict: dict[str, pd.DataFrame], mask: dict[str, np.ndarray], 
                    skeleton, 
                    max_gap, 
                    max_edge_gap: int = 5, 
                    roots: list = ("Hand_base", "Lever_base",), 
                    use_angle: bool = False): 
        
        clean = {p: df.copy() for p, df in coords_dict.items()}
        for p in self.bodyparts_to_use:
            clean[p].loc[mask[p], ["x", "y"]] = np.nan
            clean = self._fill_skeleton(clean, skeleton, max_gap, max_edge_gap, roots, use_angle)
        return clean


    def savgol_smoothing(self, coords_dict, wind_len=13, poly=3):
        smoothed_trajs = {}

        for bp, coords in coords_dict.items():
            coords = coords.copy()

            for col in ["x", "y"]:
                values = coords[col].to_numpy(dtype=float)
                smoothed = values.copy()

                # Identify contiguous valid segments
                valid = np.isfinite(values)
                segments = np.split(
                    np.where(valid)[0],
                    np.where(np.diff(np.where(valid)[0]) > 1)[0] + 1
                )

                for segment in segments:
                    n = len(segment)

                    if n >= wind_len:
                        smoothed[segment] = savgol_filter(
                            values[segment],
                            window_length=wind_len,
                            polyorder=poly
                        )

                coords[col] = smoothed

            smoothed_trajs[bp] = coords

        return smoothed_trajs

    def longest_run(self, isna: np.ndarray) -> int:
        """Length of the longest run of consecutive True values."""
        if not isna.any():
            return 0
        edges = np.diff(np.r_[0, isna.astype(int), 0])
        return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())
    

    def assess_trajectory(self, bp, outlier_mask, interpol: pd.DataFrame) -> dict:
        n_nan = interpol["x"].isna().sum()
        n_out = np.asarray(outlier_mask).sum()
        duration = len(interpol)

        if duration == 0:
            return dict(
                bp=bp,
                success=False,
                state="rejected",
                reason="empty trajectory"
            )

        nan_mask = interpol["x"].isna().to_numpy()
        outlier_mask = np.asarray(outlier_mask, dtype=bool)

        percent_nan = n_nan / duration * 100
        longest_nan = self.longest_run(nan_mask)

        percent_out = n_out / duration * 100
        longest_out = self.longest_run(outlier_mask)

        # update bodypart status
        self.status[bp].n_raw_outlier = n_out
        self.status[bp].n_inter_nan = n_nan
        self.status[bp].longest_cons_outlier = longest_out
        self.status[bp].longest_cons_nan = longest_nan

        result = dict(bp=bp, success=True, state=None, reason=None)

        assess_rejected = {
            "n_nans >= 10%": percent_nan >= 10,
            "n_out >= 20%": percent_out >= 20,
            "consecutive nan >= 8": longest_nan >= 8,
            "consecutive out >= 16": longest_out >= 16,
        }

        assess_suspicious = {
            "nans present": n_nan > 0,
            "n_out >= 3%": percent_out >= 3,
        }

        rejected_reasons = [reason for reason, condition in assess_rejected.items() if condition]
        suspicious_reasons = [reason for reason, condition in assess_suspicious.items() if condition]

        if rejected_reasons:
            result["state"] = "rejected"
            result["success"] = False
            result["reason"] = "+".join(rejected_reasons)

        elif suspicious_reasons:
            result["state"] = "suspicious"
            result["success"] = False
            result["reason"] = "+".join(suspicious_reasons)

        else:
            result["state"] = "valid"
            result["reason"] = "no nan + n_out <= 3%"

        return result



    def assess_tracking(self, traj_assess: dict) -> dict:

        n_bodypart = len(traj_assess)
        n_rejected = sum(stat["state"] == "rejected"for stat in traj_assess.values())
        n_suspicious = sum(stat["state"] == "suspicious"for stat in traj_assess.values())
        n_nan_present = sum("nans present" in stat["reason"] for stat in traj_assess.values())

        result = dict(
            success=True,
            state="valid",
            reason="valid"
        )

        rejected_nan_bps = [bp for bp, stat in traj_assess.items()
                            if "n_nans >= 10%" in (stat["reason"] or "")]

        if n_bodypart > 0 and n_rejected >= n_bodypart / 2:
            result["success"] = False
            result["state"] = "rejected"
            result["reason"] = "half bodypart rejected"

        elif rejected_nan_bps:
            result["success"] = False
            result["state"] = "rejected"
            result["reason"] = f"{', '.join(rejected_nan_bps)} has over 10% nans"

        elif n_rejected > 0 or n_suspicious > 1 or n_nan_present > 0:
            result["success"] = False
            result["state"] = "suspicious"
            result["reason"] = f"{n_suspicious} suspicious | {n_rejected} rejected | {n_nan_present} with nans"

        return result



    # --- validation ---

    def update_tracking_outcome(self, stage, tracking_assessment: dict): 
        self.outcome[stage].success = tracking_assessment["success"]
        self.outcome[stage].reason = tracking_assessment["reason"]

        return self.outcome


    def update_status(self, bp,  stage=None, new_coords: pd.DataFrame = None,
                    success=None, state=None, reason=None):
        if state:
            self.status[bp].state = state

            if new_coords is not None:
                self.coords_set[bp].coords = new_coords
                self.status[bp].duration_frame = len(new_coords)
                self.status[bp].duration_sec = len(new_coords) / self.fps

        if success is not None and stage is not None and reason is not None:
            self.status[bp].set_success(stage, success, reason)

    def status_to_dict(self): 
        return {bp: stat.to_dict() for bp, stat in self.status.items()}

    def oucome_to_dict(self): 
        return {stage: out.to_dict() for stage, out in self.outcome.items()}


    def is_valid(self) -> bool:
        """a tracking is valid if the last stage is successful (in this case, validation)"""
        last_stage = BodypartStatus.STAGES[-1]
        return self.outcome[last_stage].success
