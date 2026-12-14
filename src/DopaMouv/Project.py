# src/DopaMouv/Project.py

from src.Base.Project import Project as BaseProject
from src.Base.PathConfig import PathConfig
import src.Base.gui.database_filter as Data_filter
import src.Base.gui.clip_validator as Validator

from .File import File
from .Video import Video
from .Trial import Trial
from .TrialGroup import TrialGroup
from .Leds import Leds
from .Trajectory import TrajectoryDLC, DLCTracking
# import src.BetaMouv.Behavior as Behavior

from pathlib import Path
import yaml, joblib, sys, shutil, traceback
from src.utils import process_time
from tqdm import tqdm
from datetime import datetime
import pandas as pd
import numpy as np

import src.utils as u

import matplotlib.pyplot as plt

# nohup python3 -u main.py > main.out &
# tail -f main.out 

class Project(BaseProject):

    def __init__(self, name: str):
        super().__init__(name)

        self.config_dir: Path = Path(f"./config/{self.name}/")

        self.conditions: dict = u.load_config(self.config_dir / "conditions.yaml")
        self.subject_info: dict = u.load_config(self.config_dir / "subject_info.yaml")
        self.project_info: dict = u.load_config(self.config_dir / "project_info.yaml")

        # setup rules
        self.annotation_rules: dict = u.load_config(self.config_dir / "rules/annotation_rules.yaml")
        self.clip_duration_rules: dict = u.load_config(self.config_dir / "rules/clip_duration_rules.yaml")
        # self.exclusion_rules: dict = u.load_config(self.config_dir / "rules/exclusion_rules.yaml")

        # setup path
        self.paths: PathConfig = PathConfig(project_name=self.name, 
                                            model=Path(self.project_info["model_path"]), 
                                            raw_videos=Path(self.project_info["raw_videos_path"]))

        # trial group of the project
        joblib_filenames = list(self.paths.trials_metadata.glob("*.joblib"))
        if joblib_filenames == []: 
            print("No Joblib metadata found")
            self.trialgroup = None
        else: 
            try:
                self.trialgroup = (TrialGroup(joblib_filenames, self.conditions) if joblib_filenames else None)
            except EOFError as e:
                print(f"\nWARNING: Could not load joblib files: {e}")
                self.trialgroup = None


    @process_time
    def split_trials(self): 

        print(f"""
        =============== Video Splitting ==============
        Project name: {self.name}
        Group: {self.trialgroup.group_name}
        ==============================================\n""")

        records = {}
        all_records=[]
        dataset = list(Data_filter.load_database(File, self.paths.raw_videos, self.paths.database, "*.avi")["filename"])

        print(len(dataset))

        for i, video_path in enumerate(dataset):             

            raw_video = Video(video_path=video_path)

            output_dir = u.make_dir(self.paths.raw / f"{raw_video.file.subject}"/ raw_video.clean_name)
            subject = raw_video.file.subject            

            meta = {"date": raw_video.date.isoformat()}
            clip_duration = u.match_rule(meta, self.clip_duration_rules)

            if subject not in records : 
                records[subject] = []

            rec = {"subject": subject, "raw_path": video_path, "clean_name": raw_video.clean_name, "clip_duration": clip_duration}
            records[subject].append(rec)
            all_records.append(rec)

            print(f"\nSplitting video : {raw_video.clean_name}")
            print(f"clip duration: {clip_duration}")

            if (list(output_dir.glob("*.mp4"))) == [] : 
                print("Splitting..")
                raw_video.split_video(input_path= raw_video.path, 
                                output_dir= output_dir, 
                                CLIP_DURATION= clip_duration, 
                                CRF=0)
            else : 
                print(f"Has already been splitted !")

        # save metadata
        for subject, data in records.items():

            save_as = self.paths.raw / subject / "metadata.csv"
            df_new = pd.DataFrame(data)

            if save_as.exists():
                df_existing = pd.read_csv(save_as, index_col=0)
                df = pd.concat([df_existing, df_new], ignore_index=True)
            else:
                df = df_new
            df.to_csv(save_as, index=False)

    
        # check duplicates
        df = pd.DataFrame(all_records)
        duplicates_cleannames = df[df.duplicated(subset=["clean_name"], keep=False)].sort_values("clean_name")
        duplicates_paths = df[df.duplicated(subset=["raw_path"], keep=False)]

        print("\n========== DUPLICATE CHECK ==========")

        print(f"Unique clean_names: {df['clean_name'].nunique()}")
        print(f"Total videos: {len(df)}")

        print(f"\n Duplicate clean names: {len(duplicates_cleannames)}")
        print(f"Duplicate raw paths: {len(duplicates_paths)}")

        if not duplicates_cleannames.empty:
            print("\nGLOBAL DUPLICATES:")
            print(duplicates_cleannames[["subject", "raw_path", "clean_name"]].to_string(index=False))

        if not duplicates_paths.empty:
            print("\nDUPLICATE RAW PATHS:")
            print(duplicates_paths.to_string(index=False))



    def build_metadata(self):
        print(f"""
        =============== Build Metadata ===============
        Project name: {self.name}
        Group: {self.trialgroup.group_name}
        ==============================================\n""")

        joblib_files = list(self.paths.trials_metadata.glob("*.joblib"))
        print(f"{len(joblib_files)} joblib metadata files ({self.paths.trials_metadata})")

        # self._run_metadata(update=False)

        text = ("\nAvailable options:\n"
                "  0 : test LabelStudio LED detection (Results stored in raw/LED_check)\n"
                "  1 : Overwrite from scratch (recompute LEDs info - can be long)\n"
                "  2 : Update from yamls files\n"
                "  3 : Recover joblibs backup files\n"
                "  q : Quit\n"
                "Option selected: ")
        res = input(text).strip().lower()

        if res in ("0", ""):
            return self._test_LEDs_detection()
        if res in ("1", ""):
            return self._run_metadata(update=False)
        if res == "2":
            return self._run_metadata(update=True)
        if res == "3":
            return self._recover_joblib_backups()
        if res == "q":
            print("\nQuit !\n")
            sys.exit()
        raise ValueError(f"'{res}' is not valid, must be 'y', 'n' or 'q'")




    @process_time
    def _test_LEDs_detection(self): 

        output_dir = u.make_dir(self.paths.raw / "LED_check")
        clip_paths: list[str] = list(Data_filter.load_database(File, self.paths.raw, self.paths.database, "*.mp4")["filename"])

        sessions = set()

        for clip_path in tqdm(clip_paths, desc="Checking LEDs detection"):

            trial = Trial(clip_path)
            session_name = f"{trial.subject}_{trial.date.isoformat()}"

            if session_name in sessions : 
                continue

            sessions.add(session_name)

            rule_key = {
                "subject": trial.subject,
                "view": trial.camera_view,
                "month": trial.file.date.month,
                "year": trial.file.date.year,
            }
            annotation = u.match_rule(rule_key, self.annotation_rules)
            print(rule_key, " --> " , annotation)

            Leds(video_path=clip_path, handedness=trial.handedness, label_studio_annotation=annotation, 
                fig_output_path=output_dir / f'{session_name}_{annotation}.html', 
                csv_output_path=output_dir / f'{session_name}_{annotation}_luminosity.csv'
                )
            

    @process_time
    def _recover_joblib_backups(self):

        backup_root = self.paths.data_root / "trials_metadata_backup"

        backups_dir = sorted(backup_root.iterdir(),
                    key=lambda p: p.name.split("_")[-2] + "_" + p.name.split("_")[-1], reverse=True)

        print("\nHere are the available joblibs : (from newest to oldest)")
        for i, directory in enumerate(backups_dir):
            print(f"  {i} : {directory.name}")
        print("  q : Quit")

        res = input("Option selected: ").strip()

        if res == "q":
            print("\nQuit !\n")
            sys.exit()

        elif res.isdigit():
            index = int(res) 

            if index >= len(backups_dir):
                raise ValueError(f"Invalid file index: {index}. Choose between 0 and {len(backups_dir) - 1}.")
            selected_dir = backups_dir[index]
        else: 
            raise ValueError(f"'{res}' is not valid. Choose a file number or 'q'")

        joblibs = list(selected_dir.glob("*.joblib"))

        for job_path in joblibs: 
            print(f"\nRecovering {job_path.name} ...")
            trials: list[Trial] = joblib.load(job_path)

            # copy joblib backup to main dir
            shutil.copy(job_path, self.paths.trials_metadata)

            # save yaml
            trials_by_group, errors = {}, {}

            for trial in trials:
                try:
                    trial.to_yaml_dict()                  
                except Exception as e:
                    errors[str(trial.clip_path)] = {
                        "type": type(e).__name__,
                        "message": str(e),
                        "traceback": traceback.format_exc(),
                    }
                    continue
                trials_by_group.setdefault(trial.group, []).append(trial)

            #  report and decide BEFORE touching the disk 
            u._save_error_report(output_dir=u.make_dir(self.paths.data_root / "logs"), 
                             errors=errors, update=True)

            n_ok = sum(len(t) for t in trials_by_group.values())
            print(f"\n{n_ok} trials OK, {len(errors)} errors")

            for p, e in list(errors.items())[:10]:
                print(f"  {Path(p).name}: {e}")
            if n_ok == 0 or len(errors) > 0.1 * len(trials):
                raise RuntimeError("Too many failures, nothing was written.")
            if errors and input("Errors found. Save anyway? (y/n) : ").lower() != "y":
                print("Aborted, nothing written.")
                return

            for group, trials in trials_by_group.items():
                for t in tqdm(trials):
                    t.save_yaml()
        




    @process_time
    def _run_metadata(self, update: bool):

        clip_paths: list[str] = list(Data_filter.load_database(File, self.paths.raw, self.paths.database, "*.mp4")["filename"])

        trials_by_group, errors = {}, {}

        for clip_path in tqdm(clip_paths, desc="Metadata update" if update else "Metadata init"):
            try:
                trial = self._process_clip(clip_path, update)
                trial.to_yaml_dict()                   # strict check, nothing written yet
            except Exception as e:
                errors[str(clip_path)] = {
                    "type": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                }
                continue
            trials_by_group.setdefault(trial.group, []).append(trial)

        #  report and decide BEFORE touching the disk 
        u._save_error_report(output_dir=u.make_dir(self.paths.data_root / "logs"), 
                             errors=errors, update=update)

        n_ok = sum(len(t) for t in trials_by_group.values())
        print(f"\n{n_ok} trials OK, {len(errors)} errors")

        for p, e in list(errors.items())[:10]:
            print(f"  {Path(p).name}: {e}")
        if n_ok == 0 or len(errors) > 0.1 * len(clip_paths):
            raise RuntimeError("Too many failures, nothing was written.")
        if errors and input("Errors found. Save anyway? (y/n) : ").lower() != "y":
            print("Aborted, nothing written.")
            return

        #  backup, then write 

        if self.paths.trials_metadata.exists() and len(list(self.paths.trials_metadata.glob("*.joblib"))) > 0: 
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = u.make_dir(self.paths.data_root / "trials_metadata_backup" / f"metabuilding_{stamp}")
            shutil.copytree(self.paths.trials_metadata, backup, dirs_exist_ok=True)
            print(f"Backup: {backup}")

        # save yaml

        print("\nSaving YAML")
        for group, trials in trials_by_group.items():
            for t in tqdm(trials, desc=f"Saving {group}"):
                t.save_yaml()      

        # save joblib

        for group, trials in tqdm(trials_by_group.items(), desc="Saving joblib"):
            u.save(u.make_path(self.paths.trials_metadata, f"{group}.joblib"),
                   lambda p, t=trials: joblib.dump(t, p),)

        if self.trialgroup is None: 
            joblib_filenames = list(self.paths.trials_metadata.glob("*.joblib"))
            self.trialgroup = TrialGroup(joblib_filenames, self.conditions)
        else: 
            self.trialgroup.trials = [trial
                    for trial_list in trials_by_group.values()
                    for trial in trial_list
                ]


    def _process_clip(self, clip_path, update: bool) -> Trial:

        if update: 
            trial = Trial.load_yaml(Path(clip_path).with_suffix(".yaml"))
            trial.update(pulse_freq=trial.file.pulse_freq)
        else: 
            trial = Trial(clip_path=clip_path)

        # get the raw video path it comes from
        raw_video_df = pd.read_csv(trial.clip_path.parent.parent / "metadata.csv")
        raw_path = raw_video_df.loc[raw_video_df["clean_name"] == trial.clip_path.parent.name]["raw_path"].to_list()[0]
        trial.update(raw_video_path=raw_path)
        
        if not update:
            # 1. is the clip usable?
            clip = Video(clip_path)
            readable = clip.is_openable and clip.is_readable

            if not readable:
                for stage in trial.STAGES:
                    trial.set_success(stage=stage, success=False, reason="Clip not readable")
                trial.set_group(laser_state="UNKNOWN", task="UNKNOWN")
                return trial

            # 2. the ONLY step that differs: LED info
            trial.set_success(stage="clip_openable", success=True, reason="Clip openable")
            rule_key = {
                "subject": trial.subject,
                "view": trial.camera_view,
                "month": trial.file.date.month,
                "year": trial.file.date.year,
            }
            annotation = u.match_rule(rule_key, self.annotation_rules)
            print(rule_key, " --> " , annotation)
            trial.set_led_info(Leds(video_path=clip_path, handedness=trial.handedness, label_studio_annotation=annotation,))

        trial.set_task_success()
        trial.set_group()

        pred_path = trial.file.path.parent / f"pred_results_{trial.name}.csv"
        clean_pred_path = trial.file.path.parent / f"clean_pred_results_{trial.name}.csv"
        if pred_path.exists():
            trial.update(pred_path=pred_path, 
                        clean_pred_path=clean_pred_path)
        
        return trial


    @process_time
    def run_prediction(self): 
        self.trialgroup.load_trials()
        print(f"""
        ================= Prediction =================
        Project name:           {self.name}
        Group:                  {self.trialgroup.group_name}
        Joblib files loaded:    {len(self.trialgroup.keep_joblib)}/{len(self.trialgroup.filenames)} 
        Number of valid trials: {sum([trial.is_valid() for trial in self.trialgroup.trials])}/{len(self.trialgroup.trials)}
        ==============================================\n""")

        trial_to_pred = ['Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_72', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_65', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_62', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_69', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_71', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_78', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_37', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_86', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_89', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_79', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_49', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_57', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_50', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_56', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_67', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_01', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_05', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s2_clip_29', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_01', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_00', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_04', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_02', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_42', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_01', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_03', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s2_clip_34', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_37', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_03', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_02', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_16', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_28', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_31', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_05', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_61', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_76', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_48', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_44', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_51', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_88', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_63', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_55', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_85', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_46', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_68', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_70', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_45', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_59', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_90', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_73', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_75']

        for trial in tqdm(self.trialgroup.trials, desc="Prediction"):
            if not trial.is_valid(): 
                continue

            output_path = trial.clip_path.parent / f"pred_results_{trial.name}.csv"
            clean_pred_path = trial.clip_path.parent / f"clean_pred_results_{trial.name}.csv"   # will be used later
            trial.update(pred_path=output_path, clean_pred_path=clean_pred_path)

            trial.save_yaml()

            if output_path.exists(): 
                print(f"{output_path} already exist, prediction skipped!")
                continue 

            # prediction 
            trial.dlc_predict(model_path=self.paths.model,
                              output_csv_path=output_path)

        #  backup, save joblib
        self.trialgroup.save_backup(dir_to_copy=self.paths.trials_metadata, output_dir=self.paths.data_root / "trials_metadata_backup", 
                                    step="prediction")
        self.trialgroup.save(self.paths.trials_metadata)


         
    @process_time  
    def run_preprocessing(self):
        self.trialgroup.load_trials()

        print(f"""
        =============== Preprocessing =================
        Project name:           {self.name}
        Group:                  {self.trialgroup.group_name}
        Joblib files loaded:    {len(self.trialgroup.keep_joblib)}/{len(self.trialgroup.filenames)} 
        Number of valid trials: {sum([trial.is_valid() for trial in self.trialgroup.trials])}/{len(self.trialgroup.trials)}
        ==============================================\n""")

        scale_win = 40
        likeli_thresh = 0.6
        min_score = 1.2

        trials_by_group, errors = {}, {}

        for trial in tqdm(self.trialgroup.trials, desc="Preprocessing"):
            if not trial.is_valid() :
                continue
            try:
                trial = self._preprocesss_trial_tracking(trial, scale_win, likeli_thresh, min_score)
                trial.to_yaml_dict()                   # strict check, nothing written yet
            except Exception as e:
                errors[str(trial.name)] = {
                    "type": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                }
                continue
            trials_by_group.setdefault(trial.group, []).append(trial)

        #  report and decide BEFORE touching the disk 
        u._save_error_report(output_dir=u.make_dir(self.paths.data_root / "logs"), 
                             errors=errors, update=False)

        n_ok = sum(len(t) for t in trials_by_group.values())
        print(f"\n{n_ok} trials OK, {len(errors)} errors")

        for p, e in list(errors.items())[:10]:
            print(f"  {Path(p).name}: {e}")
        if n_ok == 0 or len(errors) > 0.1 * len(self.trialgroup.trials):
            raise RuntimeError("Too many failures, nothing was written.")
        if errors and input("Errors found. Save anyway? (y/n) : ").lower() != "y":
            print("Aborted, nothing written.")
            return


        # save yaml

        print("\nSaving YAML")
        for group, trials in trials_by_group.items():
            for t in tqdm(trials, desc=f"Saving {group}"):
                t.save_yaml()      

        #  backup, save joblib
        self.trialgroup.save_backup(dir_to_copy=self.paths.trials_metadata, output_dir=self.paths.data_root / "trials_metadata_backup", 
                                    step="preprocessing")
        self.trialgroup.save(self.paths.trials_metadata)



    def _preprocesss_trial_tracking(self, trial, scale_win = 40, likeli_thresh = 0.6, min_score = 1.2): 

        preprocess_dir = u.make_dir(self.paths.analysis(self.trialgroup.keep_val) / "preprocess")

        SKELETON = self.project_info["skeleton"]
        BODYPARTS_TO_USE = self.project_info["bodyparts"]
        REF_COORDS = self.project_info["ref_position_px"]

        tracking = DLCTracking(path=trial.pred_path,
                                view=trial.camera_view, 
                                bodyparts_to_use=BODYPARTS_TO_USE,
                                time_pad_off=trial.time_pad_off,
                                cm_per_pixel=trial.cm_per_pixel,)

        raw = tracking.load(only_valid=False)
        trajs = {}
        for bp in BODYPARTS_TO_USE: 
            trajs[bp] = raw[bp].coords
            trajs[bp].loc[trajs[bp].index[:2], ["x", "y", "likelihood"]] = (trajs[bp].loc[trajs[bp].index[2], ["x", "y", "likelihood"]].values) # replace the 2 first frame by the 3rd value
        
        scale_win = 40
        likeli_thresh = 0.6
        min_score = 1.2

        interpol, outliers_masks, scores, measures = tracking.remove_outlier(trajs, SKELETON, interpolate=True, likelihood_thresh=likeli_thresh,scale_window=scale_win, score_min=min_score, return_scores=True, return_measures=True)
        interpol_smooth = tracking.savgol_smoothing(interpol)

        traj_assessment = {}
        for bp in tracking.dlc_bodyparts: 

            if bp not in BODYPARTS_TO_USE: 
                tracking.update_status(bp, "outlier", success=False, reason="not use", state="raw")
                tracking.update_status(bp, "validation", success=False, reason="not use", state="raw")
                continue

            res = tracking.assess_trajectory(bp, outliers_masks[bp], interpol[bp])
            traj_assessment[bp] = res

            tracking.update_status(bp, "outlier", success=res["success"], reason=res["reason"])

            if res["state"] == "rejected":
                tracking.update_status(bp, "validation", success=res["success"], reason=res["reason"], state="raw")

            elif res["state"] == "suspicious" : 
                tracking.update_status(bp, "validation", success=res["success"], reason=res["reason"], state="need_validation")
            
            else:
                tracking.update_status(bp, "validation", success=res["success"], reason=res["reason"], state="interpolate", 
                                        new_coords=interpol_smooth[bp])

        tracking_assessment = tracking.assess_tracking(traj_assessment)
        output_dir = u.make_dir(preprocess_dir / tracking_assessment["state"])
        tracking.update_tracking_outcome("outlier", tracking_assessment)

        # if trcking is valid, no validation is needed
        if tracking_assessment["state"] == "valid": 
            tracking.update_tracking_outcome("validation", tracking_assessment)
            
            for bp in BODYPARTS_TO_USE: 
                if tracking.status[bp].state == "need_validation":
                        tracking.update_status(bp, "validation", success=True, reason="coherent tracking", state="intepolate", 
                                                new_coords=interpol_smooth[bp])

            
        # plotting for debugging :
        # tracking.plotly_animation_skeleton(trajs, SKELETON, save_as= output_dir / f'{trial.name}_raw.html')
        # tracking.plotly_animation_skeleton(interpol_smooth, SKELETON, save_as=output_dir / f'{trial.name}_interpol_smooth.html' )
        # tracking.plot_outliers_measures(trajs, measures, output_path_base=str(output_dir / f"clip_{trial.clip_number}"), 
        #                                 params=dict(scale_window=scale_win, z_thresh=3, len_floor=1, angle_floor=5, likelihood_thresh=likeli_thresh))

        if not (output_dir / f'{trial.name}.png').exists(): 
            tracking.plot_preprocess(trajs, interpol_smooth, outliers_masks, scores, save_as=output_dir / f'{trial.name}.png')
            
            data = {bp: traj.set_index("t") for bp, traj in interpol_smooth.items()}
            df = pd.concat({tracking.scorer: pd.concat(data, axis=1)}, axis=1, names=["scorer", "bodyparts", "coords"])
            df.to_csv(output_dir / f"{trial.name}.csv")

            vid = Video(trial.clip_path)
            vid.annotate_video(output_path=output_dir / f"{trial.name}.mp4", bodyparts=BODYPARTS_TO_USE,
                        csv_path=output_dir / f"{trial.name}.csv", skeleton_path=Path("./skeleton.yaml"))

        # saving for each trial
        trial.update(trajs_success=tracking.status, 
                        tracking_success=tracking.outcome, 
                        camera_shift=tracking.compute_camera_shift(REF_COORDS),
                        clean_pred_path = Path(trial.pred_path).parent / f"clean_{Path(trial.pred_path).stem}.csv")

        # save tracking
        tracking.save_csv(trial.clean_pred_path)

        return trial


    @process_time
    def run_validation(self):
        self.trialgroup.load_trials()
        print(f"""  
        ================= Validation =================
        Project name:           {self.name}
        Group:                  {self.trialgroup.group_name}
        Joblib files loaded:    {len(self.trialgroup.keep_joblib)}/{len(self.trialgroup.filenames)} 
        Number of valid trials: {sum([trial.is_valid() for trial in self.trialgroup.trials])}/{len(self.trialgroup.trials)}
        ==============================================\n""")

        BODYPARTS_TO_USE = self.project_info["bodyparts"]
        SKELETON = self.project_info["skeleton"]

        scale_win = 40
        likeli_thresh = 0.6
        min_score = 1.2
        
        preprocess_dir = self.paths.analysis(self.trialgroup.keep_val) / "preprocess"
        suspicious_dir = preprocess_dir / "suspicious"
        suspicious_to_clean_dir = u.make_dir(preprocess_dir / "suspicious_to_clean")

        # Find existing validation states
        validation_files = sorted(preprocess_dir.glob("validation_state_*.csv"))

        if validation_files:
            print("Validation has already been computed. Select option:")
            print("q\t: Quit")
            print("c\t: Compute again")
            for i, filename in enumerate(validation_files):
                print(f"{i}\t: load {filename.name}")

            res = input("Option selected: ").strip()

            if res == "q":
                print("\nQuit !\n")
                sys.exit()

            elif res == "c": 
                print("Re-computing validation")
                print("\n-->", len(list(suspicious_dir.iterdir())) / 3, "FILES TO VALIDATE")
                trial_states: dict = Validator.load_clip_validator(suspicious_dir)
                state_data = pd.Series(trial_states, name="state")

                if state_data.empty: 
                    print("No validation state found, quit !")
                    return
                
                # save validation state
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                state_data.to_csv(preprocess_dir / f"validation_state_{stamp}.csv")

            elif res.isdigit():
                index = int(res) 

                if index >= len(validation_files):
                    raise ValueError(f"Invalid file index: {index}. Choose between 0 and {len(validation_files) - 1}.")

                selected_file = validation_files[index]
                print(f"\nLoading validation state: {selected_file.name}")
                trial_states = pd.read_csv(selected_file, index_col=0).iloc[:, 0].to_dict() 
                state_data = pd.Series(trial_states, name="state")

                if state_data.empty: 
                    print("No validation state found, quit !")
                    return
            else: 
                raise ValueError(f"'{res}' is not valid. Choose a file number, 'c', or 'q'")

        else :
            print("No validation file found")
            print("\n-->", len(list(suspicious_dir.iterdir())) / 3, "FILES TO VALIDATE")
            trial_states: dict = Validator.load_clip_validator(suspicious_dir)

            state_data = pd.Series(trial_states, name="state")

            if state_data.empty: 
                print("No validation state found, quit !")
                return
        
            # save validation state
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            state_data.to_csv(preprocess_dir / f"validation_state_{stamp}.csv")

        
        # print info
        print("\nNumber of trials of each category (within 'suspicious' trials): ")
        print(state_data.value_counts())

        # save validation state
        for trial in tqdm(self.trialgroup.trials, desc="Saving validation"):
            if not trial.is_valid() or trial.time_pad_off is None: 
                continue

            # if not any(stat["state"] == "need_validation" for bp, stat in trial.trajs_success.items()) :
            #     continue

            tracking = DLCTracking(path=trial.clean_pred_path,
                                        view=trial.camera_view, 
                                        bodyparts_to_use=BODYPARTS_TO_USE,
                                        time_pad_off=trial.time_pad_off,
                                        cm_per_pixel=trial.cm_per_pixel,
                                        status=trial.trajs_success,
                                        outcomes=trial.tracking_success)

            state = trial_states.get(trial.name)
        
            if not state :
                continue

            if state == "rejected" :
                for bp in BODYPARTS_TO_USE: 
                    tracking.update_status(bp, "validation", success=False, reason="man reject", state="raw")
                    tracking.update_tracking_outcome("validation", dict(success=False, reason="man reject"))

            else:
                tracking.load(False) # LOAD TO SAVE with correct coordinates
                raw_tracking = DLCTracking(path=trial.pred_path, view=trial.camera_view, bodyparts_to_use=BODYPARTS_TO_USE, time_pad_off=trial.time_pad_off, cm_per_pixel=trial.cm_per_pixel, status=trial.trajs_success)
                
                raw = raw_tracking.load(False)
                raw_trajs = {}
                for bp in BODYPARTS_TO_USE: 
                    raw_trajs[bp] = raw[bp].coords
                    raw_trajs[bp].loc[raw_trajs[bp].index[:2], ["x", "y", "likelihood"]] = (raw_trajs[bp].loc[raw_trajs[bp].index[2], ["x", "y", "likelihood"]].values) # replace the 2 first frame by the 3rd value

                interpol, outliers_masks, scores = raw_tracking.remove_outlier(raw_trajs, SKELETON, interpolate=True, likelihood_thresh=likeli_thresh,scale_window=scale_win, score_min=min_score, return_scores=True)
                interpol_smooth = raw_tracking.savgol_smoothing(interpol)

                # if 'raw' -> keep the interpolation made during the preprocessing
                if state=="raw": 
                    if not (suspicious_to_clean_dir / f'{trial.name}.png').exists(): 
                        raw_tracking.plot_preprocess(raw_trajs, interpol_smooth, outliers_masks, scores, save_as=suspicious_to_clean_dir / f'{trial.name}.png')
                        
                        data = {bp: traj.set_index("t") for bp, traj in interpol_smooth.items()}
                        df = pd.concat({raw_tracking.scorer: pd.concat(data, axis=1)}, axis=1, names=["scorer", "bodyparts", "coords"])
                        df.to_csv(suspicious_to_clean_dir / f"{trial.name}.csv")

                        vid = Video(trial.clip_path)
                        vid.annotate_video(output_path=suspicious_to_clean_dir / f"{trial.name}.mp4", bodyparts=BODYPARTS_TO_USE,
                                csv_path=suspicious_to_clean_dir / f"{trial.name}.csv", skeleton_path=Path("./skeleton.yaml"))

                    for bp in BODYPARTS_TO_USE: 
                        if trial.trajs_success[bp].state == "need_validation":
                            tracking.update_status(bp, "validation", success=True, reason="man acc + 1 interpol", state="interpolate", new_coords=interpol_smooth[bp])
                    tracking.update_tracking_outcome("validation", dict(success=True, reason="man acc + 1 interpol"))

                # if 'interpol' -> interpol on top of the previous inteprolation (for traj with like 1 bodypart that still have nan)
                else:
                    interpol2 = tracking.interpolate(interpol, outliers_masks, SKELETON, max_gap=20, max_edge_gap=20)
                    interpol_smooth2 = tracking.savgol_smoothing(interpol2)

                    if not (suspicious_to_clean_dir / f'{trial.name}.png').exists(): 
                        raw_tracking.plot_preprocess(raw_trajs, interpol_smooth2, outliers_masks, scores, save_as=suspicious_to_clean_dir / f'{trial.name}.png')
                        
                        data = {bp: traj.set_index("t") for bp, traj in interpol_smooth2.items()}
                        df = pd.concat({raw_tracking.scorer: pd.concat(data, axis=1)}, axis=1, names=["scorer", "bodyparts", "coords"])
                        df.to_csv(suspicious_to_clean_dir / f"{trial.name}.csv")

                        vid = Video(trial.clip_path)
                        vid.annotate_video(output_path=suspicious_to_clean_dir / f"{trial.name}.mp4", bodyparts=BODYPARTS_TO_USE,
                                csv_path=suspicious_to_clean_dir / f"{trial.name}.csv", skeleton_path=Path("./skeleton.yaml"))

                    for bp in BODYPARTS_TO_USE: 
                        if trial.trajs_success[bp].state == "need_validation": 
                            tracking.update_status(bp, "validation", success=True, reason="man acc + 2 interpol", state="interpolate", new_coords=interpol_smooth[bp])
                    tracking.update_tracking_outcome("validation", dict(success=True, reason="man acc + 2 interpol"))

                # final saving
                tracking.save_csv(trial.clean_pred_path)

            trial.update(trajs_success = tracking.status, 
                         tracking_success=tracking.outcome)
            trial.save_yaml()

        #  backup, then save
        self.trialgroup.save_backup(dir_to_copy=self.paths.trials_metadata, output_dir=self.paths.data_root / "trials_metadata_backup", 
                                    step="validation")
        self.trialgroup.save(self.paths.trials_metadata)


    @process_time 
    def compute_metrics(self): 
        self.trialgroup.load_trials()
        print(f"""
        ============== Compute Metrics ===============
        Project name:           {self.name}
        Group:                  {self.trialgroup.group_name}
        Joblib files loaded:    {len(self.trialgroup.keep_joblib)}/{len(self.trialgroup.filenames)} 
        Number of valid trials: {sum([trial.is_valid() for trial in self.trialgroup.trials])}/{len(self.trialgroup.trials)}
        ==============================================\n""")

        analysis_dir = self.paths.analysis(self.trialgroup.keep_val)
        output_dir = u.make_dir(analysis_dir / "trials_df")

        dfs = [
            # "trial_success",
            # "tracking_success",
            # "bodypart_success",
            # "behavior",
            # "kinematics",
            "scalar",
        ]

        for df in dfs: 
            (output_dir / f"{df}.csv").unlink(missing_ok=True)  # remove old one to replace (if exists)
            self.trialgroup.build_df(output_dir, df)


