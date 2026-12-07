# src/Base/Trial.py


from pathlib import Path
import yaml, os, numpy as np
import pandas as pd
from datetime import date, datetime
from typing import get_type_hints

from src.Base.Outcome import Outcome
from src.Base.Trajectory import BodypartStatus

try:
    from yaml import CSafeDumper as SafeDumper
except ImportError:
    from yaml import SafeDumper

class Trial:
    FIELDS: tuple = ()          # everything — goes into joblib as-is
    YAML_FIELDS: tuple = ()     # subset that gets written to the per-trial yaml
    STAGES: tuple = ()

    clip_path: Path
    yaml_path: Path
    trial_outcomes: dict[str, Outcome]

    def __init__(self, clip_path: str, yaml_path: str = None):
        self.clip_path: Path = clip_path
        self.yaml_path: Path = Path(yaml_path) if yaml_path else Path(clip_path).with_suffix(".yaml")

        self.trial_outcomes: dict[str, Outcome] = {
                    name: Outcome(stage=name, order=i) 
                    for i, name in enumerate(self.STAGES)
                }
        
    # methods to save or updates Trial attributs
        
    def update(self, **kwargs):
        for key, value in kwargs.items():
            if key not in self.FIELDS:
                raise AttributeError(f"'{key}' is not a declared field of {type(self).__name__}")
            setattr(self, key, value)
        return self

    def to_dict(self) -> dict:
        """Native objects, untouched — used for joblib (object identity preserved)."""
        return {f: getattr(self, f, None) for f in self.FIELDS}

    @classmethod
    def from_dict(cls, data: dict) -> "Trial":
        instance = cls(clip_path=data["clip_path"])
        types = get_type_hints(instance.__class__)


        for f in cls.YAML_FIELDS:

            if f in data:
                value = data[f]
                field_type = types.get(f)

                if value is not None:

                    if f=="trial_outcomes" or f=="tracking_success": 
                        value = {
                                name: Outcome(stage=name, order=out["order"], success=out["success"], reason=out["reason"]) 
                                for name, out in value.items()
                            }

                    elif f=="trajs_success" and value != {} : 
                        value = {bp : BodypartStatus.from_dict(stat) for bp, stat in value.items()}

                    elif field_type is Path or "path" in f:
                        value = Path(value)

                    elif field_type is datetime or "date" in f:
                        value = datetime.fromisoformat(value)

                setattr(instance, f, value)
        return instance

    @classmethod
    def load_yaml(self, path=None) -> "Trial":
        path = path or self.yaml_path
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return self.from_dict(data)


    @staticmethod
    def _serialize_value(value):
        """Convert one value into something yaml.safe_dump can handle."""
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: Trial._serialize_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Trial._serialize_value(v) for v in value]
        if hasattr(value, "to_dict"):
            return  {k: Trial._serialize_value(v) for k, v in value.to_dict().items()}
        if isinstance(value, np.generic):  # Convert NumPy scalar types to native Python types
            return value.item()
        return value

    def to_yaml_dict(self) -> dict:
        fields = self.YAML_FIELDS or self.FIELDS
        return {f: self._serialize_value(getattr(self, f, None)) for f in fields}

    def save_yaml(self, path=None):
        path = Path(path or self.yaml_path)

        # 1. everything that can fail happens BEFORE any file is touched
        data = self.to_yaml_dict()
        if not data:
            raise ValueError(f"Trial '{self.name}': refusing to save empty YAML")
        text = yaml.dump(data, Dumper=SafeDumper, sort_keys=False)
        if not text.strip():
            raise ValueError(f"Trial '{self.name}': YAML text is empty")

        # 2. write to a temp file, then swap it in
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "w") as f:
                f.write(text)
            # the file is closed here, so the size on disk is real
            if tmp.stat().st_size == 0:
                raise IOError(f"Refusing to write empty file: {path}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)   

    # methods related to success of trials

    def set_success(self, stage: str, success: bool, reason: str):
        outcome = self.trial_outcomes.get(stage)
        if outcome is None:
            raise ValueError(f"Unknown stage '{stage}' — declared: {self.STAGES}")
        outcome.success = success
        outcome.reason = reason

    def is_valid(self, upto: str = None) -> bool:
        limit = self.trial_outcomes[upto].order if upto else float("inf")
        return all(o.success for o in self.trial_outcomes.values() if o.order <= limit)

    def failure(self) -> str:
        for outcome in sorted(self.trial_outcomes.values()):
            if not outcome.success:
                return outcome.reason
        return "successful"


    def dlc_predict(self, model_path: Path, 
                    output_csv_path : Path = None) -> pd.DataFrame:
        import tempfile
        import deeplabcut
        from deeplabcut.pose_estimation_pytorch import set_load_weights_only

        set_load_weights_only(False)

        with tempfile.TemporaryDirectory() as dlc_dest:
            # print(dlc_dest)
            deeplabcut.analyze_videos(
                f'{model_path}/config.yaml',
                [str(self.clip_path)],
                save_as_csv=False,
                # gputouse=0,
                destfolder=dlc_dest
            )

            h5_file = next(Path(dlc_dest).glob("*.h5"), None)
            df = pd.read_hdf(h5_file)

        df.index.name="frame_num"

        if output_csv_path : 
            df.to_csv(output_csv_path)

        return df



if __name__ == "__main__": 

    trial1 = Trial(clip_path=Path("/home/poemiti/IMN_Kinematics/data/BetaMouv/Rat_#531LeftHanded_20240526_ContiMT300_RightHemiCHR_L1-60_L2-40_C001H001S0003_clip_00.mp4"),)

    print(trial1)
    trial1.save_trial()
    