from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2



class Controller:
    def __init__(self, model, view):

        self.model: Model = model
        self.view: View = view
        self.i = 0

        view.set_callbacks(
            self.previous,
            self.up,
            self.down,
            self.reject
        )

        self.update()

    def update(self):

        if self.i >= len(self.model):
            self.view.destroy()
            return

        video_path = self.model.get_video_path(self.i)
        image_path = self.model.get_png_path(self.i)
        self.view.show_video(video_path, self.i, len(self.model))
        self.view.show_image(image_path)
        self.view.update_progress(self.i, len(self.model))

    def up(self):
        self.model.validation[self.model.get_trial_name(self.i)] = "interpolate"
        self.i += 1
        self.update()

    def down(self):
        self.model.validation[self.model.get_trial_name(self.i)] = "raw"
        self.i += 1
        self.update()

    def reject(self):
        self.model.validation[self.model.get_trial_name(self.i)] = "rejected"
        self.i += 1
        self.update()

    def previous(self):
        if self.i > 0:
            self.i -= 1
            self.update()



class View(tk.Tk):
    def __init__(self):
        super().__init__()
        self.stop_requested = False
        self.title("Clip validator")

        # layout
        self.info = ttk.Label(self, text="")
        self.info.pack(pady=5)

        self.progress = ttk.Progressbar(
            self,
            orient="horizontal",
            length=400,
            mode="determinate"
        )
        self.progress.pack(pady=5)

        # diplay frame (up)
        self.display_frame = ttk.Frame(self)
        self.display_frame.pack(fill="both", expand=True)

        self.display_frame.columnconfigure(0, weight=1)
        self.display_frame.columnconfigure(1, weight=1)
        self.display_frame.rowconfigure(0, weight=1)

        self.video_label = ttk.Label(self.display_frame)
        self.video_label.grid(row=0, column=0, padx=5, sticky="nsew")

        self.image_label = ttk.Label(self.display_frame)
        self.image_label.grid(row=0, column=1, padx=5, sticky="nsew")

        # button frame (down)
        self.buttons_frame = ttk.Frame(self)
        self.buttons_frame.pack(pady=10)

        self.btn_prev = ttk.Button(self.buttons_frame, text="Previous")
        self.btn_up = ttk.Button(self.buttons_frame, text="Interpol again")
        self.btn_down = ttk.Button(self.buttons_frame, text="Keep like this")
        self.btn_reject = ttk.Button(self.buttons_frame, text="Reject")
        self.btn_stop = tk.Button(self.buttons_frame, text="Stop and save", command=self.stop, bg="red")

        self.btn_prev.grid(row=0, column=0, padx=5)
        self.btn_up.grid(row=0, column=1, padx=5)
        self.btn_down.grid(row=0, column=2, padx=5)
        self.btn_reject.grid(row=0, column=3, padx=5)
        self.btn_stop.grid(row=0, column=4, padx=5)

        self.video_image = None
        self.image = None

    def set_callbacks(self, prev, up, down, reject):
        self.btn_prev.config(command=prev)
        self.btn_up.config(command=up)
        self.btn_down.config(command=down)
        self.btn_reject.config(command=reject)


    def show_video(self, path, index, total):
        name = path.stem
        
        # Stop previous loop
        if hasattr(self, "after_id"):
            try:
                self.video_label.after_cancel(self.after_id)
            except Exception:
                pass

        # Release previous video
        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()

        self.cap = cv2.VideoCapture(str(path))

        #  unique token to invalidate old loops
        self._video_token = object()
        token = self._video_token

        def update_frame():
            #  Stop if this is an old loop
            if token is not self._video_token:
                return

            ret, frame = self.cap.read()

            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                self.video_image = ImageTk.PhotoImage(img)
                self.video_label.config(image=self.video_image)

                self.after_id = self.video_label.after(30, update_frame)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.after_id = self.video_label.after(30, update_frame)

        update_frame()

        # update_frame()
        self.info.config(text=f"{name}\n{index+1}/{total}")

    def show_image(self, path): 
        
        img = Image.open(path)
        img = img.resize((700, 500))
        self.image = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.image)




    def update_progress(self, index, total):

        self.progress["maximum"] = total
        self.progress["value"] = index + 1


    def stop(self) : 
        self.stop_requested = True
        self.quit()
        self.destroy()
        return


    # -------------- key binds shortcuts -----------------

    def bind_keys(self, controller):

        self.bind("<Right>", lambda e: controller.reject())
        self.bind("<Down>", lambda e: controller.down())
        self.bind("<Up>", lambda e: controller.up())
        self.bind("<Left>", lambda e: controller.previous())
            


class Model:
    def __init__(self, trajfig_dir: Path):
        self.video_paths = sorted(trajfig_dir.rglob("*.mp4"))

        # vp = sorted(trajfig_dir.rglob("*.mp4"))

        # trial_to_pred = ['Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_72', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_65', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_62', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_69', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_71', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_78', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_37', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_86', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_89', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_79', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_49', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_57', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_50', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_56', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_67', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_01', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_05', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s2_clip_29', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_01', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_00', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_04', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_02', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_42', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_01', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241029_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_03', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s2_clip_34', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20240905_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_37', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241025_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20241107_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_02', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_35', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_03', 'Rat226_Left_20241212_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_02', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20240830_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241127_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241128_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_34', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240903_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_07', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20241105_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_16', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_28', 'Rat226_Left_20241115_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_31', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_33', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_32', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20241120_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_15', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20241204_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241125_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_05', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_11', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_12', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_08', 'Rat226_Left_20240902_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_18', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_29', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_05', 'Rat226_Left_20241129_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20240906_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#2_s1_clip_00', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_17', 'Rat226_Left_20241119_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_16', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20241206_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_24', 'Rat226_Left_20241122_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_FULL_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_20', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_61', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_76', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_48', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_28', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_26', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_44', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_06', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_27', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_04', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_51', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_22', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_41', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_88', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_09', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_25', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_63', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_21', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_55', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_85', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_13', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_46', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_19', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_31', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_14', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_68', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_70', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_39', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_45', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_10', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_59', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_36', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_23', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_90', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_30', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_43', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_73', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_38', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_03', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_42', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_40', 'Rat226_Left_20240828_Chrimson_NoGo_S1_Cuedriven_opto_Cue_30%_Stop_4p_15Hz_LeftCam_#1_s1_clip_75']

        # print(len(trial_to_pred))
        # self.video_paths = []
        # for video in vp :
        #     if Path(video).stem in trial_to_pred : 
        #         self.video_paths.append(video)
        # print(f'{len(self.video_paths)} / {len(vp)}')

        self.validation = {}

    def get_video_path(self, i) -> Path:
        return self.video_paths[i]

    def get_png_path(self, i) -> Path: 
        vid_path = self.get_video_path(i)
        return vid_path.with_suffix(".png")

    def get_trial_name(self, i) -> str: 
        path = self.get_video_path(i)
        return path.stem

    def __len__(self):
        return len(self.video_paths)





def load_clip_validator(dir) : 
    """
    Simple app that display video and image. In the directory, the videos and images must have the same name.
    The filenames should be the name of the trial. For exemple : `trial01.mp4` and `trial01.png` must refer to the same trial
    """

    model = Model(dir) 
    view = View()
    controller = Controller(model, view)
    view.bind_keys(controller)
    view.mainloop()

    if view.stop_requested : 
        return

    return model.validation





if __name__ == "__main__" : 
    
    print("No main")