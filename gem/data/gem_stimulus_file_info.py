# -*- coding: utf-8 -*-
"""

"@Author  :   Siddharth Mittal",
"@Version :   1.0",
"@Contact :   siddharth.mittal@meduniwien.ac.at",
"@License :   (C)Copyright 2024, Medical University of Vienna",
"@Desc    :   None",
        
"""

import os


class StimulusFileInfo:
    def __init__(self, stimulus_dir : str, stimulus_filename : str, stimulus_task : str) -> None:
        self.stimulus_dir = stimulus_dir
        self.stimulus_filename = stimulus_filename
        self.stimulus_task = stimulus_task

    @property
    def filepath(self) -> str:
        return os.path.join(self.stimulus_dir, self.stimulus_filename)

    @property
    def label(self) -> str:
        """The task; for a stimulus of one run only also its subject, session and run."""
        if self.stimulus_filename.startswith("sub-"):
            return self.stimulus_filename.split(".")[0].replace("_apertures", "")
        return self.stimulus_task
