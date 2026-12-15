"""CSV logger that can continue an existing run folder (for resuming), instead of wiping it.

Lightning's CSVLogger deletes metrics.csv when it writes into a folder that already has one.
ResumableCSVLogger keeps the earlier rows and appends: on a fresh run folder it behaves exactly
like CSVLogger. (From muzies, src/training/loggers.py.)
"""

import csv

from lightning.fabric.loggers.logger import rank_zero_experiment
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter


class AppendingExperimentWriter(ExperimentWriter):
    def _check_log_dir_exists(self):
        """Called once on creation. Keep an existing metrics.csv and continue with its columns."""
        if self._fs.isfile(self.metrics_file_path):
            with self._fs.open(self.metrics_file_path, "r", newline="") as file:
                # header row; new columns are added on save
                self.metrics_keys = next(csv.reader(file), [])


class ResumableCSVLogger(CSVLogger):
    @property
    @rank_zero_experiment
    def experiment(self):
        """Same as CSVLogger.experiment, but with the appending writer."""
        if self._experiment is None:
            self._fs.makedirs(self.root_dir, exist_ok=True)
            self._experiment = AppendingExperimentWriter(log_dir=self.log_dir)
        return self._experiment
