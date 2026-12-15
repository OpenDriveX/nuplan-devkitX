import cProfile
import html
import io
import logging
import pathlib
import pstats
from typing import Optional

from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.training.modeling import torch_trainer as pl

try:
    from scalene import scalene_profiler as _scalene_profiler  # type: ignore[import-untyped]
except ImportError:
    _scalene_profiler = None

logger = logging.getLogger(__name__)


class ProfileCallback(pl.Callback):
    """Profiling callback backed by Scalene (with cProfile HTML fallback when not launched under scalene CLI)."""

    def __init__(self, output_dir: pathlib.Path, interval: float = 0.01):
        """
        Initialize callback.
        :param output_dir: directory where output should be stored. Note, "profiling" sub-dir will be added
        :param interval: sampling interval hint for profiler
        """
        self._output_dir = output_dir / "profiling"
        if not is_s3_path(self._output_dir):
            self._output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Profiler will report into folder: {str(self._output_dir)}")

        self._interval = interval
        self._profiler: Optional[cProfile.Profile] = None
        self._using_scalene = False
        self._profiler_running = False

    def on_init_start(self, trainer: pl.Trainer) -> None:
        """Called during training initialization."""
        self.start_profiler("on_init_start")

    def on_init_end(self, trainer: pl.Trainer) -> None:
        """Called at the end of the training initialization."""
        self.save_profiler("on_init_end")

    def on_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Called at each epoch start."""
        self.start_profiler("on_epoch_start")

    def on_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Called at each epoch end."""
        self.save_profiler("epoch_" + str(trainer.current_epoch) + "-on_epoch_end")

    def start_profiler(self, when: str) -> None:
        """Start the profiler."""
        assert not self._profiler_running, "Profiler can not be started twice!"
        logger.info(f"STARTING profiler: {when}")
        self._profiler_running = True
        self._using_scalene = False
        if (
            _scalene_profiler is not None
            and hasattr(_scalene_profiler, "start")
            and getattr(getattr(_scalene_profiler, "Scalene", None), "_Scalene__initialized", False)
        ):
            try:
                _scalene_profiler.start()
                self._using_scalene = True
            except BaseException:
                self._using_scalene = False
        self._profiler = cProfile.Profile()
        self._profiler.enable()

    def stop_profiler(self) -> None:
        """Stop the profiler."""
        assert self._profiler_running, "Profiler has to be running!!"
        if self._profiler is not None:
            self._profiler.disable()
        if self._using_scalene and _scalene_profiler is not None and hasattr(_scalene_profiler, "stop"):
            try:
                _scalene_profiler.stop()
            except Exception:
                pass
        self._profiler_running = False

    def save_profiler(self, file_name: str) -> None:
        """Save profiling output to an HTML report."""
        self.stop_profiler()

        buf = io.StringIO()
        if self._profiler is not None:
            stats = pstats.Stats(self._profiler, stream=buf).sort_stats("cumtime")
            stats.print_stats(60)
        body = html.escape(buf.getvalue())
        profiler_out_html = f"<!doctype html><html><body><pre>{body}</pre></body></html>"

        html_save_path = self._output_dir / file_name
        path = str(html_save_path.with_suffix(".html"))
        logger.info(f"Saving profiler output to: {path}")

        with open(path, "w+", encoding="utf-8") as fp:
            fp.write(profiler_out_html)
