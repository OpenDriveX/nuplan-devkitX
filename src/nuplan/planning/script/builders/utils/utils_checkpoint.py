import pathlib
from datetime import datetime
from typing import Optional


def find_last_checkpoint_in_dir(group_dir: pathlib.Path, experiment_uid: pathlib.Path) -> Optional[pathlib.Path]:
    """
    Extract last checkpoint from a experiment
    :param group_dir: defined by ${group}/${experiment_name}/${job_name} from hydra
    :param experiment_uid: date time which will be used as ${group}/${experiment_name}/${job_name}/${experiment_uid}
    return checkpoint dir if existent, otherwise None
    """
    last_checkpoint_dir = group_dir / experiment_uid / 'checkpoints'

    if not last_checkpoint_dir.exists():
        return None

    def _ckpt_sort_key(p: pathlib.Path) -> tuple[bool, bool, int, str]:
        stem = p.stem
        has_dash = "-" in stem
        step_num = -1
        if has_dash:
            for part in stem.split("-")[1:]:
                if part.startswith("step="):
                    tok = part[len("step=") :]
                    if tok.isascii() and tok.isdigit():
                        step_num = int(tok)
                        break
        # Prefer .safetensors over legacy formats, plain epoch=K over epoch=K-step=N,
        # and among multiple -step=N checkpoints for the same epoch pick the highest step.
        return (p.suffix != ".safetensors", has_dash, -step_num, p.name)

    checkpoints = sorted(last_checkpoint_dir.iterdir(), key=_ckpt_sort_key)
    epoch_candidates: dict[int, pathlib.Path] = {}
    for path in checkpoints:
        if not path.is_file() or path.name.endswith(".state.pt"):
            continue
        if path.suffix not in (".safetensors", ".ckpt", ".pt"):
            continue
        if not path.stem.startswith("epoch="):
            continue
        epoch_token = path.stem[len("epoch=") :].split("-", 1)[0]
        if not (epoch_token.isascii() and epoch_token.isdigit()):
            continue
        epoch_num = int(epoch_token)
        prev = epoch_candidates.get(epoch_num)
        # Prefer .safetensors when both formats exist for the same epoch
        if prev is None or (path.suffix == ".safetensors" and prev.suffix != ".safetensors"):
            epoch_candidates[epoch_num] = path
    if not epoch_candidates:
        return None
    last_epoch = max(epoch_candidates)
    return epoch_candidates[last_epoch]


def extract_last_checkpoint_from_experiment(output_dir: pathlib.Path, date_format: str) -> Optional[pathlib.Path]:
    """
    Extract last checkpoint from latest experiment
    :param output_dir: of the current experiment, we assume that parent folder has previous experiments of the same type
    :param date_format: format time used for folders
    :return path to latest checkpoint, return None in case no checkpoint was found
    """
    date_times = [datetime.strptime(dir.name, date_format) for dir in output_dir.parent.iterdir() if dir != output_dir]
    date_times.sort(reverse=True)

    for date_time in date_times:
        checkpoint = find_last_checkpoint_in_dir(output_dir.parent, pathlib.Path(date_time.strftime(date_format)))
        if checkpoint:
            return checkpoint
    return None
