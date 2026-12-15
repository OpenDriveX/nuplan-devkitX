import argparse
import os
import time
from typing import Optional, Sequence

from nuplan.database.nuplan_db.db_cli_queries import (
    get_db_description,
    get_db_duration_in_us,
    get_db_log_duration,
    get_db_log_vehicles,
    get_db_scenario_info,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import download_file_if_necessary

NUPLAN_DATA_ROOT = os.getenv('NUPLAN_DATA_ROOT', "/data/sets/nuplan")
NUPLAN_DB_VERSION = f'{NUPLAN_DATA_ROOT}/nuplan-v1.1/splits/mini/2021.07.16.20.45.29_veh-35_01095_01486.db'


def _ensure_file_downloaded(data_root: str, potentially_remote_path: str) -> str:
    """
    Attempts to download the DB file from a remote URL if it does not exist locally.
    If the download fails, an error will be raised.
    :param data_root: The location to download the file, if necessary.
    :param potentially_remote_path: The path to the file.
    :return: The resulting local file path.
    """
    output_file_path: str = download_file_if_necessary(data_root, potentially_remote_path)

    if not os.path.exists(output_file_path):
        raise ValueError(f"{potentially_remote_path} could not be downloaded.")

    return output_file_path


def info(
    db_version: str = NUPLAN_DB_VERSION,
    data_root: str = NUPLAN_DATA_ROOT,
) -> None:
    """
    Print out detailed information about the selected database.
    """
    db_version = _ensure_file_downloaded(data_root, db_version)
    db_description = get_db_description(db_version)

    for table_name, table_description in db_description.tables.items():
        print(f"Table {table_name}: {table_description.row_count} rows")

        for column_name, column_description in table_description.columns.items():
            print(
                "".join(
                    [
                        f"\tcolumn {column_name}: {column_description.data_type} ",
                        "NULL " if column_description.nullable else "NOT NULL ",
                        "PRIMARY KEY " if column_description.is_primary_key else "",
                    ]
                )
            )

        print()


def duration(
    db_version: str = NUPLAN_DB_VERSION,
    data_root: str = NUPLAN_DATA_ROOT,
) -> None:
    """
    Print out the duration of the selected db.
    """
    db_version = _ensure_file_downloaded(data_root, db_version)
    db_duration_us = get_db_duration_in_us(db_version)
    db_duration_s = float(db_duration_us) / 1e6
    db_duration_str = time.strftime("%H:%M:%S", time.gmtime(db_duration_s))
    print(f"DB duration is {db_duration_str} [HH:MM:SS]")


def log_duration(
    db_version: str = NUPLAN_DB_VERSION,
    data_root: str = NUPLAN_DATA_ROOT,
) -> None:
    """
    Print out the duration of every log in the selected db.
    """
    db_version = _ensure_file_downloaded(data_root, db_version)
    num_logs = 0
    for log_file_name, log_file_duration_us in get_db_log_duration(db_version):
        log_file_duration_s = float(log_file_duration_us) / 1e6
        log_file_duration_str = time.strftime("%H:%M:%S", time.gmtime(log_file_duration_s))
        print(f"The duration of log {log_file_name} is {log_file_duration_str} [HH:MM:SS]")
        num_logs += 1

    print(f"There are {num_logs} total logs.")


def log_vehicle(
    db_version: str = NUPLAN_DB_VERSION,
    data_root: str = NUPLAN_DATA_ROOT,
) -> None:
    """
    Print out vehicle information from every log in the selected database.
    """
    db_version = _ensure_file_downloaded(data_root, db_version)
    for log_file, vehicle_name in get_db_log_vehicles(db_version):
        print(f"For the log {log_file}, vehicle {vehicle_name} was used.")


def scenarios(
    db_version: str = NUPLAN_DB_VERSION,
    data_root: str = NUPLAN_DATA_ROOT,
) -> None:
    """
    Print out the available scenarios in the selected db.
    """
    db_version = _ensure_file_downloaded(data_root, db_version)
    total_count = 0
    for tag, num_scenarios in get_db_scenario_info(db_version):
        print(f"{tag}: {num_scenarios} scenarios.")
        total_count += num_scenarios

    print(f"TOTAL: {total_count} scenarios.")


def register_subcommands(subparsers: argparse._SubParsersAction) -> None:
    """Register database subcommands on an argparse subparsers action."""
    commands = [
        ("info", info, "Print out detailed information about the selected database."),
        ("duration", duration, "Print out the duration of the selected db."),
        ("log-duration", log_duration, "Print out the duration of every log in the selected db."),
        ("log-vehicle", log_vehicle, "Print out vehicle information from every log in the selected database."),
        ("scenarios", scenarios, "Print out the available scenarios in the selected db."),
    ]
    for cmd_name, handler, help_text in commands:
        sub = subparsers.add_parser(cmd_name, help=help_text)
        sub.add_argument("db_version", nargs="?", default=NUPLAN_DB_VERSION, help="The database version.")
        sub.add_argument("--data-root", default=NUPLAN_DATA_ROOT, help="The root location of the database")
        sub.set_defaults(_handler=handler)


def cli(argv: Optional[Sequence[str]] = None) -> int:
    """Run the database CLI via stdlib argparse."""
    parser = argparse.ArgumentParser(prog="nuplan_cli db", description="nuPlan database inspection commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_subcommands(subparsers)
    args = parser.parse_args(list(argv) if argv is not None else None)
    args._handler(db_version=args.db_version, data_root=args.data_root)
    return 0


if __name__ == '__main__':
    raise SystemExit(cli())
