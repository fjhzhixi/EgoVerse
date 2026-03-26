"""
Minimal EgoVerse episode query script.

This script intentionally avoids importing the training/data-loading stack.
It only depends on:
- Python stdlib
- boto3
- sqlalchemy
- psycopg[binary]

Supported tasks:
1. List all downloadable episodes
2. List downloadable episodes that match exact-match SQL filters
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3
from sqlalchemy import URL, MetaData, Table, and_, create_engine, inspect, select


DEFAULT_COLUMNS = [
    "episode_hash",
    "lab",
    "task",
    "embodiment",
    "robot_name",
    "scene",
    "num_frames",
    "is_eval",
    "zarr_processed_path",
]


def count_by_field(rows: list[dict], field: str) -> list[dict]:
    counts: dict[str, int] = {}
    for row in rows:
        value = format_value(row.get(field))
        counts[value] = counts.get(value, 0) + 1

    grouped = [
        {field: value, "count": count}
        for value, count in counts.items()
    ]
    grouped.sort(key=lambda item: (-item["count"], item[field]))
    return grouped


def load_env_file(path: str) -> None:
    env_path = Path(path).expanduser()
    if not env_path.exists():
        raise FileNotFoundError(
            f"Env file {env_path} does not exist. Run ./egomimic/utils/aws/setup_secret.sh first."
        )

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def create_db_engine(profile: str | None = None):
    secrets_arn = os.environ.get("SECRETS_ARN")
    if not secrets_arn:
        raise RuntimeError(
            "SECRETS_ARN is not set. Ensure your env file contains it."
        )

    session = (
        boto3.session.Session(profile_name=profile)
        if profile
        else boto3.session.Session()
    )
    secrets = session.client("secretsmanager")
    secret_string = secrets.get_secret_value(SecretId=secrets_arn)["SecretString"]
    cfg = json.loads(secret_string)

    engine = create_engine(
        URL.create(
            "postgresql+psycopg",
            username=cfg.get("username", cfg.get("user", cfg.get("USER"))),
            password=cfg.get("password", cfg.get("PASSWORD")),
            host=cfg.get("host", cfg.get("HOST")),
            port=cfg.get("port", 5432),
            database=cfg.get("dbname", cfg.get("DBNAME", "appdb")),
            query={"sslmode": "require"},
        ),
        pool_pre_ping=True,
    )

    inspector = inspect(engine)
    tables = inspector.get_table_names(schema="app")
    if "episodes" not in tables:
        raise RuntimeError("Could not find app.episodes in the configured database.")

    return engine


def get_episode_table(engine):
    metadata = MetaData()
    return Table("episodes", metadata, autoload_with=engine, schema="app")


def build_conditions(episodes, filters: dict, downloadable_only: bool) -> list:
    conditions = []
    if downloadable_only:
        conditions.extend(
            [
                episodes.c.is_deleted.is_(False),
                episodes.c.zarr_processed_path.is_not(None),
                episodes.c.zarr_processed_path != "",
            ]
        )

    for key, value in filters.items():
        conditions.append(getattr(episodes.c, key) == value)

    return conditions


def query_episodes(
    *,
    profile: str | None,
    filters: dict,
    columns: list[str],
    limit: int | None,
    downloadable_only: bool,
) -> list[dict]:
    engine = create_db_engine(profile=profile)
    episodes = get_episode_table(engine)

    available_columns = {column.name for column in episodes.columns}
    unknown_filters = sorted(set(filters) - available_columns)
    if unknown_filters:
        raise ValueError(f"Unknown filter columns: {unknown_filters}")

    unknown_columns = sorted(set(columns) - available_columns)
    if unknown_columns:
        raise ValueError(f"Unknown output columns: {unknown_columns}")

    selected_columns = [getattr(episodes.c, name) for name in columns]
    stmt = select(*selected_columns)

    conditions = build_conditions(episodes, filters, downloadable_only)
    if conditions:
        stmt = stmt.where(and_(*conditions))

    stmt = stmt.order_by(episodes.c.episode_hash)
    if limit is not None:
        stmt = stmt.limit(limit)

    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()

    return [dict(row) for row in rows]


def format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def print_table(rows: list[dict], columns: list[str]) -> None:
    if not rows:
        print("No episodes matched the query.")
        return

    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(format_value(row.get(column))))

    header = " | ".join(column.ljust(widths[column]) for column in columns)
    divider = "-+-".join("-" * widths[column] for column in columns)
    print(header)
    print(divider)
    for row in rows:
        print(
            " | ".join(
                format_value(row.get(column)).ljust(widths[column])
                for column in columns
            )
        )


def parse_args() -> argparse.Namespace:
    examples = """
Usage:
1. Verify the AWS profile works:
   aws sts get-caller-identity --profile egoverse

2. Generate the env file in the current directory:
   bash setup_secret.sh --profile egoverse

3. List all downloadable episodes:
   python dataset_seq.py --profile egoverse --env-file ./.egoverse_env

4. List only episodes that match filters:
   python dataset_seq.py --profile egoverse --env-file ./.egoverse_env --filters '<JSON>'

Common filter forms:
  Single episode:
    --filters '{"episode_hash":"2025-12-26-18-07-46-296000"}'

  By embodiment:
    --filters '{"embodiment":"eva"}'

  By embodiment + task:
    --filters '{"embodiment":"aria","task":"fold_clothes"}'

  By lab + embodiment:
    --filters '{"lab":"mecka","embodiment":"aria"}'

  By evaluation tag:
    --filters '{"is_eval":true,"embodiment":"eva"}'

5. Group matched episodes by a field:
   python dataset_seq.py --profile egoverse --env-file ./.egoverse_env --filters '{"embodiment":"aria"}' --group-by task
"""
    parser = argparse.ArgumentParser(
        description="List downloadable EgoVerse episodes with minimal dependencies.",
        epilog=examples,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default="~/.egoverse_env",
        help="Path to the env file that stores DB and R2 credentials.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="AWS profile used for Secrets Manager access when resolving SECRETS_ARN.",
    )
    parser.add_argument(
        "--filters",
        type=str,
        default="{}",
        help='JSON object used as exact-match SQL filters, e.g. \'{"embodiment":"aria"}\'.',
    )
    parser.add_argument(
        "--columns",
        type=str,
        default=",".join(DEFAULT_COLUMNS),
        help="Comma-separated output columns.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on returned rows.",
    )
    parser.add_argument(
        "--include-undownloadable",
        action="store_true",
        help="Include deleted rows or rows without zarr_processed_path.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format.",
    )
    parser.add_argument(
        "--group-by",
        type=str,
        default=None,
        help="Optional field name to aggregate by and return category counts.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Recommended usage:
    1. aws sts get-caller-identity --profile egoverse
    2. bash setup_secret.sh --profile egoverse
    3. python dataset_seq.py --profile egoverse --env-file ./.egoverse_env
    4. python dataset_seq.py --profile egoverse --env-file ./.egoverse_env --filters '<JSON>'
    5. python dataset_seq.py --profile egoverse --env-file ./.egoverse_env --group-by task

    Example filters:
    - {"episode_hash":"2025-12-26-18-07-46-296000"}
    - {"embodiment":"eva"}
    - {"embodiment":"aria","task":"fold_clothes"}
    - {"lab":"mecka","embodiment":"aria"}
    - {"is_eval":true,"embodiment":"eva"}
    """
    args = parse_args()
    filters = json.loads(args.filters)
    if not isinstance(filters, dict):
        raise ValueError("--filters must be a JSON object.")

    columns = [column.strip() for column in args.columns.split(",") if column.strip()]
    if not columns:
        raise ValueError("--columns must contain at least one column.")
    if args.group_by:
        group_field = args.group_by.strip()
        if not group_field:
            raise ValueError("--group-by must not be empty.")
        if group_field not in columns:
            columns.append(group_field)

    load_env_file(args.env_file)
    rows = query_episodes(
        profile=args.profile,
        filters=filters,
        columns=columns,
        limit=args.limit,
        downloadable_only=not args.include_undownloadable,
    )

    if args.group_by:
        grouped_rows = count_by_field(rows, args.group_by)
        if args.format == "json":
            print(json.dumps(grouped_rows, indent=2, default=str))
        else:
            print_table(grouped_rows, [args.group_by, "count"])
            print(f"\nMatched {len(rows)} episode(s) across {len(grouped_rows)} group(s).")
        return

    if args.format == "json":
        print(json.dumps(rows, indent=2, default=str))
    else:
        print_table(rows, columns)
        print(f"\nMatched {len(rows)} episode(s).")


if __name__ == "__main__":
    main()
