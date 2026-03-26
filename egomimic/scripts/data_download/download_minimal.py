"""
Minimal EgoVerse dataset downloader.

This script intentionally avoids importing the training/data-loading stack.
It only depends on:
- Python stdlib
- boto3
- sqlalchemy
- psycopg[binary]

Workflow:
1. Load credentials from ~/.egoverse_env
2. Query app.episodes with exact-match filters
3. Resolve zarr_processed_path + episode_hash
4. Download matching episode directories from R2/S3 into a local folder
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from sqlalchemy import URL, MetaData, Table, and_, create_engine, inspect, select


def _uses_r2_endpoint(endpoint_url: str | None) -> bool:
    return bool(endpoint_url and "r2.cloudflarestorage.com" in endpoint_url)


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
            "SECRETS_ARN is not set. Ensure ~/.egoverse_env contains it."
        )

    session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
    secrets = session.client("secretsmanager")
    secret_string = secrets.get_secret_value(SecretId=secrets_arn)["SecretString"]
    cfg = json.loads(secret_string)

    host = cfg.get("host", cfg.get("HOST"))
    dbname = cfg.get("dbname", cfg.get("DBNAME", "appdb"))
    user = cfg.get("username", cfg.get("user", cfg.get("USER")))
    password = cfg.get("password", cfg.get("PASSWORD"))
    port = cfg.get("port", 5432)

    engine = create_engine(
        URL.create(
            "postgresql+psycopg",
            username=user,
            password=password,
            host=host,
            port=port,
            database=dbname,
            query={"sslmode": "require"},
        ),
        pool_pre_ping=True,
    )

    # Fail early with a useful error if the expected schema is unavailable.
    inspector = inspect(engine)
    tables = inspector.get_table_names(schema="app")
    if "episodes" not in tables:
        raise RuntimeError("Could not find app.episodes in the configured database.")

    return engine


def get_s3_client():
    endpoint_url = (
        os.environ.get("R2_ENDPOINT_URL")
        or os.environ.get("S3_ENDPOINT_URL")
        or os.environ.get("AWS_ENDPOINT_URL_S3")
    )
    access_key_id = os.environ.get("R2_ACCESS_KEY_ID")
    secret_access_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    session_token = os.environ.get("R2_SESSION_TOKEN")
    if _uses_r2_endpoint(endpoint_url):
        session_token = None

    if not all([endpoint_url, access_key_id, secret_access_key]):
        raise RuntimeError(
            "Missing R2 credentials. Expected endpoint URL plus "
            "R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in ~/.egoverse_env."
        )

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        aws_session_token=session_token,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def resolve_episode_rows(
    filters: dict,
    limit: int | None = None,
    profile: str | None = None,
) -> list[tuple[str, str]]:
    engine = create_db_engine(profile=profile)
    metadata = MetaData()
    episodes = Table("episodes", metadata, autoload_with=engine, schema="app")

    unknown_filters = sorted(set(filters) - {column.name for column in episodes.columns})
    if unknown_filters:
        raise ValueError(f"Unknown filter columns: {unknown_filters}")

    conditions = [episodes.c.is_deleted.is_(False)]
    for key, value in filters.items():
        conditions.append(getattr(episodes.c, key) == value)

    stmt = (
        select(episodes.c.zarr_processed_path, episodes.c.episode_hash)
        .where(and_(*conditions))
        .where(episodes.c.zarr_processed_path.is_not(None))
        .where(episodes.c.zarr_processed_path != "")
        .order_by(episodes.c.episode_hash)
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    with engine.connect() as conn:
        rows = conn.execute(stmt).all()

    return [(row.zarr_processed_path, row.episode_hash) for row in rows]


def normalize_bucket_and_prefix(bucket_name: str, processed_path: str) -> tuple[str, str]:
    path = processed_path.strip()
    if path.startswith("s3://"):
        without_scheme = path[len("s3://") :]
        path_bucket, _, remainder = without_scheme.partition("/")
        if not path_bucket:
            raise ValueError(f"Invalid s3 path: {processed_path}")
        return path_bucket, remainder.strip("/")

    return bucket_name, path.strip("/")


def episode_already_present(local_dir: Path, episode_hash: str) -> bool:
    return (local_dir / episode_hash).is_dir()


def download_prefix(
    s3_client,
    *,
    bucket: str,
    key_prefix: str,
    destination: Path,
    max_concurrency: int,
) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    prefix = key_prefix.strip("/")
    if prefix:
        prefix += "/"

    transfer_cfg = TransferConfig(
        max_concurrency=max_concurrency,
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        use_threads=True,
    )

    downloaded_files = 0
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue

            relative_key = key[len(prefix) :] if prefix else key
            local_path = destination / relative_key
            local_path.parent.mkdir(parents=True, exist_ok=True)

            if local_path.exists() and local_path.stat().st_size == obj["Size"]:
                continue

            s3_client.download_file(
                bucket,
                key,
                str(local_path),
                Config=transfer_cfg,
            )
            downloaded_files += 1

    return downloaded_files


def parse_args() -> argparse.Namespace:
    examples = """
Usage:
1. Verify the AWS profile works:
   aws sts get-caller-identity --profile egoverse

2. Generate the env file in the current directory:
   bash setup_secret.sh --profile egoverse

3. Download data:
   python download_egoverse_mini.py --profile egoverse --env-file ./.egoverse_env --local-dir ./egoverse --filters '<JSON>'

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
"""
    parser = argparse.ArgumentParser(
        description="Download EgoVerse zarr data with minimal dependencies.",
        epilog=examples,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        required=True,
        help="Local root directory where episode folders will be downloaded.",
    )
    parser.add_argument(
        "--filters",
        type=str,
        required=True,
        help='JSON object used as exact-match SQL filters, e.g. \'{"embodiment":"aria"}\'.',
    )
    parser.add_argument(
        "--bucket-name",
        type=str,
        default="rldb",
        help="Default bucket name used when zarr_processed_path is not a full s3:// path.",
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
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on the number of matched episodes to download.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=16,
        help="Concurrent multipart/file download workers used by boto3.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Recommended usage:
    1. aws sts get-caller-identity --profile egoverse
    2. bash setup_secret.sh --profile egoverse
    3. python download_egoverse_mini.py --profile egoverse --env-file ./.egoverse_env --local-dir ./egoverse --filters '<JSON>'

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

    load_env_file(args.env_file)
    s3_client = get_s3_client()

    rows = resolve_episode_rows(
        filters,
        limit=args.max_episodes,
        profile=args.profile,
    )
    if not rows:
        print("No episodes matched the provided filters.")
        return

    args.local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Matched {len(rows)} episode(s). Downloading to {args.local_dir}...")
    total_downloaded_files = 0
    skipped_episodes = 0

    for processed_path, episode_hash in rows:
        destination = args.local_dir / episode_hash
        if episode_already_present(args.local_dir, episode_hash):
            skipped_episodes += 1
            print(f"Skipping existing episode: {episode_hash}")
            continue

        bucket, key_prefix = normalize_bucket_and_prefix(args.bucket_name, processed_path)
        downloaded_files = download_prefix(
            s3_client,
            bucket=bucket,
            key_prefix=key_prefix,
            destination=destination,
            max_concurrency=args.max_concurrency,
        )
        total_downloaded_files += downloaded_files
        print(
            f"Downloaded episode {episode_hash} from s3://{bucket}/{key_prefix} "
            f"({downloaded_files} file(s))."
        )

    print(
        "Done. "
        f"episodes={len(rows)}, skipped={skipped_episodes}, downloaded_files={total_downloaded_files}"
    )


if __name__ == "__main__":
    main()
