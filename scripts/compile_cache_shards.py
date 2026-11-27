#!/usr/bin/env python3
"""
Compile and sync evaluation caches across multiple machines.

This script automates the merging of perception/evaluation cache shards
scattered across different machines. It runs `rsync` over SSH to pull
directories from remote hosts to the local machine, skipping the local host.

Default paths synced:
  - /path/to/VideoWorldOOD/ClosedVideoWorldOODCache
  - /path/to/VideoWorldOODCache
  - /path/to/OpenWan22WorldOODCache

Usage:
    # Dry run to see commands
    python scripts/compile_cache_shards.py --hosts node1,node2,node3 --dry-run

    # Run actual sync (requires SSH key auth set up)
    python scripts/compile_cache_shards.py --hosts node1,node2,node3
"""

import argparse
import concurrent.futures
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import List, Set


def get_local_identifiers() -> Set[str]:
    """Retrieve hostname, FQDN, and local IP addresses to skip self-sync."""
    local_ids = {
        "localhost",
        "127.0.0.1",
        "::1",
        socket.gethostname().lower(),
    }
    try:
        local_ids.add(socket.getfqdn().lower())
    except Exception:
        pass
    try:
        # Resolve current hostname to IP
        local_ids.add(socket.gethostbyname(socket.gethostname()).lower())
    except Exception:
        pass
    try:
        # Get all IPs across network interfaces
        for info in socket.getaddrinfo(socket.gethostname(), None):
            local_ids.add(info[4][0].lower())
    except Exception:
        pass
    return local_ids


def run_rsync(
    host: str,
    user: str,
    cache_dir: str,
    port: int,
    ssh_key: str,
    password: str,
    dry_run: bool,
    update: bool,
    ignore_existing: bool,
) -> int:
    """Run a single rsync command to pull cache_dir from host."""
    # Ensure destination path exists
    dst_dir = Path(cache_dir)
    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["rsync", "-avz"]
    if dry_run:
        cmd.append("--dry-run")
    if update:
        cmd.append("--update")
    if ignore_existing:
        cmd.append("--ignore-existing")

    # Construct SSH options
    ssh_opts = []
    if port != 22:
        ssh_opts.append(f"-p {port}")
    if ssh_key:
        ssh_opts.append(f"-i {ssh_key}")
    
    # Disable strict host key checking to prevent blocking prompts on new hosts
    ssh_opts.append("-o StrictHostKeyChecking=accept-new")

    if ssh_opts:
        cmd += ["-e", f"ssh {' '.join(ssh_opts)}"]

    # Source must end with a slash so we sync contents, not the directory name itself
    src = f"{user}@{host}:{cache_dir}/"
    cmd += [src, dst_dir.as_posix() + "/"]

    # Environment for executing subprocess
    env = os.environ.copy()
    env_prefix = ""
    if password:
        cmd = ["sshpass", "-e"] + cmd
        env["SSHPASS"] = password
        env_prefix = f"SSHPASS={password} "

    print(f"[RUNNING] Syncing {cache_dir} from {host}...\nCommand: {env_prefix}{' '.join(cmd)}")
    
    if dry_run:
        return 0

    try:
        # Run rsync command and stream output to console
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            bufsize=1,
        )
        
        # Stream stdout/stderr in real-time
        if process.stdout:
            for line in process.stdout:
                print(f"  [{host}] {line}", end="")
        
        process.wait()
        return process.returncode
    except FileNotFoundError as e:
        if len(cmd) > 0 and cmd[0] == "sshpass":
            print(f"  [{host}] ERROR: 'sshpass' utility not found. Please install it (e.g. `sudo apt-get install sshpass`) or run without a password (by setting --password '').", file=sys.stderr)
        else:
            print(f"  [{host}] ERROR: Command not found: {e}", file=sys.stderr)
        return -1
    except Exception as e:
        print(f"  [{host}] ERROR: Failed to run rsync: {e}", file=sys.stderr)
        return -1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile evaluation cache shards from multiple hosts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hosts",
        required=True,
        help="Comma or space-separated list of remote hostnames or IPs.",
    )
    parser.add_argument(
        "--user",
        default=os.environ.get("USER", ""),
        help="SSH username for connecting to the remote machines.",
    )
    parser.add_argument(
        "--caches",
        default="/path/to/VideoWorldOOD/ClosedVideoWorldOODCache,/path/to/VideoWorldOODCache,/path/to/OpenWan22WorldOODCache",
        help="Comma-separated paths to cache directories to compile.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=22,
        help="SSH port to use for remote connections.",
    )
    parser.add_argument(
        "--ssh-key",
        default="",
        help="Path to private SSH key/identity file.",
    )
    parser.add_argument(
        "--password",
        default="",
        help="SSH password for authentication (requires sshpass to be installed). Set to empty string to disable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display the rsync commands and target paths without executing them.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        default=True,
        help="Skip files that are newer on the local receiver.",
    )
    parser.add_argument(
        "--ignore-existing",
        action="store_true",
        help="Skip files that already exist on the local receiver.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of concurrent rsync operations to run in parallel.",
    )
    args = parser.parse_args()

    # Parse hosts and caches
    hosts = [h.strip() for h in args.hosts.replace(",", " ").split() if h.strip()]
    caches = [c.strip() for c in args.caches.split(",") if c.strip()]

    # Detect local hostname/IPs
    local_ids = get_local_identifiers()
    print(f"Detected local host identifiers: {sorted(list(local_ids))}")

    # Filter out local host to avoid self-syncing
    remote_hosts = []
    for host in hosts:
        if host.lower() in local_ids:
            print(f"Skipping {host} (resolved as the current/local machine).")
        else:
            remote_hosts.append(host)

    if not remote_hosts:
        print("No remote hosts specified or remaining after filtering out the local machine.")
        sys.exit(0)

    # Build queue of jobs
    jobs = []
    for host in remote_hosts:
        for cache_dir in caches:
            jobs.append((host, cache_dir))

    print("\n" + "=" * 60)
    print("  Evaluation Cache Compiler / Sync")
    print("=" * 60)
    print(f"  Remote Hosts    : {remote_hosts}")
    print(f"  Target Caches   : {caches}")
    print(f"  SSH Username    : {args.user}")
    print(f"  SSH Port        : {args.port}")
    if args.ssh_key:
        print(f"  SSH Key         : {args.ssh_key}")
    if args.password:
        print(f"  SSH Password    : {'*' * len(args.password)}")
    print(f"  Dry Run         : {args.dry_run}")
    print(f"  Update files    : {args.update}")
    print(f"  Ignore existing : {args.ignore_existing}")
    print(f"  Parallel workers: {args.workers}")
    print("=" * 60 + "\n")

    # Execute jobs
    failed_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_job = {
            executor.submit(
                run_rsync,
                host=host,
                user=args.user,
                cache_dir=cache_dir,
                port=args.port,
                ssh_key=args.ssh_key,
                password=args.password,
                dry_run=args.dry_run,
                update=args.update,
                ignore_existing=args.ignore_existing,
            ): (host, cache_dir)
            for host, cache_dir in jobs
        }
        
        for future in concurrent.futures.as_completed(future_to_job):
            host, cache_dir = future_to_job[future]
            try:
                ret_code = future.result()
                if ret_code != 0:
                    failed_jobs.append((host, cache_dir, f"rsync exited with code {ret_code}"))
                else:
                    print(f"[SUCCESS] Finished syncing {cache_dir} from {host}")
            except Exception as e:
                failed_jobs.append((host, cache_dir, str(e)))

    # Summary report
    print("\n" + "=" * 60)
    print("  Sync Execution Summary")
    print("=" * 60)
    total_jobs = len(jobs)
    succeeded = total_jobs - len(failed_jobs)
    print(f"  Total synced / jobs run: {succeeded}/{total_jobs}")
    if failed_jobs:
        print(f"  Failed jobs ({len(failed_jobs)}):")
        for host, cache_dir, error in failed_jobs:
            print(f"    - Host {host}, Cache {cache_dir}: {error}")
    print("=" * 60 + "\n")

    if failed_jobs:
        sys.exit(1)


if __name__ == "__main__":
    main()
