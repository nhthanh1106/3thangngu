"""Privacy-safe Google Drive sync helper for Kaggle notebooks.

Design rules:
- NEVER hardcode tokens, credentials, or account identifiers in code or git.
- On Kaggle, read `RCLONE_CONF_B64` (base64-encoded rclone.conf) from Kaggle
  Secrets (`kaggle_secrets.UserSecretsClient`) or environment variables.
- If no remote secret is configured, gracefully operate in local-only mode so
  notebooks remain runnable offline or on local machines.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def _get_secret(name: str) -> Optional[str]:
    """Read a secret from environment first, then Kaggle Secrets if available."""
    val = os.environ.get(name)
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


class DriveSync:
    """Thin wrapper around `rclone` for syncing benchmark artifacts with Google Drive."""

    def __init__(
        self,
        remote_root: str = "gdrive:MultiHopRAG_Bench",
        config_path: str = "/tmp/rclone.conf",
    ) -> None:
        self.remote_root = remote_root.rstrip("/")
        self.config_path = Path(config_path)
        self.enabled = False
        self._init_rclone()

    def _init_rclone(self) -> None:
        conf_b64 = _get_secret("RCLONE_CONF_B64")
        if not conf_b64:
            print("[DriveSync] RCLONE_CONF_B64 not set -> running in local-only mode.")
            return
        if shutil.which("rclone") is None:
            print("[DriveSync] `rclone` binary not found. Install it or run local-only.")
            return
        try:
            decoded = base64.b64decode(conf_b64.strip()).decode("utf-8")
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(decoded, encoding="utf-8")
            os.chmod(self.config_path, 0o600)
            self.enabled = True
            print(f"[DriveSync] Enabled rclone sync with remote `{self.remote_root}`.")
        except Exception as exc:
            print(f"[DriveSync] Failed to decode RCLONE_CONF_B64 ({exc}) -> local-only mode.")

    def _run(self, args: list[str]) -> bool:
        if not self.enabled:
            return False
        cmd = ["rclone", "--config", str(self.config_path), *args]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(f"[DriveSync] Warning: rclone exited {res.returncode}: {res.stderr.strip()}")
            return False
        return True

    def pull(self, remote_rel: str, local_dir: str | Path) -> bool:
        """Download a file or directory from Google Drive to `local_dir`."""
        local_p = Path(local_dir)
        local_p.mkdir(parents=True, exist_ok=True)
        src = f"{self.remote_root}/{remote_rel.lstrip('/')}"
        return self._run(["copy", src, str(local_p), "--transfers", "4"])

    def push(self, local_path: str | Path, remote_rel: str) -> bool:
        """Upload a local file or directory to `remote_root/remote_rel`."""
        local_p = Path(local_path)
        if not local_p.exists():
            print(f"[DriveSync] Skip push: `{local_p}` does not exist.")
            return False
        dst = f"{self.remote_root}/{remote_rel.lstrip('/')}"
        if local_p.is_file():
            return self._run(["copyto", str(local_p), dst])
        return self._run(["copy", str(local_p), dst, "--transfers", "4"])
