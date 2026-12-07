"""Single-account Kaggle REST API v1 runner (uses Bearer $KAGGLE_API_TOKEN).

Supports pushing a notebook, checking kernel status, and listing/downloading
kernel outputs using the official Kaggle REST API v1 without storing any
credentials in files or git.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request

API_BASE = "https://www.kaggle.com/api/v1"


def _token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is not set.")
    return tok


def _api_request(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    url = f"{API_BASE}/{path.lstrip('/')}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {_token()}",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Kaggle API {method} {path} failed ({exc.code}): {err_body}") from exc


def push_notebook(
    username: str,
    slug: str,
    notebook_path: str | Path,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    is_private: bool = True,
    kernel_sources: Optional[List[str]] = None,
    dataset_sources: Optional[List[str]] = None,
) -> Dict[str, Any]:
    nb_p = Path(notebook_path)
    json_body = json.loads(nb_p.read_text(encoding="utf-8"))
    if "cells" in json_body:
        for cell in json_body["cells"]:
            if cell.get("cell_type") == "code" and "outputs" in cell:
                cell["outputs"] = []
            if "source" in cell and isinstance(cell["source"], list):
                cell["source"] = "".join(cell["source"])
    text = json.dumps(json_body)
    payload: Dict[str, Any] = {
        "slug": f"{username}/{slug}",
        "newTitle": slug,
        "text": text,
        "language": "python",
        "kernelType": "notebook",
        "kernelExecutionType": "SAVE_AND_RUN_ALL",
        "isPrivate": is_private,
        "enableGpu": enable_gpu,
        "enableTpu": False,
        "enableInternet": enable_internet,
        "datasetDataSources": dataset_sources or [],
        "competitionDataSources": [],
        "kernelDataSources": kernel_sources or [],
        "modelDataSources": [],
        "categoryIds": [],
    }
    if enable_gpu:
        payload["machineShape"] = "NvidiaTeslaT4"
    return _api_request("POST", "kernels/push", payload=payload)


def get_status(username: str, slug: str) -> Dict[str, Any]:
    return _api_request(
        "GET",
        "kernels/status",
        params={"userName": username, "kernelSlug": slug},
    )


def download_outputs(username: str, slug: str, out_dir: str | Path) -> Dict[str, Any]:
    info = _api_request(
        "GET",
        "kernels/output",
        params={"userName": username, "kernelSlug": slug},
    )
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Save log if present
    log_text = info.get("log")
    if log_text:
        (out_p / "kernel.log").write_text(str(log_text), encoding="utf-8")

    downloaded = []
    for f_info in info.get("files", []):
        url = f_info.get("url")
        fname = f_info.get("fileName")
        if not url or not fname:
            continue
        target = out_p / fname
        target.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_token()}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                target.write_bytes(resp.read())
            downloaded.append(fname)
        except Exception as exc:
            # Signed GCS URLs reject Authorization header; retry without header
            with urllib.request.urlopen(url, timeout=120) as resp:
                target.write_bytes(resp.read())
            downloaded.append(fname)
    return {"num_files": len(downloaded), "files": downloaded, "has_log": bool(log_text)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-account Kaggle REST API v1 runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push")
    p_push.add_argument("--user", required=True)
    p_push.add_argument("--slug", required=True)
    p_push.add_argument("--notebook", required=True)
    p_push.add_argument("--no-gpu", action="store_true")
    p_push.add_argument("--kernel-sources", nargs="*", default=[])
    p_push.add_argument("--dataset-sources", nargs="*", default=[])

    p_stat = sub.add_parser("status")
    p_stat.add_argument("--user", required=True)
    p_stat.add_argument("--slug", required=True)

    p_out = sub.add_parser("output")
    p_out.add_argument("--user", required=True)
    p_out.add_argument("--slug", required=True)
    p_out.add_argument("--out-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "push":
        res = push_notebook(
            username=args.user,
            slug=args.slug,
            notebook_path=args.notebook,
            enable_gpu=not args.no_gpu,
            kernel_sources=args.kernel_sources,
            dataset_sources=args.dataset_sources,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "status":
        res = get_status(args.user, args.slug)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "output":
        res = download_outputs(args.user, args.slug, args.out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
