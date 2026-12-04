"""Interactive helper to upload RoyaleEngine secrets to a private Kaggle dataset."""

from __future__ import annotations

import getpass
import json
import os
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

DATASET_ID = "izyghk/royaleengine-secrets"
DATASET_TITLE = "RoyaleEngine Secrets"


def _clean_secret(raw: str, key: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1].strip()
    prefix = f"{key}="
    if val.startswith(prefix):
        val = val[len(prefix) :].strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1].strip()
    return val


def _cafile_path() -> str | None:
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if cafile:
        return cafile
    try:
        import certifi

        return certifi.where()
    except ImportError:
        return None


def _ssl_context() -> ssl.SSLContext:
    cafile = _cafile_path()
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


def _format_hf_http_error(exc: Exception, token: str) -> str:
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) is not None:
        reason = getattr(resp, "reason_phrase", None) or getattr(resp, "reason", None) or "Error"
        return f"HTTP {resp.status_code} ({reason})"
    return f"Verification error: {exc}".replace(token, "<redacted>")


def _verify_hf_token(token: str) -> tuple[bool, str]:
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        pass
    else:
        try:
            info = HfApi(token=token).whoami()
            ident = str((info or {}).get("name") or "").strip()
            return True, ident or "authenticated"
        except HfHubHTTPError as exc:
            return False, _format_hf_http_error(exc, token)
        except Exception as exc:
            return False, f"Verification error: {exc}".replace(token, "<redacted>")

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    req = urllib.request.Request(
        "https://huggingface.co/api/whoami-v2", headers=headers, method="GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=10, context=_ssl_context()) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            payload = json.loads(resp.read().decode("utf-8"))
            ident = str(payload.get("name") or "").strip()
            return True, ident or "authenticated"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code} ({exc.reason})"
    except urllib.error.URLError as exc:
        return False, f"Network error: {exc.reason}"
    except Exception as exc:
        return False, f"Verification error: {exc}".replace(token, "<redacted>")


def _prompt_secret(
    key: str,
    label: str,
    *,
    echo: bool = False,
    validator: Callable[[str], tuple[bool, str]] | None = None,
    verified_noun: str = "verified",
) -> str:
    prompt = f"{label}: "
    while True:
        raw = input(prompt) if echo else getpass.getpass(prompt)
        val = _clean_secret(raw, key)
        if not val:
            print(f"{key} cannot be empty. Please try again.")
            continue
        if validator is None:
            return val
        ok, detail = validator(val)
        if ok:
            print(f"  {key} {verified_noun} ({detail}).")
            return val
        print(f"  {key} check failed: {detail}. Please try again.")


def _verify_hf_repo_write(token: str, repo_id: str) -> tuple[bool, str]:
    if "/" not in repo_id or len(repo_id.split("/")) != 2 or not all(repo_id.split("/")):
        return False, "must be in 'owner/repo' format"
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError

        HfApi(token=token).create_repo(
            repo_id=repo_id, repo_type="model", private=True, exist_ok=True
        )
        return True, repo_id
    except ImportError:
        return True, repo_id
    except HfHubHTTPError as exc:
        return False, f"write check failed for '{repo_id}': {_format_hf_http_error(exc, token)}"
    except Exception as exc:
        return False, f"Verification error: {exc}".replace(token, "<redacted>")


def _dataset_exists(api: object, dataset_id: str) -> bool:
    try:
        status = api.dataset_status(dataset_id)  # type: ignore[attr-defined]
        return bool(status)
    except Exception:
        return False


def main() -> int:
    from kaggle.api.kaggle_api_extended import KaggleApi

    print(f"Preparing private Kaggle dataset '{DATASET_ID}' (input is hidden for tokens).")
    hf_token = _prompt_secret(
        "HF_TOKEN",
        "HF_TOKEN",
        echo=False,
        validator=_verify_hf_token,
        verified_noun="verified as",
    )
    hf_repo_id = _prompt_secret(
        "HF_REPO_ID",
        "HF_REPO_ID (e.g. username/repo)",
        echo=True,
        validator=lambda v: _verify_hf_repo_write(hf_token, v),
        verified_noun="write-verified for",
    )

    api = KaggleApi()
    api.authenticate()

    metadata = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "other"}],
    }
    secrets_payload = {
        "HF_TOKEN": hf_token,
        "HF_REPO_ID": hf_repo_id,
    }

    with tempfile.TemporaryDirectory(prefix="royale_secrets_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        secrets_file = tmp_dir / "secrets.json"
        secrets_file.write_text(json.dumps(secrets_payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(secrets_file, 0o600)

        exists = _dataset_exists(api, DATASET_ID)
        if exists:
            action = "Updated"
            result = api.dataset_create_version(
                str(tmp_dir),
                "Update secrets",
                delete_old_versions=True,
            )
        else:
            action = "Created"
            result = api.dataset_create_new(str(tmp_dir), public=False)
            if (
                result is not None
                and str(getattr(result, "status", "")).lower() != "ok"
                and "already" in str(getattr(result, "error", "")).lower()
            ):
                action = "Updated"
                result = api.dataset_create_version(
                    str(tmp_dir),
                    "Update secrets",
                    delete_old_versions=True,
                )

        status = str(getattr(result, "status", "")).lower() if result is not None else ""
        if status == "ok":
            url = getattr(result, "url", "")
            print(f"{action} private dataset '{DATASET_ID}'." + (f" ({url})" if url else ""))
            return 0

        err = getattr(result, "error", None) if result is not None else None
        print(
            f"Failed to upload private Kaggle dataset '{DATASET_ID}': {err or 'unknown error'}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
