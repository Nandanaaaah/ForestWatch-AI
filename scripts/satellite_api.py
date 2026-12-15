
"""
ForestWatch-AI - Copernicus Satellite API
Authentication module for Global Explorer.
"""

from pathlib import Path
import tomllib
import requests

ROOT = Path(__file__).resolve().parent.parent

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu"
    "/auth/realms/CDSE/protocol/openid-connect/token"
)

PROCESS_URL = (
    "https://sh.dataspace.copernicus.eu/api/v1/process"
)


def load_credentials():

    import os

    client_id = os.getenv("COPERNICUS_CLIENT_ID")
    client_secret = os.getenv("COPERNICUS_CLIENT_SECRET")

    if client_id and client_secret:
        return client_id, client_secret

    secrets_path = ROOT / ".streamlit" / "secrets.toml"

    if secrets_path.exists():

        with open(secrets_path, "rb") as file:
            config = tomllib.load(file)

        credentials = config["copernicus"]

    else:

        import streamlit as st

        credentials = st.secrets["copernicus"]

    client_id = credentials["client_id"].strip()
    client_secret = credentials["client_secret"].strip()

    if not client_id or not client_secret:
        raise ValueError("Copernicus credentials are missing.")

    return client_id, client_secret


def get_access_token():

    client_id, client_secret = load_credentials()

    response = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret
        },
        timeout=30
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Authentication failed: HTTP {response.status_code}"
        )

    result = response.json()

    if "access_token" not in result:
        raise RuntimeError("No access token received.")

    return result["access_token"]


def test_connection():

    print("=" * 55)
    print("FORESTWATCH-AI - SATELLITE API CONNECTION")
    print("=" * 55)

    try:

        load_credentials()
        print("[PASS] Credentials loaded securely")

        token = get_access_token()

        if token:
            print("[PASS] OAuth authentication successful")
            print("[PASS] Access token received")
            print("[PASS] Token kept private")

        print("=" * 55)
        print("RESULT: SATELLITE API CONNECTION PASSED")
        print("=" * 55)

    except Exception as error:

        print(f"[FAIL] {type(error).__name__}: {error}")
        print("RESULT: CONNECTION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    test_connection()

