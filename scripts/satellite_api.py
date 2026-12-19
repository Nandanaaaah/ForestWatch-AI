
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


class SatelliteAPIError(RuntimeError):
    """Safe, user-facing Copernicus request error."""


def load_credentials():

    import os

    client_id = os.getenv("COPERNICUS_CLIENT_ID")
    client_secret = os.getenv("COPERNICUS_CLIENT_SECRET")

    if client_id and client_secret and client_id.strip() and client_secret.strip():
        return client_id.strip(), client_secret.strip()

    secrets_path = ROOT / ".streamlit" / "secrets.toml"

    try:
        if secrets_path.exists():
            with open(secrets_path, "rb") as file:
                credentials = tomllib.load(file)["copernicus"]
        else:
            import streamlit as st
            credentials = st.secrets["copernicus"]
        client_id = str(credentials["client_id"]).strip()
        client_secret = str(credentials["client_secret"]).strip()
    except (OSError, KeyError, ValueError, TypeError):
        raise SatelliteAPIError("Copernicus credentials are not configured. Ask the site administrator to check the secrets configuration.") from None

    if not client_id or not client_secret:
        raise SatelliteAPIError("Copernicus credentials are incomplete.")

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
        raise SatelliteAPIError(f"Copernicus authentication failed (HTTP {response.status_code}). Check the credentials or try again later.")

    result = response.json()

    if "access_token" not in result:
        raise SatelliteAPIError("Copernicus did not return an access token.")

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


