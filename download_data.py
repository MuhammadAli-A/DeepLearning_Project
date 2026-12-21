"""Fetch the exact UCI archive used for the published experiments."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def main():
    archive = Path("sms.zip")
    if archive.exists():
        data = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unexpected archive checksum. Check the UCI release before training.")
    if not archive.exists():
        with archive.open("xb") as handle:
            handle.write(data)
    print("Verified sms.zip against the original experiment checksum.")


if __name__ == "__main__":
    main()
