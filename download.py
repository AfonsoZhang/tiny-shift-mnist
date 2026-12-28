"""Fetch the original gzip files and verify them before saving."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data"
MIRRORS = (
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
CHECKSUMS = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
}


def fetch(name, digest):
    target = DATA / name
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum. Inspect {target} before retrying.")
        print("Verified", name)
        return
    for base in MIRRORS:
        try:
            with urlopen(base + name, timeout=45) as stream:
                data = stream.read(12_000_000)
            if sha256(data).hexdigest() != digest:
                raise ValueError("SHA-256 mismatch")
        except (OSError, ValueError) as error:
            print(f"{base}{name} failed ({error})")
            continue
        with target.open("xb") as output:
            output.write(data)
        print("Downloaded and verified", name)
        return
    raise RuntimeError(f"Could not retrieve {name}. See README for manual setup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Also fetch training data")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    for name, digest in CHECKSUMS.items():
        if args.train or name.startswith("t10k-"):
            fetch(name, digest)


if __name__ == "__main__":
    main()
