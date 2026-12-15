import shutil
import subprocess
import tarfile
from pathlib import Path

from .artifacts import digest
from .data import FILES

MICROSOFT = "https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking"
CASTORINI = (
    "https://raw.githubusercontent.com/castorini/eval/ed9d1c51ae652ecd86f09da18ddf77b95bf53850"
)
MD5 = {
    "queries.tar.gz": ("c177b2795d5f2dcc524cf00fcd973be1",),
    "qrels.train.tsv": ("733fb9fe12d93e497f7289409316eccf",),
    "orcas-doctrain-queries.tsv.gz": ("519c5f522294406e3b0574d7d53cf233",),
    "orcas-doctrain-qrels.tsv.gz": ("3f94db106374be649782022c3018acd0",),
    "msmarco-docdev-queries.tsv.gz": ("ac20593d71b9c32ab2633230f9cdf10d",),
    "msmarco-docdev-qrels.tsv.gz": (
        "5eeafaeb4960979a62e7fed93273254e", "2e00fe62ebfc29eb7ed219ba15f788c9",
    ),
    "msmarco-docs.tsv.gz": ("103b19e21ad324d8a5f1ab562425c0b4",),
}


def download(path: Path, url: str) -> None:
    source = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if source != path:
        subprocess.run([
            "curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
            "--header", "X-Ms-Version: 2019-12-12", "--output", str(source), url,
        ], check=True)
    checksums = MD5.get(path.name)
    if not source.stat().st_size or (checksums and digest(source, "md5") not in checksums):
        raise ValueError(f"Bad download or checksum mismatch for {source}.")
    if source != path:
        source.replace(path)


def fetch(dataset: str, raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    if dataset == "orcas":
        for name in (*FILES[dataset], "msmarco-docs.tsv.gz"):
            download(raw / name, f"{MICROSOFT}/{name}")
        return
    for name in ("queries.tar.gz", "qrels.train.tsv"):
        download(raw / name, f"{MICROSOFT}/{name}")
    for kind in ("topics", "qrels"):
        download(raw / f"{kind}.tsv", f"{CASTORINI}/{kind}/{kind}.msmarco-passage.dev-subset.txt")
    with tarfile.open(raw / "queries.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == "queries.train.tsv":
                tmp = raw / "queries.train.tsv.part"
                with archive.extractfile(member) as source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                tmp.replace(raw / "queries.train.tsv")
                return
    raise ValueError("Missing queries.train.tsv in queries.tar.gz.")
