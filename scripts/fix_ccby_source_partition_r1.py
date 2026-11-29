"""Fix source-level train/validation roles and archive license evidence only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


SOURCES = [
    {
        "repo": "wenweili/AlJabr-1",
        "commit": "1e2d0bf4e5b71194b85958ca6b16a6f396ad25be",
        "role": "train_only",
        "language_scope": "Chinese textbook text",
        "license": "CC-BY-4.0",
        "license_path": "LICENSE",
        "attribution": "Methods of Algebra (Volume 1) / 代数学方法, repository contributors",
        "content_globs": ["chapter*.tex"],
    },
    {
        "repo": "xagr/GRAVITY",
        "commit": "9f830c62066369590b0c1d692b883f827c2c6693",
        "role": "validation_only",
        "language_scope": "Chinese textbook text",
        "license": "CC-BY-4.0",
        "license_path": "LICENSE",
        "attribution": "GRAVITY Chinese textbook, repository contributors",
        "content_globs": ["chpt/chpt*.tex", "appx/appx*.tex"],
    },
    {
        "repo": "bfenetworks/bfe-book",
        "commit": "3f64493bc309d0245234a1123af0da3a49ea20f6",
        "role": "validation_only",
        "language_scope": "Chinese book/docs only; exclude en_us subtree",
        "license": "CC-BY-4.0",
        "license_path": "LICENSE.txt",
        "attribution": "In-depth Understanding of BFE / 深入理解BFE, BFE Networks and contributors",
        "content_globs": ["README-CN.md", "background/**/*.md", "design/**/*.md", "develop/**/*.md", "operation/**/*.md", "appendix/**/*.md"],
    },
]


def fetch(url: str) -> tuple[bytes, dict]:
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (license and revision verification)"})
    with urlopen(req, timeout=30) as response:
        data = response.read()
        receipt = {
            "url": url,
            "final_url": response.geturl(),
            "http_status": response.status,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    partition = {
        "kind": "fixed_github_ccby_source_partition_v1",
        "status": "roles_fixed_before_text_sampling",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition_policy": "Repository/author groups are indivisible across train and validation. One training-only source; two validation-only sources. No article selection or body sampling has occurred yet.",
        "training_sources": [s["repo"] for s in SOURCES if s["role"] == "train_only"],
        "validation_sources": [s["repo"] for s in SOURCES if s["role"] == "validation_only"],
        "test_sources": [],
        "sources": SOURCES,
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save_json(partition_path, partition)

    evidence = {}
    for source in SOURCES:
        base = f"https://raw.githubusercontent.com/{source['repo']}/{source['commit']}"
        license_bytes, license_receipt = fetch(f"{base}/{source['license_path']}")
        license_dir = output / "license-evidence" / source["repo"].replace("/", "__")
        license_dir.mkdir(parents=True)
        license_path = license_dir / source["license_path"].split("/")[-1]
        license_path.write_bytes(license_bytes)
        (license_path.with_suffix(license_path.suffix + ".receipt.json")).write_text(
            json.dumps(license_receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if b"Attribution 4.0 International" not in license_bytes and b"Attribution 4.0" not in license_bytes:
            raise ValueError(f"CC BY 4.0 text not present in {source['repo']} license file")
        readme_bytes, readme_receipt = fetch(f"{base}/README.md")
        (license_dir / "README.md").write_bytes(readme_bytes)
        (license_dir / "README.md.receipt.json").write_text(
            json.dumps(readme_receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        evidence[source["repo"]] = {"license": license_receipt, "readme": readme_receipt}

    result = {
        "kind": "github_ccby_source_license_evidence_v1",
        "status": "all_selected_repository_license_files_verified_cc_by_4_0",
        "source_partition_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
        "sources": evidence,
        "article_bodies_downloaded": False,
        "sampling_started": False,
    }
    save_json(output / "license-evidence-manifest-r1.json", result)
    print(json.dumps({"status": result["status"], "sources": list(evidence),
                      "partition_path": str(partition_path), "article_bodies_downloaded": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
