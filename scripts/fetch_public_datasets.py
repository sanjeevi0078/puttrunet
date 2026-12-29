#!/usr/bin/env python3
"""
PuttruNet — Authoritative Public Dataset Downloader & Provenance Auditor.

STRICT ZERO-SYNTHETIC POLICY:
Every byte written by this script is fetched directly from official public
repositories (IMSc IMPPAT 3.0, IIIT-Delhi NPACT, NIH CellMiner / DPD-Cancer
NCI-60, HuggingFace/TDC HTS BioAssays, and NCBI PubMed E-utilities).
If any remote resource fails, it is reported explicitly—never mocked.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import html
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "PROVENANCE_MANIFEST.json"

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _headers_for_url(url: str) -> dict[str, str]:
    parsed = urllib.parse.urlparse(url)
    hdrs = {
        "User-Agent": BROWSER_UA,
        "Accept": "*/*",
    }
    if "imsc.res.in" in parsed.netloc:
        hdrs["Referer"] = "https://cb.imsc.res.in/imppat/download"
    elif "iiitd.edu.in" in parsed.netloc:
        hdrs["Referer"] = "https://webs.iiitd.edu.in/raghava/npact/browse.php"
    return hdrs

DIRECT_FILES: list[dict[str, str]] = [
    # --- 1. IMSc Chennai: IMPPAT 3.0 Complete Batch Release (5 September 2026) ---
    {
        "name": "imppat3_plants",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/Plant_Information_IMPPAT.tsv",
        "dest": "imppat3/Plant_Information_IMPPAT.tsv",
        "citation": "IMPPAT 3.0 (5 September 2026 release: 4,154 plants / 18,314 phytochemicals / 196,220 plant-part-phytochemical associations); 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023",
    },
    {
        "name": "imppat3_phytochemicals",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/Chemical_Information_IMPPAT_Phytochemicals.tsv",
        "dest": "imppat3/Chemical_Information_IMPPAT_Phytochemicals.tsv",
        "citation": "IMPPAT 3.0 Phytochemical Chemical & Structural Information (5 September 2026 release, 18,314 phytochemicals; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_plant_phytochemical_links",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/IMPPAT_Phytochemical_Plant_Association.tsv",
        "dest": "imppat3/IMPPAT_Phytochemical_Plant_Association.tsv",
        "citation": "IMPPAT 3.0 Plant-Part-Phytochemical Associations (5 September 2026 release, 196,220 associations; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_targets",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/Target_IMPPAT_Phytochemicals.tsv",
        "dest": "imppat3/Target_IMPPAT_Phytochemicals.tsv",
        "citation": "IMPPAT 3.0 Experimentally Supported Phytochemical-Human Target Associations (5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_bioactivity",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/Bioactivity_IMPPAT_Phytochemicals.tsv",
        "dest": "imppat3/Bioactivity_IMPPAT_Phytochemicals.tsv",
        "citation": "IMPPAT 3.0 Measured Phytochemical Bioactivities (5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_therapeutic_uses",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/IMPPAT_TherapeuticUse_Plant_Association.tsv",
        "dest": "imppat3/IMPPAT_TherapeuticUse_Plant_Association.tsv",
        "citation": "IMPPAT 3.0 Plant-Part-Therapeutic Use Associations (5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_single_formulations",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/IMPPAT_SingleHerbalFormulations.tsv",
        "dest": "imppat3/IMPPAT_SingleHerbalFormulations.tsv",
        "citation": "IMPPAT 3.0 Single Herbal Formulations (5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    {
        "name": "imppat3_polyherbal_afi_schema_ref",
        "url": "https://cb.imsc.res.in/imppat/images/Batch_Download/IMPPAT_PolyHerbalFormulations.tsv",
        "dest": "imppat3/IMPPAT_PolyHerbalFormulations.tsv",
        "citation": "IMPPAT 3.0 Polyherbal Formulations (AFI only, 0 SFI entries; 5 September 2026 release; 2.0 paper: Vivek-Ananth et al., ACS Omega 8:9, 2023)",
    },
    # --- 2. NCI-60 Growth Inhibition & UMAP-HDBSCAN ECFP4 Distance Splits ---
    {
        "name": "nci60_dpd_train",
        "url": "https://raw.githubusercontent.com/Magnushst/dpd-cancer/main/split_csvs/train.csv",
        "dest": "nci60/dpd_cancer_train.csv",
        "citation": "DPD-Cancer NCI-60 Train Split — HDBSCAN clustering on UMAP projections of ECFP4 pairwise distances (Strømme et al., arXiv:2603.26114, pp. 11-12)",
    },
    {
        "name": "nci60_dpd_val",
        "url": "https://raw.githubusercontent.com/Magnushst/dpd-cancer/main/split_csvs/val.csv",
        "dest": "nci60/dpd_cancer_val.csv",
        "citation": "DPD-Cancer NCI-60 Validation Split — HDBSCAN clustering on UMAP projections of ECFP4 pairwise distances (Strømme et al., arXiv:2603.26114, pp. 11-12)",
    },
    {
        "name": "nci60_dpd_test",
        "url": "https://raw.githubusercontent.com/Magnushst/dpd-cancer/main/split_csvs/test.csv",
        "dest": "nci60/dpd_cancer_test.csv",
        "citation": "DPD-Cancer NCI-60 Hold-Out Test Split — HDBSCAN clustering on UMAP projections of ECFP4 pairwise distances (Strømme et al., arXiv:2603.26114, pp. 11-12)",
    },
    {
        "name": "nci60_dpd_split_stats",
        "url": "https://raw.githubusercontent.com/Magnushst/dpd-cancer/main/supporting_info/split_statistics.csv",
        "dest": "nci60/dpd_cancer_split_statistics.csv",
        "citation": "DPD-Cancer Partition Comparison Statistics: Random vs Butina vs UMAP-HDBSCAN (Strømme et al., arXiv:2603.26114, Table 1)",
    },
    {
        "name": "nci60_cellminer_zscore",
        "url": "https://discover.nci.nih.gov/cellminer/download/processeddataset/DTP_NCI60_ZSCORE.zip",
        "dest": "nci60/DTP_NCI60_ZSCORE.zip",
        "citation": "NIH NCI CellMiner DTP NCI-60 Growth Inhibition Z-Score Matrix",
    },
    # --- 3. Real HTS Safety & Chemo-Interaction Datasets (TDC / MoleculeNet) ---
    {
        "name": "cyp3a4_veith_csv",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_cyp3a4_veith/resolve/main/tdc_cyp3a4_veith.csv",
        "dest": "safety/tdc_cyp3a4_veith.csv",
        "citation": "Veith et al., Nature Biotech 2009 / PubChem AID 1851 (N=12,328 CYP3A4 HTS)",
    },
    {
        "name": "cyp3a4_veith_splits",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_cyp3a4_veith/resolve/main/tdc_cyp3a4_veith_splits.json",
        "dest": "safety/tdc_cyp3a4_veith_splits.json",
        "citation": "TDC Official Scaffold Split for CYP3A4_Veith",
    },
    {
        "name": "tox21_csv",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_Tox21/resolve/main/tox21.csv",
        "dest": "safety/tox21.csv",
        "citation": "NIH NCATS Tox21 12-Assay Toxicology Panel (N=7,831)",
    },
    {
        "name": "tox21_splits",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_Tox21/resolve/main/ogb_splits_tox21.json",
        "dest": "safety/ogb_splits_tox21.json",
        "citation": "OGB Official Scaffold Split for Tox21",
    },
    {
        "name": "ames_csv",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_ames/resolve/main/tdc_ames.csv",
        "dest": "safety/tdc_ames.csv",
        "citation": "Hansen et al., J. Chem. Inf. Model. 2009 AMES Mutagenicity (N=7,278)",
    },
    {
        "name": "ames_splits",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_ames/resolve/main/tdc_ames_splits.json",
        "dest": "safety/tdc_ames_splits.json",
        "citation": "TDC Official Scaffold Split for AMES",
    },
    {
        "name": "dili_csv",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_dili/resolve/main/tdc_dili.csv",
        "dest": "safety/tdc_dili.csv",
        "citation": "Xu et al., J. Chem. Inf. Model. 2015 FDA Drug-Induced Liver Injury (N=475)",
    },
    {
        "name": "dili_splits",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_dili/resolve/main/tdc_dili_splits.json",
        "dest": "safety/tdc_dili_splits.json",
        "citation": "TDC Official Scaffold Split for DILI",
    },
    {
        "name": "herg_csv",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_herg/resolve/main/tdc_herg.csv",
        "dest": "safety/tdc_herg.csv",
        "citation": "Wang et al., Mol. Pharm. 2016 hERG Cardiotoxicity (N=655)",
    },
    {
        "name": "herg_splits",
        "url": "https://huggingface.co/datasets/scikit-fingerprints/TDC_herg/resolve/main/tdc_herg_splits.json",
        "dest": "safety/tdc_herg_splits.json",
        "citation": "TDC Official Scaffold Split for hERG",
    },
    # --- 4. CONSORT-Herbal Item 4 Open-Access XML Specification ---
    {
        "name": "consort_herbal_pmc4310614_table1",
        "url": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC4310614&retmode=xml",
        "dest": "standards/pmc_gagnier_efetch.xml",
        "citation": "Open-Access PMC4310614 (PMID 25633206) reproducing Gagnier 2006 Item 4A-4F 16 sub-items verbatim",
    },
    {
        "name": "consort_herbal_pubmed_16520478",
        "url": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=16520478,17070425&retmode=xml",
        "dest": "standards/pubmed_16520478_17070425.xml",
        "citation": "Gagnier et al., Ann Intern Med 2006;144(5):364-367 (PMID 16520478) PubMed XML",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


import certifi


def _ssl_ctx(verify: bool = True) -> ssl.SSLContext:
    if verify:
        return ssl.create_default_context(cafile=certifi.where())
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def http_get_bytes(url: str, timeout: int = 45, retries: int = 5) -> bytes:
    import random

    last_err: Exception | None = None
    ctx = _ssl_ctx(verify=True)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=_headers_for_url(url))
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429 and retry_after and retry_after.isdigit():
                wait = float(retry_after) + random.uniform(0.1, 0.5)
            else:
                wait = min(32.0, 1.0 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4)
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            wait = min(32.0, 1.0 * (2 ** (attempt - 1))) + random.uniform(0.05, 0.4)
            time.sleep(wait)
    raise RuntimeError(f"Failed GET {url} after {retries} attempts: {last_err}")


def download_stream(url: str, dest: Path, timeout: int = 180, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 256:
        print(f"  [SKIP] {dest.relative_to(ROOT)} already present ({dest.stat().st_size:,} B)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        verify = attempt <= 2
        try:
            req = urllib.request.Request(url, headers=_headers_for_url(url))
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx(verify)) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            print(f"  [OK]   {dest.relative_to(ROOT)} ({dest.stat().st_size:,} B)", flush=True)
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            print(f"  [WARN] Attempt {attempt}/{retries} failed for {url}: {exc}", flush=True)
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Could not download {url}: {last_err}")


# ---------------------------------------------------------------------------
# NPACT Harvester (IIIT-Delhi: Mangal et al., Nucleic Acids Res. 2013)
# ---------------------------------------------------------------------------
NPACT_BASE = "https://webs.iiitd.edu.in/raghava/npact"


def discover_npact_ids() -> list[str]:
    buckets = list("abcdefghijklmnopqrstuvwxyz") + [str(d) for d in range(1, 10)] + ["other"]
    found: set[str] = set()
    for b in buckets:
        url = f"{NPACT_BASE}/brws_alp.php?b={b}"
        try:
            raw = http_get_bytes(url, timeout=45, retries=3).decode("utf-8", errors="replace")
            for m in re.findall(r"NPACT\d{5}", raw):
                found.add(m)
        except Exception as exc:
            print(f"  [WARN] NPACT bucket {b} error: {exc}", flush=True)
    # Also ensure canonical ID range NPACT00001..NPACT01574 is covered
    for i in range(1, 1575):
        found.add(f"NPACT{i:05d}")
    return sorted(found)


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s or "")).strip()


def fetch_single_npact(npact_id: str) -> dict[str, Any] | None:
    detail_url = f"{NPACT_BASE}/cmpnd4.php?a={npact_id}"
    raw_html = http_get_bytes(detail_url, timeout=45, retries=3).decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "lxml")

    kv: dict[str, str] = {}
    targets: list[str] = []
    has_cell_lines = False
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) >= 2:
            key = _clean_text(tds[0].get_text(" ", strip=True))
            val = _clean_text(tds[1].get_text(" ", strip=True))
            if key and key not in kv:
                kv[key] = val
            if key == "Targets":
                for a in tds[1].find_all("a", href=True):
                    t_txt = _clean_text(a.get_text())
                    if t_txt and t_txt.lower() != "all":
                        targets.append(t_txt)
            if "cancer_activity.php" in str(tds[1]):
                has_cell_lines = True

    compound_name = kv.get("Compound", "")
    smiles = kv.get("SMILES", "")
    inchikey = kv.get("InChi Key", "")
    if not compound_name and not smiles and not inchikey:
        return None

    activities: list[dict[str, str]] = []
    if has_cell_lines:
        act_url = f"{NPACT_BASE}/cancer_activity.php?a={npact_id}"
        try:
            act_html = http_get_bytes(act_url, timeout=45, retries=3).decode("utf-8", errors="replace")
            act_soup = BeautifulSoup(act_html, "lxml")
            for tbl in act_soup.find_all("table"):
                for tr in tbl.find_all("tr"):
                    cols = [_clean_text(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
                    if len(cols) == 7 and cols[0] != "Cell Lines":
                        activities.append(
                            {
                                "npact_id": npact_id,
                                "compound_name": compound_name,
                                "cell_line": cols[0],
                                "cancer_type": cols[1],
                                "ic50_raw": cols[2],
                                "ec50_raw": cols[3],
                                "ed50_raw": cols[4],
                                "gi50_raw": cols[5],
                                "pubmed_id": cols[6],
                            }
                        )
        except Exception as exc:
            print(f"  [WARN] NPACT activity fetch failed for {npact_id}: {exc}", flush=True)

    return {
        "compound": {
            "npact_id": npact_id,
            "compound_name": compound_name,
            "iupac_name": kv.get("IUPAC", ""),
            "synonyms": kv.get("Synonyms", ""),
            "pubchem_cid": kv.get("PubChem Id", "").replace("-", "").strip(),
            "chemical_class": kv.get("Class", ""),
            "in_vivo_activity": kv.get("In-Vivo anticancer activity", ""),
            "inchikey": inchikey.replace("-", "").strip() if inchikey == "-" else inchikey.strip(),
            "inchi": kv.get("InChi", ""),
            "smiles": "" if smiles == "-" else smiles,
            "cas_number": "" if kv.get("CAS No.", "") == "-" else kv.get("CAS No.", ""),
            "targets": "|".join(sorted(set(targets))),
        },
        "activities": activities,
    }


def harvest_npact() -> tuple[Path, Path]:
    npact_dir = RAW_DIR / "npact"
    npact_dir.mkdir(parents=True, exist_ok=True)
    comp_tsv = npact_dir / "npact_compounds.tsv"
    act_tsv = npact_dir / "npact_activities.tsv"
    ckpt_jsonl = npact_dir / "npact_checkpoint.jsonl"

    if comp_tsv.exists() and act_tsv.exists() and comp_tsv.stat().st_size > 50_000:
        print(f"  [SKIP] NPACT TSVs already harvested ({comp_tsv.stat().st_size:,} B)", flush=True)
        return comp_tsv, act_tsv

    done: dict[str, dict[str, Any]] = {}
    if ckpt_jsonl.exists():
        with ckpt_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["id"]] = rec["data"]
        print(f"  [RESUME] Loaded {len(done)} cached NPACT records", flush=True)

    all_ids = discover_npact_ids()
    todo = [nid for nid in all_ids if nid not in done]
    print(f"  [NPACT] Fetching {len(todo)} remaining NPACT compound records (total={len(all_ids)})...", flush=True)

    if todo:
        with ckpt_jsonl.open("a", encoding="utf-8") as ckpt_out:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                future_to_id = {pool.submit(fetch_single_npact, nid): nid for nid in todo}
                completed = 0
                for fut in concurrent.futures.as_completed(future_to_id):
                    nid = future_to_id[fut]
                    completed += 1
                    try:
                        res = fut.result()
                        done[nid] = res
                        ckpt_out.write(json.dumps({"id": nid, "data": res}) + "\n")
                        if completed % 150 == 0 or completed == len(todo):
                            ckpt_out.flush()
                            print(f"    NPACT progress: {completed}/{len(todo)}", flush=True)
                    except Exception as exc:
                        print(f"    [WARN] NPACT {nid} failed: {exc}", flush=True)

    comp_fields = [
        "npact_id", "compound_name", "iupac_name", "synonyms", "pubchem_cid",
        "chemical_class", "in_vivo_activity", "inchikey", "inchi", "smiles",
        "cas_number", "targets",
    ]
    act_fields = [
        "npact_id", "compound_name", "cell_line", "cancer_type",
        "ic50_raw", "ec50_raw", "ed50_raw", "gi50_raw", "pubmed_id",
    ]
    compounds_written = 0
    acts_written = 0
    with comp_tsv.open("w", encoding="utf-8", newline="") as cf, act_tsv.open("w", encoding="utf-8", newline="") as af:
        cw = csv.DictWriter(cf, fieldnames=comp_fields, delimiter="\t")
        aw = csv.DictWriter(af, fieldnames=act_fields, delimiter="\t")
        cw.writeheader()
        aw.writeheader()
        for nid in sorted(done.keys()):
            payload = done[nid]
            if not payload:
                continue
            cw.writerow(payload["compound"])
            compounds_written += 1
            for arow in payload["activities"]:
                aw.writerow(arow)
                acts_written += 1

    print(f"  [OK] NPACT harvested: {compounds_written:,} compounds, {acts_written:,} cell-line records", flush=True)
    return comp_tsv, act_tsv


# ---------------------------------------------------------------------------
# NCBI PubMed E-utilities Citation Counts for Literature-Bias Covariate
# ---------------------------------------------------------------------------
EUTILS_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


class _RateLimiter:
    """Enforce a minimum interval between NCBI E-utilities HTTP dispatches (<= 3 req/s without API key)."""

    def __init__(self, min_interval_sec: float = 0.36) -> None:
        self.min_interval_sec = min_interval_sec
        self._last_dispatch: float = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_dispatch
        if self._last_dispatch > 0.0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_dispatch = time.monotonic()


def _get_ncbi_email() -> str:
    email = os.environ.get("NCBI_EMAIL", "").strip()
    if not email or "@" not in email:
        raise RuntimeError(
            "NCBI_EMAIL environment variable is not set to a valid email address. "
            "NCBI E-utilities requires a real maintainer contact address: "
            "export NCBI_EMAIL='your.name@example.edu'"
        )
    return email


def esearch_count(term: str, rate_limiter: _RateLimiter, max_attempts: int = 6) -> int:
    import random

    params = urllib.parse.urlencode(
        {
            "db": "pubmed",
            "term": term,
            "rettype": "count",
            "retmode": "json",
            "tool": "PuttruNet",
            "email": _get_ncbi_email(),
        }
    )
    url = f"{EUTILS_SEARCH}?{params}"
    ctx = _ssl_ctx(verify=True)
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        rate_limiter.wait()
        try:
            req = urllib.request.Request(url, headers=_headers_for_url(url))
            with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8", errors="replace"))
            res = data.get("esearchresult", {})
            if "count" in res:
                return int(res["count"])
            last_err = RuntimeError(f"Missing 'count' in E-utilities JSON payload: {list(data.keys())}")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in {401, 403, 404}:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429 and retry_after and retry_after.isdigit():
                time.sleep(float(retry_after) + random.uniform(0.1, 0.5))
                continue
        except Exception as exc:
            last_err = exc
        backoff = min(64.0, 1.0 * (2 ** (attempt - 1))) + random.uniform(0.1, 0.5)
        time.sleep(backoff)
    raise RuntimeError(f"NCBI esearch_count failed after {max_attempts} attempts for term={term}: {last_err}")


def _index_imppat_reference_counts() -> dict[str, int]:
    """Count unique curated IMPPAT Reference_identifier tokens per Siddha Plant_identifier."""
    imppat_ref_sets: dict[str, set[str]] = {}
    ppa_path = RAW_DIR / "imppat3" / "IMPPAT_Phytochemical_Plant_Association.tsv"
    if not ppa_path.exists():
        raise FileNotFoundError(f"Missing required IMPPAT association table: {ppa_path}")
    with ppa_path.open("r", encoding="utf-8") as pf:
        for row in csv.DictReader(pf, delimiter="\t"):
            pid_r = row.get("Plant_identifier", "").strip()
            ref_r = row.get("Reference_identifier", "").strip()
            if pid_r and ref_r:
                for token in ref_r.split("|"):
                    tok = token.strip()
                    if tok:
                        imppat_ref_sets.setdefault(pid_r, set()).add(tok)
    return {pid: len(refs) for pid, refs in imppat_ref_sets.items()}


def harvest_siddha_pubmed_counts(
    plant_tsv: Path,
    *,
    force_refetch: bool = False,
    retry_unresolved: bool = False,
) -> Path:
    out_tsv = RAW_DIR / "imppat3" / "Siddha_Plants_PubMed_Counts.tsv"
    ckpt_path = RAW_DIR / "imppat3" / "pubmed_counts_ckpt.jsonl"
    if not plant_tsv.exists():
        raise FileNotFoundError(f"Missing required IMPPAT plant table: {plant_tsv}")

    siddha_plants: list[tuple[str, str]] = []
    with plant_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            systems = row.get("System_of_Medicine", "")
            if "Siddha" in systems:
                siddha_plants.append((row["Plant_identifier"].strip(), row["Indian_Medicinal_plant"].strip()))

    imppat_ref_counts = _index_imppat_reference_counts()

    if out_tsv.exists() and not force_refetch and not retry_unresolved:
        with out_tsv.open("r", encoding="utf-8") as tf:
            header = tf.readline().strip().split("\t")
        if {"pubmed_count_is_live", "imppat_reference_count"}.issubset(set(header)):
            print(f"  [SKIP] Live-flagged Siddha PubMed citation counts already present ({out_tsv.stat().st_size:,} B)", flush=True)
            return out_tsv

    # Verify NCBI E-utilities reachability before touching any checkpoint
    rate_limiter = _RateLimiter(min_interval_sec=0.37)
    _preflight_n = esearch_count('"Terminalia chebula"[Title/Abstract]', rate_limiter, max_attempts=2)
    print(f"  [PUBMED] Preflight check OK ('Terminalia chebula' count={_preflight_n})", flush=True)

    if force_refetch and ckpt_path.exists():
        ckpt_path.unlink()

    cached: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    # Only resume clean v2 checkpoint entries (ignoring legacy unflagged v1 rows)
                    if obj.get("schema_version") == 2 and "pubmed_count_is_live" in obj:
                        if retry_unresolved and not obj.get("pubmed_count_is_live"):
                            continue
                        cached[obj["plant_id"]] = obj

    todo = [(pid, name) for pid, name in siddha_plants if pid not in cached]
    print(
        f"  [PUBMED] Querying live NCBI E-utilities (<=3 req/s) for {len(todo)}/{len(siddha_plants)} Siddha species (cached_v2={len(cached)})...",
        flush=True,
    )

    if todo:
        import socket

        socket.setdefaulttimeout(30)
        with ckpt_path.open("a", encoding="utf-8") as ckpt:
            for idx, (pid, binomial) in enumerate(todo, 1):
                imppat_ref_n = int(imppat_ref_counts.get(pid, 0))
                total_n: int | None = None
                cancer_n: int | None = None
                is_live = False
                try:
                    q_total = f'"{binomial}"[Title/Abstract]'
                    total_n = esearch_count(q_total, rate_limiter)
                    if total_n == 0:
                        cancer_n = 0
                    else:
                        q_cancer = (
                            f'"{binomial}"[Title/Abstract] AND '
                            f'(cancer[Title/Abstract] OR carcinoma[Title/Abstract] OR '
                            f'tumor[Title/Abstract] OR tumour[Title/Abstract] OR '
                            f'cytotoxic*[Title/Abstract] OR antiproliferative[Title/Abstract] OR '
                            f'antineoplastic[Title/Abstract] OR leukemi*[Title/Abstract])'
                        )
                        cancer_n = esearch_count(q_cancer, rate_limiter)
                    is_live = True
                except urllib.error.HTTPError as exc:
                    if exc.code in {401, 403, 404}:
                        raise
                    print(
                        f"    [WARN] Unresolved NCBI PubMed count after retries for {pid} ({binomial}): {exc}; leaving NULL (is_live=False)",
                        flush=True,
                    )
                    total_n = None
                    cancer_n = None
                    is_live = False
                except Exception as exc:
                    print(
                        f"    [WARN] Unresolved NCBI PubMed count after retries for {pid} ({binomial}): {exc}; leaving NULL (is_live=False)",
                        flush=True,
                    )
                    total_n = None
                    cancer_n = None
                    is_live = False

                rec = {
                    "schema_version": 2,
                    "plant_id": pid,
                    "scientific_name": binomial,
                    "pubmed_total_count": total_n,
                    "pubmed_cancer_count": cancer_n,
                    "pubmed_count_is_live": is_live,
                    "imppat_reference_count": imppat_ref_n,
                    "provenance": "PUBLIC_DATABASE",
                }
                cached[pid] = rec
                ckpt.write(json.dumps(rec) + "\n")
                ckpt.flush()
                if idx % 25 == 0 or idx == len(todo):
                    n_live_so_far = sum(1 for r in cached.values() if r.get("pubmed_count_is_live"))
                    print(
                        f"    PubMed progress: {idx}/{len(todo)} | live={n_live_so_far}/{len(cached)} ({binomial}: total={total_n}, cancer={cancer_n}, imppat_refs={imppat_ref_n})",
                        flush=True,
                    )

    tmp_out = out_tsv.with_suffix(".tsv.tmp")
    fieldnames = [
        "plant_id",
        "scientific_name",
        "pubmed_total_count",
        "pubmed_cancer_count",
        "pubmed_count_is_live",
        "imppat_reference_count",
        "provenance",
    ]
    with tmp_out.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for pid, binomial in siddha_plants:
            rec = cached.get(pid)
            imppat_ref_n = int(imppat_ref_counts.get(pid, 0))
            if rec is None:
                writer.writerow(
                    {
                        "plant_id": pid,
                        "scientific_name": binomial,
                        "pubmed_total_count": "",
                        "pubmed_cancer_count": "",
                        "pubmed_count_is_live": "False",
                        "imppat_reference_count": str(imppat_ref_n),
                        "provenance": "PUBLIC_DATABASE",
                    }
                )
            else:
                is_live = bool(rec.get("pubmed_count_is_live"))
                writer.writerow(
                    {
                        "plant_id": pid,
                        "scientific_name": binomial,
                        "pubmed_total_count": "" if (not is_live or rec.get("pubmed_total_count") is None) else str(int(rec["pubmed_total_count"])),
                        "pubmed_cancer_count": "" if (not is_live or rec.get("pubmed_cancer_count") is None) else str(int(rec["pubmed_cancer_count"])),
                        "pubmed_count_is_live": "True" if is_live else "False",
                        "imppat_reference_count": str(int(rec.get("imppat_reference_count", imppat_ref_n))),
                        "provenance": "PUBLIC_DATABASE",
                    }
                )
    tmp_out.replace(out_tsv)

    n_live_final = sum(1 for pid, _ in siddha_plants if cached.get(pid, {}).get("pubmed_count_is_live"))
    print(
        f"  [OK] PubMed literature-bias covariates saved for {len(siddha_plants):,} Siddha plants (live={n_live_final:,}, unresolved_null={len(siddha_plants) - n_live_final:,})",
        flush=True,
    )
    return out_tsv


def count_lines(path: Path) -> int | None:
    if path.suffix.lower() not in {".tsv", ".csv", ".jsonl"}:
        return None
    with path.open("rb") as f:
        return sum(1 for _ in f)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Fetch real public datasets & live NCBI PubMed covariates for PuttruNet.")
    parser.add_argument("--pubmed-only", action="store_true", help="Only run live NCBI E-utilities PubMed covariate harvest and update manifest.")
    parser.add_argument("--reset-pubmed-ckpt", action="store_true", help="Clear previous PubMed checkpoint and re-fetch all 1,151 Siddha species from scratch.")
    parser.add_argument("--retry-unresolved-pubmed", action="store_true", help="Re-query only Siddha species where pubmed_count_is_live is False.")
    args = parser.parse_args()

    print("=" * 72, flush=True)
    print("PuttruNet — Fetching 100% Real Public Scientific Datasets", flush=True)
    print("=" * 72, flush=True)
    _get_ncbi_email()  # Fail fast before batch downloads if NCBI_EMAIL is unset

    if args.pubmed_only and MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "synthetic_data_permitted": False,
            "datasets": {},
        }

    if not args.pubmed_only:
        print("\n[Stage 1/3] Downloading Direct Batch Archives (IMPPAT 3.0, NCI-60, TDC/Tox21)...", flush=True)
        for item in DIRECT_FILES:
            dest = RAW_DIR / item["dest"]
            download_stream(item["url"], dest)
            manifest["datasets"][item["name"]] = {
                "source_url": item["url"],
                "local_path": str(dest.relative_to(ROOT)),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "line_count": count_lines(dest),
                "citation": item["citation"],
            }

        print("\n[Stage 2/3] Harvesting NPACT Measured Plant Anticancer Database...", flush=True)
        comp_tsv, act_tsv = harvest_npact()
        for name, p, cit in [
            ("npact_compounds", comp_tsv, "Mangal et al., NAR 2013 NPACT Compound Master"),
            ("npact_activities", act_tsv, "Mangal et al., NAR 2013 NPACT Cell-Line Bioactivities"),
        ]:
            manifest["datasets"][name] = {
                "source_url": NPACT_BASE,
                "local_path": str(p.relative_to(ROOT)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "line_count": count_lines(p),
                "citation": cit,
            }

    print("\n[Stage 3/3] Harvesting Live NCBI PubMed Literature-Bias Covariates...", flush=True)
    pubmed_tsv = harvest_siddha_pubmed_counts(
        RAW_DIR / "imppat3" / "Plant_Information_IMPPAT.tsv",
        force_refetch=args.reset_pubmed_ckpt,
        retry_unresolved=args.retry_unresolved_pubmed,
    )
    manifest["datasets"]["siddha_pubmed_counts"] = {
        "source_url": EUTILS_SEARCH,
        "local_path": str(pubmed_tsv.relative_to(ROOT)),
        "bytes": pubmed_tsv.stat().st_size,
        "sha256": sha256_file(pubmed_tsv),
        "line_count": count_lines(pubmed_tsv),
        "citation": "NCBI PubMed E-utilities Live Literature Counts per Siddha Species (rate-limited <=3 req/s; unresolved NULL; IMPPAT reference counts stored separately)",
    }

    # Include external validation PDF already verified
    ext_pdf = RAW_DIR / "external_validation" / "Balasubramani_2026_Bioinformation_88_Siddha_Formulations.pdf"
    if ext_pdf.exists():
        manifest["datasets"]["bioinformation_2026_siddha_review_pdf"] = {
            "source_url": "https://www.bioinformation.net/022/973206300221582.pdf",
            "local_path": str(ext_pdf.relative_to(ROOT)),
            "bytes": ext_pdf.stat().st_size,
            "sha256": sha256_file(ext_pdf),
            "line_count": None,
            "citation": "Balasubramani et al., Bioinformation 22(3):1582-1592 (2026), PMID 42145347",
        }

    with MANIFEST_PATH.open("w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"\n[COMPLETE] Provenance manifest written to {MANIFEST_PATH.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
