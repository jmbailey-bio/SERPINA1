"""Retrieve article-level bibliographic identifiers from NCBI PubMed XML, backfill online dates via Crossref, and verify ClinicalTrials.gov records."""
import csv
import json
import xml.etree.ElementTree as ET
from primary import ROOT, eutil, fetch

IDS = """
26026936 27916480 35748699 38964420 40967767 38809792
42065867 43059419 42955916 42958433 40603521 41613853
42971508 41533577 40627447 42950352
33512066 33753261 41475648 41231946 40333971
27246852 38523412 21909074 10933492
""".split()

NCTS = [
    "NCT00261833", "NCT00670007", "NCT03946449", "NCT03945292", "NCT05677971",
    "NCT04474197", "NCT05643495", "NCT06738017", "NCT03636347", "NCT03679598",
    "NCT03815396", "NCT05856331", "NCT06405633", "NCT06389877", "NCT07193615",
]

MONTH_NUM = {
    "Jan": "01", "Feb": "02", "Mar": "03", "Apr": "04", "May": "05", "Jun": "06",
    "Jul": "07", "Aug": "08", "Sep": "09", "Oct": "10", "Nov": "11", "Dec": "12",
}


def _fmt_parts(parts):
    if not parts or len(parts) < 3:
        return ""
    return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"


def _crossref_online(pmid, doi):
    if not doi:
        return ""
    payload = json.loads(fetch(f"https://api.crossref.org/works/{doi}", f"crossref/{pmid}.json").read_text())
    msg = payload.get("message", {})
    po = (msg.get("published-online") or {}).get("date-parts") or [[]]
    return _fmt_parts(po[0])


def _entrez_date(article):
    for node in article.findall("./PubmedData/History/PubMedPubDate"):
        if node.attrib.get("PubStatus") == "entrez":
            y = node.findtext("Year")
            m = node.findtext("Month")
            d = node.findtext("Day")
            if y and m and d:
                return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
    return ""


def _pubdate_iso(date_el):
    if date_el is None:
        return ""
    y = date_el.findtext("Year")
    m = MONTH_NUM.get(date_el.findtext("Month") or "", "")
    d = date_el.findtext("Day")
    if y and m and d:
        return f"{int(y):04d}-{m}-{int(d):02d}"
    return ""


def main():
    path = eutil("efetch", "referenced.xml", db="pubmed", id=",".join(IDS), retmode="xml")
    rows = {}
    for article in ET.parse(path).findall("PubmedArticle"):
        citation = article.find("./MedlineCitation")
        art = citation.find("Article")
        pmid = citation.findtext("PMID")
        date = art.find("Journal/JournalIssue/PubDate")
        online = art.find("ArticleDate")
        status = article.findtext("./PubmedData/PublicationStatus") or ""
        doi = article.findtext("./PubmedData/ArticleIdList/ArticleId[@IdType='doi']") or ""
        first_au = art.find("AuthorList/Author")
        first_name = ""
        if first_au is not None:
            first_name = ((first_au.findtext("LastName") or "") + " " + (first_au.findtext("Initials") or "")).strip()

        pm_article_date = "-".join(x.text or "" for x in online) if online is not None else ""
        entrez_dt = _entrez_date(article)
        online_date = pm_article_date
        online_source = "PubMed ArticleDate" if pm_article_date else ""

        # Check Crossref when PubMed ArticleDate is absent OR later than PubMed Entrez (e.g. Wells ERJ PMID 40967767)
        if not online_date or (entrez_dt and entrez_dt < online_date):
            cr_dt = _crossref_online(pmid, doi)
            if cr_dt and (not online_date or cr_dt < online_date):
                online_date = cr_dt
                online_source = (
                    f"Crossref published-online (PubMed ArticleDate {pm_article_date})"
                    if pm_article_date
                    else "Crossref published-online"
                )
        if not online_date:
            # Exact YYYY-MM-DD PubDate/Entrez fallback (e.g. JCOPDF PMID 38809792)
            online_date = _pubdate_iso(date) or entrez_dt
            online_source = "PubMed PubDate/Entrez"

        rows[pmid] = {
            "pmid": pmid,
            "doi": doi,
            "first_author": first_name,
            "title": "".join(art.find("ArticleTitle").itertext()),
            "journal": art.findtext("Journal/ISOAbbreviation") or "",
            "issue_date": " ".join(x.text or "" for x in date) if date is not None else "",
            "online_date": online_date,
            "online_date_source": online_source,
            "pubmed_status": status,
        }
    missing = [i for i in IDS if i not in rows]
    if missing:
        raise ValueError(f"PubMed did not return {missing}")
    with (ROOT / "serpina1_primary_literature.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[IDS[0]]))
        writer.writeheader()
        writer.writerows(rows[i] for i in IDS)

    # Also cache and verify every referenced ClinicalTrials.gov v2 study record
    ct_verified = 0
    for nct in NCTS:
        payload = json.loads(fetch(f"https://clinicaltrials.gov/api/v2/studies/{nct}", f"ctgov/{nct}.json").read_text())
        if payload.get("protocolSection", {}).get("identificationModule", {}).get("nctId") != nct:
            raise ValueError(f"CT.gov mismatch for {nct}")
        ct_verified += 1
    print(f"Verified {len(IDS)} PubMed records -> serpina1_primary_literature.csv and {ct_verified} CT.gov records")


if __name__ == "__main__":
    main()
