"""Retrieve article-level bibliographic identifiers from NCBI PubMed XML, backfill online dates via Crossref, and verify ClinicalTrials.gov records."""
import csv
import json
import xml.etree.ElementTree as ET
from primary import ROOT, eutil, fetch

IDS = """
39368841 41537382 42775060 42723281 17693179 42925733
29653686 38694233 43116167 39513367 37770764 30297904
42298102 43050731 41990466 41387948 41308641 42587037
28132689 22549968 31118288 31076506 27049649 11718561
14568534 15557004
""".split()

NCTS = [
    "NCT05099640", "NCT05166161", "NCT00104247", "NCT01819727",
    "NCT01889862", "NCT03694353", "NCT05781399", "NCT06971731",
    "NCT04534842", "NCT05764239", "NCT04480567", "NCT03952156",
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
    try:
        payload = json.loads(fetch(f"https://api.crossref.org/works/{doi}", f"crossref/{pmid}.json").read_text())
    except Exception:
        return ""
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
            online_date = _pubdate_iso(date) or entrez_dt
            online_source = "PubMed PubDate/Entrez"

        journal_issue = art.find("Journal/JournalIssue")
        vol = journal_issue.findtext("Volume") or "" if journal_issue is not None else ""
        iss = journal_issue.findtext("Issue") or "" if journal_issue is not None else ""
        rows[pmid] = {
            "pmid": pmid,
            "doi": doi,
            "first_author": first_name,
            "title": "".join(art.find("ArticleTitle").itertext()),
            "journal": art.findtext("Journal/ISOAbbreviation") or "",
            "volume": vol,
            "issue": iss,
            "issue_date": " ".join(x.text or "" for x in date) if date is not None else "",
            "online_date": online_date,
            "online_date_source": online_source,
            "pubmed_status": status,
        }
    missing = [i for i in IDS if i not in rows]
    if missing:
        raise ValueError(f"PubMed did not return {missing}")
    with (ROOT / "pah_primary_literature.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[IDS[0]]))
        writer.writeheader()
        writer.writerows(rows[i] for i in IDS)

    ct_verified = 0
    for nct in NCTS:
        payload = json.loads(fetch(f"https://clinicaltrials.gov/api/v2/studies/{nct}", f"ctgov/{nct}.json").read_text())
        ps = payload.get("protocolSection", {})
        if ps.get("identificationModule", {}).get("nctId") != nct:
            raise ValueError(f"CT.gov mismatch for {nct}")
        st = ps.get("statusModule", {}).get("overallStatus", "")
        hr = payload.get("hasResults", False)
        print(f"  CT.gov {nct}: status={st} hasResults={hr}")
        ct_verified += 1
    print(f"Verified {len(IDS)} PubMed records -> pah_primary_literature.csv and {ct_verified} CT.gov records")
    for i in IDS:
        r = rows[i]
        print(f"  {r['pmid']} | {r['doi']:34s} | {r['first_author']:18s} | {r['journal']} {r['volume']}({r['issue']}) | issue={r['issue_date']:14s} | online={r['online_date']}")


if __name__ == "__main__":
    main()
