"""Indication- and era-stratified OpenFDA FAERS and SPL label audit for AATD augmentation products and vorinostat."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import ssl
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from io import BytesIO
from itertools import combinations
from pathlib import Path

try:
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

from scipy.stats import false_discovery_control, fisher_exact

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "faers"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

API_EVENT = "https://api.fda.gov/drug/event.json"
API_LABEL = "https://api.fda.gov/drug/label.json"
UA = "SERPINA1-research/1.0"
_LAST_LIVE_TS = 0.0
LIVE_PACE_SECONDS = 0.65

PED_LT18_UPPER: dict[str, str] = {
    "800": "1.8",
    "801": "18",
    "802": "216",
    "803": "939.2142857142857",
    "804": "6574.5",
    "805": "157788",
}
PED_LT6_UPPER: dict[str, str] = {
    "800": "0.6",
    "801": "6",
    "802": "72",
    "803": "313.07142857142856",
    "804": "2191.5",
    "805": "52596",
}


class OpenFDARateLimitError(RuntimeError):
    def __init__(self, message: str, status: dict):
        super().__init__(message)
        self.status = status


def _build_ped_query(upper_map: dict[str, str]) -> str:
    clauses = [
        f"(patient.patientonsetage:[0 TO {hi}}} AND patient.patientonsetageunit:{unit})"
        for unit, hi in upper_map.items()
    ]
    return "(" + " OR ".join(clauses) + ")"


PED_LT18_Q = _build_ped_query(PED_LT18_UPPER)
PED_LT6_Q = _build_ped_query(PED_LT6_UPPER)


def _validate_openfda_payload(
    data: object, url: str, is_count_query: bool, source: str = "live"
) -> dict:
    """Validate OpenFDA JSON structure identically for both live and cached responses (12-branch schema guard)."""
    if not isinstance(data, dict):
        raise RuntimeError(f"Malformed {source} OpenFDA JSON (expected object) for {url}")
    if "error" in data:
        err_obj = (
            data["error"]
            if isinstance(data["error"], dict)
            else {"code": "UNKNOWN", "message": str(data["error"])}
        )
        code = str(err_obj.get("code", ""))
        msg = str(err_obj.get("message", ""))
        raise RuntimeError(f"OpenFDA {source} API error payload ({code}): {msg} for {url}")
    results = data.get("results")
    if not isinstance(results, list):
        raise RuntimeError(f"Malformed {source} OpenFDA response (missing list 'results') for {url}")
    if "meta" in data and not isinstance(data.get("meta"), dict):
        raise RuntimeError(f"Malformed {source} OpenFDA response (non-dict 'meta') for {url}")
    if is_count_query:
        for row in results:
            term = row.get("term") if isinstance(row, dict) else None
            valid_term = (
                isinstance(term, (str, int, float))
                and not isinstance(term, bool)
                and str(term).strip() != ""
            )
            if (
                not isinstance(row, dict)
                or not valid_term
                or type(row.get("count")) is not int
                or row["count"] < 0
            ):
                raise RuntimeError(f"Malformed {source} OpenFDA count row in response for {url}")
    else:
        meta = data.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError(f"Malformed {source} OpenFDA response (missing dict 'meta') for {url}")
        meta_res = meta.get("results")
        if not isinstance(meta_res, dict):
            raise RuntimeError(
                f"Malformed {source} OpenFDA response (missing dict 'meta.results') for {url}"
            )
        total = meta_res.get("total")
        if type(total) is not int or total < 0:
            raise RuntimeError(
                f"Missing non-negative integer meta.results.total in {source} OpenFDA response for {url}"
            )
    return data


def write_cache(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(payload, handle)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def fetch_json(
    url: str,
    retries: int = 10,
    use_cache: bool = True,
    opener=None,
    sleep_base: float = 2.0,
    cache_dir: Path | None = None,
    pace_seconds: float | None = None,
) -> dict:
    """Strict OpenFDA JSON fetcher with polite pacing and Retry-After backoff on HTTP 429/5xx."""
    global _LAST_LIVE_TS
    is_count_query = "count=" in urllib.parse.urlparse(url).query
    active_cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    cache_path = None
    if use_cache and (opener is None or cache_dir is not None):
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        cache_path = active_cache_dir / f"{key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Corrupt cached JSON at {cache_path} for {url}") from exc
            return _validate_openfda_payload(cached, url, is_count_query, source="cached")

    def default_open(req, timeout=30):
        return urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX)

    open_fn = opener if opener is not None else default_open
    eff_pace = (
        (0.0 if opener is not None else LIVE_PACE_SECONDS) if pace_seconds is None else pace_seconds
    )
    last_err = None

    for attempt in range(retries):
        if eff_pace > 0.0:
            now = time.monotonic()
            wait_s = eff_pace - (now - _LAST_LIVE_TS)
            if wait_s > 0:
                time.sleep(wait_s)
            _LAST_LIVE_TS = time.monotonic()

        request_url = url
        api_key = os.environ.get("OPENFDA_API_KEY", "").strip()
        if api_key and "api_key=" not in url:
            request_url += ("&" if "?" in url else "?") + "api_key=" + urllib.parse.quote(api_key)
        req = urllib.request.Request(request_url, headers={"User-Agent": UA})
        try:
            with open_fn(req, timeout=35) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Non-JSON HTTP 200 OpenFDA response for {url}") from exc
            validated = _validate_openfda_payload(data, url, is_count_query, source="live")
            if cache_path is not None:
                write_cache(cache_path, validated)
            return validated

        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            parsed_err = None
            try:
                parsed_obj = json.loads(body) if body else None
                if isinstance(parsed_obj, dict) and isinstance(parsed_obj.get("error"), dict):
                    parsed_err = parsed_obj["error"]
            except json.JSONDecodeError:
                parsed_err = None

            if parsed_err:
                code = str(parsed_err.get("code", ""))
                msg = str(parsed_err.get("message", ""))
                if exc.code == 404 and code == "NOT_FOUND" and "no matches found" in msg.lower():
                    zero = {"meta": {"results": {"total": 0}}, "results": []}
                    if cache_path is not None:
                        write_cache(cache_path, zero)
                    return zero
                if code == "NOT_FOUND" and exc.code != 404:
                    raise RuntimeError(
                        f"OpenFDA anomalous HTTP {exc.code} with NOT_FOUND payload ({msg}) for {url}"
                    )
                if code == "ENDPOINT_NOT_FOUND" or exc.code in (400, 403, 404):
                    raise RuntimeError(f"OpenFDA fatal HTTP {exc.code} ({code}): {msg} for {url}")

            if exc.code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"OpenFDA transient HTTP {exc.code}: {body[:200]}")
                ra = None
                ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
                if ra_hdr and str(ra_hdr).strip().isdigit():
                    ra = float(ra_hdr)
                elif ra_hdr:
                    try:
                        ra = max(
                            0.0,
                            (parsedate_to_datetime(ra_hdr) - datetime.now(timezone.utc)).total_seconds(),
                        )
                    except (ValueError, TypeError, OverflowError):
                        pass
                backoff = min(65.0, sleep_base * (2 ** min(attempt, 5)))
                if ra is not None and ra > 120:
                    status = {
                        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "endpoint": url.split("?")[0],
                        "query": url,
                        "http_status": exc.code,
                        "error_code": (parsed_err or {}).get("code", "OVER_RATE_LIMIT"),
                        "error_message": (parsed_err or {}).get("message", body[:240]),
                        "retry_after_seconds": int(round(ra)),
                    }
                    raise OpenFDARateLimitError(
                        f"OpenFDA Retry-After of {ra:.0f}s is outside the transient backoff window",
                        status,
                    )
                if ra is not None:
                    backoff = max(backoff, ra)
                time.sleep(backoff)
                continue
            raise RuntimeError(f"OpenFDA non-retryable HTTP {exc.code}: {body[:200]} for {url}") from exc

        except RuntimeError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(min(30.0, sleep_base * (attempt + 1)))

    raise RuntimeError(f"OpenFDA fetch exhausted {retries} retries for {url}: {last_err}")


def run_self_test() -> None:
    """Verify all 12 fetch_json error-handling, HTTP status, meta:null, count-row, 429 Retry-After, and cache-schema branches."""

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._b = payload

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def make_http_err(code: int, body: str, headers: dict | None = None):
        return urllib.error.HTTPError(
            "https://api.fda.gov/drug/event.json",
            code,
            "ERR",
            headers or {},
            BytesIO(body.encode("utf-8")),
        )

    nf_body = '{"error":{"code":"NOT_FOUND","message":"No matches found!"}}'

    # 1. Legitimate HTTP 404 NOT_FOUND with "no matches found" -> zero-count dict
    res0 = fetch_json(
        "https://api.fda.gov/drug/event.json?search=test&limit=1",
        use_cache=False,
        opener=lambda req, timeout=30: (_ for _ in ()).throw(make_http_err(404, nf_body)),
    )
    assert res0["meta"]["results"]["total"] == 0 and res0["results"] == []

    # 2. HTTP 200 containing NOT_FOUND error payload -> MUST raise RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: _FakeResp(nf_body.encode("utf-8")),
        )
        raise AssertionError("Should reject HTTP 200 NOT_FOUND")
    except RuntimeError:
        pass

    # 3. HTTP 400 with NOT_FOUND -> MUST raise RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: (_ for _ in ()).throw(make_http_err(400, nf_body)),
        )
        raise AssertionError("Should reject HTTP 400 NOT_FOUND")
    except RuntimeError:
        pass

    # 4. HTTP 500 with NOT_FOUND -> MUST raise RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: (_ for _ in ()).throw(make_http_err(500, nf_body)),
        )
        raise AssertionError("Should reject HTTP 500 NOT_FOUND")
    except RuntimeError:
        pass

    # 5. HTTP 404 ENDPOINT_NOT_FOUND -> MUST raise RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/bad.json?limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: (_ for _ in ()).throw(
                make_http_err(404, '{"error":{"code":"ENDPOINT_NOT_FOUND","message":"No endpoint"}}')
            ),
        )
        raise AssertionError("Should reject ENDPOINT_NOT_FOUND")
    except RuntimeError:
        pass

    # 6. HTTP 404 NOT_FOUND with unexpected message -> MUST raise RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: (_ for _ in ()).throw(
                make_http_err(404, '{"error":{"code":"NOT_FOUND","message":"Route missing"}}')
            ),
        )
        raise AssertionError("Should reject non-empty-match 404")
    except RuntimeError:
        pass

    # 7. HTTP 200 missing meta.results.total -> RuntimeError
    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            use_cache=False,
            opener=lambda req, timeout=30: _FakeResp(b'{"meta":{},"results":[]}'),
        )
        raise AssertionError("Should reject missing meta.results.total")
    except RuntimeError:
        pass

    # 8. HTTP 503 exhausted retries -> RuntimeError after exact retry count
    calls = {"n": 0}

    def opener_503(req, timeout=30):
        calls["n"] += 1
        raise make_http_err(503, '{"error":{"code":"SERVER_ERROR","message":"busy"}}')

    try:
        fetch_json(
            "https://api.fda.gov/drug/event.json?search=test&limit=1",
            retries=2,
            use_cache=False,
            opener=opener_503,
            sleep_base=0.005,
        )
        raise AssertionError("Should fail on exhausted 503 retries")
    except RuntimeError:
        assert calls["n"] == 2

    # 9. Valid HTTP 200 count= query without meta.results.total -> OK
    res_c = fetch_json(
        "https://api.fda.gov/drug/event.json?search=test&count=patient.reaction.reactionmeddrapt.exact",
        use_cache=False,
        opener=lambda req, timeout=30: _FakeResp(b'{"results":[{"term":"HEADACHE","count":7}]}'),
    )
    assert res_c["results"][0]["count"] == 7

    # 10. Malformed cached JSON -> RuntimeError
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        test_url = "https://api.fda.gov/drug/event.json?search=cachetest&limit=1"
        cache_file = tmp_path / f"{hashlib.sha256(test_url.encode('utf-8')).hexdigest()[:24]}.json"
        for bad_payload in [
            '{"results": []}',
            '{"meta": null, "results": []}',
            '{"meta": {"results": null}, "results": []}',
            nf_body,
            '{"meta": {"results": {"total": true}}, "results": []}',
        ]:
            cache_file.write_text(bad_payload, encoding="utf-8")
            try:
                fetch_json(test_url, use_cache=True, cache_dir=tmp_path)
                raise AssertionError(f"Should reject malformed cached JSON: {bad_payload}")
            except RuntimeError:
                pass

    # 11. Malformed count= rows -> RuntimeError
    for bad_count_payload in [
        {"results": [{"term": "HEADACHE", "count": "bad"}]},
        {"results": [{"term": None, "count": 5}]},
        {"results": [{"term": {}, "count": 5}]},
        {"meta": None, "results": [{"term": "HEADACHE", "count": 5}]},
    ]:
        try:
            fetch_json(
                "https://api.fda.gov/drug/event.json?search=test&count=patient.reaction.reactionmeddrapt.exact",
                use_cache=False,
                opener=lambda req, timeout=30, p=bad_count_payload: _FakeResp(
                    json.dumps(p).encode("utf-8")
                ),
            )
            raise AssertionError(f"Should reject malformed count= response: {bad_count_payload}")
        except RuntimeError:
            pass

    # 12. HTTP 429 transient backoff recovery -> succeeds on 2nd attempt
    calls_429 = {"n": 0}

    def opener_429_recover(req, timeout=30):
        calls_429["n"] += 1
        if calls_429["n"] == 1:
            raise make_http_err(
                429,
                '{"error":{"code":"OVER_RATE_LIMIT","message":"rate limit"}}',
                headers={"Retry-After": "0"},
            )
        return _FakeResp(b'{"meta":{"results":{"total":42}},"results":[]}')

    res_429 = fetch_json(
        "https://api.fda.gov/drug/event.json?search=test429&limit=1",
        retries=3,
        use_cache=False,
        opener=opener_429_recover,
        sleep_base=0.005,
    )
    assert res_429["meta"]["results"]["total"] == 42 and calls_429["n"] == 2

    print(
        "SELF-TEST PASSED: 12/12 PASS. All 12 fetch_json HTTP/404/200/400/500/503/429, meta:null, count-term/row, and cache-schema branches verified."
    )


def or_and_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float, float, float | None]:
    """Two-sided exact Fisher p-value, Woolf/Haldane-Anscombe OR & 95% CI, and proportion ratio (PR)."""
    _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    n1, n2 = a + b, c + d
    p1 = a / n1 if n1 > 0 else 0.0
    p2 = c / n2 if n2 > 0 else 0.0
    pr = (p1 / p2) if p2 > 0 else None
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    odds_ratio = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(odds_ratio) - 1.96 * se)
    ci_hi = math.exp(math.log(odds_ratio) + 1.96 * se)
    return odds_ratio, ci_lo, ci_hi, float(pval), pr


def _to_es_float32(raw: object) -> float | None:
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    try:
        f32 = struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return None
    return f32 if math.isfinite(f32) else None


def _is_pediatric_report(rec: dict, upper_map: dict[str, str] = PED_LT18_UPPER) -> bool:
    patient = rec.get("patient", {})
    raw = patient.get("patientonsetage")
    unit = str(patient.get("patientonsetageunit") or "").strip()
    if raw is None or unit not in upper_map:
        return False
    val32 = _to_es_float32(raw)
    hi32 = _to_es_float32(upper_map[unit])
    if val32 is None or hi32 is None:
        return False
    return 0.0 <= val32 < hi32


START, END = "20260101", "20261207"
DRUGS = {
    "prolastin": {
        "generics": ["ALPHA-1-PROTEINASE INHIBITOR (HUMAN)"],
        "products": ["PROLASTIN", "PROLASTIN-C", "PROLASTIN C", "PROLASTIN-C LIQUID"],
        "brands": ["PROLASTIN-C", "PROLASTIN"],
    },
    "zemaira": {
        "generics": ["ALPHA-1-PROTEINASE INHIBITOR (HUMAN)"],
        "products": ["ZEMAIRA", "RESPREEZA"],
        "brands": ["ZEMAIRA"],
    },
    "glassia": {
        "generics": ["ALPHA-1-PROTEINASE INHIBITOR (HUMAN)"],
        "products": ["GLASSIA"],
        "brands": ["GLASSIA"],
    },
    "aralast": {
        "generics": ["ALPHA-1-PROTEINASE INHIBITOR (HUMAN)"],
        "products": ["ARALAST", "ARALAST NP"],
        "brands": ["ARALAST NP", "ARALAST"],
    },
    "vorinostat": {
        "generics": ["VORINOSTAT"],
        "products": ["VORINOSTAT", "ZOLINZA"],
        "brands": ["ZOLINZA"],
    },
}

ENDPOINTS = {
    "PT Alanine aminotransferase increased": ["ALANINE AMINOTRANSFERASE INCREASED"],
    "PT Dyspnoea": ["DYSPNOEA"],
    "PT Headache": ["HEADACHE"],
    "PT Anaphylactic reaction": ["ANAPHYLACTIC REACTION"],
    "PT Infusion related reaction": ["INFUSION RELATED REACTION"],
    "PT Pulmonary embolism": ["PULMONARY EMBOLISM"],
    "Hepatic injury composite": [
        "ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED",
        "HEPATIC ENZYME INCREASED", "DRUG-INDUCED LIVER INJURY", "HEPATIC FAILURE",
        "HEPATITIS", "HEPATIC CIRRHOSIS", "HYPERBILIRUBINAEMIA",
    ],
    "Hypersensitivity and infusion-reaction composite": [
        "ANAPHYLACTIC REACTION", "ANAPHYLACTOID REACTION", "HYPERSENSITIVITY",
        "INFUSION RELATED REACTION", "URTICARIA", "ANGIOEDEMA", "BRONCHOSPASM",
    ],
    "Thromboembolic composite": [
        "PULMONARY EMBOLISM", "DEEP VEIN THROMBOSIS", "THROMBOSIS",
        "VENOUS THROMBOSIS", "CEREBROVASCULAR ACCIDENT", "MYOCARDIAL INFARCTION",
    ],
    "PT Ear pain": ["EAR PAIN"],
    "PT Dental caries": ["DENTAL CARIES"],
    "Death flag": [],
    "Serious flag": [],
}

CO = {
    "Inhaled COPD therapies": ["tiotropium", "umeclidinium", "fluticasone", "budesonide", "albuterol", "salbutamol"],
    "Systemic corticosteroids": ["prednisone", "prednisolone", "methylprednisolone", "dexamethasone"],
    "Anticoagulants": ["warfarin", "apixaban", "rivaroxaban", "enoxaparin", "heparin"],
    "Autophagy or chaperone probes": ["carbamazepine", "ursodiol", "ursodeoxycholic acid", "sirolimus"],
}

LABEL_FIELDS = [
    "boxed_warning", "warnings_and_cautions", "warnings", "contraindications",
    "drug_interactions", "adverse_reactions", "use_in_specific_populations", "indications_and_usage",
]


def _clause(field: str, value: str) -> str:
    return f'{field}:"{value}"'


def drug_queries(drug: str, start: str = START, end: str = END) -> list[str]:
    spec = DRUGS[drug]
    brand_only = "(" + " OR ".join(_clause("patient.drug.openfda.brand_name", b) for b in spec["brands"]) + ")"
    parts = [_clause("patient.drug.medicinalproduct", p) for p in spec["products"]]
    parts += [_clause("patient.drug.openfda.brand_name", b) for b in spec["brands"]]
    if drug == "vorinostat":
        parts += [_clause("patient.drug.openfda.generic_name", g) for g in spec["generics"]]
    union = "(" + " OR ".join(parts) + ")"
    return [f"({q}) AND receivedate:[{start} TO {end}]" for q in (brand_only, union)]


def request_event(search: str, **params) -> dict:
    return fetch_json(API_EVENT + "?" + urllib.parse.urlencode(dict(search=search, **params)))


def entry_hit(drug: dict, spec: dict, key: str) -> bool:
    blob = " ".join([drug["product"], *drug["brands"], *(drug["generics"] if key == "vorinostat" else [])]).lower()
    terms = spec["products"] + spec["brands"] + (spec["generics"] if key == "vorinostat" else [])
    for raw in terms:
        if re.search(r"(?<![a-z0-9])" + re.escape(raw.lower()) + r"(?![a-z0-9])", blob):
            return True
    return False


def is_aatd(text: str) -> bool:
    return any(tok in text for tok in ("antitrypsin", "anti-trypsin", "aatd", "alpha-1", "alpha 1", "emphysema"))


def word_hit(blob: str, words: list[str]) -> bool:
    return any(re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", blob) for word in words)


def compact(record: dict) -> dict:
    patient = record["patient"]
    drugs = []
    for drug in patient["drug"]:
        annotated = drug.get("openfda") or {}
        drugs.append({
            "product": drug.get("medicinalproduct") or "",
            "generics": list(annotated.get("generic_name") or []),
            "brands": list(annotated.get("brand_name") or []),
            "indication": (drug.get("drugindication") or "").lower(),
            "role": str(drug.get("drugcharacterization") or ""),
        })
    return {
        "patient": {k: patient.get(k) for k in ("patientonsetage", "patientonsetageunit")},
        "receivedate": record["receivedate"],
        "drugs": drugs,
        "pts": frozenset(x["reactionmeddrapt"].upper() for x in patient["reaction"]),
        "serious": record.get("serious"),
        "death": record.get("seriousnessdeath"),
        "version": int(record["safetyreportversion"]),
    }


def roles_for(rec: dict, drug: str) -> dict:
    hits = [d for d in rec["drugs"] if entry_hit(d, DRUGS[drug], drug)]
    roles = sorted({d["role"] for d in hits if d["role"]})
    return {
        "matched": bool(hits),
        "roles": "|".join(roles),
        "suspect": "1" in roles,
        "concomitant_only": bool(hits) and "1" not in roles,
        "aatd": any(is_aatd(d["indication"]) for d in hits),
    }


def acquire(drugs: list[str], windows: dict | None = None):
    arms, counts, reports = {}, {}, {}
    for drug in drugs:
        start, end = (windows or {}).get(drug, (START, END))
        brand_q, union = drug_queries(drug, start, end)
        counts[drug] = request_event(brand_q, limit=1)["meta"]["results"]["total"]
        lookup = request_event(union, limit=1)["meta"]
        total = lookup["results"]["total"]

        def reduce_pages(reverse: bool, total: int = total, union: str = union):
            latest, seen = {}, 0
            if total == 0:
                return latest, seen
            for skip in sorted(range(0, total, 100), reverse=reverse):
                page = request_event(union, sort="safetyreportid.exact:asc", limit=min(100, total - skip), skip=skip)
                assert page["meta"]["results"]["total"] == total
                rows = list(reversed(page["results"])) if reverse else page["results"]
                for record in rows:
                    key = record["safetyreportid"]
                    cand = compact(record)
                    seen += 1
                    old = latest.get(key)
                    if old and old["version"] == cand["version"] and old != cand:
                        raise ValueError(f"Conflicting records for {key} at version {cand['version']}")
                    if old is None or old["version"] < cand["version"]:
                        latest[key] = cand
            assert seen == total
            return latest, seen

        forward, _ = reduce_pages(False)
        backward, _ = reduce_pages(True)
        assert forward == backward
        for key, value in forward.items():
            if key in reports and reports[key] != value:
                raise ValueError(f"Report {key} disagrees across drug queries")
            reports[key] = value
        arms[drug] = set(forward)
        local = {key for key in arms[drug] if roles_for(reports[key], drug)["matched"]}
        if local != arms[drug]:
            raise ValueError((drug, "query rows not recovered locally", len(arms[drug]) - len(local)))
        print(drug, total, "unique", len(forward), lookup.get("last_updated"), flush=True)
    return arms, counts, reports


def first_approval(brand: str) -> tuple[str, str]:
    url = "https://api.fda.gov/drug/drugsfda.json?" + urllib.parse.urlencode({"search": f'products.brand_name:"{brand}"', "limit": 100})
    results = fetch_json(url)["results"]
    dates = [
        sub["submission_status_date"]
        for app in results
        for sub in app.get("submissions", [])
        if sub.get("submission_type") == "ORIG" and sub.get("submission_status") == "AP" and sub.get("submission_status_date")
    ]
    if not dates:
        raise ValueError(f"No original approval date for {brand}")
    return min(dates), url


def export(name: str, rows: list[dict]) -> None:
    tested = [r for r in rows if r.get("fisher_p") is not None]
    if tested:
        qvals = false_discovery_control([r["fisher_p"] for r in tested])
        for row, q in zip(tested, qvals):
            row["bh_q"] = float(q)
    if not rows:
        raise ValueError("No records")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (BASE_DIR / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def label_audit() -> dict:
    rows = []
    for drug, spec in DRUGS.items():
        for brand in spec["brands"]:
            try:
                approval, approval_url = first_approval(brand)
            except Exception:
                approval, approval_url = "", ""
            url = API_LABEL + "?" + urllib.parse.urlencode({"search": f'openfda.brand_name:"{brand}"', "sort": "effective_time:desc", "limit": 20})
            results = fetch_json(url)["results"]
            matches = [r for r in results if brand in [s.upper() for s in r.get("openfda", {}).get("brand_name", [])]]
            if not matches:
                continue
            newest = matches[0]["effective_time"]
            for record in matches:
                if record["effective_time"] != newest:
                    continue
                full = {field: "\n".join(record.get(field) or []) for field in LABEL_FIELDS}
                rows.append({
                    "drug": drug, "brand": brand, "first_us_approval": approval,
                    "approval_query": approval_url, "set_id": record["set_id"],
                    "effective_time": record["effective_time"], "query": url, **full,
                })
    if rows:
        export("faers_serpina1_label_audit.csv", rows)
    return {(r["drug"], r["brand"]): r["first_us_approval"] for r in rows}


def add_prop(row: dict, prefix: str, n: int, total: int) -> None:
    row[prefix + "_events"] = n
    row[prefix + "_total"] = total
    row[prefix + "_pct"] = (100.0 * n / total) if total else None


def proportion(section: str, arm: str, metric: str, n: int, total: int, **extra) -> dict:
    row = {"section": section, "arm_a": arm, "endpoint": metric, **extra}
    add_prop(row, "a", n, total)
    return row


def comparison(section, arm_a, arm_b, stratum, role_filter, ep, A, B, E):
    assert not A & B
    a, b = len(A & E), len(B & E)
    row = proportion(
        section, arm_a, ep, a, len(A),
        arm_b=arm_b, stratum=stratum, role_filter=role_filter,
        exact_terms=" | ".join(ENDPOINTS.get(ep, [])) or {"Death flag": "seriousnessdeath:1", "Serious flag": "serious:1"}.get(ep, " ".join(CO.get(ep, []))),
    )
    add_prop(row, "b", b, len(B))
    if A and B and (0 < a + b < len(A) + len(B)):
        odds, lo, hi, p, pr = or_and_ci(a, len(A) - a, b, len(B) - b)
        row.update(odds_ratio=odds, ci_lo=lo, ci_hi=hi, fisher_p=p, proportion_ratio=pr)
    return row


def analyze(arms, counts, reports, windows, label="2026"):
    flags = {"Death flag": "death", "Serious flag": "serious"}
    events = {
        name: ({k for k, r in reports.items() if r[flags[name]] == "1"} if name in flags else {k for k, r in reports.items() if r["pts"].intersection(terms)})
        for name, terms in ENDPOINTS.items()
    }
    exposures = {
        grp: {k for k, r in reports.items() if word_hit(" ".join(" ".join([d["product"], *d["generics"], *d["brands"]]) for d in r["drugs"]).lower(), words)}
        for grp, words in CO.items()
    }
    rows, ddi = [], []
    info = {drug: {key: roles_for(reports[key], drug) for key in ids} for drug, ids in arms.items()}
    restricted, suspect, suspect_aatd = {}, {}, {}
    for drug, ids in arms.items():
        brand_q, union = drug_queries(drug, *windows.get(drug, (START, END)))
        meta = info[drug]
        restricted[drug] = {k for k in ids if meta[k]["aatd"]}
        suspect[drug] = {k for k in ids if meta[k]["suspect"]}
        suspect_aatd[drug] = {k for k in ids if meta[k]["suspect"] and meta[k]["aatd"]}
        concomitant = {k for k in ids if meta[k]["concomitant_only"]}
        rows.append(proportion("Coverage", drug, "brand_only", counts[drug], len(ids), brand_query=brand_q, full_query=union, era=label))
        rows.append(proportion("Role", drug, "suspect", len(suspect[drug]), len(ids), era=label, drugcharacterization="1"))
        rows.append(proportion("Role", drug, "concomitant_only", len(concomitant), len(ids), era=label, drugcharacterization="not 1"))
        rows.append(proportion("Metadata", drug, "target-entry AATD/emphysema indication", len(restricted[drug]), len(ids), era=label))
        for name, limits in [("under 18", PED_LT18_UPPER), ("under 6", PED_LT6_UPPER)]:
            local = sum(_is_pediatric_report(reports[k], limits) for k in ids)
            indexed = request_event(union + " AND " + _build_ped_query(limits), limit=1)["meta"]["results"]["total"]
            if local != indexed:
                raise ValueError((drug, name, local, indexed))
            rows.append(proportion("Metadata", drug, name, local, len(ids), indexed_count=indexed, era=label))
        for ep, chosen in events.items():
            rows.append(proportion("Frequency", drug, ep, len(ids & chosen), len(ids), era=label))

    role_banks = {
        "any": {"all": arms, "target-entry AATD": restricted},
        "suspect": {"all": suspect, "target-entry AATD": suspect_aatd},
    }
    for a, b in combinations(arms, 2):
        for role_filter, bank in role_banks.items():
            for stratum, source in bank.items():
                overlap = source[a] & source[b]
                A, B = source[a] - overlap, source[b] - overlap
                for ep, chosen in events.items():
                    row = comparison("Comparison", a, b, stratum, role_filter, ep, A, B, chosen)
                    row["dual_reports_excluded"] = len(overlap)
                    row["era"] = label
                    rows.append(row)
                for ep, chosen in exposures.items():
                    ddi.append(comparison("Between drugs", a, b, stratum, role_filter, ep, A, B, chosen))
    for drug, ids in arms.items():
        for grp, chosen in exposures.items():
            ddi.append(proportion("Co-reporting", drug, grp, len(ids & chosen), len(ids), era=label, role_filter="any"))
            for ep in ("Hepatic injury composite", "Hypersensitivity and infusion-reaction composite", "Thromboembolic composite"):
                row = comparison("Within drug", f"{drug} with {grp}", f"{drug} without {grp}", "all", "any", ep, ids & chosen, ids - chosen, events[ep])
                row["era"] = label
                ddi.append(row)
    return rows, ddi


def main():
    try:
        # Single clean live probe before attempting full multi-endpoint pull
        probe_q, _ = drug_queries("prolastin")
        request_event(probe_q, limit=1)
        approvals = label_audit()
        glassia_date = approvals.get(("glassia", "GLASSIA"), "20100701")
        launch_end = (datetime.strptime(glassia_date, "%Y%m%d") + timedelta(days=364)).strftime("%Y%m%d")
        arms, counts, reports = acquire(list(DRUGS))
        rows, ddi = analyze(arms, counts, reports, {d: (START, END) for d in DRUGS}, label="2026")
        l_arms, l_counts, l_reports = acquire(["glassia"], {"glassia": (glassia_date, launch_end)})
        l_rows, l_ddi = analyze(l_arms, l_counts, l_reports, {"glassia": (glassia_date, launch_end)}, label="launch_365d")
        export("faers_serpina1_results.csv", rows + l_rows)
        export("faers_serpina1_ddi.csv", ddi + l_ddi)
        print("Live OpenFDA FAERS audit completed.")
    except OpenFDARateLimitError as exc:
        status_path = BASE_DIR / "openfda_rate_limit_status.json"
        status_path.write_text(json.dumps(exc.status, indent=2) + "\n", encoding="utf-8")
        print(f"OpenFDA rate-limited (HTTP {exc.status['http_status']}, Retry-After {exc.status['retry_after_seconds']}s); archived {status_path.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        run_self_test()
    else:
        main()
