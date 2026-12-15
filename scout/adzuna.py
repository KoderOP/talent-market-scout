"""Adzuna jobs API client: retries with backoff on 429/5xx/timeouts, and
normalises postings into a small flat dict. Never raises to the caller."""
from __future__ import annotations

import os
import time

import requests

BASE = "https://api.adzuna.com/v1/api/jobs"
COUNTRIES = {"gb", "us", "au", "br", "ca", "de", "fr", "in", "it", "mx", "nl",
             "nz", "pl", "sg", "za", "at", "ch", "es"}


def _slim(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": r.get("title", ""),
        "company": (r.get("company") or {}).get("display_name", ""),
        "location": (r.get("location") or {}).get("display_name", ""),
        "salary_min": r.get("salary_min"), "salary_max": r.get("salary_max"),
        "salary_is_predicted": r.get("salary_is_predicted"),
        "created": r.get("created"),
        "description": (r.get("description") or "")[:600],
        "url": r.get("redirect_url"),
    }


def search(what: str, where: str, country: str = "us", max_days_old: int = 30,
           max_results: int = 100, retries: int = 3, timeout: int = 20) -> dict:
    """Return {"postings": [...], "total": int|None, "error": str|None}."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"postings": [], "total": None, "error": "ADZUNA_APP_ID/ADZUNA_APP_KEY not set"}
    country = country.lower()
    if country not in COUNTRIES:
        return {"postings": [], "total": None, "error": f"unsupported country '{country}'"}
    postings, total, err = [], None, None
    per_page = 50
    for page in range(1, (max_results + per_page - 1) // per_page + 1):
        params = {"app_id": app_id, "app_key": app_key, "results_per_page": per_page,
                  "what": what, "max_days_old": max_days_old, "content-type": "application/json"}
        if where:
            params["where"] = where
        data = None
        for attempt in range(retries):
            try:
                resp = requests.get(f"{BASE}/{country}/search/{page}", params=params, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    err = f"HTTP {resp.status_code}"
                    time.sleep(min(2 ** attempt, 8))
                    continue
                resp.raise_for_status()
                data, err = resp.json(), None
                break
            except (requests.Timeout, requests.ConnectionError) as e:
                err = f"{type(e).__name__}"
                time.sleep(min(2 ** attempt, 8))
            except Exception as e:  # 4xx, bad JSON
                err = f"{type(e).__name__}: {e}"[:200]
                break
        if data is None:
            break
        total = data.get("count", total)
        results = data.get("results") or []
        postings += [_slim(r) for r in results]
        if len(results) < per_page:
            break
    return {"postings": postings, "total": total, "error": err}
