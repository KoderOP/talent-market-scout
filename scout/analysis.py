"""Deterministic analysis. Every number in the brief is computed here from
postings, never by the LLM."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD",
            "de": "EUR", "fr": "EUR", "nl": "EUR", "sg": "SGD", "nz": "NZD",
            "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR", "it": "EUR",
            "es": "EUR", "at": "EUR", "ch": "CHF"}

# ---- dedupe ---------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")))
        pid = str(p.get("id", ""))
        if (pid and pid in seen_ids) or key in seen_keys:
            continue
        seen_ids.add(pid)
        seen_keys.add(key)
        out.append(p)
    return out

# ---- relevance ------------------------------------------------------------
_STOP = {"and", "or", "the", "of", "for", "a", "in", "at", "to", "sr", "jr"}


def _tokens(s: str) -> set[str]:
    return {t for t in _norm(s).split() if t not in _STOP and len(t) > 1}


def is_relevant(posting_title: str, title_variants: list[str]) -> bool:
    """Relevant if the posting title contains all tokens of at least one variant."""
    pt = _tokens(posting_title)
    return any(v and _tokens(v) <= pt for v in title_variants)

# ---- salary ---------------------------------------------------------------

def annual_salary(p: dict) -> tuple[Optional[float], Optional[str]]:
    """Return (annual midpoint, reason_excluded). Predicted salaries (Adzuna's
    own estimates) are treated as undisclosed. Hourly-looking numbers are
    annualised; ambiguous monthly-looking numbers are excluded, not guessed."""
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if p.get("salary_is_predicted") in (True, 1, "1"):
        return None, "predicted"
    vals = [v for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, "none"
    mid = sum(vals) / len(vals)
    if mid < 500:       # looks hourly
        return mid * 2080, None
    if mid < 15000:     # ambiguous: monthly? thousands? don't guess
        return None, "ambiguous_period"
    return mid, None


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * q
    f, c = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compensation(postings: list[dict], currency: str) -> dict:
    vals, excluded = [], Counter()
    for p in postings:
        v, why = annual_salary(p)
        if v is None:
            excluded[why] += 1
        else:
            vals.append(v)
    out = {"currency": currency, "period": "annual", "n_disclosed": 0,
           "n_total": len(postings), "disclosure_rate": 0.0,
           "excluded": dict(excluded), "outliers_dropped": 0}
    if vals:  # drop gross outliers relative to the median
        med = statistics.median(vals)
        kept = [v for v in vals if 0.2 * med <= v <= 5 * med]
        out["outliers_dropped"] = len(vals) - len(kept)
        vals = kept
    if not vals:
        return out
    s = sorted(vals)
    out.update(n_disclosed=len(s), disclosure_rate=len(s) / len(postings),
               median=round(statistics.median(s)), p25=round(_quantile(s, .25)),
               p75=round(_quantile(s, .75)))
    return out

# ---- skills ---------------------------------------------------------------
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js",
    "nodejs": "Node.js", "node.js": "Node.js", "ts": "TypeScript",
    "typescript": "TypeScript", "py": "Python", "python3": "Python",
    "python": "Python", "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "sql server": "SQL Server",
    "mssql": "SQL Server", "ml": "Machine Learning",
    "machine learning": "Machine Learning", "tableau": "Tableau", "sql": "SQL",
    "mysql": "MySQL", "react.js": "React", "reactjs": "React", "react": "React",
}


def normalise_skill(s: str) -> str:
    k = re.sub(r"\s+", " ", (s or "").strip().lower())
    return ALIASES.get(k, s.strip() if s else "")


def skill_counts(per_posting: dict[str, list[str]]) -> list[tuple[str, int]]:
    """Counted once per posting, after alias merging."""
    c: Counter = Counter()
    for skills in per_posting.values():
        c.update({normalise_skill(s) for s in skills if s and s.strip()})
    return c.most_common()

# ---- demand ---------------------------------------------------------------

def _age_days(p: dict, now: datetime) -> Optional[float]:
    try:
        d = datetime.fromisoformat(str(p.get("created")).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return max((now - d).total_seconds() / 86400, 0)
    except Exception:
        return None


def demand(postings: list[dict], total_available: Optional[int], now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p, now) for p in postings) if a is not None]
    emp = Counter(p.get("company") for p in postings if p.get("company"))
    n = len(postings)
    return {
        "n_relevant": n, "total_available": total_available,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "share_last_14d": round(sum(a <= 14 for a in ages) / len(ages), 2) if ages else None,
        "n_employers": len(emp),
        "top_employers": emp.most_common(5),
        "top5_share": round(sum(c for _, c in emp.most_common(5)) / n, 2) if n else None,
    }

# ---- confidence & outlook -------------------------------------------------
# Thresholds (documented in README): High needs >=30 postings AND >=60% of the
# sample behind the claim; Medium needs >=10 postings; else Low.
HIGH_N, MEDIUM_N, HIGH_SHARE = 30, 10, 0.60


def confidence(n_behind: int, n_sample: int) -> str:
    if n_sample and n_behind >= HIGH_N and n_behind / n_sample >= HIGH_SHARE:
        return "High"
    if n_behind >= MEDIUM_N:
        return "Medium"
    return "Low"


def outlook(dem: dict, skills_per_posting: float) -> tuple[str, str]:
    """Heuristic from demand-side proxies only (no supply data is available).
    Scores 0-4; see README 'Known limitations'."""
    pts, why = 0, []
    tot = dem.get("total_available") or dem["n_relevant"]
    if tot >= 500:
        pts += 1; why.append(f"{tot} matching postings")
    f = dem.get("share_last_14d")
    if f is not None and f >= 0.5:
        pts += 1; why.append(f"{round(f*100)}% posted in last 14 days")
    if skills_per_posting >= 6:
        pts += 1; why.append(f"~{skills_per_posting:.0f} skills asked per posting")
    if dem.get("top5_share") is not None and dem["top5_share"] < 0.35 and dem["n_employers"] >= 15:
        pts += 1; why.append(f"{dem['n_employers']} different employers competing")
    rating = "Favourable" if pts <= 1 else "Competitive" if pts == 2 else "Hard to fill"
    reason = ("; ".join(why) if why else "low volume and little employer competition") + \
        f" (demand-side heuristic, score {pts}/4)"
    return rating, reason


# ---- location -> country (deterministic fallback when the planner LLM fails)
_PLACES = {
    "in": ["india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai", "kolkata", "gurgaon", "gurugram", "noida", "ahmedabad"],
    "us": ["usa", "united states", "texas", "california", "new york", "seattle", "austin", "boston", "chicago", "florida", "san francisco"],
    "gb": ["uk", "united kingdom", "england", "london", "manchester", "scotland", "birmingham"],
    "ca": ["canada", "toronto", "vancouver", "ontario", "montreal"],
    "au": ["australia", "sydney", "melbourne", "brisbane"],
    "de": ["germany", "berlin", "munich"], "fr": ["france", "paris"],
    "nl": ["netherlands", "amsterdam"], "sg": ["singapore"],
}


def guess_country(location: str):
    loc = _norm(location)
    for code, names in _PLACES.items():
        if any(re.search(rf"\b{re.escape(n)}\b", loc) for n in names):
            return code
    return None
