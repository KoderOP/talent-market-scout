from datetime import datetime, timezone

from scout import analysis as A


def P(id, title="Data Analyst", company="Acme", loc="Bangalore", lo=None, hi=None, pred="0", created="2026-12-10T00:00:00Z"):
    return dict(id=id, title=title, company=company, location=loc, salary_min=lo,
                salary_max=hi, salary_is_predicted=pred, created=created, description="")


def test_dedupe_by_id_and_by_title_company_location():
    ps = [P("1"), P("1"), P("2", title="Data  Analyst!", company="ACME", loc="bangalore"), P("3", company="Other")]
    assert [p["id"] for p in A.dedupe(ps)] == ["1", "3"]


def test_relevance_requires_all_variant_tokens():
    v = ["Data Analyst", "Business Data Analyst"]
    assert A.is_relevant("Senior Data Analyst - Pricing", v)
    assert not A.is_relevant("Data Engineer", v)
    assert not A.is_relevant("Analyst", v)


def test_salary_hourly_annualised_ambiguous_and_predicted_excluded():
    assert A.annual_salary(P("1", lo=40, hi=60))[0] == 50 * 2080
    assert A.annual_salary(P("1", lo=900000, hi=1100000))[0] == 1_000_000
    assert A.annual_salary(P("1", lo=5000, hi=7000)) == (None, "ambiguous_period")
    assert A.annual_salary(P("1", lo=900000, hi=1100000, pred="1")) == (None, "predicted")
    assert A.annual_salary(P("1")) == (None, "none")


def test_compensation_stats_and_outlier_drop():
    ps = [P(str(i), lo=v, hi=v) for i, v in enumerate([500000, 600000, 700000, 800000, 900000, 60000000])]
    ps += [P("x"), P("y")]  # no pay
    c = A.compensation(ps, "INR")
    assert c["n_total"] == 8 and c["n_disclosed"] == 5 and c["outliers_dropped"] == 1
    assert c["median"] == 700000 and c["p25"] == 600000 and c["p75"] == 800000
    assert abs(c["disclosure_rate"] - 5 / 8) < 1e-9


def test_compensation_none_disclosed():
    c = A.compensation([P("1"), P("2")], "USD")
    assert c["n_disclosed"] == 0 and "median" not in c


def test_skill_aliases_merge_and_count_once_per_posting():
    per = {"1": ["Postgres", "PostgreSQL", "SQL"], "2": ["postgresql", "Python"], "3": ["py", "python3"]}
    d = dict(A.skill_counts(per))
    assert d["PostgreSQL"] == 2      # once per posting, variants merged
    assert d["Python"] == 2 and d["SQL"] == 1


def test_demand_recency_and_employers():
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    ps = [P("1", created="2026-12-12T00:00:00Z"), P("2", company="B", created="2026-10-01T00:00:00Z"),
          P("3", created="garbage")]
    d = A.demand(ps, 400, now)
    assert d["n_relevant"] == 3 and d["share_last_14d"] == 0.5 and d["top_employers"][0] == ("Acme", 2)


def test_confidence_thresholds():
    assert A.confidence(40, 50) == "High"
    assert A.confidence(40, 100) == "Medium"   # strong n but weak share
    assert A.confidence(12, 12) == "Medium"
    assert A.confidence(3, 3) == "Low"


def test_outlook_is_one_of_three():
    d = dict(n_relevant=300, total_available=900, share_last_14d=0.7, n_employers=60, top5_share=0.1)
    assert A.outlook(d, 8)[0] == "Hard to fill"
    d2 = dict(n_relevant=5, total_available=5, share_last_14d=0.1, n_employers=3, top5_share=0.9)
    assert A.outlook(d2, 2)[0] == "Favourable"


def test_guess_country():
    assert A.guess_country("Bangalore") == "in"
    assert A.guess_country("Austin, Texas") == "us"
    assert A.guess_country("Atlantis") is None
