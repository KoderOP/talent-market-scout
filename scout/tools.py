"""The jobs API as a LangChain tool, bound to the model in the fetch node."""
from langchain_core.tools import tool

from scout import adzuna


@tool
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30,
                max_results: int = 100) -> dict:
    """Search live job postings.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore". Empty string = whole country.
        country: two-letter Adzuna country code (in, us, gb, ca, au, de, ...).
        max_days_old: only postings newer than this many days.
        max_results: cap on postings to retrieve (<=200).
    """
    return adzuna.search(what, where, country, max_days_old, min(max_results, 200))
