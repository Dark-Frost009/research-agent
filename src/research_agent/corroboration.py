"""How many different websites support each cited claim.

"Verified" means a claim's quote really exists in its evidence and supports
it. It does not mean the source is right: the live evaluation found one blog's
mistake repeated, with a valid citation, in every verified answer to the same
question. A claim that only one website supports deserves a visible hint.

This module counts websites deterministically from trusted data only:

- a citation's own ``evidence_ids`` (proven by the quote checks), and
- its ``corroborated_by`` evidence IDs (other excerpts the verifier said also
  support the claim; Python already checked they are real).

Each piece of evidence belongs to a Source, and each Source has a hostname.
A site is that hostname with a leading ``www.`` removed, so
``www.example.com`` and ``example.com`` count once, while
``en.wikipedia.org`` and ``de.wikipedia.org`` count twice. Pages copied from
one site to another still count as different sites; this is a hint about thin
support, not a fact check.

Missing references are skipped rather than raised, so a label can only ever
show fewer sites than the truth, never more.
"""

from collections.abc import Iterable, Mapping

from research_agent.models.schemas import Citation, Evidence, Source


def site_name(domain: str) -> str:
    """Normalize a Source hostname for counting: lower case, no ``www.``."""
    name = domain.strip().lower().rstrip('.')
    return name[4:] if name.startswith('www.') and len(name) > 4 else name


def supporting_sites(
    citation: Citation,
    evidence_by_id: Mapping[str, Evidence],
    sources_by_id: Mapping[str, Source],
) -> list[str]:
    """Return the sorted, distinct sites whose evidence supports the claim."""
    sites: set[str] = set()
    for evidence_id in [*citation.evidence_ids, *citation.corroborated_by]:
        evidence = evidence_by_id.get(evidence_id)
        source = sources_by_id.get(evidence.source_id) if evidence is not None else None
        if source is not None:
            sites.add(site_name(source.domain))
    return sorted(sites)


def site_counts(
    citations: Iterable[Citation],
    evidence: Iterable[Evidence],
    sources: Iterable[Source],
) -> dict[str, int]:
    """Map each citation ID to its number of supporting sites."""
    evidence_by_id = {item.id: item for item in evidence}
    sources_by_id = {item.id: item for item in sources}
    return {
        citation.id: len(supporting_sites(citation, evidence_by_id, sources_by_id))
        for citation in citations
    }


def support_label(count: int) -> str:
    """Neutral display text. It states a count; it never claims a verdict."""
    if count <= 1:
        return 'Supported by 1 site'
    return f'Supported by {count} sites'
