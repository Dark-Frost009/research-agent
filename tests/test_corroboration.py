"""Counting the websites that support each claim: pure, offline."""
import pytest

from research_agent.corroboration import site_counts, site_name, support_label, supporting_sites
from research_agent.models.schemas import Citation, Evidence, Source


def source(source_id, domain):
    return Source(id=source_id, url=f'https://{domain}/page', domain=domain)


def evidence(evidence_id, source_id):
    return Evidence(id=evidence_id, source_id=source_id, excerpt='Some excerpt text.')


SOURCES = {s.id: s for s in [
    source('s_blog', 'witestlab.poly.edu'),
    source('s_wiki', 'en.wikipedia.org'),
    source('s_wiki_de', 'de.wikipedia.org'),
    source('s_www', 'www.cellstream.com'),
    source('s_bare', 'cellstream.com'),
]}
EVIDENCE = {e.id: e for e in [
    evidence('e_blog1', 's_blog'), evidence('e_blog2', 's_blog'),
    evidence('e_wiki', 's_wiki'), evidence('e_wiki_de', 's_wiki_de'),
    evidence('e_www', 's_www'), evidence('e_bare', 's_bare'),
]}


def cite(own, also=()):
    return Citation(id='c1', claim_text='A claim.', evidence_ids=list(own), corroborated_by=list(also))


@pytest.mark.parametrize('domain, expected', [
    ('www.example.com', 'example.com'),
    ('WWW.Example.COM', 'example.com'),
    ('example.com.', 'example.com'),
    ('en.wikipedia.org', 'en.wikipedia.org'),
    ('www', 'www'),
    ('wwwexample.com', 'wwwexample.com'),
])
def test_site_name(domain, expected):
    assert site_name(domain) == expected


def test_one_site_even_with_several_excerpts_from_it():
    assert supporting_sites(cite(['e_blog1'], ['e_blog2']), EVIDENCE, SOURCES) == ['witestlab.poly.edu']


def test_corroboration_from_other_sites_is_counted():
    sites = supporting_sites(cite(['e_blog1'], ['e_wiki', 'e_wiki_de']), EVIDENCE, SOURCES)
    assert sites == ['de.wikipedia.org', 'en.wikipedia.org', 'witestlab.poly.edu']


def test_www_and_bare_host_count_once():
    assert supporting_sites(cite(['e_www'], ['e_bare']), EVIDENCE, SOURCES) == ['cellstream.com']


def test_repeats_and_own_evidence_listed_again_are_harmless():
    assert supporting_sites(cite(['e_blog1'], ['e_blog1', 'e_blog1']), EVIDENCE, SOURCES) == ['witestlab.poly.edu']


def test_missing_references_only_lower_the_count():
    assert supporting_sites(cite(['e_blog1'], ['e_unknown']), EVIDENCE, SOURCES) == ['witestlab.poly.edu']
    orphan = {**EVIDENCE, 'e_orphan': evidence('e_orphan', 's_missing')}
    assert supporting_sites(cite(['e_blog1'], ['e_orphan']), orphan, SOURCES) == ['witestlab.poly.edu']


def test_reports_saved_before_corroboration_count_only_their_own_evidence():
    old = Citation.model_validate({'id': 'c1', 'claim_text': 'Old claim.', 'evidence_ids': ['e_blog1']})
    assert old.corroborated_by == []
    assert supporting_sites(old, EVIDENCE, SOURCES) == ['witestlab.poly.edu']


def test_site_counts_per_citation():
    citations = [
        Citation(id='c1', claim_text='One.', evidence_ids=['e_blog1']),
        Citation(id='c2', claim_text='Two.', evidence_ids=['e_blog1'], corroborated_by=['e_wiki']),
    ]
    assert site_counts(citations, EVIDENCE.values(), SOURCES.values()) == {'c1': 1, 'c2': 2}


@pytest.mark.parametrize('count, text', [
    (0, 'Supported by 1 site'), (1, 'Supported by 1 site'),
    (2, 'Supported by 2 sites'), (5, 'Supported by 5 sites'),
])
def test_support_label_is_neutral(count, text):
    assert support_label(count) == text
    assert 'wrong' not in text.lower() and 'unreliable' not in text.lower()
