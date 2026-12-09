from metakat.toc.download_articles.agriculturejournals.source import AgricultureJournalsSource
from metakat.toc.download_articles.common.cli import main
from metakat.toc.download_articles.cuni.source import CuniSource
from metakat.toc.download_articles.cvut_journals.source import CvutJournalsSource
from metakat.toc.download_articles.dikda.source import DikdaSource
from metakat.toc.download_articles.dml_cz.source import DmlCzSource
from metakat.toc.download_articles.journal_sites.source import JournalSitesSource
from metakat.toc.download_articles.knav.source import KnavSource
from metakat.toc.download_articles.landing_pages.source import LandingPagesSource
from metakat.toc.download_articles.muni_digilib.source import MuniDigilibSource
from metakat.toc.download_articles.muni_journals.source import MuniJournalsSource
from metakat.toc.download_articles.mzk.source import MzkSource
from metakat.toc.download_articles.national_museum.source import NationalMuseumSource
from metakat.toc.download_articles.nkp.source import NkpSource
from metakat.toc.download_articles.ojs_sites.source import OjsSitesSource
from metakat.toc.download_articles.upol.source import UpolSource

SOURCES = {
    "agriculturejournals": AgricultureJournalsSource,
    "cuni": CuniSource,
    "cvut_journals": CvutJournalsSource,
    "dikda": DikdaSource,
    "dml_cz": DmlCzSource,
    "journal_sites": JournalSitesSource,
    "knav": KnavSource,
    "landing_pages": LandingPagesSource,
    "muni_digilib": MuniDigilibSource,
    "muni_journals": MuniJournalsSource,
    "mzk": MzkSource,
    "national_museum": NationalMuseumSource,
    "nkp": NkpSource,
    "ojs_sites": OjsSitesSource,
    "upol": UpolSource,
}

if __name__ == "__main__":
    main(SOURCES)
