# MetaKat

MetaKat reads digitized books and periodicals and describes them: it finds where each document begins and
ends, what every page is, what is printed on the title pages, and how the table of contents maps onto the
pages. Its output is structured, catalog-ready metadata (MetaKat JSON and NDK MODS records), so that people
describing a scanned collection can check and correct a proposal instead of typing everything by hand.

MetaKat runs as a web service at <https://metakat.smart.lib.cas.cz> (API documentation at
<https://metakat.smart.lib.cas.cz/docs>). The service is a deployment of [DocAPI](https://github.com/DCGM/DocAPI);
the MetaKat workers in this repository process the batches sent to it. Its results are checked and corrected
in [MetaCheck](https://github.com/LIBCAS/MetaCheck).

**The documentation is available on the [wiki](https://github.com/DCGM/MetaKat/wiki):**

- [User guide](https://github.com/DCGM/MetaKat/wiki/User-guide): what to send to MetaKat, how to send it and what comes back.
- [Deployment guide](https://github.com/DCGM/MetaKat/wiki/Deployment-guide): running your own MetaKat service.
- [Technical description](https://github.com/DCGM/MetaKat/wiki/Technical-description): how each stage of the pipeline works.
- [Datasets](https://github.com/DCGM/MetaKat/wiki/Datasets) and [Publications](https://github.com/DCGM/MetaKat/wiki/Publications).

MetaKat is an output of the project Smart digiline – machine learning for digitization of printed heritage
(ID: DH23P03OVV066), funded by the Ministry of Culture of the Czech Republic from the research programme NAKI III.
More info at <https://smart.lib.cas.cz/>.

Software MetaKat je výstupem projektu Smart digilinka – strojové učení pro digitalizaci tištěného dědictví
(ID: DH23P03OVV066) podpořeného z dotačního programu Ministerstva kultury ČR NAKI III. Více o projektu
<https://smart.lib.cas.cz/>.
