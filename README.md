# MetaKat

In the digitization of books and periodicals, MetaKat reads their scans and describes them: it finds where each
document begins and ends, what every page is, the documents' bibliographic metadata, and how the table of contents
maps onto the pages. Its output is structured, catalog-ready metadata (MetaKat JSON and NDK MODS records), so that people
describing a scanned collection can check and correct a proposal instead of typing everything by hand.

MetaKat runs as a web service at <https://metakat.smart.lib.cas.cz> (API documentation at
<https://metakat.smart.lib.cas.cz/docs>). The service is a deployment of [DocAPI](https://github.com/DCGM/DocAPI);
the MetaKat workers in this repository process the batches sent to it. Its results are checked and corrected
in [MetaCheck](https://github.com/LIBCAS/MetaCheck).

**The documentation is available on the [wiki](https://github.com/DCGM/MetaKat/wiki), and as one PDF built from it,
the [MetaKat manual](docs/manual/MetaKat-manual.pdf), with the user guide and the technical documentation:**

- [User guide](https://github.com/DCGM/MetaKat/wiki/User-guide): what to send to MetaKat, how to send it and what comes back.
- [Deployment guide](https://github.com/DCGM/MetaKat/wiki/Deployment-guide): running your own MetaKat service.
- [Technical description](https://github.com/DCGM/MetaKat/wiki/Technical-description): how each stage of the pipeline works.
- [Datasets](https://github.com/DCGM/MetaKat/wiki/Datasets) and [Publications](https://github.com/DCGM/MetaKat/wiki/Publications).

## License

MetaKat's own code is under the [MIT License](LICENSE).

The worker images (`ghcr.io/dcgm/metakat-worker`) also contain third-party packages under their own licenses.
Two of them are under the GNU Affero General Public License v3: [Ultralytics](https://github.com/ultralytics/ultralytics),
which runs the YOLO detectors, and [PyMuPDF](https://github.com/pymupdf/PyMuPDF), which writes the interactive PDF. The
images as a whole are therefore distributed under AGPL-3.0; their complete source is this repository and the packages
pinned in `metakat/worker/docapi/docker/requirements*.lock`. This does not affect MetaKat's outputs, nor programs that
use MetaKat through its API.

The models are published on Hugging Face, each under the license on its model card: the YOLO detectors under AGPL-3.0,
the fine-tuned Qwen models under Apache-2.0, and the PERO OCR model under BSD-3-Clause.

## Funding

MetaKat is an output of the project Smart digiline – machine learning for digitization of printed heritage
(ID: DH23P03OVV066), funded by the Ministry of Culture of the Czech Republic from the research programme NAKI III.
More info at <https://smart.lib.cas.cz/>.

Software MetaKat je výstupem projektu Smart digilinka – strojové učení pro digitalizaci tištěného dědictví
(ID: DH23P03OVV066) podpořeného z dotačního programu Ministerstva kultury ČR NAKI III. Více o projektu
<https://smart.lib.cas.cz/>.
