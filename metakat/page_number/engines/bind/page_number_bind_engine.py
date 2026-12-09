import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from metakat.page_number.engines.core.definitions import (
    load_page_number_core_engine,
)
from metakat.schemas.base_objects import MetakatIO
from metakat.engine_config import require_config_mapping, require_engine_name, require_known_keys


logger = logging.getLogger(__name__)


class PageNumberBindEngine(ABC):
    # The settings the binder accepts; a binder that reads more extends it.
    CONFIG_KEYS = frozenset({"name"})

    def __init__(
        self,
        config: Mapping[str, Any],
        core_config: Mapping[str, Any],
    ):
        self.config = require_config_mapping(config, "Page-number bind config")
        self.name = require_engine_name(self.config, "Page-number bind config")
        require_known_keys(self.config, self.CONFIG_KEYS, "Page-number bind config")
        self.core_engine = load_page_number_core_engine(core_config)
        logger.info("Loaded page number bind engine: %s", self.name)

    @abstractmethod
    def process(
        self,
        batch_dir: str,
        metakat_io: MetakatIO,
    ) -> MetakatIO:
        """The preliminary pass, before the page-type stage: plain numbers only."""

    def process_final(
        self,
        batch_dir: str,
        metakat_io: MetakatIO,
    ) -> MetakatIO:
        """The final pass, after the page-type stage, which supersedes the preliminary numbers.

        An engine without a final pass leaves the preliminary result as it is."""
        return metakat_io
