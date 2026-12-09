from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from metakat.biblio.engines.core.definitions import load_biblio_core_engine
from metakat.engine_config import require_config_mapping, require_engine_name, require_known_keys
from metakat.schemas.base_objects import MetakatIO

import logging


logger = logging.getLogger(__name__)


class BiblioBindEngine(ABC):
    # The settings the binder accepts; a binder that reads more extends it.
    CONFIG_KEYS = frozenset({"name"})

    def __init__(
        self,
        config: Mapping[str, Any],
        core_config: Mapping[str, Any],
    ):
        self.config = require_config_mapping(config, "Biblio bind config")
        self.name = require_engine_name(self.config, "Biblio bind config")
        require_known_keys(self.config, self.CONFIG_KEYS, "Biblio bind config")
        self.core_engine = load_biblio_core_engine(core_config)

        logger.info(f"Loaded biblio bind engine: {self.name}")

    @abstractmethod
    def process(self, batch_dir: str, metakat_io: MetakatIO) -> MetakatIO:
        pass
