from collections.abc import Mapping
from typing import Any

from metakat.engine_config import require_config_mapping, require_engine_name

from metakat.toc.engines.bind.toc_bind_engine_article import TocBindEngineArticle
from metakat.toc.engines.bind.toc_bind_engine import TocBindEngine
from metakat.toc.engines.bind.toc_bind_engine_base import TocBindEngineBase

toc_bind_engines = {
    'toc_bind_engine_article': TocBindEngineArticle,
    'toc_bind_engine_base': TocBindEngineBase,
}

def load_toc_bind_engine(
    bind_config: Mapping[str, Any],
    core_config: Mapping[str, Any],
) -> TocBindEngine:
    engine_config = require_config_mapping(bind_config, "Chapter bind config")
    name = require_engine_name(engine_config, "Chapter bind config")
    bind_engine_class = toc_bind_engines.get(name)
    if bind_engine_class is None:
        raise ValueError(f"Unknown chapter bind engine: {name}")

    return bind_engine_class(engine_config, core_config)
