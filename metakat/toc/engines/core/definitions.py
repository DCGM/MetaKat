from collections.abc import Mapping
from typing import Any

from metakat.engine_config import require_engine_name

from metakat.common.engines.registry import (
    EngineEntry,
    check_engine_requirements,
    resolve_engine_class,
)

from metakat.toc.engines.core.toc_core_engine import TocCoreEngine

_LOCATION = "Chapter core config"
_LABEL = "Chapter core engine"

# The pipeline engine itself needs nothing beyond the base dependencies; its
# requirements come from whichever stage implementations the config selects.
toc_core_engines = {
    'toc_core_engine_pipeline': EngineEntry(
        module='metakat.toc.engines.core.toc_core_engine_pipeline',
        attribute='TocPipelineCoreEngine',
    ),
}

def load_toc_core_engine(config: Mapping[str, Any]) -> TocCoreEngine:
    core_engine_class, engine_config = resolve_engine_class(
        toc_core_engines,
        config,
        _LOCATION,
        _LABEL,
    )
    return core_engine_class(engine_config)


def check_toc_core_engine(config: Mapping[str, Any]) -> None:
    """Verify the configured chapter core engine and its stages are available."""
    check_engine_requirements(
        toc_core_engines,
        config,
        _LOCATION,
        _LABEL,
    )

    name = require_engine_name(config, _LOCATION)
    if name != 'toc_core_engine_pipeline':
        return

    # Importing the pipeline module is cheap now that stages are deferred, and
    # it is the only place that knows which stage implementations exist.
    from metakat.toc.engines.core.toc_core_engine_pipeline import (
        check_toc_pipeline_stages,
    )

    check_toc_pipeline_stages(config)
