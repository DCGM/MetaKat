"""OCR extraction and the exact grouped statistics normalization used in training."""
from pathlib import Path

import numpy as np

from ._page_stats import (PageStats, PageStatsNormalization, alto_features, alto_text, parse_ocr,
                          reading_order_text, text_vector)


class AltoStatsEncoder:
    def __init__(self, normalization='fixed_v1', extra_groups=None):
        self.stats = PageStats(extra_groups=extra_groups)
        self.normalization = (True if normalization == 'fixed_v1'
                              else PageStatsNormalization.from_dict(normalization))
        self.names = self.stats.grouped_names()
        self.dim = len(self.names)

    def encode(self, paths, *, return_texts=True):
        values = np.zeros((len(paths), self.dim), np.float32)
        present = np.zeros(len(paths), bool)
        texts = [] if return_texts else None
        for i, path in enumerate(paths):
            if path is None:
                if return_texts:
                    texts.append(None)
                continue
            parsed = parse_ocr(Path(path).read_bytes())
            if parsed is None:
                raise ValueError(f'OCR has no Page element: {path}')
            if return_texts:
                texts.append(reading_order_text(parsed))
            full = np.asarray(text_vector(alto_text(parsed)) + alto_features(parsed), np.float32)
            # Training raw stats passed through the sparse FP16 store before grouping.
            full = full.astype(np.float16).astype(np.float32)[None]
            vector, names = self.stats.view(full, grouped=True, normalize=self.normalization)
            if tuple(names) != tuple(self.names) or not np.isfinite(vector).all():
                raise ValueError('Invalid grouped OCR statistics')
            values[i] = vector[0] / np.sqrt(self.dim)
            present[i] = True
        return values, present, texts

    @staticmethod
    def iter_texts(paths):
        """Read one OCR page at a time for the separate text modality pass (in reading order)."""
        for path in paths:
            if path is None:
                yield None
                continue
            parsed = parse_ocr(Path(path).read_bytes())
            if parsed is None:
                raise ValueError(f'OCR has no Page element: {path}')
            yield reading_order_text(parsed)

    def validate_feature_state(self, state, dims):
        expected = {
            'stats_names': list(self.names), 'stats_metadata': self.stats.metadata(),
            'normalization': ('fixed_v1' if self.normalization is True else self.normalization.to_dict()),
            'dense_normalization': 'l2_float32_eps_1e-12',
            'stats_block_scale': '1/sqrt(dim)', 'coordinate_normalization': 'clip_page_fractions_0_1',
            'modality_order': ['image', 'text', 'stats'], 'dims': dims,
        }
        if self.stats.extra_groups:
            expected['stats_extra_groups'] = {g: list(s) for g, s in self.stats.extra_groups.items()}
        # Older training state uses tuples for names; JSON artifacts use lists.
        import json
        if json.loads(json.dumps(state)) != json.loads(json.dumps(expected)):
            raise ValueError('Context checkpoint feature schema/normalization mismatch')


def normalize_dense(values, present):
    values = np.asarray(values, np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Invalid dense features')
    norms = np.linalg.norm(values.astype(np.float64), axis=-1, keepdims=True)
    result = (values / np.maximum(norms, 1e-12)).astype(np.float32)
    result[~present] = 0
    return result
