"""Current context exports enforce the training feature contract."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from metakat.page_type.engines.core.context.alto_stats import AltoStatsEncoder
from metakat.page_type.engines.core.context.context import PageTypeCoreEngineContext, scan_features
from metakat.page_type.engines.core.context.merging import InferenceConfig
from metakat.page_type.engines.core.context.mmbert import prepare_text
from metakat.page_type.engines.core.context.models import PageTagger
from .test_context import artifact, tiny_backbone, features, feature_state


@pytest.mark.parametrize('text,expected', [
    ('Obsah\n\n   \n\t\nKapitola 1\n', 'Obsah\nKapitola 1'),
    ('  a \t b\u00a0c  \nd', 'a b c\nd'),
    ('\n \n\n', ''),
    ('', ''),
    ('\n' * 4000 + 'Title', 'Title'),
])
def test_normalized_lines_remove_blank_lines_before_character_limit(text, expected):
    assert prepare_text(text, 'ocr_lines') == expected


def test_text_uses_ocr_lines_and_rejects_other_policies():
    text = '  a\n\n b\n'
    assert prepare_text(text) == 'a\nb'
    assert prepare_text('abcd\n\n   abcd', 'ocr_lines', 7) == 'abcd\nab'
    for policy in ('none', 'unknown'):
        with pytest.raises(ValueError):
            prepare_text(text, policy)


def test_alto_and_page_text_normalize_equally_despite_empty_lines(tmp_path):
    alto = tmp_path / 'alto.xml'
    alto.write_text('''<alto><Layout><Page WIDTH="100" HEIGHT="200"><TextBlock>
      <TextLine HPOS="1" VPOS="10" WIDTH="80" HEIGHT="10"><String CONTENT="  Volume  2 "/></TextLine>
      <TextLine HPOS="1" VPOS="30" WIDTH="80" HEIGHT="10"/>
      <TextLine HPOS="1" VPOS="50" WIDTH="80" HEIGHT="10"><String CONTENT="  Title "/></TextLine>
      </TextBlock></Page></Layout></alto>''')
    page = tmp_path / 'page.xml'
    page.write_text('''<PcGts><Page imageWidth="100" imageHeight="200"><TextRegion>
      <TextLine><Coords points="1,10 81,10 81,20 1,20"/><Baseline points="1,20 81,20"/>
      <TextEquiv><Unicode>  Volume  2 </Unicode></TextEquiv></TextLine>
      <TextLine><Coords points="1,30 81,30 81,40 1,40"/><Baseline points="1,40 81,40"/>
      <TextEquiv><Unicode>   </Unicode></TextEquiv></TextLine>
      <TextLine><Coords points="1,50 81,50 81,60 1,60"/><Baseline points="1,60 81,60"/>
      <TextEquiv><Unicode>  Title </Unicode></TextEquiv></TextLine>
      </TextRegion></Page></PcGts>''')
    texts = list(AltoStatsEncoder.iter_texts([alto, page]))
    assert texts[0] != texts[1]  # Raw ALTO extraction retains the empty row.
    assert [prepare_text(t, 'ocr_lines') for t in texts] == ['Volume 2\nTitle'] * 2


@pytest.mark.parametrize('auxiliary_edges', [False, True])
def test_three_tasks_scan_with_or_without_auxiliary_heads(auxiliary_edges):
    model = PageTagger(tiny_backbone(), {'image': 4, 'text': 3, 'stats': 2, 'pagination': 5,
                                       'boundaries': 5}, auxiliary_edges=auxiliary_edges).eval()
    result = scan_features(model, features(17, model.dims), InferenceConfig(window_size=8, overlap=4))
    assert result['type'].shape == result['placement'].shape == result['starts'].shape == (17,)
    assert np.isfinite(result['starts_document_probs'][1:]).all()
    assert ('page_start_probs' in result) == auxiliary_edges


def current_artifact(tmp_path):
    path, state = artifact(tmp_path)
    groups = {f'extra{i}': ['volume', 'band '] for i in range(11)}
    stats = AltoStatsEncoder(extra_groups=groups)
    dims = {'image': 4, 'text': 3, 'stats': stats.dim}
    model = PageTagger(tiny_backbone(), dict(dims, pagination=5, boundaries=5), auxiliary_edges=False)
    state.update(format='metakat_context_v5', model=model.state_dict(), specification=model.specification(),
                 features=dict(feature_state(stats, dims), stats_extra_groups=groups),
                 text_preprocessing={'normalization': 'ocr_lines', 'max_chars': 4000, 'max_length': 8192},
                 feature_precision='float16')
    torch.save(state, path)
    return path, state


def test_v5_loads_no_heads_180_stats_and_immutable_text_policy(tmp_path):
    path, _ = current_artifact(tmp_path)
    with patch('metakat.page_type.engines.core.context.context.DinoEncoder', return_value=SimpleNamespace(dim=4)), \
         patch('metakat.page_type.engines.core.context.context.MmbertEncoder', return_value=SimpleNamespace(dim=3)) as text:
        engine = PageTypeCoreEngineContext({'name': 'context', 'checkpoint_path': str(path), 'device': 'cpu',
                                            'image_checkpoint_path': 'unused', 'text_model_dir': 'unused'})
    assert engine.stats.dim == 180
    assert not engine.model.auxiliary_edges
    assert text.call_args.kwargs['normalization'] == 'ocr_lines'
    assert text.call_args.kwargs['max_chars'] == 4000


@pytest.mark.parametrize('change', ['missing_text', 'policy', 'override', 'precision', 'float32', 'unnormalized', 'groups'])
def test_v5_contract_mismatch_fails_before_loading_encoders(tmp_path, change):
    path, state = current_artifact(tmp_path)
    cfg = {'name': 'context', 'checkpoint_path': str(path), 'device': 'cpu'}
    if change == 'missing_text':
        state.pop('text_preprocessing')
    elif change == 'policy':
        state['text_preprocessing']['normalization'] = 'unknown'
    elif change == 'override':
        cfg['text'] = {'normalization': 'none'}
    elif change == 'precision':
        state.pop('feature_precision')
    elif change == 'float32':
        state['feature_precision'] = 'float32'
    elif change == 'unnormalized':
        state['text_preprocessing']['normalization'] = 'none'
    else:
        state['features']['stats_extra_groups']['renamed'] = state['features']['stats_extra_groups'].pop('extra0')
    torch.save(state, path)
    with patch('metakat.page_type.engines.core.context.context.DinoEncoder') as dino:
        with pytest.raises(ValueError):
            PageTypeCoreEngineContext(cfg)
        dino.assert_not_called()
