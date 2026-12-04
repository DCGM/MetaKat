"""Build new local engine ZIPs by replacing only an existing context core.

Reads explicitly named source bundles in one engine directory. Existing files
are never overwritten. Does not register engines or contact inference services.
Run only after validating the exported model against its training implementation.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import torch
import yaml

from metakat.engine_config import load_config_file, prepare_engine_config
from metakat.process_batch import _preflight_engine_requirements


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resources(config):
    """The configured local model files/directories, with no filesystem search."""
    if isinstance(config, dict):
        for key, value in config.items():
            if key.endswith(('_path', '_dir')) and value is not None:
                yield Path(value)
            else:
                yield from resources(value)
    elif isinstance(config, list):
        for value in config:
            yield from resources(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source-checkpoint-sha256', required=True)
    parser.add_argument('--version', default='v1.8.0')
    parser.add_argument('--source-version', default='v1.7.0')
    parser.add_argument('--model-directory', default='page_type_core_engine_context.r25-2026-12-04')
    parser.add_argument('--engines', nargs='+', required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    if state['format'] != 'metakat_context_v5':
        raise ValueError('This builder requires an explicit v5 feature contract')
    root = args.root.resolve()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('Commit validated runtime changes before packaging')
    hashes = {}

    def fingerprint(path):
        stat = path.stat()
        key = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        if key not in hashes:
            hashes[key] = {'bytes': stat.st_size, 'sha256': sha256(path)}
        return hashes[key]

    # Refuse the whole operation before creating anything if a destination exists.
    for name in args.engines:
        if Path(name).name != name or not name:
            raise ValueError('Engine names must be plain directory names')
        for suffix in ('', '.zip', '.engine.json', '.preparation.json', '.preparing', '.zip.writing'):
            dest = root / (f'{name}.{args.version}' + suffix)
            if dest.exists():
                raise FileExistsError(dest)

    for name in args.engines:
        old_name, new_name = f'{name}.{args.source_version}', f'{name}.{args.version}'
        source, target = root / old_name, root / new_name
        stage = root / (new_name + '.preparing')
        config = load_config_file(source / 'engine_config.json')
        if config != load_config_file(source / 'engine_config.yaml'):
            raise ValueError(f'JSON/YAML differ: {source}')
        descriptor = json.loads((root / (old_name + '.engine.json')).read_text())
        if descriptor['definition'] != config:
            raise ValueError(f'Descriptor differs: {source}')
        original_config = copy.deepcopy(config)
        old_core = config['page_type']['core']
        old_model = Path(old_core['checkpoint_path']).parent
        new_model = old_model.with_name(args.model_directory)
        core = copy.deepcopy(old_core)
        for key in ('checkpoint_path', 'image_checkpoint_path', 'text_model_dir'):
            relative = Path(core[key]).relative_to(old_model)
            core[key] = (new_model / relative).as_posix()
        core['text'].update(state['text_preprocessing'])
        core['inference'] = copy.deepcopy(state['inference'])
        config['page_type']['core'] = core
        stage.mkdir()
        # Source bundles have only a handful of files. Do not traverse the data root.
        expected = {}
        for path in sorted(source.rglob('*')):
            relative = path.relative_to(source)
            if path.is_symlink():
                raise ValueError(f'Symlink in source bundle: {relative}')
            if not path.is_file() or '.cache' in relative.parts:
                continue
            if relative.as_posix() in ('engine_config.json', 'engine_config.yaml'):
                continue
            replacement = relative
            if relative.is_relative_to(old_model):
                if relative == old_model / 'context.pt':
                    continue
                replacement = new_model / relative.relative_to(old_model)
            destination = stage / replacement
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, destination)
            expected[replacement.as_posix()] = fingerprint(path)
        context = stage / new_model / 'context.pt'
        shutil.copyfile(args.checkpoint, context)
        expected[(new_model / 'context.pt').as_posix()] = fingerprint(context)
        (stage / 'engine_config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
        (stage / 'engine_config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        prepared = prepare_engine_config(config, base_dir=stage, require_within_base=True)
        _preflight_engine_requirements(prepared)
        for path in resources(prepared):
            if not path.exists():
                raise FileNotFoundError(path)
        for path in stage.rglob('*'):
            if path.is_file():
                expected[path.relative_to(stage).as_posix()] = fingerprint(path)
        # Check that every other stage retains its exact configuration.
        assert {k: v for k, v in config.items() if k != 'page_type'} == {
            k: v for k, v in original_config.items() if k != 'page_type'}
        assert config['page_type']['bind'] == original_config['page_type']['bind']
        stage.rename(target)
        archive = root / (new_name + '.zip')
        temporary = root / (new_name + '.zip.writing')
        print('Packing', new_name, flush=True)
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as output:
            for relative in sorted(expected):
                output.write(target / relative, relative)
        # Read back every entry: validates ZIP CRCs and the full uncompressed hashes.
        with zipfile.ZipFile(temporary) as check:
            assert set(check.namelist()) == set(expected)
            for relative, info in expected.items():
                with check.open(relative) as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == info['sha256']
                assert check.getinfo(relative).file_size == info['bytes']
        temporary.rename(archive)
        descriptor.update(version=args.version, definition=config, default=False)
        (root / (new_name + '.engine.json')).write_text(json.dumps(descriptor, indent=2, ensure_ascii=False) + '\n')
        provenance = {'status': 'ready', 'source_bundle': old_name, 'prepared_bundle': new_name,
                      'runtime_repository': 'DCGM/MetaKat', 'runtime_commit': commit,
                      'context_model': 'r25 W512 without auxiliary start/end heads, step 18750',
                      'source_checkpoint_sha256': args.source_checkpoint_sha256,
                      'context_sha256': sha256(args.checkpoint),
                      'feature_precision': state['feature_precision'],
                      'text_preprocessing': state['text_preprocessing'],
                      'statistics_dimensions': state['specification']['dims']['stats'],
                      'files': expected, 'archive': dict(path=str(archive), **fingerprint(archive)),
                      'checks': ['configuration/descriptor agreement', 'local dependency preflight',
                                 'all resource paths confined to bundle', 'unchanged other stages',
                                 'all ZIP member hashes and CRCs verified'],
                      'api_registered': False, 'paid_requests': 0}
        (root / (new_name + '.preparation.json')).write_text(json.dumps(provenance, indent=2) + '\n')
        print('Ready', archive, flush=True)


if __name__ == '__main__':
    main()
