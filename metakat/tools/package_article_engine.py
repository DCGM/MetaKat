"""Stage the article engine from existing periodical and TOC packages."""
import argparse
import json
import shutil
from pathlib import Path


def _require_merged_vllm_checkpoint(checkpoint: Path) -> None:
    if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise ValueError(f"Expected a merged vLLM model export in {checkpoint}")


def build(
    periodical: Path,
    toc: Path,
    checkpoint: Path,
    output: Path,
    *,
    toc_checkpoint: Path | None = None,
    archive: bool = False,
) -> None:
    config = json.loads((periodical / "engine_config.json").read_text())
    toc_source_config = json.loads((toc / "engine_config.json").read_text())
    toc_config = toc_source_config.get("toc") or toc_source_config["chapter"]
    core = toc_config["core"]
    _require_merged_vllm_checkpoint(checkpoint)
    if toc_checkpoint is not None:
        _require_merged_vllm_checkpoint(toc_checkpoint)

    archive_path = output.with_name(output.name + ".zip")
    if archive and archive_path.exists():
        raise FileExistsError(archive_path)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("page_number", "page_type", "biblio"):
        shutil.copytree(periodical / name, output / name)

    opening_model_dir = "toc/core/toc_destination_engine_vlm_article_opening/metakat-article-title-page-qwen"
    shutil.copytree(checkpoint, output / opening_model_dir, ignore=shutil.ignore_patterns(".cache"))

    config["toc"] = toc_config
    toc_config["bind"]["name"] = "toc_bind_engine_article"
    core["name"] = "toc_core_engine_pipeline"
    core["alignment"]["name"] = "toc_alignment_engine_fuzzy"
    core.pop("page_analysis", None)
    core["destination"] = {
        "name": "toc_destination_engine_vlm_article_opening",
        "local": {
            "model_dir": opening_model_dir,
            "served_model_name": "metakat-article-title-page-qwen",
            "vllm_args": [
                "--max-model-len", "8192",
                "--limit-mm-per-prompt", '{"image":1}',
                "--default-chat-template-kwargs", '{"enable_thinking":false}',
                "--enforce-eager",
            ],
        },
    }

    if toc_checkpoint is not None:
        toc_model_dir = "toc/core/toc_extraction_engine_vlm_windowed/metakat-article-toc-qwen"
        shutil.copytree(toc_checkpoint, output / toc_model_dir, ignore=shutil.ignore_patterns(".cache"))
        core["extraction"] = {
            "name": "toc_extraction_engine_vlm_windowed",
            "local": {
                "model_dir": toc_model_dir,
                "served_model_name": "metakat-article-toc-qwen",
                "vllm_args": [
                    "--max-model-len", "7168",
                    "--limit-mm-per-prompt", '{"image":1}',
                    "--default-chat-template-kwargs", '{"enable_thinking":false}',
                    "--enforce-eager",
                ],
            },
        }
        article_description = (
            "Extends periodical processing with locally served article TOC extraction "
            "and article-opening detection."
        )
    else:
        toc_model = Path(core["extraction"]["model_path"])
        if not (toc_model.is_relative_to("toc") or toc_model.is_relative_to("chapter")) or ".." in toc_model.parts:
            raise ValueError(f"Expected a relative TOC model path under toc/ or chapter/: {toc_model}")
        dest_toc_model = Path("toc", *toc_model.parts[1:]) if toc_model.parts[0] == "chapter" else toc_model
        (output / dest_toc_model).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(toc / toc_model, output / dest_toc_model)
        core["extraction"]["name"] = "toc_extraction_engine_yolo_alto"
        core["extraction"]["model_path"] = str(dest_toc_model)
        article_description = (
            "Extends periodical processing with article TOCs and locally served article-opening detection."
        )

    def write(filename, data):
        (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    write("engine_config.json", config)
    write("article.v1.9.0.engine.json", {
        "name": "article", "version": "v1.9.0",
        "description": article_description,
        "definition": config, "default": False, "active": True,
    })
    core["extraction"] = {
        "name": "toc_extraction_engine_vlm_prompts",
        "prompt_profile": "article",
        "vlm": {
            "api_url": "https://openrouter.ai/api/v1",
            "model": "openai/gpt-6-luna",
            "api_key_env": "OPENROUTER_API_KEY",
            "reasoning_effort": "medium",
            "zdr": True,
            "max_attempts": 1,
            "max_tokens": 32768,
        },
    }
    write("engine_config.luna.json", config)
    write("article.luna.v1.9.0.engine.json", {
        "name": "article.luna", "version": "v1.9.0",
        "description": "Uses Luna to read article TOCs and a locally served model for article openings.",
        "definition": config, "default": False, "active": True,
    })
    if archive:
        shutil.make_archive(str(output), "zip", root_dir=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periodical", type=Path, required=True, help="Unpacked periodical engine")
    parser.add_argument("--toc", type=Path, required=True, help="Unpacked TOC engine")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Merged Qwen3.5-2B article-opening checkpoint")
    parser.add_argument("--toc-checkpoint", type=Path, help="Optional merged Qwen3.5-2B local article TOC checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the engine configs and weights")
    parser.add_argument("--zip", dest="archive", action="store_true", help="Also write a shared DocAPI ZIP beside the directory")
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
