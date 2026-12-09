"""Stage the article v1.9 engine from the existing periodical and chapter packages."""
import argparse
import json
import shutil
from pathlib import Path


def build(periodical: Path, chapter: Path, checkpoint: Path, output: Path, *, archive: bool = False) -> None:
    config = json.loads((periodical / "engine_config.json").read_text())
    chapter_config = json.loads((chapter / "engine_config.json").read_text())["chapter"]
    core = chapter_config["core"]
    toc_model = Path(core["extraction"]["model_path"])
    if not toc_model.is_relative_to("chapter") or ".." in toc_model.parts:
        raise ValueError(f"Expected a relative TOC model path under chapter/: {toc_model}")
    if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise ValueError(f"Expected a merged vLLM model export in {checkpoint}")

    archive_path = output.with_name(output.name + ".zip")
    if archive and archive_path.exists():
        raise FileExistsError(archive_path)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("page_number", "page_type", "biblio"):
        shutil.copytree(periodical / name, output / name)
    (output / toc_model).parent.mkdir(parents=True)
    shutil.copyfile(chapter / toc_model, output / toc_model)
    model_dir = "chapter/core/chapter_page_analysis_engine_vllm/metakat-article-title-page-qwen"
    shutil.copytree(checkpoint, output / model_dir, ignore=shutil.ignore_patterns(".cache"))

    config["chapter"] = chapter_config
    chapter_config["bind"]["name"] = "article_bind_engine"
    core["page_analysis"] = {
        "name": "chapter_page_analysis_engine_vllm",
        "local": {
            "model_dir": model_dir,
            "served_model_name": "metakat-article-title-page-qwen",
            "vllm_args": ["--max-model-len", "8192", "--limit-mm-per-prompt", '{"image":1}',
                          "--default-chat-template-kwargs", '{"enable_thinking":false}', "--enforce-eager"],
        },
    }

    def write(filename, data):
        (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    write("engine_config.json", config)
    write("article.v1.9.0.engine.json", {
        "name": "article", "version": "v1.9.0",
        "description": "Extends periodical processing with journal TOCs and locally served article-opening detection.",
        "definition": config, "default": False, "active": True,
    })
    core["extraction"] = {
        "name": "chapter_extraction_engine_vlm",
        "prompt_profile": "journal",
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
        "description": "Uses Luna to read journal TOCs and a locally served model for article openings.",
        "definition": config, "default": False, "active": True,
    })
    if archive:
        shutil.make_archive(str(output), "zip", root_dir=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periodical", type=Path, required=True, help="Unpacked periodical v1.9.0 engine")
    parser.add_argument("--chapter", type=Path, required=True, help="Unpacked chapter v1.9.0 engine")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Merged Qwen3.5-2B line24 + OCR checkpoint 600")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two engine configs and weights")
    parser.add_argument("--zip", dest="archive", action="store_true", help="Also write a shared DocAPI ZIP beside the directory")
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
