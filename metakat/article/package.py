"""Stage the article v1.8 engine from the existing periodical and chapter packages."""
import argparse
import json
import shutil
from pathlib import Path


def build(periodical: Path, chapter: Path, checkpoint: Path, output: Path) -> None:
    config = json.loads((periodical / "engine_config.json").read_text())
    chapter_config = json.loads((chapter / "engine_config.json").read_text())["chapter"]
    if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise ValueError(f"Expected a merged vLLM model export in {checkpoint}")

    output.mkdir(parents=True, exist_ok=False)
    for name in ("page_number", "page_type", "biblio"):
        shutil.copytree(periodical / name, output / name)
    shutil.copytree(chapter / "chapter", output / "chapter")
    model_dir = "article/models/qwen3.5-0.8b-line24-ocr-checkpoint-550"
    shutil.copytree(checkpoint, output / model_dir, ignore=shutil.ignore_patterns(".cache"))

    config["chapter"] = chapter_config
    chapter_config["bind"]["name"] = "article_bind_engine"
    core = chapter_config["core"]
    core["name"] = "article_core_engine_pipeline"
    core["page_analysis"].update(
        name="article_page_analysis_engine_vllm",
        local={
            "model_dir": model_dir,
            "served_model_name": "article-qwen3.5-0.8b-line24-ocr-550",
            "vllm_args": ["--max-model-len", "16384", "--limit-mm-per-prompt", '{"image":1}',
                          "--default-chat-template-kwargs", '{"enable_thinking":false}', "--enforce-eager"],
        },
    )

    def write(filename, data):
        (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    write("engine_config.json", config)
    write("article.v1.8.0.engine.json", {
        "name": "article", "version": "v1.8.0",
        "description": "Extends periodical processing with journal TOCs and locally served article-opening detection.",
        "definition": config, "default": False, "active": True,
    })
    core["extraction"] = {
        "name": "article_extraction_engine_luna",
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
    write("article.luna.v1.8.0.engine.json", {
        "name": "article.luna", "version": "v1.8.0",
        "description": "Uses Luna to read journal TOCs and a locally served model for article openings.",
        "definition": config, "default": False, "active": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periodical", type=Path, required=True, help="Unpacked periodical v1.8.0 engine")
    parser.add_argument("--chapter", type=Path, required=True, help="Unpacked chapter v1.8.0 engine")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Merged line24 + OCR checkpoint 550")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two engine configs and weights")
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
