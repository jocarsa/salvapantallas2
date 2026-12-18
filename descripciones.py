#!/usr/bin/env python3

import os
import json
import time
import mimetypes
import urllib.request
import urllib.error

from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIG
# ============================================================

API_URL = "https://covalently-untasked-daphne.ngrok-free.dev/api/"
API_USER = "jocarsa"
API_PASSWORD = "jocarsa"
API_MODEL = "qwen2.5-coder:7b"

ROOT_FOLDER = Path(__file__).resolve().parent

OUTPUT_FILE_NAME = "youtube.txt"
ROOT_MARKDOWN_FILE = ROOT_FOLDER / "youtube_index.md"

REQUEST_DELAY_SECONDS = 2

IGNORED_DIRS = {
    ".git",
    ".svn",
    ".hg",
    "__pycache__",
    "node_modules",
    "vendor",
    "venv",
    ".venv",
    "dist",
    "build",
    "target",
    "out",
    ".idea",
    ".vscode",
    "bin",
    "obj",
}

IGNORED_FILES = {
    OUTPUT_FILE_NAME,
    ROOT_MARKDOWN_FILE.name,
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "composer.lock",
}

TEXT_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".php",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".cu",
    ".cuh",
    ".java",
    ".cs",
    ".go",
    ".rs",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
    ".sh",
    ".bash",
    ".sql",
    ".ini",
    ".conf",
    ".cfg",
    ".toml",
    ".vert",
    ".frag",
    ".glsl",
}


# ============================================================
# TEXT FILE DETECTION
# ============================================================

def is_probably_text_file(path: Path):

    if path.name in IGNORED_FILES:
        return False

    if path.suffix.lower() in TEXT_EXTENSIONS:
        return True

    mime, _ = mimetypes.guess_type(str(path))

    if mime and mime.startswith("text/"):
        return True

    try:
        with open(path, "rb") as f:
            chunk = f.read(2048)

        if b"\x00" in chunk:
            return False

        chunk.decode("utf-8")

        return True

    except Exception:
        return False


# ============================================================
# READ FULL FILE
# ============================================================

def read_text_file(path: Path):

    for encoding in ("utf-8", "latin-1", "cp1252"):

        try:
            return path.read_text(
                encoding=encoding,
                errors="replace"
            )

        except Exception:
            pass

    return ""


# ============================================================
# FIND PROJECTS
# ============================================================

def find_project_folders(root: Path):

    projects = []

    for first_level in sorted(root.iterdir()):

        if not first_level.is_dir():
            continue

        if first_level.name in IGNORED_DIRS:
            continue

        for second_level in sorted(first_level.iterdir()):

            if not second_level.is_dir():
                continue

            if second_level.name in IGNORED_DIRS:
                continue

            projects.append(second_level)

    return projects


# ============================================================
# COLLECT FULL SOURCE CODE
# ============================================================

def collect_project_code(project_folder: Path):

    collected = []

    for current_root, dirs, files in os.walk(project_folder):

        dirs[:] = [
            d for d in dirs
            if d not in IGNORED_DIRS
        ]

        for filename in sorted(files):

            path = Path(current_root) / filename

            if not is_probably_text_file(path):
                continue

            relative_path = path.relative_to(project_folder)

            content = read_text_file(path)

            if not content.strip():
                continue

            collected.append(
                f"\n\n"
                f"============================================================\n"
                f"FILE: {relative_path}\n"
                f"============================================================\n\n"
                f"{content}\n"
            )

    return "".join(collected)


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(project_folder: Path, code_text: str):

    project_name = project_folder.name

    return f"""
You are a professional YouTube copywriter.

I am giving you the full source code of a generative screensaver, ambient video, visual effects or procedural graphics project.

Your task is NOT to explain the code.

Your task is to understand what kind of visual experience this software probably generates, and write a commercial YouTube description for viewers.

The final text must sound cinematic, immersive and attractive.

Write in English.

DO NOT:
- Explain programming.
- Explain source code.
- Mention software analysis.
- Mention code files.
- Mention being an AI.

The response must contain:

1. A short attractive YouTube title.
2. A commercial cinematic description.
3. A viewer-oriented explanation of the visual experience.
4. A short hashtags section.

The style should fit:
- screensavers
- relaxing loops
- sci-fi visuals
- generative art
- ambient videos
- procedural animations
- futuristic visuals
- meditation visuals
- abstract motion graphics

Project name:
{project_name}

FULL SOURCE CODE:
{code_text}
""".strip()


# ============================================================
# REMOTE API
# ============================================================

def call_remote_api(prompt: str):

    payload = {
        "user": API_USER,
        "password": API_PASSWORD,
        "question": prompt,
        "model": API_MODEL
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=600
        ) as response:

            raw = response.read().decode(
                "utf-8",
                errors="replace"
            )

    except urllib.error.HTTPError as e:

        body = e.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"HTTP ERROR {e.code}: {body}"
        )

    except Exception as e:

        raise RuntimeError(
            f"REQUEST FAILED: {e}"
        )

    try:
        parsed = json.loads(raw)

    except Exception:
        return raw.strip()

    for key in (
        "answer",
        "response",
        "result",
        "message",
        "content",
        "text"
    ):

        if key in parsed and isinstance(parsed[key], str):
            return parsed[key].strip()

    return raw.strip()


# ============================================================
# SAVE YOUTUBE.TXT
# ============================================================

def append_youtube_txt(project_folder: Path, description: str):

    output_path = project_folder / OUTPUT_FILE_NAME

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    block = (
        "\n\n"
        "============================================================\n"
        f"GENERATED: {timestamp}\n"
        "============================================================\n\n"
        f"{description.strip()}\n"
    )

    with open(
        output_path,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(block)


# ============================================================
# SAVE ROOT MARKDOWN
# ============================================================

def append_root_markdown(project_folder: Path, description: str):

    relative = project_folder.relative_to(
        ROOT_FOLDER
    ).as_posix()

    block = f"""
# {project_folder.name}

Folder:

`{relative}`

Description:

{description.strip()}

---

"""

    with open(
        ROOT_MARKDOWN_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(block)


# ============================================================
# INIT ROOT MARKDOWN
# ============================================================

def initialize_root_markdown():

    if ROOT_MARKDOWN_FILE.exists():
        return

    header = f"""# YouTube Project Index

Generated from:

`{ROOT_FOLDER}`

Started:

{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

"""

    ROOT_MARKDOWN_FILE.write_text(
        header,
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("============================================================")
    print("YOUTUBE DESCRIPTION GENERATOR")
    print("============================================================")
    print()

    print("ROOT:")
    print(ROOT_FOLDER)
    print()

    initialize_root_markdown()

    projects = find_project_folders(ROOT_FOLDER)

    print(f"PROJECTS FOUND: {len(projects)}")
    print()

    for index, project_folder in enumerate(projects, start=1):

        print("============================================================")
        print(f"[{index}/{len(projects)}]")
        print(project_folder)
        print("============================================================")
        print()

        try:

            print("Reading project source code...")

            code_text = collect_project_code(
                project_folder
            )

            if not code_text.strip():

                print("No readable text files found.")
                print()

                continue

            print(f"Characters collected: {len(code_text)}")
            print()

            print("Building prompt...")

            prompt = build_prompt(
                project_folder,
                code_text
            )

            print("Calling remote API...")
            print()

            description = call_remote_api(prompt)

            if not description.strip():

                print("Empty response.")
                print()

                continue

            print("Saving youtube.txt...")

            append_youtube_txt(
                project_folder,
                description
            )

            print("Updating markdown index...")

            append_root_markdown(
                project_folder,
                description
            )

            print()
            print("DONE")
            print()

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

        except KeyboardInterrupt:

            print()
            print("Interrupted by user.")
            print()

            break

        except Exception as e:

            print()
            print("ERROR:")
            print(e)
            print()

            error_block = f"""
# {project_folder.name}

Folder:

`{project_folder.relative_to(ROOT_FOLDER).as_posix()}`

ERROR:

`{str(e)}`

---

"""

            with open(
                ROOT_MARKDOWN_FILE,
                "a",
                encoding="utf-8"
            ) as f:

                f.write(error_block)

    print("============================================================")
    print("FINISHED")
    print("============================================================")
    print()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
