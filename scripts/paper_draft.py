"""Rebuild the archived working draft with its original filenames and source."""

from pathlib import Path

from scripts.paper_grounded_answers import main

if __name__ == "__main__":
    main(Path("paper/paper-draft"))
