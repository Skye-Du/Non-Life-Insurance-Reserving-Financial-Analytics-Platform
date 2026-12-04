"""User feedback from the dashboard and the in-app help text (read from docs/user_guide.md)."""
import json
import re
from datetime import datetime, timezone

from reserving_platform.config import PROJECT_ROOT, path

GUIDE = PROJECT_ROOT / "docs" / "user_guide.md"
CHANGELOG = PROJECT_ROOT / "CHANGELOG.md"


def guide_section(title: str) -> str:
    """Body of the '## <title>' section of the user guide (single source for in-app help)."""
    text = GUIDE.read_text()
    m = re.search(rf"^## {re.escape(title)}\s*$(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    if not m:
        raise KeyError(f"No section '## {title}' in {GUIDE.name}")
    return m.group(1).strip()


def latest_changes(n: int = 1) -> str:
    """The newest n release sections of CHANGELOG.md."""
    parts = re.split(r"(?=^## )", CHANGELOG.read_text(), flags=re.M)
    releases = [p.strip() for p in parts if p.startswith("## ")]
    return "\n\n".join(releases[:n])


def record(page: str, rating: str, comment: str = "") -> None:
    entry = {"page": page, "rating": rating, "comment": comment.strip(),
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    log = path("reports") / "feedback.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")
