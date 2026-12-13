"""
GitHub repository loading: metadata via the GitHub REST API, source via a
shallow git clone. Public repositories only — the clone step uses no
credentials, so a private repo simply fails to clone.

Security: cloned code is NEVER executed, only read as text.
"""
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.config import settings

_GITHUB_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(\.git)?/?$"
)


class IngestionError(Exception):
    pass


@dataclass
class RepoMetadata:
    owner: str
    name: str
    default_branch: str
    stars: int
    languages: dict[str, float]  # language -> percentage of bytes
    commit_sha: str


@dataclass
class SourceFile:
    path: str
    content: str
    language: str


def validate_github_url(url: str) -> tuple[str, str]:
    match = _GITHUB_URL_RE.match(url.strip())
    if not match:
        raise IngestionError(
            "Only public GitHub repository URLs are supported, e.g. https://github.com/owner/repo"
        )
    return match.group("owner"), match.group("repo")


def _gh_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    return headers


def fetch_repo_metadata(url: str) -> RepoMetadata:
    """Uses the GitHub REST API for metadata. Falls back gracefully (zeros/empty)
    if the API is rate-limited (60 req/hr unauthenticated) — metadata is a nice-to-have,
    never block ingestion on it."""
    owner, repo = validate_github_url(url)
    base = f"https://api.github.com/repos/{owner}/{repo}"

    default_branch, stars, languages, commit_sha = "main", 0, {}, ""

    try:
        with httpx.Client(timeout=10.0, headers=_gh_headers()) as client:
            repo_resp = client.get(base)
            if repo_resp.status_code == 404:
                raise IngestionError("Repository not found. Make sure it's public and the URL is correct.")
            repo_resp.raise_for_status()
            data = repo_resp.json()
            default_branch = data.get("default_branch", "main")
            stars = data.get("stargazers_count", 0)

            lang_resp = client.get(f"{base}/languages")
            if lang_resp.status_code == 200:
                raw = lang_resp.json()
                total = sum(raw.values()) or 1
                languages = {k: round(v / total * 100, 1) for k, v in raw.items()}

            branch_resp = client.get(f"{base}/commits/{default_branch}")
            if branch_resp.status_code == 200:
                commit_sha = branch_resp.json().get("sha", "")
    except IngestionError:
        raise
    except httpx.HTTPError:
        pass  # metadata is best-effort; ingestion proceeds without it

    return RepoMetadata(
        owner=owner, name=repo, default_branch=default_branch,
        stars=stars, languages=languages, commit_sha=commit_sha,
    )


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def _read_head_commit(repo_dir: Path) -> str:
    """The exact commit that was cloned. Empty string if git can't tell us."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        sha = out.stdout.strip()
        return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else ""
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return ""


def remote_head_commit(url: str) -> str:
    """The commit the repo's default branch points at right now, via
    `git ls-remote` (a tiny request, no download). Empty string on failure,
    in which case the caller just indexes normally."""
    validate_github_url(url)
    try:
        out = subprocess.run(
            ["git", "ls-remote", url, "HEAD"],
            check=True, capture_output=True, text=True, timeout=20,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        sha = out.stdout.split()[0] if out.stdout.strip() else ""
        return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else ""
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, IndexError):
        return ""


def clone_repo(url: str) -> tuple[Path, str]:
    """Shallow-clone a public repo. Returns (checkout_dir, commit_sha).

    The commit is read from the clone itself, before .git is deleted, so it
    always matches the code that gets indexed. (The GitHub API's latest
    commit, fetched separately, can differ if someone pushes in between,
    and is blank when the API is rate-limited.)
    """
    validate_github_url(url)
    tmp_dir = Path(tempfile.mkdtemp(prefix="repomind_"))
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", url, str(tmp_dir)],
            check=True, capture_output=True, timeout=settings.clone_timeout_seconds,
        )
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise IngestionError("Could not clone repository. Make sure it's public and the URL is correct.") from e
    except subprocess.TimeoutExpired as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise IngestionError("Cloning the repository timed out.") from e

    commit_sha = _read_head_commit(tmp_dir)
    shutil.rmtree(tmp_dir / ".git", ignore_errors=True)

    size_mb = _dir_size_mb(tmp_dir)
    if size_mb > settings.max_repo_size_mb:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise IngestionError(f"Repository is {size_mb:.0f}MB, exceeding the {settings.max_repo_size_mb}MB demo limit.")
    return tmp_dir, commit_sha


_LANG_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java",
    ".go": "go", ".rb": "ruby", ".c": "c", ".cpp": "cpp",
    ".h": "c", ".hpp": "cpp", ".rs": "rust", ".md": "markdown",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml",
}

# Directories we never descend into.
_SKIP_DIRS = {
    "node_modules", "vendor", "dist", "build", "out", ".venv", "venv",
    "__pycache__", ".next", "target", "bin", "obj", ".git",
}

# Filenames / suffixes that are almost certainly generated, locked, or secrets —
# excluded even if their extension is otherwise allow-listed.
_EXCLUDED_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Cargo.lock", "Gemfile.lock", ".env", ".env.local", ".env.production",
}
_EXCLUDED_SUFFIXES = (".min.js", ".min.css", ".map")


def _is_minified_or_generated(path: Path) -> bool:
    if path.name in _EXCLUDED_FILENAMES:
        return True
    return any(path.name.endswith(suf) for suf in _EXCLUDED_SUFFIXES)


def load_source_files(repo_dir: Path) -> list[SourceFile]:
    files: list[SourceFile] = []

    for path in repo_dir.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if _is_minified_or_generated(path):
            continue
        if path.suffix not in settings.allowed_extensions:
            continue
        if path.stat().st_size > settings.max_file_size_kb * 1024:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not content.strip():
            continue

        rel_path = str(path.relative_to(repo_dir))
        files.append(SourceFile(
            path=rel_path, content=content,
            language=_LANG_BY_EXT.get(path.suffix, "text"),
        ))
        if len(files) >= settings.max_files:
            break

    return files


def cleanup(repo_dir: Path) -> None:
    shutil.rmtree(repo_dir, ignore_errors=True)
