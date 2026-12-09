"""attest CLI: ingest, tag, serve, runs, claims, browse, kg-report, install."""

import argparse
import contextlib
import inspect
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import httpx


def _default_feeds_path() -> str:
    """ATTEST_FEEDS, else a cwd-relative feeds.toml (dev checkout), else the
    packaged copy.

    Mirrors feeds.py::CANDIDATES_PATH and kg.py::_ALIAS_PATH: a
    Path(__file__)-relative fallback so `attest ingest` works from a wheel
    install with no checkout present, not just from the repo root.
    ATTEST_FEEDS lets an installer seed a different first feed set -- the
    packaged one is mostly machine learning -- without writing into a
    checkout it verifies byte for byte.
    """
    configured = os.environ.get("ATTEST_FEEDS")
    if configured:
        return configured
    local = Path("feeds.toml")
    if local.exists():
        return str(local)
    return str(Path(__file__).resolve().parent / "feeds.toml")


@contextlib.contextmanager
def open_db(db_arg: str | None, *, need_vectors: bool = False):
    """Open a connection for a CLI arg's DB path and guarantee it closes.

    `sqlite3.Connection.__enter__` manages transactions, not handle
    lifetime, so a plain `with get_db(...)` would leave the handle open --
    this wraps it in `contextlib.closing` around the resolved path.

    `need_vectors=True` is Task 12's per-operation gate: pass it from a
    command that will touch item_vectors/reference_vectors (ingest, library
    sync/search/embed, eval) so a Python without the sqlite-vec extension
    refuses here, clearly and once, instead of the command body reaching
    "no such table: item_vectors" partway through -- get_db() itself leaves
    those tables uncreated in that case (db.py:_ensure_vec_tables), on
    purpose, rather than raise attempting a CREATE VIRTUAL TABLE the
    extension cannot support. `runs scan/compare/list/show/record` and
    `claims` never pass this: CLAUDE.md's own framing is "the ledger and
    claim checking need no model; the feed does," and that guarantee is the
    entire point of Task 12 -- it must hold even when vectors are broken.
    """
    import sqlite3

    from attestation.db import get_db, resolve_db_path, vector_extension_available
    from attestation.db import vector_extension_unavailable_message as _vec_msg

    path = resolve_db_path(db_arg)
    try:
        # A path whose directory does not exist yet is an ordinary first run,
        # not an error -- but a path under a directory that cannot be created
        # is a typo, and it should read as one.
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = get_db(path)
    except (AttributeError, OSError, sqlite3.Error) as exc:
        # A typo in ATTEST_DB, or a cwd the user cannot write, printed 18 lines of
        # traceback ending in "unable to open database file" -- which does not
        # say WHICH file, and so does not say which typo. Every other failure
        # in this CLI is a sentence; this one was the exception because it fired
        # before any command body ran, outside every command's own error
        # handling. mkdir raises OSError, sqlite3 raises OperationalError (not
        # an OSError), and get_db() itself now degrades the one AttributeError
        # it knows about (Task 12's missing enable_load_extension) rather than
        # raising it -- AttributeError stays in this filter as a hedge against
        # a variant this composition root has not seen yet, so a future one
        # degrades this one call rather than killing every subcommand outright.
        raise SystemExit(fail(f"cannot open database at {path}: {exc}")) from exc
    if need_vectors and not vector_extension_available(conn):
        conn.close()
        raise SystemExit(fail(_vec_msg()))
    with contextlib.closing(conn):
        yield conn


def fail(message: str) -> int:
    """Report a failure on stderr and return the exit code.

    Every failure path printed to stdout, so `attest runs list > runs.txt`
    wrote "no runs recorded" into the data file and `| jq` fed the complaint to
    jq. Exit codes are for programs; streams are how a program separates its
    answer from its excuse.
    """
    print(message, file=sys.stderr)
    return 1


# Every subcommand's one-line purpose, typed ONCE. build_parser reads from
# this for `add_parser(..., help=HELP[name])`; `_documented` (below) reads
# the same entry to set each `cmd_*` handler's docstring first line, so
# `attest <cmd> --help` and `cmd_<name>.__doc__` share one string rather
# than two that can drift apart -- the failure `test_a_subcommand_help_
# describes_what_it_prints` exists to catch. `runs`'s sub-subcommands use a
# dotted key ("runs.scan") since they are not top-level attest subcommands.
HELP: dict[str, str] = {
    "ingest": "fetch feeds, embed, store",
    "tag": "LLM-tag untagged items (topic tags + content type)",
    "serve": "run the web UI",
    "eval": "cross-validated AUC for a persona's click classifier",
    "warmup": "pin chat + embedding models in VRAM",
    "reload": "restart running MCP servers so code edits take effect",
    "backup": "write a consistent copy of the database",
    "reembed": "rebuild every vector with the configured embedder, keeping everything else",
    "emit": "agent configs generated from the tool surfaces",
    "manifest": "what a packager needs to know, derived from this package",
    "kg-report": "knowledge-graph health + topic clusters",
    "claims": "verify claims written in Markdown or LaTeX against runs",
    "browse": "open the ledger in Datasette (read-only)",
    "support": "check that each cited paper supports the sentence citing it",
    "runs": "experiment ledger read from artifacts on disk",
    "runs.scan": "re-read runs from a workspace directory",
    "runs.list": "runs in the ledger",
    "runs.compare": "rank the arms of an experiment family",
    "runs.plan": "which seed runs would separate the top arms of a family, and what they cost",
    "runs.show": "one run in full",
    "runs.record": "write per-arm result/config files the ledger can scan",
    "runs.lineage": "trace a run back through its datasets to the runs and builds that made them",
    "model": "registered model versions, traced to the runs and data that made them",
    "model.trace": "trace a model version to the run that output its files and that run's data",
    "runs.status": "runs in flight now (submitted, running, stale), read from state.json files",
    "runs.watch": "poll runs in flight and report transitions since the last poll (--once: cron)",
    "bootstrap-persona": "write pseudo-clicks for a persona",
    "persona-merge": "fold duplicate personas into one; their names become aliases of it",
    "install": "idempotent setup + --check doctor mode",
    "library": "the deduplicated reference library (BibTeX, Zotero, feed, opt-in web)",
    "library.sync": "read every configured source into the store",
    "library.search": "search the library (semantic when embedded)",
    "library.tag": "LLM-tag untagged references",
    "library.embed": "embed references that have no vector",
    "library.status": "counts per source, vectors, tags, citation edges",
    "library.related": "what a reference cites and what cites it, from real reference lists",
    "research": "search arXiv/PubMed/CrossRef for papers and keep them in the library",
    "sources": "manage feed sources (RSS URLs and research: topics)",
    "sources.add": "register an RSS feed or a research: topic (no fetch; next ingest)",
    "library.fulltext": "fetch bodies (arXiv PDF / PMC XML) for references that lack one",
    "library.export": "write a filtered set of references as one .bib (new files only)",
    "library.dashboard": "write the library dashboard JSON (a host page's one input file)",
    "library.bib": "write each persona's bibliography .bib into ATTEST_BIB_OUT; no-op when unset",
    "bib": "the citation manager: search, format, import, edit, merge and export references",
    "bib.search": "search the library (semantic when embedded, keyword otherwise)",
    "bib.show": "one reference in full: fields, sources, tags, note, BibTeX, citation",
    "bib.format": "formatted citations in a bundled CSL style (APA, IEEE, Chicago, Nature...)",
    "bib.import": "read a .bib file (or a local zotero.sqlite) into the library; files untouched",
    "bib.edit": "edit a reference's fields, note or tags; the owner's .bib follows",
    "bib.merge": "list duplicate references, or merge one into another (aliases kept)",
    "bib.export": "write references as BibTeX or formatted text (new files only)",
    "desk": "the Reading desk page: today's ranked papers, verdicts taken back",
    "desk.build": "render the page for a persona to a file (imports pending verdicts first)",
    "desk.import": "record the page's pending verdicts as clicks",
    "desk.refresh": "import, build and publish as configured in .env; no-op when unconfigured",
    "prereg": "preregister a prediction about a family's arms; judge it once the runs exist",
    "prereg.add": "sign a hypothesis (family, metric, predicted ordering, margin) before the runs",
    "prereg.check": "judge registered hypotheses against the ledger; exit 1 on refuted/altered",
    "prereg.list": "registered hypotheses and anything changed since they were signed",
    "record": "signed run records: what a run read, checked and concluded",
    "record.create": "sign a run record from a JSON spec (for tools outside attest)",
    "record.verify": "check a run record's signature and the files it names",
    "record.key": "print this install's record-signing public key and key id",
}


def _documented(name: str):
    """Decorator: set a `cmd_*` handler's docstring from `HELP[name]`.

    Applied at the def site, so the docstring exists the moment the module
    is imported -- unlike setting `__doc__` inside `build_parser`, which
    would leave it `None` until that function is first called. `HELP[name]`
    becomes the docstring's first line; any rationale already written below
    it (the function's own literal docstring, holding only the rationale
    body with no summary line -- see the functions below) is kept as the
    paragraph(s) that follow, never retyped here.
    """

    def decorate(func):
        """Apply to one `cmd_*` function: derive its `__doc__` and return it
        unchanged otherwise -- this is a docstring rewrite, not a wrapper."""
        body = inspect.cleandoc(func.__doc__ or "")
        func.__doc__ = HELP[name] + (f"\n\n{body}" if body else "")
        return func

    return decorate


def build_parser() -> argparse.ArgumentParser:
    """Assemble every `attest` subcommand, each `help=` read from `HELP`
    rather than retyped (see `HELP` and `_documented` above), so `--help`
    and `cmd_<name>.__doc__` share one string and cannot drift the way
    `eval --help` once did (see `test_a_subcommand_help_describes_
    what_it_prints`)."""
    p = argparse.ArgumentParser(prog="attest")
    p.add_argument("--version", action="version", version=f"attest {version('attestation')}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_db(sp):
        """Add the --db flag every subcommand but warmup/emit/install shares."""
        sp.add_argument(
            "--db",
            default=None,
            help="DB path. Resolution order if omitted: ATTEST_DB (or RSS_DB) env var > "
            "~/.hermes/skills/science-recommendations/data/hermes.db (if it exists) > ./hermes.db",
        )

    sp = sub.add_parser("ingest", help=HELP["ingest"])
    add_db(sp)
    sp.add_argument("--feeds", default=_default_feeds_path())
    sp.add_argument("--no-research", action="store_true", help="skip research: feeds this run")
    sp.add_argument(
        "--fulltext-limit", type=int, default=10, help="bodies to fetch after ingest (0 = none)"
    )
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("research", help=HELP["research"])
    add_db(sp)
    sp.add_argument("query")
    sp.add_argument(
        "--sources", default="arxiv,pubmed", help="comma-separated: arxiv,pubmed,crossref,openalex"
    )
    sp.add_argument("--journal", help="pubmed/crossref only")
    sp.add_argument("--since-days", type=int, default=365)
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--no-store", action="store_true", help="preview; do not write the library")
    sp.set_defaults(func=cmd_research)

    sp = sub.add_parser("sources", help=HELP["sources"])
    add_db(sp)
    src_sub = sp.add_subparsers(dest="sources_command", required=True)
    ap = src_sub.add_parser("add", help=HELP["sources.add"])
    ap.add_argument("url", help="an RSS/Atom URL or research:<clients>?q=<query>[&journal=...]")
    ap.add_argument("--title")
    ap.add_argument("--user", help="persona to record as the one who added it")
    ap.set_defaults(func=cmd_sources_add)

    sp = sub.add_parser("tag", help=HELP["tag"])
    add_db(sp)
    sp.add_argument("--limit", type=int, default=None, help="max items to tag this run")
    sp.set_defaults(func=cmd_tag)

    sp = sub.add_parser("serve", help=HELP["serve"])
    add_db(sp)
    sp.add_argument("--port", type=int, default=8899)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("eval", help=HELP["eval"])
    add_db(sp)
    sp.add_argument("--user", required=True)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("warmup", help=HELP["warmup"])
    sp.set_defaults(func=cmd_warmup)

    sp = sub.add_parser("reload", help=HELP["reload"])
    sp.set_defaults(func=cmd_reload)

    sp = sub.add_parser("backup", help=HELP["backup"])
    add_db(sp)
    sp.add_argument("dest", help="path to write; must not already exist")
    sp.set_defaults(func=cmd_backup)

    sp = sub.add_parser("reembed", help=HELP["reembed"])
    add_db(sp)
    sp.add_argument(
        "--force",
        action="store_true",
        help="drop and rebuild even when the stored model and width already match",
    )
    sp.set_defaults(func=cmd_reembed)

    sp = sub.add_parser("emit", help=HELP["emit"])
    sp.add_argument(
        "--write", action="store_true", help="write the Claude agent files (default: report only)"
    )
    sp.set_defaults(func=cmd_emit)

    sp = sub.add_parser("manifest", help=HELP["manifest"])
    sp.set_defaults(func=cmd_manifest)

    sp = sub.add_parser("kg-report", help=HELP["kg-report"])
    add_db(sp)
    sp.add_argument("--min-size", type=int, default=3, help="smallest cluster to list")
    sp.set_defaults(func=cmd_kg_report)

    sp = sub.add_parser("claims", help=HELP["claims"])
    add_db(sp)
    sp.add_argument("path", nargs="?", help="file or directory (default: $RESEARCH_ROOT)")
    sp.add_argument("--verdict", help="show only this verdict")
    sp.add_argument(
        "--coverage",
        action="store_true",
        help="instead: list numbers in prose that no claim covers",
    )
    sp.add_argument("--record", metavar="OUT.json", help="also write a signed run record")
    sp.add_argument("--force-record", action="store_true", help="replace an existing record")
    sp.add_argument(
        "--citations",
        action="store_true",
        help="instead: list citation keys (cite= and LaTeX \\cite) the bibliography lacks",
    )
    sp.add_argument(
        "--figures",
        action="store_true",
        help="instead: check each included figure against the files it was drawn from",
    )
    sp.set_defaults(func=cmd_claims)

    sp = sub.add_parser("browse", help=HELP["browse"])
    add_db(sp)
    sp.add_argument("--port", type=int, default=8898)
    sp.add_argument("--open", action="store_true", help="open a browser window")
    sp.set_defaults(func=cmd_browse)

    sp = sub.add_parser("support", help=HELP["support"])
    add_db(sp)
    sp.add_argument("path", nargs="?", help="a Markdown or .tex draft, or a directory of them")
    sp.add_argument("--sentence", help="check one sentence instead of a draft (needs --cite)")
    sp.add_argument("--cite", help="the citation key, DOI or arXiv id --sentence cites")
    sp.add_argument(
        "--judge",
        choices=("auto", "llm", "none"),
        default="auto",
        help="auto: the local model, else the deterministic check; none: deterministic only",
    )
    sp.add_argument("--verdict", help="show only this verdict")
    sp.add_argument(
        "--fail-on",
        default="contradicted",
        help="comma-separated verdicts that make the exit status 1 (default: contradicted)",
    )
    sp.add_argument("--limit", type=int, default=None, help="check at most this many citations")
    sp.add_argument("--json", action="store_true", help="print the result as JSON")
    sp.set_defaults(func=cmd_support)

    sp = sub.add_parser("desk", help=HELP["desk"])
    add_db(sp)
    desk_sub = sp.add_subparsers(dest="desk_command", required=True)
    dp = desk_sub.add_parser("build", help=HELP["desk.build"])
    dp.add_argument("--user", required=True)
    dp.add_argument("--out", required=True, type=Path)
    dp.add_argument("--limit", type=int, default=20)
    dp.set_defaults(func=cmd_desk_build)
    dp = desk_sub.add_parser("import", help=HELP["desk.import"])
    dp.add_argument("--user", required=True)
    dp.set_defaults(func=cmd_desk_import)
    dp = desk_sub.add_parser("refresh", help=HELP["desk.refresh"])
    dp.set_defaults(func=cmd_desk_refresh)

    sp = sub.add_parser("runs", help=HELP["runs"])
    add_db(sp)
    runs_sub = sp.add_subparsers(dest="runs_command", required=True)

    rp = runs_sub.add_parser("scan", help=HELP["runs.scan"])
    rp.add_argument("--root", help="workspace dir (default: $RESEARCH_ROOT)")
    rp.add_argument("--project", help="scan only this project")
    rp.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exit 1 when any record is QUARANTINED (fails conformance); --no-strict"
        " still lists them and exits 0 (default: strict)",
    )
    rp.set_defaults(func=cmd_runs_scan)

    rp = runs_sub.add_parser("list", help=HELP["runs.list"])
    rp.add_argument("--project")
    rp.add_argument("--family")
    rp.add_argument("--limit", type=int, default=20)
    rp.set_defaults(func=cmd_runs_list)

    rp = runs_sub.add_parser("compare", help=HELP["runs.compare"])
    rp.add_argument("family")
    rp.add_argument("--metric", help="default: the metric most arms share")
    rp.add_argument("--project", help="required when the family exists in more than one project")
    rp.set_defaults(func=cmd_runs_compare)

    rp = runs_sub.add_parser("plan", help=HELP["runs.plan"])
    rp.add_argument("family")
    rp.add_argument("--metric", help="default: the metric most arms share")
    rp.add_argument("--project", help="required when the family exists in more than one project")
    rp.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="interval level the seed counts are sized for (default 0.95, what runs compare uses)",
    )
    rp.add_argument(
        "--power",
        type=float,
        default=0.8,
        help="chance a replicated experiment separates a pair if the estimates hold (default 0.8)",
    )
    rp.add_argument("--top", type=int, default=3, help="how many top arms to plan for (2-5)")
    rp.add_argument("--json", action="store_true", help="print the plan as JSON")
    rp.set_defaults(func=cmd_runs_plan)

    rp = runs_sub.add_parser("show", help=HELP["runs.show"])
    rp.add_argument("project")
    rp.add_argument("name")
    rp.set_defaults(func=cmd_runs_show)

    rp = runs_sub.add_parser("lineage", help=HELP["runs.lineage"])
    rp.add_argument("run", help="the run directory (or its attestation/run.json)")
    rp.add_argument(
        "--search",
        action="append",
        default=[],
        metavar="PATH",
        help="where to find dataset and run records (repeatable; default: the current directory)",
    )
    rp.add_argument("--json", action="store_true", help="print the lineage as JSON")
    rp.set_defaults(func=cmd_runs_lineage)

    rp = runs_sub.add_parser("status", help=HELP["runs.status"])
    rp.add_argument("--root", help="workspace dir (default: $RESEARCH_ROOT)")
    rp.add_argument("--project", help="only this project")
    rp.add_argument(
        "--stale-hours",
        type=float,
        default=None,
        help="flag a running job stale after this long with no transition and no heartbeat"
        " (without one: no write to history.jsonl/logs/steps) (default: 2; evidence, never"
        " a verdict)",
    )
    rp.add_argument("--json", action="store_true", help="print the rows as JSON")
    rp.set_defaults(func=cmd_runs_status)

    rp = runs_sub.add_parser("watch", help=HELP["runs.watch"])
    rp.add_argument("--root", help="workspace dir (default: $RESEARCH_ROOT)")
    rp.add_argument("--project", help="only this project")
    rp.add_argument(
        "--interval",
        type=float,
        default=None,
        metavar="SECONDS",
        help="seconds between polls (default: 30, minimum 1)",
    )
    rp.add_argument("--once", action="store_true", help="poll once and exit (for cron and tests)")
    rp.add_argument(
        "--stale-hours",
        type=float,
        default=None,
        help="as `runs status`: flag a running job stale after this long (default: 2;"
        " evidence, never a verdict)",
    )
    rp.add_argument(
        "--state-file",
        metavar="PATH",
        help="where the last-seen snapshot lives (default: one file per workspace under"
        " $HERMES_HOME/run-watch/)",
    )
    rp.add_argument(
        "--notify",
        action="append",
        metavar="SINK",
        help="where events go (repeatable; default: stdout): stdout, jsonl[:PATH] (- or no"
        " path = stdout), command:SHELL_COMMAND (event JSON on stdin, ATTEST_EVENT_* in the"
        " environment), webhook[:URL] (POSTs off this machine: needs ATTEST_NOTIFY_WEB=1;"
        " prefer ATTEST_NOTIFY_WEBHOOK_URL to typing the URL)",
    )
    rp.set_defaults(func=cmd_runs_watch)

    rp = runs_sub.add_parser("record", help=HELP["runs.record"])
    rp.add_argument("family")
    rp.add_argument(
        "--arm",
        dest="arms",
        action="append",
        nargs="+",
        metavar=("NAME", "METRIC=VALUE"),
        required=True,
        help="one arm: its name, then one or more METRIC=VALUE pairs",
    )
    rp.add_argument("--corpus", help="corpus name; declares it in corpora.toml")
    rp.add_argument(
        "--direction",
        dest="directions",
        action="append",
        default=[],
        metavar="METRIC=lower_is_better|higher_is_better",
        help="declare a metric not already in ledger.METRIC_DIRECTION",
    )
    rp.add_argument(
        "--config",
        dest="config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra provenance pair written into each arm's config file",
    )
    rp.add_argument("--root", default=".", help="where to write files (default: cwd)")
    rp.add_argument("--dry-run", action="store_true", help="print the manifest, write nothing")
    rp.add_argument("--force", action="store_true", help="overwrite existing files/entries")
    rp.add_argument(
        "--scan", action="store_true", help="also run `runs scan` and print `runs compare`"
    )
    rp.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --scan, exit 1 when any record is QUARANTINED (fails conformance); --no-strict"
        " still lists them and exits 0 (default: strict)",
    )
    rp.set_defaults(func=cmd_runs_record)

    sp = sub.add_parser("library", help=HELP["library"])
    add_db(sp)
    lib_sub = sp.add_subparsers(dest="library_command", required=True)

    lp = lib_sub.add_parser("sync", help=HELP["library.sync"])
    lp.add_argument(
        "--sources", help="comma-separated subset: bibtex,zotero,feed,arxiv,crossref,s2"
    )
    lp.add_argument("--limit", type=int, help="max rows per enricher and per embed pass")
    lp.set_defaults(func=cmd_library_sync)

    lp = lib_sub.add_parser("search", help=HELP["library.search"])
    lp.add_argument("query", nargs="?", default="")
    lp.add_argument("--author", help="surname filter")
    lp.add_argument("--year", type=int)
    lp.add_argument("--tag")
    lp.add_argument("--limit", type=int, default=10)
    lp.set_defaults(func=cmd_library_search)

    lp = lib_sub.add_parser("tag", help=HELP["library.tag"])
    lp.add_argument("--limit", type=int)
    lp.set_defaults(func=cmd_library_tag)

    lp = lib_sub.add_parser("embed", help=HELP["library.embed"])
    lp.add_argument("--limit", type=int)
    lp.set_defaults(func=cmd_library_embed)

    lp = lib_sub.add_parser("status", help=HELP["library.status"])
    lp.set_defaults(func=cmd_library_status)

    lp = lib_sub.add_parser("related", help=HELP["library.related"])
    lp.add_argument("key", help="citation key, DOI, arXiv id, or library identity")
    lp.set_defaults(func=cmd_library_related)

    lp = lib_sub.add_parser("fulltext", help=HELP["library.fulltext"])
    lp.add_argument("--limit", type=int, default=10)
    lp.set_defaults(func=cmd_library_fulltext)

    lp = lib_sub.add_parser("bib", help=HELP["library.bib"])
    lp.add_argument("--user", help="one persona (default: every persona with signal)")
    lp.set_defaults(func=cmd_library_bib)
    lp = lib_sub.add_parser("dashboard", help=HELP["library.dashboard"])
    lp.add_argument(
        "--out",
        help="output path (default: $ATTEST_LIBRARY_DASHBOARD, else the Research Desk's"
        " workspace/research-desk/library/library.json)",
    )
    lp.add_argument(
        "--persona", help="whose saved papers to mark (default: $ATTEST_DESK_USER, else owner)"
    )
    lp.add_argument(
        "--limit", type=int, default=5000, help="max references listed (default and maximum: 5000)"
    )
    lp.add_argument(
        "--style",
        help="the citation style precomputed into each row (default: $ATTEST_CITATION_STYLE,"
        " else apa)",
    )
    lp.set_defaults(func=cmd_library_dashboard)
    lp = lib_sub.add_parser("export", help=HELP["library.export"])
    lp.add_argument(
        "--bib", required=True, help="output path; refuses to overwrite without --force"
    )
    lp.add_argument("--author")
    lp.add_argument("--year", type=int)
    lp.add_argument("--tag")
    lp.add_argument("--source", help="reference_sources.source prefix, e.g. zotero, research:arxiv")
    lp.add_argument("--force", action="store_true")
    lp.set_defaults(func=cmd_library_export)

    from attestation import cli_bib  # lazy: `attest --help` must stay fast

    cli_bib.register(sub, add_db)

    sp = sub.add_parser("bootstrap-persona", help=HELP["bootstrap-persona"])
    add_db(sp)
    sp.add_argument("name")
    sp.add_argument("-k", type=int, default=30)
    sp.set_defaults(func=cmd_bootstrap_persona)

    sp = sub.add_parser("persona-merge", help=HELP["persona-merge"])
    add_db(sp)
    sp.add_argument("into", help="the persona to keep, e.g. matt")
    sp.add_argument("drop", nargs="+", help='duplicates to fold in, e.g. "Matthew Goldey"')
    sp.set_defaults(func=cmd_persona_merge)

    _add_record_parser(sub)

    from attestation import cli_prereg  # lazy, like cli_bib

    cli_prereg.register(sub, add_db)

    from attestation import cli_model

    cli_model.register(sub)

    # Commands that name a tracker live with the adapters (tracker names stay
    # in ledger_adapters/, tests/test_tracker_names.py); their HELP joins this one.
    from attestation import ledger_adapters

    for command in ledger_adapters.COMMANDS:
        HELP.update(command.HELP)
        command.register(sub)

    sp = sub.add_parser("install", help=HELP["install"])
    sp.add_argument("--check", action="store_true", help="detect only, change nothing")
    sp.add_argument("--yes", action="store_true", help="non-interactive consent")
    sp.add_argument("--now", action="store_true", help="also run the tag backfill inline")
    sp.set_defaults(func=cmd_install)
    return p


def _add_record_parser(sub) -> None:
    """`attest record create|verify|key` -- see `attestation.run_record`."""
    from attestation.run_record import verify as record_verify

    sp = sub.add_parser("record", help=HELP["record"])
    rec_sub = sp.add_subparsers(dest="record_command", required=True)
    rp = rec_sub.add_parser("create", help=HELP["record.create"])
    rp.add_argument("--spec", required=True, help="the run, as JSON (see the design spec)")
    rp.add_argument("--out", required=True, help="where to write the record")
    rp.add_argument("--root", default=None, help="where the spec's paths resolve (default: cwd)")
    rp.add_argument("--force", action="store_true", help="replace an existing record")
    rp.set_defaults(func=cmd_record_create)
    rp = rec_sub.add_parser("verify", help=HELP["record.verify"])
    record_verify.add_arguments(rp)
    rp.set_defaults(func=cmd_record_verify)
    rp = rec_sub.add_parser("key", help=HELP["record.key"])
    rp.add_argument("--export", metavar="PUB.pem", help="also write the public key here")
    rp.set_defaults(func=cmd_record_key)


def warmup() -> None:
    """Pin chat + embed models in VRAM. Ollama-specific by design: derives the
    native /api base from the /v1 base URL; other backends don't need pinning."""
    from attestation.llm import (
        BackendNotConfigured,
        base_url,
        chat_model,
        chat_target,
        embed_model,
    )

    try:
        if chat_target().url_source.startswith("Hermes"):
            print("warmup is Ollama-only; chat is the model Hermes is connected to -- skipping")
            return
        chat_model()
    except BackendNotConfigured as exc:
        print(str(exc))
        return

    # How long Ollama holds the models in RAM after warmup.
    #
    # This was `-1` -- forever, until Ollama restarts. On a 23 GB machine that
    # pinned 5.4 GB across two llama-server processes and the kernel started
    # OOM-killing whatever else was running: a browser, a quantum-chemistry
    # job, the terminal. The pin exists so a demo does not stall on a cold
    # model load, and a demo is minutes long, not permanent.
    keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")
    native = base_url().rstrip("/").removesuffix("/v1")
    try:
        httpx.post(
            f"{native}/api/chat",
            json={
                "model": chat_model(),
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"num_ctx": 8192},
            },
            timeout=300,
        ).raise_for_status()
        httpx.post(
            f"{native}/api/embed",
            json={"model": embed_model(), "input": "warmup", "keep_alive": keep_alive},
            timeout=300,
        ).raise_for_status()
    except httpx.HTTPError:
        print("warmup is Ollama-only; skipping for this backend")
        return
    print(f"models loaded (chat={chat_model()}, keep_alive={keep_alive})")


def _running_mcp_pids() -> list[int]:
    """PIDs of live `attest-mcp` processes, excluding the `uv run` wrappers.

    Matching the console script rather than the command line: a wrapper shares
    the same argv, and signalling it kills the shim while the watchdog
    respawns the pair, which looks like it worked and does not reload.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["pgrep", "-f", "bin/attest-mcp$"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(line) for line in out.split() if line.isdigit() and int(line) != os.getpid()]


def _emit_agent_files(root, write: bool) -> int:
    """Report -- or with `write`, create -- the .claude/agents files.

    Split from `cmd_emit` for the complexity ratchet, and because "is the MCP
    config right" and "are the agent files right" are two questions with two
    answers.
    """
    from attestation import emit

    agents_dir = root / ".claude" / "agents"
    generated = emit.claude_agents(root)

    if not write:
        stale = [
            name
            for name, body in generated.items()
            if not (agents_dir / f"attestation-{name}.md").is_file()
            or (agents_dir / f"attestation-{name}.md").read_text() != body
        ]
        if stale:
            print(f"{len(stale)} agent file(s) missing or differing: {', '.join(sorted(stale))}")
            print("  run `attest emit --write` to regenerate (an existing file that differs")
            print("  is reported, never overwritten -- a deliberate edit survives)")
        else:
            print(f"claude agents: all {len(generated)} present and current")
        return 0

    agents_dir.mkdir(parents=True, exist_ok=True)
    wrote, refused = [], []
    for name, body in generated.items():
        path = agents_dir / f"attestation-{name}.md"
        # Write only what is missing or already matches. An existing file whose
        # contents differ is someone's edit, and losing it is not this
        # command's call: the realistic path is not running --write on a file
        # you just changed, it is adding a fifth surface and silently losing an
        # unrelated edit as a side effect.
        if path.is_file() and path.read_text() != body:
            refused.append(name)
            continue
        path.write_text(body)
        wrote.append(name)

    if wrote:
        print(f"wrote {len(wrote)} agent file(s) to {agents_dir}")
    if refused:
        print(f"{len(refused)} file(s) differ from what would be generated and were LEFT")
        for name in sorted(refused):
            print(f"  {agents_dir / f'attestation-{name}.md'}")
        print("  delete one to accept the generated version, or keep your edit")
        return 1
    return 0


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _desk_import_line(got) -> str:
    if got is None:
        return "verdicts: nothing to import"
    return f"verdicts: recorded {got.recorded}, unchanged {got.unchanged}, skipped {got.skipped}"


@_documented("desk.build")
def cmd_desk_build(args: argparse.Namespace) -> int:
    """Pending page verdicts are imported first so the page never shows a
    paper already judged."""
    from attestation import desk
    from attestation.embed import Embedder
    from attestation.rank import get_user

    with open_db(args.db, need_vectors=True) as conn:
        user = get_user(conn, args.user)
        if user is None:
            return fail(f"no persona {args.user!r}")
        print(_desk_import_line(desk.import_pending(conn)))
        _write_atomic(args.out, desk.render_desk(conn, Embedder(), user["id"], args.limit))
    print(f"wrote {args.out}")
    return 0


@_documented("desk.import")
def cmd_desk_import(args: argparse.Namespace) -> int:
    """Without building anything: the rehearsal and a curious operator use it."""
    from attestation import desk
    from attestation.rank import get_user

    state_path, _ = desk.desk_config()
    with open_db(args.db) as conn:
        user = get_user(conn, args.user)
        if user is None:
            return fail(f"no persona {args.user!r}")
        if state_path is None:
            print("desk not configured: ATTEST_DESK_STATE is unset")
            return 0
        got = desk.import_verdicts(conn, user["id"], desk.read_state(state_path))
    print(_desk_import_line(got))
    return 0


@_documented("desk.refresh")
def cmd_desk_refresh(args: argparse.Namespace) -> int:
    """What the hourly refresh runs. Unconfigured, or configured for a persona
    that the first conversation has not created yet, is success: the refresh
    must not go red on a machine that simply has no desk yet."""
    from attestation import desk
    from attestation.embed import Embedder
    from attestation.rank import get_user

    state_path, name = desk.desk_config()
    if state_path is None or name is None:
        print("desk not configured: set ATTEST_DESK_STATE and ATTEST_DESK_USER")
        return 0
    with open_db(args.db, need_vectors=True) as conn:
        user = get_user(conn, name)
        if user is None:
            print(f"desk: no persona {name!r} yet; nothing built")
            return 0
        print(_desk_import_line(desk.import_pending(conn)))
        out = desk.desk_output_path()
        _write_atomic(out, desk.render_desk(conn, Embedder(), user["id"]))
    print(f"wrote {out}")
    command = (os.environ.get("ATTEST_DESK_PUBLISH") or "").strip()
    if not command:
        return 0
    try:
        done = desk.publish(command)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"desk: publish FAILED ({exc})")
        return 1
    if done.returncode != 0:
        print(f"desk: publish FAILED (exit {done.returncode}): {done.stderr.strip()[:300]}")
        return 1
    refused = desk.refusal(done.stdout)
    if refused is not None:
        print(f"desk: publish FAILED (refused): {refused[:300]}")
        return 1
    # The publisher's own output (for a hosted page, its link) is passed
    # through: it is what the caller has to show the reader.
    if done.stdout.strip():
        print(done.stdout.strip()[:2000])
    print("desk: published")
    return 0


@_documented("backup")
def cmd_backup(args: argparse.Namespace) -> int:
    """
    A single-file copy, exact and restorable -- exists because `cp hermes.db
    backup.db` is what an operator types and it silently drops the WAL -- the
    copy opens, looks intact, and is missing the newest writes. Five such
    copies were found beside the live database.
    """
    from attestation.db import backup_db, get_db, resolve_db_path

    src = resolve_db_path(args.db)
    if not src.exists():
        return fail(f"no database at {src}")
    try:
        dest = backup_db(get_db(src), args.dest)
    except FileExistsError as exc:
        print(str(exc))
        return 1
    size = dest.stat().st_size / 1e6
    print(f"wrote {dest} ({size:.1f} MB) — restore by copying it back over {src}")
    return 0


@_documented("reembed")
def cmd_reembed(args: argparse.Namespace) -> int:
    """Switch an existing database to the configured EMBED_MODEL/EMBED_DIMS
    in place (spec 2026-10-06, decision 6). The new embedder must answer
    before anything is dropped, and a backup is taken before the drop. On a
    database that already matches, only the rows with no vector are filled,
    so a run cut short is finished by running it again."""
    import time

    from attestation import library
    from attestation.db import drop_vectors, get_db, resolve_db_path
    from attestation.embed import Embedder
    from attestation.ingest import embed_missing_items

    path = resolve_db_path(args.db)
    if not path.exists():
        return fail(f"no database at {path}")
    embedder = Embedder()
    try:
        embedder.embed_query("attest reembed check")
    except Exception as exc:  # noqa: BLE001 -- any failure of the configured
        # embedder (auth, EOL model, network, wrong shape) must stop this
        # before the index is dropped; the message is the diagnosis.
        print(f"reembed: the configured embedder did not answer, nothing changed ({exc})")
        return 1
    try:
        get_db(path).close()
        mismatched = None
    except RuntimeError as exc:  # the dims/model guard in _ensure_vec_tables
        mismatched = str(exc)
    if mismatched or args.force:
        backup = path.with_name(f"{path.stem}.pre-reembed-{time.strftime('%Y%m%d-%H%M%S')}.db")
        drop_vectors(path, backup)
        print(
            f"backed up to {backup}; dropped the vector index"
            + (f" ({mismatched})" if mismatched else "")
        )
    with open_db(args.db, need_vectors=True) as conn:
        items = embed_missing_items(conn, embedder)
        print(f"items: {items} re-embedded")
        done, missing, error = library.embed_missing(conn, embedder, None)
    print(
        f"references: {done} re-embedded, {missing} still without a vector"
        + (f" ({error})" if error else "")
    )
    # A live attest-mcp holds the OLD model's profile vectors in memory
    # (rank._PROFILE_VEC_CACHE) and never reloads on its own.
    print("run `attest reload` so live MCP servers pick up the new vectors")
    return 1 if error else 0


@_documented("manifest")
def cmd_manifest(args: argparse.Namespace) -> int:
    """`attest manifest`: the integration facts, as JSON on stdout.

    A packager (agentmarkit's starter presets, today) otherwise transcribes
    them by hand into its own repo, where they go stale -- which is how a pin
    sat 81 commits behind and `HERMES_HOME` went undocumented for a release.
    Everything printed is derived from this package, never typed twice.
    """
    from attestation import manifest

    print(manifest.render(), end="")
    return 0


@_documented("emit")
def cmd_emit(args: argparse.Namespace) -> int:
    """
    Reports by default -- or with --write, produces -- the per-surface agent
    configs. Reporting is the default because nothing here overwrites: a
    difference between generated and on-disk is a fact the user acts on, not
    one this command resolves for them. See emit.py's module docstring.
    """
    import subprocess

    from attestation import emit
    from attestation.install import _checkout_root, _find_agent_binary

    root = _checkout_root()
    if root is None:
        print("not running from a checkout; nothing to point a config at")
        return 1

    agent = _find_agent_binary()
    if agent:
        proc = subprocess.run(
            [agent, "config", "get", "mcp_servers"], capture_output=True, text=True, timeout=60
        )
        findings = emit.check_hermes(emit.parse_config_dump(proc.stdout), root)
        if findings:
            print(f"{len(findings)} config problem(s):")
            for f in findings:
                print(f"  [{f.kind}] {f.detail}")
        else:
            print(f"mcp surfaces: all {len(emit.hermes_servers(root))} present and current")
    else:
        print("no agent binary found; skipping the MCP config check")

    return _emit_agent_files(root, args.write)


@_documented("reload")
def cmd_reload(args: argparse.Namespace) -> int:
    """
    An MCP server is spawned once per session and never reloads. Both live
    servers here were once found running code five commits stale -- the Hermes
    gateway and a Claude Code session, against commits made hours later -- so
    every fix landed in between was invisible to the agent using them.

    `hermes mcp test` does not catch that: it spawns a FRESH process, so it
    reports the code on disk rather than what a session is serving.

    Signalling is enough, but the respawn is LAZY: measured against a live
    Hermes gateway, nothing restarted for at least ten seconds after the kill
    and the new process appeared only when a tool was next called. So a reload
    leaves the server down rather than instantly fresh, which is fine for a
    chat session and worth saying rather than implying otherwise.
    """
    import signal

    pids = _running_mcp_pids()
    if not pids:
        print("no running attest-mcp servers; nothing to reload")
        return 0
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError) as exc:
            # A watchdog may reap or restart one between listing and
            # signalling. That is a race, not a failure, and must not stop
            # the remaining servers from being reloaded.
            print(f"  {pid}: already gone ({type(exc).__name__})")
            continue
        print(f"  {pid}: signalled")
    print(
        f"stopped {len(pids)} server(s). Each respawns on its client's next tool"
        " call, so the first call after this is slower and picks up your edits."
    )
    return 0


@_documented("warmup")
def cmd_warmup(args: argparse.Namespace) -> int:
    import attestation.cli  # self-import so tests can monkeypatch attestation.cli.warmup

    attestation.cli.warmup()
    return 0


def _citation_resolver(target: Path | None = None):
    """The configured bibliographic sources (plus, for a LaTeX target, the
    `.bib` files beside each paper; no target, as for `attest support
    --sentence`, is the configured sources alone).

    Imported here rather than at module scope, matching
    `attestation.mcp.claims_tools._citation_resolver`: `claims.check` takes
    the resolver as an injected argument precisely so the ledger does not
    depend on the citation readers at import time, and this wiring should not
    undo that. `Resolver.from_env()` only stores paths and reads
    `ATTEST_CITATION_WEB` -- it does not touch a `.bib` file or Zotero's
    sqlite database until a lookup happens, so there is nothing here to guard
    against with a broad except.
    """
    from attestation import citations, latex

    bib_paths = latex.resolver_bib_paths(target) if target is not None else None
    return citations.Resolver.from_env(bib_paths=bib_paths)


def _print_coverage(target: Path) -> int:
    """`attest claims --coverage`: the numbers no claim covers; always exit 0."""
    from attestation import claims as claims_mod

    cov = claims_mod.coverage(target)
    for u in cov["uncovered"]:
        where = f"{Path(u['file']).name}:{u['line']}"
        print(f"  uncovered  {where:24s} {u['value']:<12g} {u['context'][:60]}")
    print(
        f"\n{cov['covered']}/{cov['numbers']} number(s) covered by a claim"
        f" across {cov['files']} file(s)"
    )
    return 0


def _print_figures(target: Path, verdict: str | None) -> int:
    """`attest claims --figures`: exit 1 on a stale or missing figure or a malformed note."""
    from attestation import figures

    report = figures.check(target)
    for problem in report["malformed"]:
        print(f"  malformed  {problem}")
    for fig in report["figures"]:
        if verdict and fig.verdict != verdict:
            continue
        where = f"{Path(fig.file).name}:{fig.line}"
        print(f"  {fig.verdict:8s} {where:24s} {fig.path}  {fig.message}")
    if not report["total"]:
        print(f"no figures found under {target}")
        return 1 if report["malformed"] else 0
    summary = ", ".join(f"{n} {k}" for k, n in sorted(report["counts"].items()))
    skipped = f" ({report['skipped']} remote or macro path(s) skipped)" if report["skipped"] else ""
    print(f"\n{report['total']} figure(s): {summary}{skipped}")
    print(f"note: {figures.NOTE}")
    if report["counts"].get("orphan"):
        print("annotate one beside the figure it describes:")
        print("  <!-- figure: figs/loss.png from=results/a.json -->    (% figure: in .tex)")
    return 1 if figures.failing(report) else 0


def _claims_instead(args: argparse.Namespace, target: Path) -> int | None:
    """The `--coverage`/`--citations`/`--figures` modes, which replace the check."""
    if args.coverage:
        return _print_coverage(target)
    if args.citations:
        return _print_citations(target, args.db)
    if args.figures:
        return _print_figures(target, args.verdict)
    return None


def _print_citations(target: Path, db: str | None) -> int:
    """`cite.check` from the shell: exit 1 when any key resolves to nothing."""
    from attestation import citations, latex
    from attestation import claims as claims_mod

    with open_db(db) as conn:
        resolver = citations.Resolver.from_env(
            store=lambda: conn, bib_paths=latex.resolver_bib_paths(target)
        )
        out = claims_mod.check_citation_keys(target, resolver)
    for v in out["uncited"]:
        print(f"  uncited    {Path(v.claim.path).name}:{v.claim.line}  {v.claim.cite}  {v.message}")
    for m in out["missing_keys"]:
        unloaded = m.get("defined_in_unloaded")
        note = f"  (defined in {unloaded}, not loaded)" if unloaded else ""
        hint = f"  closest: {', '.join(m['closest'])}" if m["closest"] else ""
        print(f"  missing    {m['where']}  {m['key']}{note}{hint}")
    for name in out["unresolved_bib_resources"]:
        print(f"  no-bib     {name}  (named by \\bibliography/\\addbibresource, not found)")
    # A repeated key builds (BibTeX keeps the first) but warns, and which
    # entry wins depends on load order: reported, not counted as unresolved.
    for r in out["repeated_keys"]:
        print(f"  repeated   {r['key']}  (defined in {', '.join(r['files'])}; cite from one)")
    bad = len(out["uncited"]) + len(out["missing_keys"]) + len(out["unresolved_bib_resources"])
    print(
        f"\n{len(out['claims'])} claim(s), {out['citation_keys_used']} \\cite key(s):"
        f" {bad} unresolved"
    )
    return 1 if bad else 0


def _print_verdicts(out: dict, verdict: str | None) -> None:
    """Malformed annotations, each verdict with its caveats, then each model chain."""
    for problem in out["malformed"]:
        print(f"  malformed  {problem}")
    for v in out["verdicts"]:
        if verdict and v.verdict != verdict:
            continue
        where = f"{Path(v.claim.path).name}:{v.claim.line}"
        print(f"  {v.verdict:13s} {where:28s} {v.claim.metric}={v.claim.value:g}  {v.message}")
        # Beside the verdict, never instead of it: the exit status ignores them.
        for caveat in v.caveats:
            print(f"  {'':13s} caveat: {caveat}")
    # Only drafts with `model=` have any: the rest print exactly what they did.
    for traced in out["models"]:
        print(f"  {'model':13s} {traced['chain']}")


def _model_tracer(target: Path):
    """The lazy `model=` tracer (attestation.model_trace), injected into
    claims.check like the citation resolver."""
    from attestation import model_trace

    return model_trace.tracer_for(target)


@_documented("claims")
def cmd_claims(args: argparse.Namespace) -> int:
    from attestation import claims as claims_mod
    from attestation import ledger

    target = Path(args.path).expanduser() if args.path else ledger.workspace_root()
    if target is None:
        print("pass a path, or set RESEARCH_ROOT")
        return 1
    if not target.exists():
        return fail(f"no such path: {target}")

    instead = _claims_instead(args, target)
    if instead is not None:
        return instead

    started = _record_clock()
    with open_db(args.db) as conn:
        out = claims_mod.check(
            conn, target, resolver=_citation_resolver(target), tracer=_model_tracer(target)
        )
    record_failed = _record_claims(args, target, out, started)

    _print_verdicts(out, args.verdict)

    if not out["claims"]:
        print(f"no claims found under {target}")
        print("annotate one beside the prose it describes:")
        print("  <!-- claim: project/run metric=wer value=0.053 tol=0.001 -->")
        print("or, in a .tex file, as a comment:")
        print("  % claim: project/run metric=wer value=0.053 tol=0.001")
        return 0

    summary = ", ".join(f"{n} {k}" for k, n in sorted(out["counts"].items()))
    print(f"\n{out['claims']} claim(s): {summary}")
    if out["malformed"]:
        print(f"{len(out['malformed'])} malformed")
    # a contradicted claim is a document asserting something false; that is
    # worth a non-zero exit so it can gate a commit if anyone wants it to
    bad = out["counts"].get("contradicted", 0) + len(out["malformed"]) + record_failed
    return 1 if bad else 0


def _support_found(args: argparse.Namespace):
    """The citing sentences `attest support` was asked about, or an exit code."""
    from attestation import support_text

    if args.sentence:
        if not args.cite:
            return fail("--sentence needs --cite KEY (a citation key, DOI or arXiv id)")
        return [support_text.CitingSentence("<sentence>", 1, args.sentence, (args.cite,))]
    if not args.path:
        return fail("pass a draft (Markdown or .tex), or --sentence with --cite")
    target = Path(args.path).expanduser()
    if not target.exists():
        return fail(f"no such path: {target}")
    from attestation import support

    return support.citing_sentences(target)


def _print_support(out: dict, verdict: str | None) -> None:
    from attestation import support

    for r in support.by_severity(out["results"]):
        if verdict and r.verdict != verdict:
            continue
        level = r.text_level or "no text"
        print(f"  {r.verdict:20s} {Path(r.path).name}:{r.line}  {r.key} [{level}]  {r.reason}")
        print(f"  {'':20s} sentence: {r.sentence[:110]}")
        if r.quote:
            print(f"  {'':20s} source:   {r.quote[:160]!r}")
    summary = ", ".join(f"{n} {k}" for k, n in sorted(out["counts"].items())) or "none"
    print(f"\n{len(out['results'])} citation(s) checked: {summary}")
    print(f"judge: {', '.join(out['judges']) or '-'}; retrieval: {out['retrieval']}")
    for note in out["notes"]:
        print(f"note: {note}")
    if out["n_skipped"]:
        print(f"{out['n_skipped']} citation(s) not checked (--limit)")


@_documented("support")
def cmd_support(args: argparse.Namespace) -> int:
    """Exits 1 when any verdict named in --fail-on occurs (default
    `contradicted`, matching `attest claims`), so it can gate a commit."""
    import json

    from attestation import support

    found = _support_found(args)
    if isinstance(found, int):
        return found
    if not found:
        print("no citing sentences found (Pandoc [@key], claim cite=, or \\cite{key})")
        return 0
    fail_on = {k.strip() for k in args.fail_on.split(",") if k.strip()}
    unknown = fail_on - {str(k) for k in support.SupportKind}
    if unknown:
        return fail(f"--fail-on: unknown verdict(s) {', '.join(sorted(unknown))}")
    with open_db(args.db) as conn:
        checker = support.Checker(
            conn=conn,
            resolver=_citation_resolver(Path(args.path).expanduser() if args.path else None),
            judge=support.Judge(args.judge),
        )
        out = support.run(checker, found, limit=args.limit)
    if args.json:
        rows = {**out, "results": [r.to_row() for r in support.by_severity(out["results"])]}
        print(json.dumps(rows, indent=2))
    else:
        _print_support(out, args.verdict)
    return 1 if support.failing(out["results"], fail_on) else 0


def _record_clock() -> str:
    from attestation.run_record.build import now

    return now()


def _write_signed(recorder, out: str, force: bool) -> int:
    """Sign `recorder` with the configured key and write it; 0 or 1."""
    from attestation.run_record import build, keys

    try:
        envelope = recorder.sign(keys.resolve_key_source().signer())
        path = build.write_record(envelope, Path(out), force=force)
    except (keys.RecordKeyError, FileExistsError, ValueError, OSError) as exc:
        return fail(f"run record not written: {exc}")
    print(f"run record written: {path}", file=sys.stderr)
    return 0


def _record_claims(args: argparse.Namespace, target: Path, out: dict, started: str) -> int:
    """`attest claims --record`: write what the check read and concluded."""
    if not args.record:
        return 0
    from attestation import citations
    from attestation.run_record import adapters

    try:
        recorder = adapters.record_claims_check(
            target,
            out["verdicts"],
            out["malformed"],
            bib_paths=citations.bib_paths_from_env(),
            started_at=started,
        )
    except ValueError as exc:
        return fail(f"run record not written: {exc}")
    return _write_signed(recorder, args.record, args.force_record)


@_documented("record.create")
def cmd_record_create(args: argparse.Namespace) -> int:
    """The generic entry point: any tool or agent describes its run as JSON
    (tool, models, queries, papers, inputs, outputs, checks) and this hashes
    the files, signs, and writes the record."""
    from attestation.run_record import build

    try:
        spec = json.loads(Path(args.spec).expanduser().read_text(encoding="utf-8"))
        root = Path(args.root).expanduser() if args.root else None
        recorder = build.from_spec(spec, root=root)
    except (OSError, ValueError) as exc:
        return fail(f"cannot build a record from {args.spec}: {exc}")
    return _write_signed(recorder, args.out, args.force)


@_documented("record.verify")
def cmd_record_verify(args: argparse.Namespace) -> int:
    """Needs no database: the record and, optionally, its files."""
    from attestation.run_record import verify as record_verify

    return record_verify.run(args)


@_documented("record.key")
def cmd_record_key(args: argparse.Namespace) -> int:
    """Generates the per-install key on first use (or reads ATTEST_RECORD_KEY)."""
    from attestation.run_record import keys

    try:
        signer = keys.resolve_key_source().signer()
    except keys.RecordKeyError as exc:
        return fail(str(exc))
    print(f"keyid {signer.keyid}")
    print(f"source {signer.source}")
    print(signer.public_pem(), end="")
    if args.export:
        Path(args.export).expanduser().write_text(signer.public_pem(), encoding="ascii")
        print(f"public key written: {args.export}", file=sys.stderr)
    return 0


@_documented("browse")
def cmd_browse(args: argparse.Namespace) -> int:
    import shutil
    import subprocess

    from attestation.db import resolve_db_path

    datasette = shutil.which("datasette") or str(Path(sys.executable).parent / "datasette")
    if not Path(datasette).exists():
        print("datasette is not installed -- `uv sync --group dev`")
        return 1
    db_path = resolve_db_path(args.db)
    if not Path(db_path).exists():
        return fail(f"no database at {db_path}")
    config = Path(__file__).resolve().parents[2] / "datasette.yml"
    cmd = [datasette, "--immutable", str(db_path), "--port", str(args.port)]
    # The database holds a vec0 virtual table for embeddings. Datasette's
    # own SQLite has no such module and refuses to open the file at all
    # ("no such module: vec0") unless the extension is loaded the same way
    # db.get_db does it.
    try:
        import sqlite_vec

        cmd += ["--load-extension", str(sqlite_vec.loadable_path())]
    except Exception:  # noqa: BLE001 - sqlite-vec is optional here; any
        # import or path failure just means vec0 tables are unavailable in
        # the viewer, which is a warning rather than a reason to not launch.
        print("warning: sqlite-vec not loadable; tables using vec0 will be unavailable")
    if config.exists():
        # canned queries are the point: named SQL with shareable URLs
        cmd += ["--metadata", str(config)]
    if args.open:
        cmd.append("-o")
    # --immutable, always: a viewer must never be able to write. It also
    # lets Datasette cache counts, which matters at 62k metric rows.
    print(f"browsing {db_path} read-only at http://localhost:{args.port}")
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


@_documented("runs.scan")
def cmd_runs_scan(args: argparse.Namespace) -> int:
    from attestation import ledger

    with open_db(args.db) as conn:
        root = ledger.workspace_root(args.root)
        if root is None:
            print("set RESEARCH_ROOT (or pass --root) to the directory holding your projects")
            return 1
        out = ledger.scan(conn, root, project=args.project)
        if out.get("message"):
            print(out["message"])
            return 1
        for name, count in sorted(out["scanned"].items()):
            print(f"  {name:28s} {count} run(s)")
        print(f"{sum(out['scanned'].values())} run(s) across {len(out['scanned'])} project(s)")
        if out["empty"]:
            # reported with a reason, not hidden: "found nothing" is not
            # "nothing there", and a bare count leaves the user no next step.
            print()
            for name in out["empty"]:
                print(f"  no runs in {name}: {out['diagnostics'].get(name, 'unrecognised layout')}")
        return _scan_verdict(out, strict=args.strict)


def _scan_verdict(out: dict, *, strict: bool) -> int:
    """Print what a scan refused or lost, prominently; the exit code.

    A record that fails conformance is QUARANTINED: never imported, listed
    with its path and every reason, and (strict, the default) the command
    exits 1 -- a scan that exits 0 while refusing records was the silence
    this replaced (docs/superpowers/specs/2026-11-19-conformance-suite-
    design.md, Decision 3). LOSSY lists values the readers skipped."""
    for project, notes in sorted((out.get("lossy") or {}).items()):
        print()
        print(f"LOSSY ({project}):")
        for note in notes:
            print(f"  {note}")
    quarantined = out.get("quarantined") or []
    if not quarantined:
        return 0
    print()
    print(f"QUARANTINED ({len(quarantined)} record(s) -- failed conformance, not imported):")
    for q in quarantined:
        print(f"  {q['path']}  [{', '.join(q['rules'])}]")
        for reason in q["reasons"]:
            print(f"      {reason}")
    if strict:
        print("exit 1: records were quarantined (pass --no-strict to exit 0 anyway)")
        return 1
    return 0


@_documented("runs.list")
def cmd_runs_list(args: argparse.Namespace) -> int:
    from attestation import ledger

    with open_db(args.db) as conn:
        found = ledger.list_runs(conn, args.project, args.family, args.limit)
        if not found:
            return fail("no runs recorded -- run `attest runs scan` first")
        for r in found:
            fam = f"[{r['family']}]" if r["family"] else ""
            print(f"  {r['project']:20s} {r['name']:38s} {r['status']:10s} {fam}")
        print()
        for f in ledger.families(conn, args.project):
            print(f"  family {f['family']:32s} {f['n']} run(s)  ({f['project']})")
        return 0


def _print_compare(result: dict) -> None:
    """Render one `ledger.compare()` result the way `runs compare` always
    has -- factored out so `runs record --scan` can print the identical
    table for the family it just wrote, rather than a second rendering that
    could drift from this one."""
    header = f"{result['family']} — ranked by {result['metric']} ({_direction_cell(result)})"
    # Naming the shared corpus says the comparison was *checked*, not
    # assumed -- the reader cannot tell those apart otherwise.
    if result.get("corpus"):
        header += f", all arms on {result['corpus']}"
    print(header + "\n")
    # A wall-time column appears only when some arm has one, so a family with
    # no recorded durations prints exactly what it always has.
    timed = any(a.get("wall_time_s") is not None for a in result["arms"])
    wall_h, wall_r = (f"{'wall_s':>8s}  ", f"{'-' * 8}  ") if timed else ("", "")
    print(f"  {'arm':44s} {result['metric']:>10s} {'n':>6s}  {'step':>8s}  {wall_h}source")
    print(f"  {'-' * 44} {'-' * 10} {'-' * 6}  {'-' * 8}  {wall_r}{'-' * 6}")
    for arm in result["arms"]:
        # every row carries where the number came from: an auditor's
        # first question is "from which file?"
        src = arm.get("source_path") or ""
        if arm["value"] is None:
            wall = _wall_cell(arm, timed)
            print(f"  {arm['name']:44s} {'(none)':>10s} {'':>6s}  {'':>8s}  {wall}{src}")
            continue
        n = str(arm["n"]) if arm.get("n") is not None else "?"
        step = str(arm["step"]) if arm["step"] is not None else ""
        if arm.get("n_runs"):
            # a pooled arm's value is a mean; say over how many runs
            src = f"mean of {arm['n_runs']} runs, first {src}"
        wall = _wall_cell(arm, timed)
        print(f"  {arm['name']:44s} {arm['value']:>10.4f} {n:>6s}  {step:>8s}  {wall}{src}")

    _print_replicates(result)
    print(f"\nwinner: {result['winner']}")
    for caveat in result.get("caveats", []):
        print(f"  caveat: {caveat}")
    if result["without_metric"]:
        print(
            f"  {len(result['without_metric'])} arm(s) have no {result['metric']}:"
            f" {', '.join(result['without_metric'])}"
        )


def _direction_cell(result: dict) -> str:
    """The compare header's direction, naming its source only when the
    records supplied it -- a declared family prints exactly what it always
    has (record-declared-direction spec)."""
    if result.get("direction_source") == "records":
        return f"{result['direction']}, declared by its records"
    return result["direction"]


def _wall_cell(arm: dict, timed: bool) -> str:
    """The wall-time cell of one compare row: total seconds over the arm's runs,
    or blank when it has none; empty text when no arm in the table is timed."""
    if not timed:
        return ""
    wall = arm.get("wall_time_s")
    return f"{(f'{wall:.4g}' if wall is not None else ''):>8s}  "


def _print_replicates(result: dict) -> None:
    """One line per pooled seed-replicate arm (mean, spread, interval, the
    runs it pooled), then whether the top two separate. Prints nothing for a
    family of single runs, whose output must stay exactly what it was --
    golden paths pin it."""
    pooled = [a for a in result["arms"] if a.get("n_runs")]
    if not pooled:
        return
    print("\n  replicates:")
    for arm in pooled:
        if arm.get("ci_low") is not None:
            spread = f"95% CI [{arm['ci_low']:.4f}, {arm['ci_high']:.4f}]"
        else:
            spread = f"range [{arm['min']:.4f}, {arm['max']:.4f}], no interval"
        more = arm["n_runs"] - len(arm["runs"])
        runs = ", ".join(arm["runs"]) + (f" (+{more} more)" if more > 0 else "")
        print(
            f"  {arm['name']}: mean {arm['mean']:.4f} sd {arm['sd']:.4f}"
            f" over {arm['n_runs']} runs, {spread} -- {runs}"
        )
    verdict = {True: "yes", False: "no", None: "cannot tell"}[result.get("separable")]
    effect = result.get("effect_size")
    d = f", Cohen's d {effect['cohen_d']}" if effect else ""
    print(f"  top two separable: {verdict}{d}")


@_documented("runs.compare")
def cmd_runs_compare(args: argparse.Namespace) -> int:
    from attestation import ledger

    with open_db(args.db) as conn:
        try:
            result = ledger.compare(conn, args.family, metric=args.metric, project=args.project)
        except ValueError as exc:
            return fail(str(exc))
        if not result["arms"]:
            # say which families exist rather than dead-ending: `compare
            # <project>` is the intuitive first guess and is not a family
            return fail(result.get("message") or f"no runs in family {args.family!r}")
        _print_compare(result)
        return 0


@_documented("runs.plan")
def cmd_runs_plan(args: argparse.Namespace) -> int:
    """Reads `runs compare` for the family and plans from it (replan.py, pure):
    it only reads the ledger, never writes a file or starts a run, and exits 0
    for any plan including "nothing to run" -- a refusal to size a pair is the
    plan's content, not a failure. An unknown family or metric fails like
    `runs compare`, and so does an out-of-range option."""
    from attestation import ledger, replan

    with open_db(args.db) as conn:
        try:
            result = ledger.compare(conn, args.family, metric=args.metric, project=args.project)
            if not result["arms"]:
                return fail(result.get("message") or f"no runs in family {args.family!r}")
            found = replan.plan(result, confidence=args.confidence, power=args.power, top=args.top)
        except ValueError as exc:
            return fail(str(exc))
    print(json.dumps(found, indent=2, sort_keys=True) if args.json else replan.render(found))
    return 0


@_documented("runs.show")
def cmd_runs_show(args: argparse.Namespace) -> int:
    from attestation import ledger

    with open_db(args.db) as conn:
        found = ledger.detail(conn, args.project, args.name)
        if found is None:
            print(f"no run {args.name!r} in project {args.project!r}")
            return 1
        print(f"{found['project']}/{found['name']}  [{found['status']}]")
        print(f"source: {found['source_path']}")
        if found.get("provenance"):
            print(f"provenance: {'; '.join(found['provenance'])}")
        if found.get("notes"):
            print(f"\n{found['notes']}\n")
        for m in found["metrics"]:
            step = f" step={m['step']}" if m["step"] is not None else ""
            split = f" split={m['split']}" if m["split"] else ""
            print(f"  {m['metric']:24s} {m['value']:>14.6f}{step}{split}")
        return 0


def _lineage_records(paths: list[str]) -> tuple[list, list, list[str]]:
    """(dataset records, run records, unreadable) under `paths`: what
    `attest runs lineage` resolves against. An unreadable record is listed and
    skipped -- the conformance suite is where it fails."""
    from attestation_schema import RecordError, layout, read, read_dataset

    datasets, runs, skipped = [], [], []
    for root in paths:
        for d in layout.find_datasets(root):
            try:
                datasets.append(read_dataset(d))
            except (RecordError, OSError) as exc:
                skipped.append(f"{d}: {exc}")
        for d in layout.find_runs(root):
            if (d / layout.RUN_JSON).is_file():
                try:
                    runs.append(read(d))
                except (RecordError, OSError) as exc:
                    skipped.append(f"{d}: {exc}")
    return datasets, runs, skipped


@_documented("runs.lineage")
def cmd_runs_lineage(args: argparse.Namespace) -> int:
    """Reads files only (no ledger database): every dataset and run record
    under --search, resolved by digest (attestation_schema.resolve_lineage).
    Exits 1 when a link is broken. Spec: 2026-11-19-dataset-records-design.md."""
    from attestation_schema import RecordError, read, resolve_lineage

    try:
        run = read(args.run)
    except (RecordError, OSError) as exc:
        print(f"attest runs lineage: cannot read {args.run}: {exc}", file=sys.stderr)
        return 2
    datasets, runs, skipped = _lineage_records(args.search or ["."])
    lineage = resolve_lineage(run, datasets, runs)
    if args.json:
        print(json.dumps({**lineage.to_dict(), "skipped": skipped}, indent=2))
    else:
        print(lineage.format())
        for line in skipped:
            print(f"skipped (unreadable): {line}")
    return 0 if lineage.ok else 1


def _age(seconds: float | None) -> str:
    """`3h12m`, `4m`, `12s`: an age a reader scans, not a timestamp."""
    if seconds is None:
        return "-"
    s = int(max(seconds, 0))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 60}m" if s >= 60 else f"{s}s"


_PID_UNCHECKED = (
    "PID-UNCHECKED: the heartbeat came from another host (a remote worker), so whether its process"
    " still exists cannot be asked from here; only the beat's age is evidence"
)


def _print_pid_legend(rows) -> None:
    """The PID-UNCHECKED legend, once, when a row carries that label."""
    if any(r.pid_alive is None and r.heartbeat_age_s is not None for r in rows):
        print(_PID_UNCHECKED)


def _status_line(row) -> str:
    """One `attest runs status` row: state, ages, where, and what the file says."""
    state = row.state or "?"
    if row.stale:
        state += " STALE"
    if row.pid_alive is False:
        state += " PID-GONE"
    elif row.pid_alive is None and row.heartbeat_age_s is not None:
        state += " PID-UNCHECKED"  # a beat from another host: nothing here can ask (_PID_UNCHECKED)
    if row.kind == "lagging":
        state += f" (record: {row.record_status})"
    ident = f"{row.run_id}  {row.backend}:{row.job_id}" if row.run_id else ""
    line = f"  {state:24s} {_age(row.age_s):>7s} {_age(row.idle_s):>7s}  {row.run_dir}  {ident}"
    return line + (f"\n      {row.message}" if row.message else "")


_STATUS_HEADINGS = {
    "in_flight": "IN FLIGHT (state.json, no run.json yet)",
    "unrecorded": "ENDED WITHOUT A RECORD (terminal state.json, no run.json)",
    "lagging": "RECORD WRITTEN, STATE NOT SETTLED (run.json is authoritative)",
    "unreadable": "UNREADABLE state.json (no run.json)",
}


@_documented("runs.status")
def cmd_runs_status(args: argparse.Namespace) -> int:
    """Reads files only (no ledger database, nothing written): every run
    directory under --root whose attestation/state.json is not simply a
    finished run beside its record. `stale` is evidence -- no transition and
    no heartbeat beat (without one: no write to history.jsonl, logs/ or steps/)
    for --stale-hours -- never a verdict that the job died. Exits 0 whatever it finds: a status is a
    report, not a check. Spec: 2026-11-20-in-flight-run-states-design.md."""
    from attestation import inflight, ledger

    root = ledger.workspace_root(args.root)
    if root is None:
        return fail("set RESEARCH_ROOT (or pass --root) to the directory holding your projects")
    stale_after = inflight.STALE_AFTER_S if args.stale_hours is None else args.stale_hours * 3600
    out = inflight.status(root, args.project, stale_after=stale_after)
    if out.get("message"):
        return fail(out["message"])
    rows = out["rows"]
    if args.json:
        print(json.dumps({"counts": out["counts"], "rows": [r.to_dict() for r in rows]}, indent=2))
        return 0
    for kind in inflight.KIND_ORDER:
        group = [r for r in rows if r.kind == kind]
        if not group:
            continue
        print(_STATUS_HEADINGS[kind])
        print(f"  {'state':24s} {'age':>7s} {'idle':>7s}  run dir  run_id  backend:job_id")
        for row in group:
            print(_status_line(row))
        print()
    _print_pid_legend(rows)
    print(inflight.summary(out["counts"]))
    return 0


def _watch_report(poll, *, label: str) -> None:
    """The human report for one poll: the table on a baseline or `--once`, and
    always the summary line."""
    from attestation import inflight

    if label:
        print(label)
    for kind in inflight.KIND_ORDER:
        group = [r for r in poll.rows if r.kind == kind]
        if not group:
            continue
        print(_STATUS_HEADINGS[kind])
        for row in group:
            print(_status_line(row))
    print(inflight.summary(poll.counts))


def _watch_setup(args: argparse.Namespace):
    """`(root, sinks, snapshot path, stale_after)` for `runs watch`, or the
    sentence that says why not."""
    from attestation import inflight, ledger, notify, paths

    root = ledger.workspace_root(args.root)
    if root is None:
        return "set RESEARCH_ROOT (or pass --root) to the directory holding your projects"
    if args.interval is not None and args.interval <= 0:
        return "--interval must be positive"
    try:
        sinks = notify.build_sinks(args.notify)
    except (notify.DeliveryError, notify.SinkSpecError) as exc:
        return str(exc)  # NetworkDisabledError is a DeliveryError: refuse, never drop silently
    stale_after = inflight.STALE_AFTER_S if args.stale_hours is None else args.stale_hours * 3600
    state_file = args.state_file
    snap = Path(state_file).expanduser() if state_file else paths.watch_snapshot(root, args.project)
    return root, sinks, snap, stale_after


@_documented("runs.watch")
def cmd_runs_watch(args: argparse.Namespace) -> int:
    """Polls what `runs status` reads and reports the TRANSITIONS since the last
    poll -- submitted, started, finished, failed, cancelled, went_stale, resumed,
    died, unreadable, vanished -- from a snapshot file (nothing in the database,
    nothing written to the workspace). The first poll is a baseline and raises no
    events. `died` and `went_stale` are evidence, never a verdict. Events go to
    --notify sinks; a webhook is the one network feature and needs
    ATTEST_NOTIFY_WEB=1 (read when the sink is built). Exits 0 whatever it
    finds, as `runs status` does; 1 for a missing root or a bad --notify, and
    for a failed delivery under --once. Spec:
    2026-11-28-heartbeat-watch-notify-design.md."""
    from attestation import inflight, notify, watch

    setup = _watch_setup(args)
    if isinstance(setup, str):
        return fail(setup)
    root, sinks, snap, stale_after = setup
    machine = any(s.claims_stdout for s in sinks)
    failures: list[str] = []

    def on_poll(poll) -> None:
        """Report one poll, then deliver its events to every sink."""
        if poll.note:
            print(f"watch: {poll.note}", file=sys.stderr)
        if not machine and (poll.baseline or args.once):
            _watch_report(
                poll, label="baseline (no events on a first poll):" if poll.baseline else ""
            )
        elif not machine and poll.events:
            print(inflight.summary(poll.counts))
        failures.extend(notify.deliver(sinks, poll.events))

    try:
        watch.watch(
            root,
            args.project,
            snap,
            interval=args.interval if args.interval is not None else watch.DEFAULT_INTERVAL_S,
            stale_after=stale_after,
            max_polls=1 if args.once else None,
            on_poll=on_poll,
        )
    except FileNotFoundError as exc:
        return fail(str(exc))
    except OSError as exc:
        return fail(f"cannot keep the watch snapshot at {snap}: {exc}")
    except KeyboardInterrupt:
        return 0
    return 1 if args.once and failures else 0


def _parse_kv_pairs(pairs: list[str], *, label: str) -> dict[str, str]:
    """`["k=v", ...]` to `{k: v}`, raising `ValueError` naming `label` on a
    pair missing `=` -- shared by `--direction` and `--config`, both of
    which take the same `KEY=VALUE` shape on the command line."""
    out: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"{label} {pair!r} must be KEY=VALUE")
        out[key] = value
    return out


def _parse_arms(raw_arms: list[list[str]]) -> dict[str, dict[str, float]]:
    """argparse's `--arm` groups (`[[name, "m1=v1", "m2=v2"], ...]`) to
    `{name: {metric: value}}`, validating each metric name and parsing each
    value to `float` -- the one place `runs record` turns argv into the
    plain data `record.plan`/`record.undeclared` take. Raises `ValueError`
    (metric name, value, or duplicate arm) rather than returning a partial
    result, so the caller can refuse before writing anything.
    """
    from attestation import record

    arms: dict[str, dict[str, float]] = {}
    for group in raw_arms:
        if not group:
            raise ValueError("--arm needs a name and at least one METRIC=VALUE")
        name, *pairs = group
        record.validate_name(name, label="--arm name")
        if name in arms:
            raise ValueError(f"--arm {name!r} given more than once")
        if not pairs:
            raise ValueError(f"--arm {name!r} has no METRIC=VALUE pairs")
        metrics: dict[str, float] = {}
        for pair in pairs:
            metric, sep, value = pair.partition("=")
            if not sep:
                raise ValueError(f"--arm {name!r}: {pair!r} must be METRIC=VALUE")
            record.validate_metric_name(metric)
            metrics[metric] = record.parse_metric_value(value)
        arms[name] = metrics
    return arms


def _parse_record_args(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    """`(arms, declared_directions, config)` from `args`, or raise
    `ValueError` naming the first bad `--arm`/`--direction`/`--config`.
    Split out of `cmd_runs_record` so that function's own branching stays
    about ORCHESTRATION (parse, refuse, plan, write, scan) rather than
    argv shape."""
    from attestation import record

    record.validate_name(args.family, label="family")
    if args.corpus is not None:
        record.validate_name(args.corpus, label="--corpus")
    arms = _parse_arms(args.arms)
    declared = _parse_kv_pairs(args.directions, label="--direction")
    for metric, direction in declared.items():
        record.validate_metric_name(metric)
        record.validate_direction(metric, direction)
    config = _parse_kv_pairs(args.config, label="--config")
    return arms, declared, config


def _direction_conflict_detail(overridden: dict[str, tuple[str, str]]) -> str:
    """`[metric_direction] entr{y,ies}: m: 'old' -> 'new', ...` -- the one
    phrase both the refusal message and the --force override message build
    from, so the two read as the same finding stated two ways rather than
    two hand-written phrasings that could drift."""
    detail = ", ".join(f"{m}: {old!r} -> {new!r}" for m, (old, new) in overridden.items())
    plural = "y" if len(overridden) == 1 else "ies"
    return f"[metric_direction] entr{plural}: {detail}"


def _direction_conflict_message(overridden: dict[str, tuple[str, str]]) -> str:
    """The refusal `cmd_runs_record` prints when `--force` is not given."""
    detail = _direction_conflict_detail(overridden)
    return f"refusing to overwrite an existing {detail} without --force"


def _apply_direction_override(manifest: dict[str, str], declared: dict[str, str]) -> dict[str, str]:
    """`manifest` with its `metric_direction.toml` entry replaced by one
    covering ALL of `declared` (redundant, non-conflicting declarations
    included) -- `plan()`'s own redundancy elision only sees "already
    known", not "already known and a --force override was requested", so
    `plan()` alone would leave `--force` with nothing new to write."""
    return {**manifest, "metric_direction.toml": _metric_direction_toml_fragment(declared)}


def _metric_direction_toml_fragment(overridden: dict[str, str]) -> str:
    """`[metric_direction]\nkey = "value"\n...` for exactly the metrics
    `--force` is overriding -- the same fresh-file shape `plan()` builds,
    parseable by `record.toml_tables()` and mergeable by `record.
    merge_toml_table(force=True)`, which is what actually overwrites the
    file's differing value; this only supplies the entry `plan()` itself
    omits (its own redundancy elision only sees "already known", not
    "already known and a --force override was requested"), so `--force`
    has something to write at all.
    """
    lines = ["[metric_direction]"]
    for metric, direction in overridden.items():
        lines.append(f'{metric} = "{direction}"')
    return "\n".join(lines) + "\n"


def _toml_target(relpath: str, root: Path):
    """Where one manifest TOML entry actually gets written.
    `metric_direction.toml` is NOT root-relative: the ledger always reads it
    from `ledger._metric_direction_path()` (the LEDGER_METRIC_DIRECTION_FILE
    env var, else ~/.hermes/), same as `runs.compare`'s own refusal names --
    writing it under `root` instead would declare a direction `compare`
    never looks at. `corpora.toml` is the one genuinely root-relative merge
    target the spec names ("corpora.toml at the root")."""
    from attestation import ledger

    return ledger._metric_direction_path() if relpath == "metric_direction.toml" else root / relpath


def _merge_toml_files(toml_files: dict[str, str], root: Path, *, force: bool) -> dict[Path, str]:
    """Every manifest TOML entry, merged (never yet written) into whatever
    text already exists at its real target (see `_toml_target`) --
    computed ENTIRELY IN MEMORY so a conflict (`record.merge_toml_table`'s
    `ValueError` without `--force`) is raised before any file this call
    touches is written, matching `record.write`'s own "refuse before
    writing anything" guarantee for the per-arm results/configs files.
    Split out of the old `_write_toml_files` for exactly that reordering --
    `cmd_runs_record` used to call `record.write` (which already had this
    property) and then this function (which did not: it merged AND wrote
    in the same loop, so a second TOML table's conflict crashed after the
    first table's merge, and after the per-arm files, had already reached
    disk).

    Each entry holds exactly one declared table's worth of new entries
    (parsed back out of the fresh-file content `plan()` built):
    `metric_direction.toml` has one flat `[metric_direction]` table;
    `corpora.toml` has two, `[corpus.<name>]` and `[assign.family]`, merged
    in turn so neither clobbers the other.
    """
    from attestation import record

    merged: dict[Path, str] = {}
    for relpath, content in toml_files.items():
        path = _toml_target(relpath, root)
        existing_text = path.read_text() if path.exists() else ""
        for table, entries in record.toml_tables(content):
            existing_text = record.merge_toml_table(existing_text, table, entries, force=force)
        merged[path] = existing_text
    return merged


def _write_merged_toml(merged: dict[Path, str]) -> list[Path]:
    """Write every already-merged TOML text (see `_merge_toml_files`) and
    return the paths written -- the only I/O half of the old
    `_write_toml_files`."""
    written = []
    for path, text in merged.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(path)
    return written


def _run_record_scan(args: argparse.Namespace, root: Path) -> int:
    """The `--scan` half of `runs record`: fold `runs scan` + `runs compare`
    for the just-written family into the same invocation."""
    from attestation import ledger

    with open_db(args.db) as conn:
        scan_out = ledger.scan(conn, root, project=None)
        if scan_out.get("message"):
            print(scan_out["message"])
            return 1
        for name, count in sorted(scan_out["scanned"].items()):
            print(f"  {name:28s} {count} run(s)")
        if _scan_verdict(scan_out, strict=args.strict):
            return 1
        try:
            result = ledger.compare(conn, args.family)
        except ValueError as exc:
            return fail(str(exc))
        if not result["arms"]:
            # Silence here is how `record lr-sweep --arm lr_3e4` went unnoticed:
            # the scan grouped the arms under another family and this printed
            # nothing at all.
            return fail(f"scanned, but no arms of family {args.family!r} to compare")
        _print_compare(result)
    return 0


def _plan_with_direction_check(
    family: str,
    arms: dict[str, dict[str, float]],
    corpus: str | None,
    declared: dict[str, str],
    config: dict[str, str],
    known: dict[str, str],
    *,
    force: bool,
) -> tuple[dict[str, str], dict[str, tuple[str, str]], str | None]:
    """`(manifest, overridden, error)` -- `cmd_runs_record`'s own direction-
    conflict branch, split out to keep that function's complexity down to
    ORCHESTRATION (parse, refuse, build, write, scan). `error` is set
    (manifest empty) exactly when a differing declared direction was found
    and `force` is false; otherwise `manifest` is `record.plan`'s result,
    with `_apply_direction_override` layered on top when `force` did
    override something.
    """
    from attestation import record

    overridden = record.differing_directions(declared, known)
    if overridden and not force:
        return {}, overridden, _direction_conflict_message(overridden)

    manifest = record.plan(
        family,
        arms,
        corpus=corpus,
        directions=declared,
        config=config,
        known_directions=known,
    )
    if overridden:
        manifest = _apply_direction_override(manifest, declared)
    return manifest, overridden, None


def _write_record_manifest(
    manifest: dict[str, str], root: Path, *, force: bool
) -> tuple[list[Path], str | None]:
    """`(written, error)` -- writes `manifest` under `root` and returns the
    paths written, or an empty list and an error message on refusal.

    TOML merges are computed BEFORE any write -- `record.write`'s own
    per-arm collision check already refuses before writing anything; a
    differing TOML entry (no `--force`) must refuse just as cleanly, not
    crash with a raw traceback after the per-arm files already landed on
    disk (found in review: assigning family `asr` to a second corpus
    without `--force` wrote the second call's results/config files, THEN
    raised an uncaught `ValueError`).
    """
    from attestation import record

    per_arm = {k: v for k, v in manifest.items() if not k.endswith(".toml")}
    toml_files = {k: v for k, v in manifest.items() if k.endswith(".toml")}

    try:
        merged_toml = _merge_toml_files(toml_files, root, force=force)
    except ValueError as exc:
        return [], str(exc)

    try:
        written = record.write(root, per_arm, force=force)
    except FileExistsError as exc:
        return [], str(exc)
    written += _write_merged_toml(merged_toml)
    return written, None


@_documented("runs.record")
def cmd_runs_record(args: argparse.Namespace) -> int:
    """
    New files only (results/configs refuse on an existing target unless
    `--force`); the direction and corpus files always merge, keeping every
    foreign entry, refusing to clobber a differing value without `--force`.
    `--dry-run` prints the manifest -- `{"files": {relpath: content}}` -- and
    writes nothing; `evals/run_record_eval.py --command` drives this same
    path to score the planner deterministically, no model involved.
    """
    from attestation import ledger, record

    # Resolved to an absolute path: `--scan` derives the project name from
    # `root.name`, and an unresolved "." has none -- every recorded run
    # would land under project "" instead of the directory's real name.
    root = Path(args.root).expanduser().resolve()

    try:
        arms, declared, config = _parse_record_args(args)
    except ValueError as exc:
        return fail(str(exc))

    known = ledger.metric_directions()
    missing = record.undeclared(arms, {**known, **declared})
    if missing:
        # Same sentence `runs.compare` prints for one named metric, so an
        # agent following this refusal and one following `compare`'s learn
        # the identical remedy rather than two phrasings of the same rule.
        return fail("\n".join(ledger.unknown_direction_message(m) for m in missing))

    manifest, overridden, error = _plan_with_direction_check(
        args.family, arms, args.corpus, declared, config, known, force=args.force
    )
    if error:
        return fail(error)

    if args.dry_run:
        print(json.dumps({"files": manifest}, indent=2, sort_keys=True))
        return 0

    written, error = _write_record_manifest(manifest, root, force=args.force)
    if error:
        return fail(error)

    for path in written:
        print(f"wrote {path}")
    if overridden:
        # --force was used to change an already-declared direction: say so
        # explicitly, not just "wrote metric_direction.toml" -- a silent
        # override is the exact failure this whole check exists to prevent.
        print(f"overrode existing {_direction_conflict_detail(overridden)} (--force)")

    return _run_record_scan(args, root) if args.scan else 0


def _embedder_or_none():
    """An Embedder when the model server answers, else None (fielded search).

    One cheap probe rather than letting every row's embed call fail: the
    library's search and sync both degrade cleanly without an embedder, and a
    dead server should cost one round trip, not one per reference.
    """
    from attestation.embed import Embedder
    from attestation.llm import embed_base_url

    try:
        httpx.get(f"{embed_base_url().rstrip('/')}/models", timeout=2.0)
    except httpx.HTTPError:
        return None
    return Embedder()


@_documented("library.sync")
def cmd_library_sync(args: argparse.Namespace) -> int:
    from attestation import library, library_readers

    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None
    with open_db(args.db, need_vectors=True) as conn:
        try:
            readers = library_readers.readers_from_env(conn, sources=sources)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report = library.sync(conn, readers, embedder=_embedder_or_none(), limit=args.limit)
    for name, b in report.sources.items():
        line = f"{name}: +{b['added']} added, {b['merged']} merged, {b['unchanged']} unchanged"
        if b["enriched"]:
            line += f", {b['enriched']} enriched"
        if b["failed"]:
            line += f", {b['failed']} failed"
        print(line)
    for name in library_readers.unarmed(sources):
        flag = "ATTEST_CITATION_SCHOLAR" if name == "s2" else "ATTEST_CITATION_WEB"
        print(f"{name}: not armed ({flag} is unset), nothing fetched")
    tail = f" ({report.embed_error})" if report.embed_error else ""
    print(f"embedded {report.embedded}, {report.unembedded} without a vector{tail}")
    if report.conflicts:
        print(
            f"{report.conflicts} field conflict(s) recorded; first: {report.conflict_samples[:5]}"
        )
    return 0


@_documented("library.search")
def cmd_library_search(args: argparse.Namespace) -> int:
    from attestation import library

    with open_db(args.db, need_vectors=True) as conn:
        res = library.search(
            conn,
            args.query,
            embedder=_embedder_or_none(),
            author=args.author,
            year=args.year,
            tag=args.tag,
            limit=args.limit,
        )
    for h in res.hits:
        sim = f" {h.similarity:.3f}" if h.similarity is not None else ""
        print(f"{h.year or '----'}{sim}  {h.title[:90]}  [{h.bib_key or h.identity}]")
    print(
        f"{res.n_matches} match(es); " + ("semantic" if res.semantic else res.caveat or "fielded")
    )
    return 0


@_documented("library.tag")
def cmd_library_tag(args: argparse.Namespace) -> int:
    from attestation.features import run_reference_tagging
    from attestation.llm import (
        BackendNotConfigured,
        chat_failure_message,
        chat_model,
        default_chat_fn,
    )

    try:
        model = chat_model()
    except BackendNotConfigured as exc:
        print(str(exc), file=sys.stderr)
        return 1
    with open_db(args.db) as conn:
        stats = run_reference_tagging(conn, default_chat_fn, model, limit=args.limit)
    print(stats)
    if stats.get("chat_down"):
        print(chat_failure_message(stats.get("chat_error")), file=sys.stderr)
        return 1
    return 1 if (stats["tagged"] == 0 and stats["failed"] > 0) else 0


@_documented("library.embed")
def cmd_library_embed(args: argparse.Namespace) -> int:
    from attestation import library
    from attestation.embed import Embedder

    with open_db(args.db, need_vectors=True) as conn:
        done, missing, error = library.embed_missing(conn, Embedder(), args.limit)
    print(f"embedded {done}, {missing} still without a vector" + (f" ({error})" if error else ""))
    return 1 if error and done == 0 else 0


@_documented("library.related")
def cmd_library_related(args: argparse.Namespace) -> int:
    from attestation import library

    with open_db(args.db) as conn:
        rel = library.related(conn, args.key)
        if rel is None:
            n = library.status(conn)["references"]
            return fail(f"no library reference matches {args.key!r} ({n} references in the store)")
    h = rel.reference
    print(f"{h.year or '----'}  {h.title[:90]}  [{h.bib_key or h.identity}]")
    for label, rows, n in (
        ("cites", rel.cites, rel.n_cites),
        ("cited_by", rel.cited_by, rel.n_cited_by),
    ):
        print(f"{label} {n}")
        for nb in rows:
            where = "in library" if nb.in_library else "not in library"
            print(f"  [{where}] {nb.key or nb.identity}  {(nb.title or '')[:80]}")
    return 0


@_documented("library.status")
def cmd_library_status(args: argparse.Namespace) -> int:
    from attestation import library

    with open_db(args.db, need_vectors=True) as conn:
        print(json.dumps(library.status(conn), indent=2))
    return 0


@_documented("library.fulltext")
def cmd_library_fulltext(args: argparse.Namespace) -> int:
    from attestation import research

    with open_db(args.db) as conn:
        counts = research.fetch_fulltext(conn, limit=args.limit)
    print(f"fetched {counts['fetched']}, none {counts['none']}, failed {counts['failed']}")
    return 0


@_documented("library.bib")
def cmd_library_bib(args: argparse.Namespace) -> int:
    """Inert without ATTEST_BIB_OUT, like the desk without its .env lines: the
    hourly refresh runs this on every machine and must not go red on one that
    simply has no bibliography folder."""
    from attestation import bibliography
    from attestation.rank import get_user

    if bibliography.output_dir() is None:
        print("bibliography not configured: set ATTEST_BIB_OUT")
        return 0
    with open_db(args.db) as conn:
        if args.user:
            user = get_user(conn, args.user)
            if user is None:
                print(f"error: unknown persona {args.user!r}", file=sys.stderr)
                return 2
            bibliography.fold(conn, user["id"])
            bibliography.write(conn, user["id"])
            written = {user["name"]: len(bibliography.entries(conn, user["id"]))}
        else:
            written = bibliography.write_all(conn)
    for name, n in written.items():
        print(f"{bibliography.file_name(name)}: {n} entries")
    if not written:
        print("no persona has a bibliography yet")
    return 0


@_documented("library.dashboard")
def cmd_library_dashboard(args: argparse.Namespace) -> int:
    """Read-only over the database except the formatted-citation cache it warms
    first (a first 5,000-reference APA pass takes ~100 s, later ones only render
    what changed); the one file it writes is replaced atomically. The hourly
    refresh runs it as a degraded step, so it must work on an empty database."""
    from pathlib import Path

    from attestation import cite_format, dashboard

    try:
        style = cite_format.style_id(args.style) if args.style else cite_format.default_style()
    except ValueError as exc:
        return fail(str(exc))
    if args.limit < 0:
        return fail("--limit must be 0 or more")
    if args.limit > dashboard.MAX_LIMIT:
        print(f"--limit clamped to {dashboard.MAX_LIMIT}", file=sys.stderr)
    out = Path(args.out).expanduser() if args.out else dashboard.default_path()
    persona = args.persona or os.environ.get("ATTEST_DESK_USER") or dashboard.DEFAULT_PERSONA
    with open_db(args.db) as conn:
        dashboard.warm(conn, style, args.limit)
        doc = dashboard.build(conn, persona=persona, limit=args.limit, style=style)
    if out.is_dir():
        return fail(f"--out {out} is a directory; name the file, e.g. {out / 'library.json'}")
    try:
        dashboard.write(out, doc)
    except OSError as exc:
        return fail(f"cannot write {out}: {exc.strerror or exc}")
    t = doc["totals"]
    print(
        f"wrote {out}: {t['items']} items, {t['references']} references"
        f" ({len(doc['references'])} listed{', truncated' if doc['references_truncated'] else ''}),"
        f" {t['saved']} saved"
    )
    return 0


@_documented("library.export")
def cmd_library_export(args: argparse.Namespace) -> int:
    """`attest library export --bib`: writes a NEW file only, never
    overwriting silently -- pass `--force` to replace one that exists."""
    from pathlib import Path

    from attestation import library

    target = Path(args.bib)
    if target.exists() and not args.force:
        return fail(f"{target} exists; pass --force to overwrite")
    with open_db(args.db) as conn:
        rows = library.select_rows(
            conn, author=args.author, year=args.year, tag=args.tag, source=args.source
        )
    if not rows:
        return fail("no references match; nothing written")
    target.write_text(library.export_bib(rows))
    print(f"wrote {len(rows)} entr{'y' if len(rows) == 1 else 'ies'} to {target}")
    return 0


@_documented("kg-report")
def cmd_kg_report(args: argparse.Namespace) -> int:
    from attestation import kg

    with open_db(args.db) as conn:
        health = kg.health(conn)
        # Ten zeros do not answer "what does my reading graph look like", and
        # they hide the actual fix: the graph is DERIVED from the tagging pass,
        # so an empty one means nothing has been tagged yet. `attest runs list`
        # already sets the house pattern for this.
        if not health.get("nodes"):
            tagged = conn.execute("SELECT COUNT(*) FROM item_tags").fetchone()[0]
            items = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            # fail(), like every other empty/error state. This branch predates
            # that convention and kept printing guidance to stdout with exit 0,
            # so a pipeline could not tell "no graph yet" from "here is your
            # graph" -- while `runs compare` and `eval` both exit 1 to stderr
            # for the same shape of nothing-to-report.
            if not items:
                return fail("no items yet -- run `attest ingest` to fetch some, then `attest tag`")
            if not tagged:
                return fail(f"{items} item(s), none tagged -- run `attest tag` to build the graph")
            return fail(
                f"{tagged} tag assignment(s) but no concepts: a tag must be used at least"
                f" {kg.MIN_TAG_USES} times to become one. Tag more items."
            )

        for key, value in health.items():
            print(f"{key:24s} {value}")
        print()
        for i, c in enumerate(kg.communities(conn, min_size=args.min_size), 1):
            print(f"{i}. [{c['label']}] — {len(c['members'])} concepts")
            print(f"   {', '.join(c['members'])}\n")
        return 0


@_documented("ingest")
def cmd_ingest(args: argparse.Namespace) -> int:
    from attestation import research
    from attestation.embed import Embedder
    from attestation.ingest import run_ingest

    clients = research.null_clients() if args.no_research else research.clients_from_env()
    with open_db(args.db, need_vectors=True) as conn:
        stats = run_ingest(conn, Embedder(), args.feeds, clients=clients)
        if args.fulltext_limit > 0:
            stats["fulltext"] = research.fetch_fulltext(
                conn, limit=args.fulltext_limit, clients=clients
            )
    print(stats)
    # ingest.py already prints the diagnostic ("embedding model unreachable
    # ... is ollama running?") via logging when embedder_down latches -- this
    # only fixes the exit code, matching cmd_tag's precedent for chat_down.
    #
    # embedder_down LATCHES true (_ingest_outcome) if ANY feed in the run hit
    # it, even when earlier feeds succeeded: run_ingest breaks out of its loop
    # the moment the backend is found down, so the remaining feeds in
    # feeds.toml were never attempted. That is a degraded, incomplete run --
    # not a partial success -- so this exits 1 even when `added` is nonzero,
    # the same way cmd_tag exits 1 on chat_down regardless of any items
    # tagged before the backend died. A cron script or install.py step reading
    # exit 0 as "the feed is current" must not be told that on a run that
    # stopped early.
    return 1 if stats.get("embedder_down") else 0


@_documented("research")
def cmd_research(args: argparse.Namespace) -> int:
    """`attest research <query>`: ad hoc search over the configured clients,
    upserted into the library unless `--no-store` -- a manual complement to
    the standing `research:` feeds `sources add` registers."""
    from datetime import date, timedelta

    from attestation import research

    names = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    try:
        topic = research.parse_topic(research.topic_url(names, args.query, args.journal))
    except research.TopicError as exc:
        return fail(str(exc))
    since = date.today() - timedelta(days=args.since_days) if args.since_days else None
    fetched = research.fetch_topic(
        topic, research.clients_from_env(), since=since, limit=args.limit
    )
    if fetched.offline:
        return fail("research clients are off (ATTEST_RESEARCH_WEB=0); nothing searched")
    for err in fetched.errors:
        print(f"warning: {err}", file=sys.stderr)
    for p in fetched.papers:
        ident = p.doi or p.arxiv_id or p.external_id
        print(f"{p.published or '----'}  {ident:32s}  {p.title[:70]}")
    if args.no_store:
        print(f"{len(fetched.papers)} paper(s); not stored")
        return 0
    with open_db(args.db) as conn:
        stored = research.store_papers(conn, fetched.papers)
    print(f"{len(fetched.papers)} paper(s); {stored} new in the library")
    return 0


@_documented("sources.add")
def cmd_sources_add(args: argparse.Namespace) -> int:
    """`attest sources add`: register an RSS feed or a `research:` topic --
    validated up front, but items and papers only appear after the next
    ingest (see `feeds.add_source`)."""
    from attestation import feeds

    with open_db(args.db) as conn:
        added_by = None
        if args.user:
            row = conn.execute("SELECT id FROM users WHERE name = ?", (args.user,)).fetchone()
            if row is None:
                return fail(f"unknown user: {args.user!r}")
            added_by = row["id"]
        try:
            _feed_id, message = feeds.add_source(conn, args.url, args.title, added_by=added_by)
        except feeds.FeedError as exc:
            return fail(str(exc))
    print(message)
    return 0


@_documented("tag")
def cmd_tag(args: argparse.Namespace) -> int:
    import attestation.features
    from attestation.llm import (
        BackendNotConfigured,
        chat_failure_message,
        chat_model,
        default_chat_fn,
    )

    try:
        model = chat_model()
    except BackendNotConfigured as exc:
        # Opted into Hermes' model and Hermes has none: say so before opening
        # the database, instead of a traceback or a run of failed items.
        print(str(exc), file=sys.stderr)
        return 1
    with open_db(args.db) as conn:
        stats = attestation.features.run_tagging(conn, default_chat_fn, model, limit=args.limit)
    print(stats)
    if stats.get("chat_down"):
        # This composition root may import llm and name where the url and model
        # came from; ingest.py is a domain module and may not, so its sibling
        # message names the env var instead. The stats dict alone said
        # `failed: 2` and left the cause to be guessed -- and for a model the
        # server never had (HTTP 404) it said nothing at all.
        print(
            chat_failure_message(stats.get("chat_error"))
            + " (`attest install --check` diagnoses this)",
            file=sys.stderr,
        )
        return 1
    return 1 if (stats["tagged"] == 0 and stats["failed"] > 0) else 0


@_documented("serve")
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from attestation.db import resolve_db_path
    from attestation.server import create_app

    uvicorn.run(create_app(resolve_db_path(args.db)), host="127.0.0.1", port=args.port)
    return 0


@_documented("eval")
def cmd_eval(args: argparse.Namespace) -> int:
    from attestation.rank import evaluate_user, get_user
    from attestation.simulate import source_skew_caveat

    with open_db(args.db, need_vectors=True) as conn:
        user = get_user(conn, args.user)
        result = evaluate_user(conn, user["id"]) if user else None
        skew = source_skew_caveat(conn, user["id"]) if user else None
    if result is None:
        # Nonzero, like every other failure path here. "I could not measure
        # this" is not the answer the command exists to produce, and a script
        # gating on `attest eval` read the old exit 0 as a pass. Both causes
        # land here -- an unknown persona and a real one with too few mixed
        # clicks -- and both are told what would fix them.
        message = "insufficient click data for a meaningful holdout (need 10+ mixed clicks)"
        if user is None:
            # There is no `attest personas`: an earlier version of this line
            # advised one, and it exits 2 with "invalid choice". Personas are
            # listed by calling `feed.persona_status` with no `user` argument
            # (folded from the retired feed.personas tool, which this message
            # used to name) and by the web UI, so name something that exists
            # rather than something that reads well.
            message += (
                f"\n  (no persona named {args.user!r} -- call"
                " `feed.persona_status` with no user to list them, as does"
                " `attest serve`)"
            )
        return fail(message)

    # "leave-last-5-out" named an approach evaluate_user's own docstring says
    # it abandoned -- it is a shuffled StratifiedKFold, and for a 22-click
    # persona that is 2 folds, neither "last" nor "5".
    #
    # And the caveat warned about the wrong thing. Sample size is real, but the
    # larger limit is WHAT is measured: replacing a persona's interests with
    # unrelated text changed its top five to 1-of-5 overlap and left this
    # number bit-identical, because it scores the click classifier and not the
    # two terms that moved.
    print(
        f"click-classifier AUC: {result['auc']:.3f}"
        f"  ({result['n_splits']}-fold over {result['n_clicks']} clicks)"
    )
    print(f"  measures {result['measures']}")
    # The repo's own skew warning, routed to the number it warns about. It says
    # verbatim "rate some items from that feed as not-useful before trusting an
    # evaluation score", computes correctly, and fires at 94% on this database
    # -- and its only caller was feed.simulate_feedback, a one-shot write tool.
    # The right warning existed and never reached the score.
    if skew:
        print(f"  WARNING: {skew}")

    provenance = result.get("provenance_auc")
    if provenance is not None and provenance >= result["auc"]:
        # The number above is not measuring what it appears to. Printed
        # whenever provenance separates at least as well as usefulness, because
        # at that point the classifier cannot be shown to have learned anything
        # about this reader that it did not learn about where the labels came
        # from. Measured on the live database: 1.000 against 0.964.
        print(
            f"  WARNING: predicting where each label CAME FROM scores"
            f" {provenance:.3f} on the same data -- at or above the score above."
            " Harvested positives are items the ranker surfaced; generated"
            " negatives are sampled to be rejected. The classifier may be"
            " separating those two populations rather than useful from not."
        )
    return 0


@_documented("persona-merge")
def cmd_persona_merge(args: argparse.Namespace) -> int:
    """Clicks and explanations move to the kept persona (its own verdict wins
    where both rated an item), interests are unioned, and each dropped name is
    recorded as an alias: a later read or rating under it -- Discord passes
    the sender's display name -- reaches the kept persona instead of quietly
    creating the duplicate again."""
    from attestation import personas

    with open_db(args.db) as conn:
        try:
            out = personas.merge(conn, into=args.into, drop=args.drop)
        except ValueError as exc:
            return fail(str(exc))
    print(
        f"merged {', '.join(out['aliased']) or 'nothing new'} into {out['into']!r}:"
        f" {out['moved']} rating(s) moved, {out['conflicts']} kept the existing verdict"
    )
    for name in out["aliased"]:
        print(f"  {name!r} now reaches {out['into']!r}")
    return 0


@_documented("bootstrap-persona")
def cmd_bootstrap_persona(args: argparse.Namespace) -> int:
    from attestation.db import SEED_USERS
    from attestation.embed import Embedder
    from attestation.rank import bootstrap_persona, create_user, get_user

    with open_db(args.db) as conn:
        # A new database has no personas. The demo ones exist only when asked
        # for by name, and this command is how the README asks.
        if args.name in SEED_USERS and get_user(conn, args.name) is None:
            create_user(conn, args.name, SEED_USERS[args.name])
        try:
            n = bootstrap_persona(conn, Embedder(), args.name, k=args.k)
        except ValueError as exc:
            # bootstrap_persona raises on an unknown name, and this was the one
            # user-triggerable traceback in the CLI -- on a command the README
            # recommends verbatim. Print the reason and the fix, like
            # cmd_runs_compare does with its own ValueError.
            print(exc)
            names = [r["name"] for r in conn.execute("SELECT name FROM users ORDER BY name")]
            print(
                f"  known personas: {', '.join(names)}"
                if names
                else "  no personas exist yet -- name a demo persona to create it:"
                f" {', '.join(SEED_USERS)}"
            )
            return 1
    print(f"wrote {n} pseudo-clicks for {args.name}")
    return 0


@_documented("install")
def cmd_install(args: argparse.Namespace) -> int:
    import attestation.install

    return attestation.install.run_install(check=args.check, yes=args.yes, now=args.now)


def main(argv: list[str] | None = None) -> int:
    """Parse argv, dispatch to the matching `cmd_*`, and normalise its exit code.

    A console-script entry point returning anything other than an int, or
    raising instead of returning, is invisible until something inspects the
    process exit status -- `open_db` reports a bad DB path this way (see its
    docstring), so a SystemExit it raises is converted back to a plain int
    here, which is the one place that keeps main()'s contract true for the
    tests and for anything embedding the CLI directly, not just the console
    script.
    """
    from attestation.llm import load_env

    load_env()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SystemExit as exc:
        # open_db reports an unusable database path and exits. It is a context
        # manager wrapping ten command bodies, so it cannot return an exit code
        # the way a command body does -- it raises one. Converting it back here
        # keeps main()'s contract ("returns an int") true for callers that are
        # not the console script: the tests, and anything embedding the CLI.
        return exc.code if isinstance(exc.code, int) else 1
