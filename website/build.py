"""Build the static guide from the repository's Markdown and live FastMCP schemas."""

import asyncio
import json
import posixpath
import re
import shutil
from hashlib import sha256
from html import escape
from pathlib import Path
from runpy import run_path
from string import Template
from urllib.parse import urlsplit

import jsonschema
from latex2mathml.converter import convert
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from waveform import peaks

from jolt.cli import server

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "build/site"
BASE = "/jolt-mcp/"
HOST = "https://rizamohamedt.github.io"
REPO = "https://github.com/rizamohamedt/jolt-mcp"
COMPARISONS = {
    f"benchmarks/{name}.md": (f"benchmarks/{name}/", label)
    for name, label in (
        ("audible", "audible starts"),
        ("onsets", "caption starts"),
        ("fresh", "movie scenes · v2"),
        ("pauses", "broadcast pauses"),
        ("broadcast", "all broadcast gaps"),
        ("footage", "original movies"),
        ("models", "synthetic clips"),
    )
    if (ROOT / f"benchmarks/{name}.md").is_file() and (ROOT / f"benchmarks/{name}.json").is_file()
}
GUIDES = {
    "README.md": ("guide/", "quickstart"),
    "docs/install.md": ("install/", "install"),
    "docs/tools.md": ("tools/", "tool reference"),
    "docs/context.md": ("context/", "dialogue"),
    "docs/finishing.md": ("finishing/", "finishing"),
    "docs/recipes.md": ("recipes/", "prompts"),
    "docs/transcription.md": ("transcription/", "transcription"),
    "docs/session.md": ("session/", "codex session"),
    "benchmarks/README.md": ("benchmarks/", "benchmarks"),
    **COMPARISONS,
    "CONTRIBUTING.md": ("contributing/", "contributing"),
}
PAGES = {file: route for file, (route, _) in GUIDES.items()}
for path in sorted((ROOT / "benchmarks").glob("*.md")):
    if path.name != "README.md":
        PAGES[f"benchmarks/{path.name}"] = f"benchmarks/{path.stem}/"


def link(source, url):
    target = urlsplit(url)
    if target.scheme or not target.path:
        return url
    path = posixpath.normpath(posixpath.join(posixpath.dirname(source), target.path))
    if not (ROOT / path).is_file() or path.startswith("../"):
        raise ValueError(f"{source}: missing link {url}")
    if path in PAGES:
        dest = BASE + PAGES[path]
    elif path.startswith("docs/"):
        dest = BASE + "assets/" + posixpath.basename(path)
        shutil.copyfile(ROOT / path, OUT / dest.removeprefix(BASE))
    else:
        dest = f"{REPO}/blob/main/{path}"
    return dest + ("#" + target.fragment if target.fragment else "")


def code_block(code, lang, _attrs=""):
    language = lang if lang in {"sh", "json", "powershell", "python", "bash"} else "text"
    rendered = highlight(code, get_lexer_by_name(language), HtmlFormatter(nowrap=True))
    return f'<pre><code class="language-{language}">{rendered}</code></pre>'


def article(source):
    text = (ROOT / source).read_text(encoding="utf-8")
    if source == "README.md":
        text = text.split("<!-- guide -->")[1]
    md = MarkdownIt("commonmark", {"html": False, "highlight": code_block}).enable("table")
    default_fence = md.renderer.rules["fence"]

    def fence(tokens, index, options, env):
        if tokens[index].info == "math":
            equation = convert(tokens[index].content.strip(), display="block")
            return f'<div class="equation">{equation}</div>'
        return default_fence(tokens, index, options, env)

    md.renderer.rules["fence"] = fence
    tokens = md.parse(text)
    title = "quickstart"
    contents = []
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            name = tokens[i + 1].content
            slug = re.sub(r"[^\w -]", "", name.lower()).replace(" ", "-")
            token.attrSet("id", slug)
            if token.tag == "h1":
                title = name
            elif token.tag == "h2":
                contents.append(f'<a href="#{slug}">{escape(name)}</a>')
        for child in token.children or ():
            for attr in ("href", "src"):
                if url := child.attrGet(attr):
                    child.attrSet(attr, link(source, url))
    body = md.renderer.render(tokens, md.options, {})
    if source == "README.md":
        body = "<h1>quickstart</h1>" + body
    body = body.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    if source in COMPARISONS:
        intro, heading, rest = body.partition("<h2")
        body = intro + comparison(source) + heading + rest
    return title, body, "".join(contents)


def asset(path):
    """Keep stable download paths while invalidating cached assets on content changes."""
    shutil.copyfile(path, OUT / "assets" / path.name)
    digest = sha256(path.read_bytes()).hexdigest()[:12]
    return f"{BASE}assets/{path.name}?v={digest}"


def paired_hits(results):
    """Keep clips in the same order for every competitor, gain and training set."""
    score = run_path(str(ROOT / "benchmarks/model_stats.py"))["_score"]
    hits = {}
    for condition, key in (
        ("original", "test"),
        ("quiet", "attenuated"),
        ("transfer", "transfer"),
        ("transfer_quiet", "transfer_attenuated"),
    ):
        if key not in results:
            continue
        for source, trial in zip(results["test"], results[key], strict=True):
            for field in ("index", "group", "truth_ms"):
                if source[field] != trial[field]:
                    raise ValueError(f"unpaired {key} clip at {trial['index']}")
            for name, picks in trial["picks_ms"].items():
                row = hits.setdefault(name, {}).setdefault(condition, {})
                errors = score(trial["truth_ms"], picks).errors
                for group in ("", trial["group"]):
                    series = row.setdefault(group, {})
                    for radius, matched in errors.items():
                        # At most three hits per clip, so a single digit is enough.
                        series[radius] = series.get(radius, "") + str(len(matched))
    return hits


def review_table(results):
    """Score progressively longer review lists separately from the paired comparison."""
    if "review_ms" not in results["test"][0]:
        return ""
    matches = run_path(str(ROOT / "benchmarks/review.py"))["matches"]
    limits = (3, 6, 9)
    values = {}
    for gain, key in (("original", "test"), ("quiet", "attenuated")):
        clips = results[key]
        models = results["summary"]["models"] if gain == "original" else results["quiet_models"]
        primary = models["jolt speech"]
        for clip in clips:
            review = clip["review_ms"]
            if review[:3] != clip["picks_ms"]["jolt speech"] or len(review) > 9:
                raise ValueError(f"invalid review list for {key} clip {clip['index']}")
        values[gain] = {}
        for group, stats in {"": primary, **primary["by_group"]}.items():
            subset = [c for c in clips if not group or c["group"] == group]
            values[gain][group] = {}
            for ms, baseline in stats["by_tolerance"].items():
                rows = []
                for limit in limits:
                    hits = sum(
                        matches(c["truth_ms"], c["review_ms"][:limit], int(ms)) for c in subset
                    )
                    picks = sum(min(limit, len(c["review_ms"])) for c in subset)
                    labels = baseline["labels"]
                    if limit == 3 and (hits, picks) != (baseline["hits"], baseline["picks"]):
                        raise ValueError(f"review scores disagree with {key} at ±{ms} ms")
                    precision = f"{hits / picks:.2%}" if picks else "–"
                    rows.append(
                        [f"{hits} / {labels}", str(picks), f"{hits / labels:.2%}", precision]
                    )
                values[gain][group][ms] = rows

    body = []
    for limit, cells in zip(limits, values["original"][""]["500"], strict=True):
        row = "".join(f"<td>{cell}</td>" for cell in cells)
        body.append(f'<tr><th scope="row">{limit}</th>{row}</tr>')
    return f"""<section class="review" aria-labelledby="review-title"
               data-review="{escape(json.dumps(values))}">
        <h2 id="review-title">jolt review only</h2>
        <p>the chart above stops at three picks per clip. review up to six alternatives
        to find more starts. precision is the share of reviewed picks that match a start.</p>
        <table aria-labelledby="review-title review-settings">
          <caption id="review-settings" aria-live="polite">original · all clips · ±500 ms</caption>
          <thead><tr><th scope="col">limit</th><th scope="col">hits</th>
            <th scope="col">picks</th><th scope="col">recall</th><th scope="col">precision</th>
          </tr></thead><tbody>{"".join(body)}</tbody>
        </table>
        </section>"""


def inspector(page, data, names):
    """Put both sets of timing marks alongside the raw, unrounded predictions."""
    if data.get("speech_version") != 3:
        return ""
    labels = None
    if page == "benchmarks/onsets.md":
        labels = json.loads((ROOT / "benchmarks/acoustic-labels.json").read_text())["clips"]
    manifest = "lectures-manifest.json" if labels is not None else "audible-labels.json"
    sources = json.loads((ROOT / "benchmarks" / manifest).read_text())["sources"]
    pages = {row["file"]: row["page"] for row in sources}
    if not all(url.startswith("https://ocw.mit.edu/courses/") for url in pages.values()):
        raise ValueError("Unexpected lecture page")
    examples = []
    for i, (normal, quiet) in enumerate(zip(data["test"], data["attenuated"], strict=True)):
        marks = normal["truth_ms"]
        if labels is not None:
            if any(labels[i][k] != normal[k] for k in ("file", "start_ms", "index")):
                raise ValueError("Misaligned listening marks")
            marks = labels[i]["onsets_ms"]
        examples.append(
            {
                "source": normal["file"],
                "page": pages[normal["file"]],
                "group": normal["group"],
                "start": normal["start_ms"] // 1000,
                "truth": normal["truth_ms"],
                "heard": marks if labels is not None else None,
                "original": [normal["picks_ms"][key] for key in names],
                "quiet": [quiet["picks_ms"][key] for key in names],
            }
        )
    return f"""<details id="inspect" hidden data-examples="{escape(json.dumps(examples, separators=(",", ":")))}">
      <summary>inspect individual clips</summary>
      <div class="source"><label for="example">source and offset</label>
        <select id="example"></select><a id="lecture">open lecture ↗</a></div>
      <div class="tracks" aria-live="polite"></div>
      <small>seconds from the start of each 36 s excerpt. blue marks show matches.
        hollow marks show misses. the shaded bands follow the selected tolerance.</small>
    </details>"""


def comparison(page):
    """Render the primary result up front, with drill-downs over the same published counts."""
    source = (ROOT / page).with_suffix(".json")
    download = asset(source)
    results = json.loads(source.read_text())
    summary = results["summary"]
    models = summary["models"]
    conditions = {"original": models, "quiet": results["quiet_models"]}
    training = ""
    if "transfer_models" in results:
        conditions.update(
            transfer=results["transfer_models"],
            transfer_quiet=results["transfer_quiet_models"],
        )
        training = """<div class="training">
          <label for="fit">train local models on</label>
          <select id="fit" aria-describedby="fit-note">
            <option value="real">80 movies</option>
            <option value="transfer">160 synthetic clips</option>
          </select>
          <small id="fit-note">only logistic regression, extra trees and mlp change.
            jolt and the test clips stay fixed.</small>
        </div>"""
    tabs = []
    for path, (route, label) in COMPARISONS.items():
        active = ' aria-current="page"' if path == page else ""
        tabs.append(f'<a href="{BASE}{route}#comparison"{active}>{label}</a>')
    groups = next(iter(models.values()))["by_group"]
    options = "".join(
        f'<option value="{escape(group)}">{escape(group.lower())}</option>' for group in groups
    )
    rows = []
    pairs = paired_hits(results)
    alternatives = []
    order = sorted(models, key=lambda key: -models[key]["recall"])
    baseline = "speech v2" if "speech v2" in models else "speech v1"
    for name in order:
        stats = models[name]
        counts = {
            gain: {
                group: {ms: [v["hits"], v["labels"]] for ms, v in row["by_tolerance"].items()}
                for group, row in {"": data[name], **data[name]["by_group"]}.items()
            }
            for gain, data in conditions.items()
            if name in data
        }
        for gain, grouped in pairs[name].items():
            for group, series in grouped.items():
                for radius, digits in series.items():
                    if counts[gain][group][str(radius)] != [sum(map(int, digits)), 3 * len(digits)]:
                        raise ValueError(f"unexpected {name} scores at ±{radius} ms for {gain}")
        label = "jolt standard" if name == "jolt default" else name
        pin = ' class="reference"' if name == summary["reference"] else ""
        if not pin:
            selected = " selected" if name == baseline else ""
            alternatives.append(f'<option value="{len(rows)}"{selected}>{escape(label)}</option>')
        clips = escape(json.dumps(pairs[name]))
        rows.append(f"""<div{pin} data-counts="{escape(json.dumps(counts))}" data-clips="{clips}">
           <span>{escape(label)}</span><meter aria-label="{escape(label)} recall" min="0" max="1" value="{stats["recall"]}"></meter>
           <span>{stats["hits"]} / {stats["labels"]}</span><b>{stats["recall"]:.1%}</b></div>""")
    return f"""<section id="comparison" class="compare" aria-label="event recall">
        <nav class="datasets" aria-label="benchmark dataset">{"".join(tabs)}</nav>
        <div class="selects">
          <strong>recall@3</strong>
          <select aria-label="audio level" id="gain">
            <option value="original">original</option><option value="quiet">−12 db</option>
          </select>
          <select aria-label="clip group" id="stratum"{" hidden" if len(groups) < 2 else ""}>
            <option value="">all clips</option>{options}
          </select>
          <select aria-label="timing tolerance" id="radius">
            <option value="100">±100 ms</option><option value="250">±250 ms</option>
            <option value="500" selected>±500 ms</option><option value="1000">±1,000 ms</option>
          </select>
        </div>
        <div class="bars" aria-live="polite">{"".join(rows)}</div>
        <div id="paired" hidden>
          <label for="opponent">{escape(summary["reference"])} vs.</label>
          <select id="opponent">{"".join(alternatives)}</select>
          <output for="opponent gain stratum radius" id="margin"></output>
          <div class="breakdown" aria-hidden="true"><i></i><i></i><i></i></div>
          <small aria-live="polite" id="record"></small>
        </div>
        {training}
        {inspector(page, results, order)}
        <a href="{download}" download>download all predictions (.json) ↓</a>
        </section>{review_table(results)}"""


def explorer():
    calls = json.loads((HERE / "calls.json").read_text())
    tools = {t.name: t for t in asyncio.run(server(ROOT).list_tools())}
    if tools.keys() != calls.keys():
        raise ValueError(f"Missing or unknown examples: {tools.keys() ^ calls.keys()}")
    folder = OUT / "api"
    folder.mkdir(exist_ok=True)
    catalogue = []
    rows = []
    for name, arguments in calls.items():
        tool = tools[name]
        jsonschema.validate(arguments, tool.inputSchema)
        catalogue.append(tool.model_dump(mode="json", by_alias=True, exclude_none=True))
        (folder / f"{name}.json").write_text(json.dumps(tool.inputSchema, indent=2))
        description = " ".join(tool.description.split())
        mode = "read" if tool.annotations.readOnlyHint else "write"
        if name == "audition_cue":
            mode = "app only"
        example = json.dumps({"name": name, "arguments": arguments}, indent=2)
        rows.append(f"""
          <details id="{name}" class="tool">
            <summary><span>{name}</span><small>{mode}</small></summary>
            <p>{escape(description)}</p>
            <div class="tool-links"><a href="#{name}">permalink</a>
            <a href="{name}.json">input schema ↗</a></div>
            {code_block(example, "json")}
          </details>""")
    (folder / "tools.json").write_text(json.dumps({"tools": catalogue}, indent=2))
    return f"""
        <h1>tool explorer</h1>
        <p>copy the <code>params</code> object for a <code>tools/call</code> request.
        examples use the <a href="{BASE}guide/#first-cut">first cut</a> files. dialogue examples
        assume matching subtitles. transcription needs voiced takes and
        <a href="{BASE}transcription/">whisper.cpp</a>.</p>
        <p><a href="tools.json">all {len(tools)} tool definitions ↗</a> ·
        <a href="{BASE}tools/">cli equivalents</a></p>
        <label class="filter" hidden>filter tools
        <input type="search" placeholder="try captions, mix or render" autocomplete="off">
        <span role="status"></span></label>
        <div class="tools">{"".join(rows)}</div>"""


def home():
    # Keep the copy buttons in sync with the tested snippets in the two guides.
    markdown = (ROOT / "README.md").read_text() + (ROOT / "docs/install.md").read_text()
    blocks = [token for token in MarkdownIt().parse(markdown) if token.type == "fence"]
    commands = []
    for prefix, help_text in [
        ("codex mcp add", "reopen codex and check <code>codex mcp list</code>."),
        ("claude mcp add", "start claude in the same directory and check <code>/mcp</code>."),
        (
            '{\n  "mcpServers"',
            "replace the absolute path in your desktop config, then restart claude.",
        ),
        ("uvx --from", "this exports <code>first.mp4</code> immediately. use a fresh output name."),
    ]:
        block = next(t for t in blocks if t.content.startswith(prefix))
        commands.append(
            '<div class="command">'
            + code_block(block.content, block.info)
            + f"<p>{help_text}</p></div>"
        )
    levels = peaks(ROOT / "docs/codex.mp4")
    bars = "".join(
        f"M{4 * i + 2} {46 - round(43 * v)}v{2 * round(43 * v)}" for i, v in enumerate(levels)
    )
    primary = next(iter(COMPARISONS))
    return Template((HERE / "hero.html").read_text()).substitute(
        wave=f'<path d="{bars}"/>', commands="".join(commands), comparison=BASE + PAGES[primary]
    )


def main():
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    stylesheet = asset(HERE / "style.css")
    script = asset(HERE / "app.js")
    for path in [
        ROOT / "docs/jolt.svg",
        ROOT / "docs/codex.mp4",
    ]:
        shutil.copyfile(path, OUT / "assets" / path.name)
    layout = Template((HERE / "layout.html").read_text())
    urls = []
    for source, route in {"home": "", **PAGES, "api": "api/"}.items():
        if source == "home":
            title, body, toc = "jolt mcp — local video editing for codex and claude", home(), ""
        elif source == "api":
            title, body, toc = "tool explorer", explorer(), ""
        else:
            title, body, toc = article(source)
        url = HOST + BASE + route
        urls.append(f"<url><loc>{url}</loc></url>")
        links = ""
        for dest, label in [*GUIDES.values(), ("api/", "tool explorer")]:
            active = ' aria-current="page"' if dest == route else ""
            links += f'<a href="{BASE}{dest}"{active}>{label}</a>'
        subtitle = f"{title} · jolt mcp" if route else title
        if route:
            toc = "<h2>on this page</h2>" + toc if toc else ""
            body = f"""<div class="layout">
                <aside><nav aria-label="documentation">{toc}<h2>guides</h2>{links}</nav></aside>
                <article>{body}</article>
                </div>"""
        page = layout.substitute(
            url=url,
            title=escape(subtitle),
            stylesheet=stylesheet,
            script=script,
            content=body,
            source={"api": "website/calls.json", "home": "README.md"}.get(source, source),
        )
        (OUT / route).mkdir(exist_ok=True)
        (OUT / route / "index.html").write_text(page, encoding="utf-8")
    (OUT / "sitemap.xml").write_text(
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + "".join(urls) + "</urlset>"
    )
    print(f"built {len(urls)} pages in {OUT}")


if __name__ == "__main__":
    main()
