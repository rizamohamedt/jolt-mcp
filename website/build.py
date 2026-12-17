"""Build the static guide from the repository's Markdown and live FastMCP schemas."""

import asyncio
import json
import posixpath
import re
import shutil
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

import jsonschema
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
    return title, body, "".join(contents)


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
    return Template((HERE / "hero.html").read_text()).substitute(
        wave=f'<path d="{bars}"/>', commands="".join(commands)
    )


def main():
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    for path in [
        HERE / "style.css",
        HERE / "app.js",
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
