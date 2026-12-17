"""Check the published paths of the rendered guide without network access."""

from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from xml.etree import ElementTree

SITE = Path(__file__).resolve().parents[1] / "build/site"
BASE = "https://rizamohamedt.github.io/jolt-mcp/"
PROJECT = urlsplit(BASE)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.canonicals = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if "id" in fields:
            self.ids.add(fields["id"])
        if tag == "link" and fields.get("rel") == "canonical":
            self.canonicals.append(fields.get("href"))
        if fields.get("property") == "og:image" or fields.get("name") == "twitter:image":
            self.links.append(fields["content"])
        self.links.extend(fields[key] for key in ("href", "src", "poster") if key in fields)
        if "srcset" in fields:
            self.links.extend(item.split()[0] for item in fields["srcset"].split(","))


def main():
    # Compare paths as strings so macOS also catches case errors on GitHub Pages.
    files = {p.relative_to(SITE).as_posix(): p for p in SITE.rglob("*") if p.is_file()}
    pages = {}
    for key, path in files.items():
        if key.endswith(".html"):
            page = Page()
            page.feed(path.read_text(encoding="utf-8"))
            page.close()
            pages[key] = page
    if "index.html" not in pages:
        raise SystemExit("missing build/site/index.html. run website/build.py first")

    errors = []
    expected = Counter()
    for key, page in pages.items():
        url = BASE + (key.removesuffix("index.html") if files[key].name == "index.html" else key)
        expected[url] += 1
        if page.canonicals != [url]:
            errors.append(f"{key}: expected one canonical {url}, got {page.canonicals}")
        for link in page.links:
            target = urlsplit(urljoin(url, link))
            if target.netloc != PROJECT.netloc:
                continue
            dest = unquote(target.path).removeprefix(PROJECT.path)
            if dest.endswith("/") or not dest:
                dest += "index.html"
            if dest not in files:
                errors.append(f"{key}: missing file for {link}")
            elif (
                dest in pages
                and target.fragment
                and unquote(target.fragment) not in pages[dest].ids
            ):
                errors.append(f"{key}: missing anchor for {link}")

    sitemap = ElementTree.parse(SITE / "sitemap.xml")
    urls = sitemap.findall("s:url/s:loc", {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"})
    actual = Counter(node.text for node in urls)
    if actual != expected:
        errors.append(
            f"sitemap: missing {list(expected - actual)}, unexpected {list(actual - expected)}"
        )
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"checked {len(pages)} pages, local links, anchors, assets, canonicals and sitemap")


if __name__ == "__main__":
    main()
