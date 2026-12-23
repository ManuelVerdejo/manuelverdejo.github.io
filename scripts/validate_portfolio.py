"""Repository-wide hygiene, link integrity, SEO, and syntax validator."""

import ast
import json
import re
import subprocess
import warnings
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent


class TagBalanceChecker(HTMLParser):
    VOID = {
        "meta", "link", "input", "br", "hr", "img", "source",
        "area", "base", "col", "embed", "param", "track", "wbr",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t not in self.VOID:
            self.stack.append(t)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.VOID:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing </{t}> with empty stack")
        elif self.stack[-1] == t:
            self.stack.pop()
        else:
            self.errors.append(f"Mismatched closing </{t}>, expected </{self.stack[-1]}>")


def check_hygiene():
    root_files = [p.name for p in ROOT.iterdir() if p.is_file()]
    bad_ext = (".zip", ".pdf", ".py", ".r", ".pbix", ".mp3", ".jpg")
    leftovers = [f for f in root_files if f.lower().endswith(bad_ext)]
    assert not leftovers, f"Root has unexpected files: {leftovers}"

    projects_dir = ROOT / "projects"
    junk_found = []
    for p in projects_dir.rglob("*"):
        parts = set(p.relative_to(projects_dir).parts)
        if parts & {".git", ".ipynb_checkpoints", "logs"}:
            junk_found.append(str(p.relative_to(ROOT)))
        elif p.is_file() and p.name in {".RData", ".Rhistory"}:
            junk_found.append(str(p.relative_to(ROOT)))

    # Ensure no __pycache__ or *.pyc files are tracked by Git
    if (ROOT / ".git").exists():
        tracked = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files"],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        for rel in tracked:
            if "__pycache__" in rel or rel.endswith((".pyc", ".pyo")):
                junk_found.append(rel)

    assert not junk_found, f"Junk found inside projects/: {junk_found}"
    print("[PASS] Repository & project directory hygiene")


def check_html_pages():
    html_targets = [
        ROOT / "index.html",
        ROOT / "index_en.html",
        ROOT / "projects" / "explainable-ai-audit" / "output" / "dashboard" / "xai_dashboard.html",
        ROOT / "projects" / "sql-ecommerce-analytics" / "reports" / "sql_analytics_report.html",
        ROOT / "projects" / "logistics-fleet-analytics" / "calculator" / "index.html",
        ROOT / "projects" / "bmw-sales-analysis" / "reports" / "BMW_Sales_Report.html",
    ] + sorted((ROOT / "projects").glob("*/demo.html"))
    for fpath in html_targets:
        assert fpath.exists(), f"Missing HTML file: {fpath}"
        text = fpath.read_text(encoding="utf-8")
        assert "\ufffd" not in text, f"Replacement character found in {fpath}"
        for bad in (
            "\u00c3\u00a9",
            "\u00c3\u00ad",
            "\u00c3\u00b3",
            "\u00c3\u00ba",
            "\u00c3\u00b1",
            "\u00c3\u00a1",
        ):
            assert bad not in text, f"Possible mojibake '{bad}' in {fpath}"

        parser = TagBalanceChecker()
        parser.feed(text)
        assert not parser.errors, f"HTML tag errors in {fpath}: {parser.errors}"
        assert not parser.stack, f"Unclosed HTML tags in {fpath}: {parser.stack}"

        for m in re.finditer(r'(?:href|src)="([^"]+)"', text):
            val = m.group(1)
            if val.startswith(("http://", "https://", "data:", "mailto:", "#")):
                continue
            clean_val = unquote(val.split("?", 1)[0].split("#", 1)[0])
            target = (fpath.parent / clean_val).resolve()
            assert target.exists(), f"Broken relative link in {fpath.relative_to(ROOT)}: {val}"
    print(f"[PASS] Validated {len(html_targets)} HTML pages (UTF-8, tag balance, relative links)")


def check_readmes():
    md_files = [ROOT / "README.md"] + sorted((ROOT / "projects").glob("*/README.md"))
    assert len(md_files) == 25, f"Expected 25 README.md files, got {len(md_files)}"
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        assert "\ufffd" not in text, f"Replacement char in {md}"
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target_raw = m.group(1).strip()
            if target_raw.startswith(("http://", "https://", "#")):
                continue
            target = (md.parent / unquote(target_raw.strip("<>"))).resolve()
            assert target.exists(), f"Broken link in {md.relative_to(ROOT)}: {target_raw}"
    print(f"[PASS] Validated {len(md_files)} README.md files (0 broken links)")


def load_window_var(js_path: Path, var_name: str):
    code = (
        "const fs = require('fs'); const vm = require('vm');"
        "const sandbox = { window: {} };"
        f"vm.runInNewContext(fs.readFileSync({json.dumps(str(js_path))}, 'utf8'), sandbox);"
        f"process.stdout.write(JSON.stringify(sandbox.window[{json.dumps(var_name)}]));"
    )
    res = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def check_js():
    for js_rel in ("js/data/projects.js", "js/data/certificates.js", "js/app.js", "js/animations.js"):
        js_path = ROOT / js_rel
        assert js_path.exists(), f"Missing {js_rel}"
        subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=True)

    inline_html_targets = (
        ROOT / "projects" / "eda-master-pro" / "index.html",
        ROOT / "projects" / "credit-scoring-system" / "credit_scoring_system.html",
        ROOT / "projects" / "explainable-ai-audit" / "output" / "dashboard" / "xai_dashboard.html",
        ROOT / "projects" / "sql-ecommerce-analytics" / "reports" / "sql_analytics_report.html",
        ROOT / "projects" / "logistics-fleet-analytics" / "calculator" / "index.html",
        ROOT / "projects" / "bmw-sales-analysis" / "reports" / "BMW_Sales_Report.html",
        *sorted((ROOT / "projects").glob("*/demo.html")),
    )
    checked_inline_scripts = 0
    script_re = re.compile(r"<script(?:\s+([^>]*))?>(.*?)</script>", re.I | re.S)
    for html_path in inline_html_targets:
        assert html_path.exists(), f"Missing HTML app file: {html_path}"
        html_text = html_path.read_text(encoding="utf-8")
        for idx, m in enumerate(script_re.finditer(html_text), start=1):
            attrs, body = m.group(1) or "", m.group(2)
            if re.search(r"\bsrc\s*=", attrs, re.I):
                continue
            if not body.strip():
                continue
            res = subprocess.run(
                [
                    "node",
                    "-e",
                    (
                        "const fs=require('fs'), vm=require('vm');"
                        f"new vm.Script(fs.readFileSync(0,'utf8'), {{filename: {json.dumps(f'{html_path.name}#script{idx}')}}});"
                    ),
                ],
                input=body,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            assert res.returncode == 0, (
                f"Inline script syntax error in {html_path.relative_to(ROOT)} (block {idx}): {res.stderr}"
            )
            checked_inline_scripts += 1

    proj_data = load_window_var(ROOT / "js/data/projects.js", "PORTFOLIO_PROJECTS")
    assert len(proj_data["es"]) == 30 and len(proj_data["en"]) == 30
    repo_prefix = "https://github.com/ManuelVerdejo/manuelverdejo.github.io/"
    for lang in ("es", "en"):
        for p in proj_data[lang]:
            assert p.get("thumbnail"), f"Missing thumbnail in project {p['id']} ({lang})"
            assert p.get("gallery"), f"Empty gallery in project {p['id']} ({lang})"
            for field in ("demoUrl", "docsUrl", "downloadUrl", "thumbnail"):
                val = p.get(field, "")
                if val:
                    assert (ROOT / val).exists(), f"Missing {field} in project {p['id']} ({lang}): {val}"
            for g in p.get("gallery", []):
                assert (ROOT / g["src"]).exists(), f"Missing gallery image in project {p['id']} ({lang}): {g['src']}"
            gh = p.get("githubUrl", "")
            assert gh.startswith(repo_prefix), f"Bad githubUrl in project {p['id']}: {gh}"
            sub = gh[len(repo_prefix):]
            for prefix in ("tree/main/", "blob/main/"):
                if sub.startswith(prefix):
                    sub = sub[len(prefix):]
                    break
            assert (ROOT / sub).exists(), f"Missing githubUrl target for project {p['id']}: {sub}"

    cert_data = load_window_var(ROOT / "js/data/certificates.js", "PORTFOLIO_CERTIFICATES")
    disk_certs = {
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in (ROOT / "certificates").rglob("*.pdf")
    }
    for lang in ("es", "en"):
        referenced = set()
        for cat in cert_data[lang]:
            for item in cat["items"]:
                assert (ROOT / item["url"]).exists(), f"Missing certificate ({lang}): {item['url']}"
                referenced.add(item["url"])
        orphans = disk_certs - referenced
        assert not orphans, f"Orphan certificates not in {lang}: {orphans}"
        assert len(referenced) == 63, f"Expected 63 certificates in {lang}, got {len(referenced)}"

    print(
        f"[PASS] JS syntax ({checked_inline_scripts} inline scripts), "
        "30 projects (ES/EN + galleries), and 63 certificates verified"
    )


def check_seo_and_meta():
    for req_file in ("LICENSE", "robots.txt", "sitemap.xml", ".gitignore", ".gitattributes"):
        assert (ROOT / req_file).exists(), f"Missing {req_file}"

    robots = (ROOT / "robots.txt").read_text(encoding="utf-8")
    assert "Sitemap: https://manuelverdejo.github.io/sitemap.xml" in robots

    tree = ET.parse(ROOT / "sitemap.xml")
    locs = [el.text for el in tree.getroot().iter() if el.tag.endswith("loc") and el.text]
    assert len(locs) >= 9, f"Expected >= 9 URLs in sitemap.xml, got {len(locs)}"
    base = "https://manuelverdejo.github.io/"
    for loc in locs:
        assert loc.startswith(base), f"Unexpected sitemap URL: {loc}"
        rel = loc[len(base):]
        if not rel:
            rel = "index.html"
        elif rel.endswith("/"):
            rel += "index.html"
        assert (ROOT / rel).exists(), f"Sitemap target missing on disk: {rel}"
    print(f"[PASS] LICENSE, robots.txt, and sitemap.xml ({len(locs)} URLs) verified")


def check_python_code_quality():
    mojibake_markers = (
        "\ufffd",
        "\u00c3\u00a9",
        "\u00c3\u00ad",
        "\u00c3\u00b3",
        "\u00c3\u00ba",
        "\u00c3\u00b1",
        "\u00c3\u00a1",
        "\u00c2\u00b0",
        "\u00e2\u20ac\u2122",
        "\u00e2\u20ac\u201d",
        "\u00c5\u2019",
    )
    py_files = sorted(
        list((ROOT / "projects").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
    )
    for py_path in py_files:
        rel = py_path.relative_to(ROOT)
        txt = py_path.read_text(encoding="utf-8")
        for bad in mojibake_markers:
            assert bad not in txt, f"Possible encoding/mojibake artifact {bad!r} in {rel}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            tree = ast.parse(txt, filename=str(rel))
            compile(tree, str(rel), "exec")
        syntax_warns = [w for w in caught if issubclass(w.category, SyntaxWarning)]
        assert not syntax_warns, (
            f"SyntaxWarning in {rel}: "
            + "; ".join(f"L{w.lineno}: {w.message}" for w in syntax_warns)
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                raise AssertionError(f"Bare 'except:' found in {rel} at line {node.lineno}")

    forbidden_placeholders = (
        "your.email@example.com",
        "your-email@example.com",
        "github.com/yourusername",
        "dev-team@example.com",
        "qa-team@example.com",
        "mlops-team@example.com",
        "data-team@example.com",
        "data-science-leads@example.com",
        "stakeholders@example.com",
    )
    for cfg in sorted((ROOT / "projects").rglob("*")):
        if cfg.is_file() and cfg.suffix.lower() in {".py", ".r", ".yaml", ".yml"}:
            content = cfg.read_text(encoding="utf-8", errors="replace")
            for ph in forbidden_placeholders:
                assert ph not in content, f"Placeholder '{ph}' found in {cfg.relative_to(ROOT)}"

    print(f"[PASS] Python AST/warnings/bare-except & placeholder checks ({len(py_files)} Python files)")


def main():
    check_hygiene()
    check_html_pages()
    check_readmes()
    check_js()
    check_seo_and_meta()
    check_python_code_quality()
    print("ALL PORTFOLIO VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
