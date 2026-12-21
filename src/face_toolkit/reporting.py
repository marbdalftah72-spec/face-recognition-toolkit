"""Reporting: Markdown, HTML and JSON summaries of toolkit state."""

import html
import json

SYNTHETIC_NOTICE = (
    "All identities, embeddings and detections in this report are "
    "synthetic data generated in-process. No real person was processed."
)


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _table(rows):
    lines = ["| Metric | Value |", "| --- | --- |"]
    for key, value in rows:
        lines.append(f"| {key} | {_fmt(value)} |")
    return "\n".join(lines)


def gallery_report(gallery):
    stats = gallery.stats()
    lines = ["# Gallery report", "", f"_{SYNTHETIC_NOTICE}_", "",
             _table(sorted(stats.items())), "", "## Identities", ""]
    if len(gallery) == 0:
        lines.append("_Gallery is empty._")
    for identity in gallery.list_identities():
        lines.append(f"- `{identity.identity_id}` ({identity.label}): "
                     f"{identity.template_count} template(s)")
    return "\n".join(lines) + "\n"


def evaluation_report(metrics, title="Verification evaluation"):
    rows = [(k, v) for k, v in metrics.items() if not isinstance(v, (dict, list))]
    lines = [f"# {title}", "", f"_{SYNTHETIC_NOTICE}_", "", _table(rows)]
    confusion = metrics.get("confusion")
    if confusion:
        lines += ["", "## Confusion at threshold", "",
                  _table(sorted(confusion.items()))]
    cmc = metrics.get("cmc")
    if cmc:
        lines += ["", "## CMC curve", "", "| Rank | CMC |", "| --- | --- |"]
        lines += [f"| {p['rank']} | {p['cmc']:.4f} |" for p in cmc]
    return "\n".join(lines) + "\n"


def full_report(gallery, verification=None, identification=None,
                privacy=None):
    parts = [gallery_report(gallery)]
    if verification:
        parts.append(evaluation_report(verification))
    if identification:
        parts.append(evaluation_report(identification,
                                       "Identification evaluation"))
    if privacy:
        parts.append("# Privacy summary\n\n" + _table(sorted(privacy.items())) + "\n")
    return "\n".join(parts)


def html_report(markdown_text, title="Face Recognition Toolkit report"):
    """Minimal, dependency-free Markdown-to-HTML for headings/tables/lists.

    Everything is escaped first; only the few constructs our own reports
    emit are converted, so report content can never inject markup.
    """
    out = []
    in_table = False
    for raw in markdown_text.splitlines():
        line = raw.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-", " "} for c in cells):
                continue
            tag = "th" if not in_table else "td"
            out.append("<tr>" + "".join(
                f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>")
            if not in_table:
                out.insert(len(out) - 1, "<table>")
                in_table = True
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if not line:
            continue
        if line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("- "):
            out.append(f"<li>{html.escape(line[2:])}</li>")
        else:
            out.append(f"<p>{html.escape(line.strip('_'))}</p>")
    if in_table:
        out.append("</table>")
    body = "\n".join(out)
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:820px;"
            "margin:2rem auto;padding:0 1rem;line-height:1.5}"
            "table{border-collapse:collapse}th,td{border:1px solid #ccc;"
            "padding:.35rem .7rem;text-align:left}</style></head>"
            f"<body>\n{body}\n</body></html>\n")


def json_report(payload):
    return json.dumps({"synthetic_only": True, "notice": SYNTHETIC_NOTICE,
                       "data": payload}, indent=2, sort_keys=True) + "\n"
