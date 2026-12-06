"""Generate the static bibliography of the thesis from references.bib.

It writes two files that main.tex includes with \\input:
  - bibliography_keys.tex: abbreviated author and year of each key, for the
    "(Author, year)~[n]" citations of \\parencite and \\textcite.
  - bibliography_items.tex: the thebibliography environment with the references in
    author-year format, sorted by surname, year and title.

Usage:  python3 generate_bibliography.py   (from the thesis folder)
"""
import re
import unicodedata

BIB = "references.bib"

UNICODE_TO_LATEX = {"\u2013": "--", "\u2014": "---", "\u2019": "'", "\u201c": "``", "\u201d": "''"}


def clean_unicode(s):
    for a, b in UNICODE_TO_LATEX.items():
        s = s.replace(a, b)
    return s


def read_bib(path):
    """Minimal BibTeX reader: entries @type{key, field = {value}, ...} with nested braces."""
    text = open(path, encoding="utf8").read()
    entries = []
    pos = 0
    while True:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text[pos:])
        if not m:
            break
        kind, key = m.group(1).lower(), m.group(2)
        i = pos + m.end()
        fields = {}
        while True:
            mc = re.match(r"\s*(\w+)\s*=\s*", text[i:])
            if not mc:
                break
            name = mc.group(1).lower()
            i += mc.end()
            if text[i] == "{":
                level, j = 0, i
                while True:
                    if text[j] == "{":
                        level += 1
                    elif text[j] == "}":
                        level -= 1
                        if level == 0:
                            break
                    j += 1
                value = text[i + 1:j]
                i = j + 1
            else:
                mv = re.match(r"([^,\n}]+)", text[i:])
                value = mv.group(1).strip()
                i += mv.end()
            fields[name] = clean_unicode(" ".join(value.split()))
            mcomma = re.match(r"\s*,", text[i:])
            if mcomma:
                i += mcomma.end()
        entries.append((kind, key, fields))
        pos = i
    return entries


def split_authors(s):
    return [a.strip() for a in re.split(r"\s+and\s+", s) if a.strip()]


def surname_and_name(author):
    if author.lower() == "others":
        return None, None
    if "," in author:
        surname, name = author.split(",", 1)
        return surname.strip(), name.strip()
    parts = author.split()
    return parts[-1], " ".join(parts[:-1])


def first_letter(part):
    """First letter of a name, keeping a LaTeX accent group such as {\\'E} or {\\L}."""
    if part.startswith("{\\"):
        level = 0
        for k, c in enumerate(part):
            if c == "{":
                level += 1
            elif c == "}":
                level -= 1
                if level == 0:
                    return part[:k + 1]
    return part[0]


def initials(name):
    out = []
    for word in name.split():
        pieces = [t for t in word.split("-") if t]
        out.append("-".join(first_letter(t) + "." for t in pieces))
    return " ".join(out)


def no_braces(s):
    return s.replace("{", "").replace("}", "")


def join_list(items):
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + " and " + items[1]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def reference_authors(field):
    names, others = [], False
    for a in split_authors(field):
        sn, fn = surname_and_name(a)
        if sn is None:
            others = True
            continue
        names.append(f"{no_braces(sn)}, {initials(fn)}" if fn else no_braces(sn))
    if others:
        return ", ".join(names) + " et al."
    return join_list(names)


def reference_editors(field):
    names = []
    for a in split_authors(field):
        sn, fn = surname_and_name(a)
        names.append(f"{initials(fn)} {no_braces(sn)}" if fn else no_braces(sn))
    return join_list(names) + (" (Eds.)" if len(names) > 1 else " (Ed.)")


def citation_label(field):
    authors = split_authors(field)
    surnames = [no_braces(surname_and_name(a)[0]) for a in authors if a.lower() != "others"]
    n = len(authors)
    if n == 1:
        return surnames[0]
    if n == 2 and len(surnames) == 2:
        return f"{surnames[0]} and {surnames[1]}"
    return f"{surnames[0]} et al."


def normalise(s):
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = re.sub(r"[{}\\'\"`^~=.]", "", s)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def sort_key(entry):
    _, key, c = entry
    surnames = tuple(normalise(surname_and_name(a)[0] or "zzz") for a in split_authors(c.get("author", "")))
    return (surnames, c.get("year", ""), normalise(c.get("title", "")))


def edition(ed):
    m = re.match(r"(\d+)", ed)
    return f"{ed}~ed."


def doi_link(doi):
    return f"\\href{{https://doi.org/{doi}}}{{\\nolinkurl{{https://doi.org/{doi}}}}}"


def format_entry(kind, c):
    parts = [f"{reference_authors(c['author'])} ({c['year']})."]
    title = c["title"]
    if kind == "article":
        parts.append(f"{title}.")
        journal = f"\\textit{{{c['journal']}}}"
        if "volume" in c:
            journal += f", \\textit{{{c['volume']}}}"
            if "number" in c:
                journal += f"({c['number']})"
        if "pages" in c:
            journal += f", {c['pages']}"
        parts.append(journal + ".")
    elif kind == "book":
        details = []
        if "edition" in c:
            details.append(edition(c["edition"]))
        if "series" in c:
            details.append(f"{c['series']}" + (f", vol.~{c['volume']}" if "volume" in c else ""))
        t = f"\\textit{{{title}}}"
        if details:
            t += " (" + "; ".join(details) + ")"
        parts.append(t + ".")
        parts.append(f"{c['publisher']}.")
    elif kind in ("inproceedings", "incollection"):
        parts.append(f"{title}.")
        in_ = "In "
        if "editor" in c:
            in_ += reference_editors(c["editor"]) + ", "
        in_ += f"\\textit{{{c['booktitle']}}}"
        details = []
        if "series" in c:
            details.append(c["series"] + (f", vol.~{c['volume']}" if "volume" in c else ""))
        elif "volume" in c and kind == "incollection":
            details.append(f"vol.~{c['volume']}")
        if "pages" in c:
            details.append(f"pp.~{c['pages']}")
        if details:
            in_ += " (" + ", ".join(details) + ")"
        parts.append(in_ + ".")
        if "publisher" in c:
            parts.append(f"{c['publisher']}.")
        elif "organization" in c:
            parts.append(f"{c['organization']}.")
    elif kind == "misc":
        parts.append(f"\\textit{{{title}}} [Data set].")
        if "howpublished" in c:
            parts.append(f"{c['howpublished']}.")
    else:
        parts.append(f"{title}.")
    if "note" in c:
        parts.append(f"{c['note']}.")
    if "eprint" in c:
        parts.append(f"\\href{{https://arxiv.org/abs/{c['eprint']}}}{{arXiv:{c['eprint']}}}.")
    if "doi" in c:
        parts.append(doi_link(c["doi"]))
    elif "url" in c:
        parts.append(f"\\url{{{c['url']}}}")
    return " ".join(parts)


def main():
    entries = sorted(read_bib(BIB), key=sort_key)
    with open("bibliography_keys.tex", "w", encoding="utf8") as f:
        f.write("% Generated by generate_bibliography.py from references.bib. Do not edit by hand.\n")
        for kind, key, c in entries:
            f.write(f"\\citeinfo{{{key}}}{{{citation_label(c['author'])}}}{{{c['year']}}}\n")
    with open("bibliography_items.tex", "w", encoding="utf8") as f:
        f.write("% Generated by generate_bibliography.py from references.bib. Do not edit by hand.\n")
        f.write("\\begin{thebibliography}{99}\n")
        f.write("\\phantomsection\\addcontentsline{toc}{section}{\\refname}\n")
        for kind, key, c in entries:
            f.write(f"\\bibitem{{{key}}} {format_entry(kind, c)}\n\n")
        f.write("\\end{thebibliography}\n")
    print(f"{len(entries)} references written.")


if __name__ == "__main__":
    main()
