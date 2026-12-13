"""
Find a fund's current KID (DFI) link on its CNMV register page.

PLAN
  CNMV KID links are tokenised "verdocumento" URLs that change when a new KID is filed,
  so we never store them. Instead we store the fund's register page and, at fetch time:
    1. download the page HTML;
    2. walk its table rows; each cell carries a data-th attribute naming its column
       ("DFI (*)", "ISIN", "Folleto", ...);
    3. return the link in the "DFI (*)" cell of the row whose ISIN matches ours.
       Single-class funds have no ISIN column in that row, so we fall back to the
       only DFI link on the page.
  Parsing uses the standard library (html.parser) to keep dependencies small.
"""

from html.parser import HTMLParser

DFI_COLUMN = "DFI (*)"


# GOAL:   turn the page's table rows into simple {column: (text, href)} dicts.
# HOW:    a small HTMLParser state machine tracking the current <tr>, <td> and <a>.
# RESULT: rows = [{"ISIN": ("ES01...", href), "DFI (*)": ("", "https://...ver?e=...")}, ...]
class _RowParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, tuple[str, str]]] = []
        self._row: dict[str, tuple[str, str]] | None = None
        self._col: str | None = None
        self._text: list[str] = []
        self._href = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "tr":
            self._row = {}
        elif tag == "td" and self._row is not None:
            self._col, self._text, self._href = a.get("data-th"), [], ""
        elif tag == "a" and self._col is not None and not self._href:
            self._href = a.get("href") or ""

    def handle_data(self, data: str) -> None:
        if self._col is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._row is not None and self._col:
            self._row[self._col] = ("".join(self._text).strip(), self._href)
            self._col = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


# GOAL:   pick the right KID link for one ISIN.
# HOW:    exact ISIN match first; otherwise the single DFI link of a single-class page.
# RESULT: the URL, or None if the page has no usable KID (e.g. a class with an empty DFI cell).
def find_kid_url(html: str, isin: str) -> str | None:
    parser = _RowParser()
    parser.feed(html)
    without_isin: list[str] = []
    for row in parser.rows:
        _, href = row.get(DFI_COLUMN, ("", ""))
        if not href:
            continue
        row_isin = row.get("ISIN", ("", ""))[0]
        if row_isin == isin:
            return href
        if not row_isin:
            without_isin.append(href)
    return without_isin[0] if len(without_isin) == 1 else None
