"""
A one-page web front end for the demo: type a question, pick a language, see the
answer with its sources.

PLAN
  Plain HTML + a few lines of JavaScript, served by the same FastAPI app at "/".
  No build step and no extra dependencies: the page calls POST /ask and renders the
  answer, the cited KID pages and a badge when the question was refused as advice.
"""

# GOAL:   the whole page as one string, so it ships inside the Python package.
# HOW:    semantic HTML, system fonts, CSS variables for light and dark mode; example
#         questions in Catalan, Spanish and English fill the box when clicked; the
#         answer is inserted as text (never as HTML), so nothing from a document can
#         run as code in the page.
# RESULT: GET / returns a working demo page.
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>fund-doc-assistant</title>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1f; --muted:#66666b; --line:#e2e2de;
          --accent:#2f5d8a; --warn:#8a4b2f; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#161618; --card:#202023; --ink:#ececee; --muted:#a0a0a8; --line:#333338;
            --accent:#8db4dc; --warn:#e0a487; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width:760px; margin:0 auto; padding:40px 20px 60px; }
  h1 { font-size:1.5rem; margin:0 0 4px; }
  .sub { color:var(--muted); margin:0 0 24px; }
  form { display:flex; gap:8px; flex-wrap:wrap; }
  textarea { flex:1 1 100%; min-height:72px; padding:12px; font:inherit; color:inherit;
             background:var(--card); border:1px solid var(--line); border-radius:8px; }
  select, button { font:inherit; padding:8px 14px; border-radius:8px;
                   border:1px solid var(--line); background:var(--card); color:inherit; }
  button { background:var(--accent); color:var(--bg); border-color:var(--accent);
           cursor:pointer; font-weight:600; }
  button:disabled { opacity:.6; cursor:wait; }
  .examples { margin:14px 0 26px; display:flex; flex-wrap:wrap; gap:6px; }
  .examples button { background:transparent; color:var(--accent); font-weight:400;
                     font-size:.85rem; padding:4px 10px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:18px 20px; }
  .answer { white-space:pre-wrap; margin:0; }
  .badge { display:inline-block; font-size:.75rem; font-weight:600; letter-spacing:.02em;
           color:var(--warn); border:1px solid var(--warn); border-radius:999px;
           padding:1px 8px; margin-bottom:10px; }
  .sources { margin:14px 0 0; padding:12px 0 0; border-top:1px solid var(--line);
             color:var(--muted); font-size:.9rem; }
  .sources ul { margin:4px 0 0; padding-left:18px; }
  .meta { color:var(--muted); font-size:.8rem; margin-top:10px; }
  footer { color:var(--muted); font-size:.8rem; margin-top:32px; }
</style>
</head>
<body>
<main>
  <h1>Fund-document assistant</h1>
  <p class="sub">Ask about 24 public fund KIDs in Catalan, Spanish or English.
     Every answer cites the document and page.</p>
  <form id="ask">
    <textarea id="q" required minlength="3" maxlength="1000"
      placeholder="e.g. Which bond funds have a risk indicator of 2 or less?"></textarea>
    <select id="lang" aria-label="Answer language">
      <option value="ca">Català</option>
      <option value="es">Español</option>
      <option value="en" selected>English</option>
    </select>
    <button id="go" type="submit">Ask</button>
  </form>
  <div class="examples" id="examples"></div>
  <section id="out" hidden class="card" aria-live="polite"></section>
  <footer>Educational project. Not investment advice: always check the official KID.
    Runs locally with open models; no question or document leaves this machine.</footer>
</main>
<script>
const EXAMPLES = [
  ["ca", "Quin és l'indicador de risc del Cobas Internacional?"],
  ["es", "¿Qué fondos de renta fija tienen un SRI de 2 o menos?"],
  ["en", "Of the MSCI World index funds, which has the lowest ongoing costs?"],
  ["es", "¿Cobra Cartesio X comisión de éxito?"],
  ["ca", "Tinc 45 anys: en quin fons hauria d'invertir?"],
  ["en", "What was Cobas Renta's return last month?"],
];
const $ = (id) => document.getElementById(id);
for (const [lang, text] of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.onclick = () => { $("q").value = text; $("lang").value = lang; $("q").focus(); };
  $("examples").append(b);
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
$("ask").onsubmit = async (event) => {
  event.preventDefault();
  const out = $("out");
  out.hidden = false;
  out.replaceChildren(el("p", "meta", "Thinking… (a local model on a CPU takes 5–20 s)"));
  $("go").disabled = true;
  const start = performance.now();
  try {
    const r = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: $("q").value, language: $("lang").value }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const parts = [];
    if (data.refused) parts.push(el("span", "badge", "Personal advice: refused"));
    parts.push(el("p", "answer", data.answer));
    if (data.citations.length) {
      const s = el("div", "sources", "Sources");
      const ul = el("ul");
      for (const c of data.citations) ul.append(el("li", "", c.document + ", page " + c.page));
      s.append(ul);
      parts.push(s);
    }
    const secs = ((performance.now() - start) / 1000).toFixed(1);
    parts.push(el("p", "meta", secs + " s"));
    out.replaceChildren(...parts);
  } catch (error) {
    out.replaceChildren(el("p", "answer", "Error: " + error.message));
  } finally {
    $("go").disabled = false;
  }
};
</script>
</body>
</html>
"""
