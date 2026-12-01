# The shared design (ui_tokens.css) built into a result page (2026-11-29), so every page reads as one product and still works when the
# saved file is opened on its own. The page's own styles come after the tokens and refer to them. "?dev" on the page (or on the
# service page that shows it in a frame) adds class "dev" to <html>, which reveals the parts marked dev-only (netlists, Verilog).
import io, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = ("<script>try{if(window.parent!==window)document.documentElement.classList.add('framed');if(/[?&]dev\\b/.test(location.search)||(window.parent!==window&&/[?&]dev\\b/.test(window.parent.location.search)))"
       "document.documentElement.classList.add('dev')}catch(e){}</script>")
# characters that must not appear as themselves inside a <script>: written as JSON escapes (code point -> escape)
SCRIPT_SAFE = {ord('<'): '\\u003c', ord('>'): '\\u003e', ord('&'): '\\u0026', 0x2028: '\\u2028', 0x2029: '\\u2029'}


def inline(tpl, dark=True):
    """dark=False for a page whose own styles are light only (the graph page): the dark values are left out"""
    import re
    css = io.open(os.path.join(HERE, 'ui_tokens.css'), encoding='utf-8').read()
    if not dark:
        css = re.sub(r'@media \(prefers-color-scheme:dark\)\{:root\{.*?\}\}', '', css, flags=re.S).replace('color-scheme:light dark', 'color-scheme:light')
    mt = io.open(os.path.join(HERE, 'mathtext.js'), encoding='utf-8').read()     # math set the same way on every page (2026-12-01)
    return tpl.replace('<style>', '<style>' + css + '</style>' + DEV + '<script>' + mt + '</script><style>', 1)


def data(obj):
    """obj as JSON for a page's <script> (the __DATA__ of a template). The text in it comes from what a model read in an uploaded
    PDF, so the characters of SCRIPT_SAFE are written as JSON escapes: a string holding the closing script tag cannot end the
    script and run as markup (2026-12-01, before the service went behind a public address). The page reads the same values."""
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':')).translate(SCRIPT_SAFE)
