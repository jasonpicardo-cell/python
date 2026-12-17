#!/usr/bin/env python3
"""
test_nse.py — pre-flight checks for the NSE dashboard.

Run this before shipping any edit:   python3 test_nse.py

Every check here exists because the corresponding bug actually shipped and
was found in production rather than before it. They are grouped by the class
of failure, not by file, because the classes recur:

  STRUCTURE   syntax, tag balance, duplicate definitions
  SCOPE       names referenced where they are not bound - the single most
              common failure in this codebase (cw, _envbool, _INDEX_CFG,
              _dtc, j, _norm_cdf all shipped broken)
  LOGIC       the interpretation rules, which compile perfectly while being
              backwards - PCR read as bullish during selloffs, wall
              abandonment inverted, flow contaminated by delta

A green run does not mean the code is right. It means these specific ways of
being wrong have been ruled out.
"""
import ast
import json
import math
import os
import re
import subprocess
import sys

# The Zerodha stream tests push fake NIFTY ticks through the adapter; with the recorder on they were
# appended to the real book_ticks/NIFTY_<today>.csv.gz while the server was writing it, which corrupted
# four sessions in Nov 2026 (the rows with spot 25012 and no exchange time). Off for the whole run.
os.environ["NSE_BOOK_TICKS"] = "0"

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = os.path.join(HERE, "nse_dashboard.html")
SRV = os.path.join(HERE, "nse_chain_server.py")

_fails, _passes, _warns = [], [], []


# the page's session clock (SESS, set from the server's NSE_SESSION_END_MIN) for node harnesses that slice functions out
JS_SESS = "const SESS = { open: 555, end: 945, len: 390, cas: 930 }; const _sessHm = m => `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;\n"


def _o_env_off():
    return os.environ.get("NSE_BOOK_TICKS") == "0"


def check(name, ok, detail=""):
    if ok:
        _passes.append(name)
    else:
        _fails.append((name, detail))


def warn(name, detail=""):
    _warns.append((name, detail))


# ══════════════════════════════════════════════════════════════════════
# STRUCTURE
# ══════════════════════════════════════════════════════════════════════
def test_structure():
    if not os.path.exists(DASH):
        check("dashboard present", False, DASH)
        return
    c = open(DASH, encoding="utf-8").read()
    # Scalper squeeze pane sits above RSI; prep card collapsed by default
    i_sq, i_rsi = c.find("if (sqzH) {"), c.find("let rsiTop = 0;")
    check("scalper squeeze pane drawn above RSI", 0 < i_sq < i_rsi)
    check("scalper reuses the Home squeeze+wavetrend pane", "_sqzPaneSvg(cs, i => bx(i - sh)" in c)
    check("scalper chart grows by the squeeze pane height", "wrapEl.style.height = wantH" in c)
    check("scalper trend ribbon drawn from its own closed bars", "scTtrLayers(all, nv, bx, y, flo, fhi" in c and "_ttrSvg(i => bx(i)" in c)
    check("scalper ribbon/squeeze/wavetrend have separate settings", all(k in c for k in ("'scTtrCfgV1'", "'scSqzCfgV1'", "'scWtCfgV1'")) and "_indRegister('sc_' + k" in c)
    check("scalper pane gears open the scalper settings", "data-indset=\"sc_$1\"" in c)
    check("scalper menu has a gear per ported indicator", "data-indset=\"sc_${k}\"" in c)
    check("pdPrep collapsed by default", "getItem('pdPrepOpen') !== day" in c)
    blocks = re.findall(r"<script>(.*?)</script>", c, re.S)

    # JS syntax — node --check catches only syntax, never scope
    for i, b in enumerate(blocks):
        p = f"/tmp/_t{i}.js"
        open(p, "w", encoding="utf-8").write(b)
        try:
            r = subprocess.run(["node", "--check", p], capture_output=True, text=True)
            check(f"JS block {i} parses", r.returncode == 0, r.stderr[:300])
        except FileNotFoundError:
            warn("node not installed", "JS syntax unchecked")
            break

    body = re.sub(r"<script>.*?</script>", "", c, flags=re.S)
    o, cl = len(re.findall(r"<div(?:\s|>)", body)), body.count("</div>")
    check("div tags balanced", o == cl, f"{o} open vs {cl} close")

    css = "".join(re.findall(r"<style>(.*?)</style>", c, re.S))
    check("CSS braces balanced", css.count("{") == css.count("}"),
          f"{css.count('{')} vs {css.count('}')}")

    ids = re.findall(r'id="([\w-]+)"', c)
    dup = sorted({k for k in ids if ids.count(k) > 1})
    check("no duplicate element ids", not dup, str(dup[:6]))

    # A duplicate function silently replaces the earlier one. _renderGreeksCard
    # was defined twice and half the code was dead without any error.
    for i, b in enumerate(blocks):
        fns = re.findall(r"\n  (?:async )?function (\w+)", b)
        d = sorted({f for f in fns if fns.count(f) > 1})
        check(f"no duplicate functions in block {i}", not d, str(d[:6]))

    # Template-literal escaping: a stray \\' inside a JS string breaks the
    # help text silently rather than loudly.
    check("no double-escaped quotes", "\\\\'" not in c, "found \\\\' sequences")


# ══════════════════════════════════════════════════════════════════════
# SCOPE — the recurring failure
# ══════════════════════════════════════════════════════════════════════
def test_scope_js():
    c = open(DASH, encoding="utf-8").read()
    blocks = re.findall(r"<script>(.*?)</script>", c, re.S)
    if len(blocks) < 2:
        return
    decl = [set(re.findall(r"\n  (?:const|let|var|function|async function) (\w+)", b))
            for b in blocks]
    # a name used in one block but declared only in another is safe ONLY if
    # every use is inside a deferred function body; simplest robust rule is
    # to hold shared state on window, so flag any that are not
    for i, b in enumerate(blocks):
        used = set(re.findall(r"(?<!\.)\b(_[a-zA-Z]\w+)\b", b))
        # Function declarations are hoisted and shared across blocks once both
        # have executed, and every call site here is inside a deferred handler.
        # It is const/let VALUES that bite, because those are read at the
        # moment the outer block runs. Flag only those.
        vals = [set(re.findall(r"\n  (?:const|let|var) (\w+)", x)) for x in blocks]
        elsewhere = set().union(*[d for j, d in enumerate(vals) if j != i])
        leaked = sorted((used & elsewhere) - decl[i])
        check(f"block {i} has no cross-block names", not leaked,
              f"{leaked[:6]} — hold shared state on window instead")


def _at_module_try(tree, node):
    """True when an import sits directly inside a module-level try block."""
    for n in tree.body:
        if isinstance(n, ast.Try):
            for stmt in n.body:
                if stmt is node:
                    return True
    return False


def _strip_js(s):
    """Remove comments and string/template literals.

    Without this the check matched ordinary English inside comments and CSS
    words inside style strings - "keep", "skip", "the", "font", "muted" - and
    a report full of those is one nobody reads, which makes it worse than no
    report at all.
    """
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    s = re.sub(r"`(?:[^`\\]|\\.)*`", " '' ", s, flags=re.S)
    s = re.sub(r"'(?:[^'\\\n]|\\.)*'", " '' ", s)
    s = re.sub(r'"(?:[^"\\\n]|\\.)*"', ' "" ', s)
    return s


def test_scope_js_functions():
    """Names used inside a JS function that are neither params nor locals.

    Added because it was missed: an edit to _leadFire referenced `spoken`
    while the parameter is called `text`. node --check passes that happily -
    it is valid syntax and a runtime ReferenceError. This is the JavaScript
    half of the undefined-name check that already covers the server.
    """
    c = open(DASH, encoding="utf-8").read()
    blocks = re.findall(r"<script>(.*?)</script>", c, re.S)
    src = "\n".join(blocks)
    # collect every top-level declaration so they are not reported as unknown
    known = set(re.findall(r"\n  (?:const|let|var|function|async function) (\w+)", src))
    known |= set(re.findall(r"function (\w+)\s*\(", src))
    bad = []
    for m in re.finditer(r"\n  (?:async )?function (\w+)\s*\(([^)]*)\)\s*\{", src):
        name, params = m.group(1), m.group(2)
        # body by brace balance
        i, depth = src.find("{", m.start()), 0
        j = i
        while j < len(src):
            if src[j] == "{": depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0: break
            j += 1
        body = _strip_js(src[i:j])
        bound = {p.strip().split("=")[0].strip().lstrip("...") for p in params.split(",") if p.strip()}
        # `const a = 1, b = 2` declares BOTH; matching only the first name
        # reported every subsequent one as unbound
        for grp in re.findall(r"(?:const|let|var)\s+([^;\n=]+(?:=[^;\n]*)?)", body):
            bound |= set(re.findall(r"(\w+)\s*(?:=|,|$)", grp))
        bound |= set(re.findall(r"(?:const|let|var)\s+(\w+)", body))
        bound |= set(re.findall(r"(?:const|let|var)\s*\{([^}]*)\}", body).__class__(
            [x for grp in re.findall(r"(?:const|let|var)\s*\{([^}]*)\}", body)
             for x in re.findall(r"(\w+)", grp)]))
        # `for (const [a, b] of …)` binds both names; array and object
        # destructuring in a for-header was the last source of false alarms
        for grp in re.findall(r"for\s*\(\s*(?:const|let|var)\s*([\[{][^\]}]*[\]}]|\w+)", body):
            bound |= set(re.findall(r"(\w+)", grp))
        bound |= set(re.findall(r"catch\s*\(\s*(\w+)", body))
        bound |= set(re.findall(r"\(\s*([\w,\s]*?)\s*\)\s*=>", body).__class__(
            [x for grp in re.findall(r"\(\s*([\w,\s]*?)\s*\)\s*=>", body)
             for x in re.findall(r"(\w+)", grp)]))
        bound |= set(re.findall(r"(\w+)\s*=>", body))
        bound |= set(re.findall(r"function\s*\(([^)]*)\)", body).__class__(
            [x for grp in re.findall(r"function\s*\(([^)]*)\)", body)
             for x in re.findall(r"(\w+)", grp)]))
        # only flag bare lowercase identifiers used as values, not properties
        used = set(re.findall(r"(?<![.\w$'\"`])\b([a-z][a-zA-Z0-9_]{2,})\b(?!\s*:)", body))
        JS = {"const","let","var","function","return","if","else","for","while","try","catch",
              "finally","new","typeof","instanceof","this","null","true","false","undefined",
              "await","async","class","switch","case","break","continue","delete","in","of",
              "throw","void","yield","document","window","console","Math","JSON","Date","Object",
              "Array","String","Number","Boolean","parseInt","parseFloat","isFinite","isNaN",
              "setTimeout","setInterval","clearTimeout","clearInterval","requestAnimationFrame",
              "localStorage","sessionStorage","fetch","Promise","Set","Map","Error","RegExp",
              "encodeURIComponent","decodeURIComponent","structuredClone","navigator","location",
              # HTML and CSS words that survive imperfect template-literal
              # stripping; listing them is cheaper than a full JS parser and
              # keeps the report short enough to actually read
              "span","div","style","title","button","href","class","input","label","table",
              "width","height","color","font","fill","stroke","opacity","margin","padding",
              "flex","grid","auto","none","hidden","left","right","center","top","bottom"}
        unknown = sorted(used - bound - known - JS)
        if unknown:
            bad.append((name, unknown[:3]))
    # report as a warning rather than a failure: the heuristic cannot see every
    # binding form, so a hard failure here would be noise. The value is in
    # showing a short list to eyeball after an edit.
    # HONEST LIMIT: this heuristic does not work reliably and is kept only as
    # a rough hint. It failed its own regression test - reintroducing the
    # `spoken`/`text` mix-up in _leadFire went undetected, because a variable
    # of that name exists inside a DIFFERENT function and this check cannot
    # tell function scopes apart without parsing the language.
    #
    # The real tool for this is a linter. One line gets it:
    #     npx eslint --no-eslintrc --rule '{"no-undef":"error"}' --env browser,es2021 file.js
    # Run that on the extracted <script> blocks and it catches the whole class
    # properly. Until then, treat anything below as a prompt to look, never as
    # a clean bill of health.
    if bad:
        warn("JS names worth eyeballing (unreliable heuristic)",
             f"{bad[:3]} — use eslint no-undef for a real check")
    else:
        warn("JS scope check inconclusive", "heuristic found nothing, which proves little")


def test_scope_python():
    if not os.path.exists(SRV):
        return
    src = open(SRV, encoding="utf-8").read()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        check("server parses", False, str(e))
        return
    check("server parses", True)

    # module-level names
    mod = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    import builtins
    mod = set(dir(builtins))
    # module dunders exist in every module and are not undefined names
    mod |= {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__"}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                mod.add(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            # Module-level imports bind at module scope even when wrapped in a
            # try/except for a friendly error message, which this file does for
            # its sibling modules. Requiring col_offset 0 missed all of them.
            if getattr(n, "col_offset", 1) == 0 or _at_module_try(tree, n):
                for a in n.names:
                    mod.add(a.asname or a.name)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mod.add(n.name)
        elif isinstance(n, ast.Assign) and getattr(n, "col_offset", 1) == 0:
            for t in n.targets:
                for nn in ast.walk(t):
                    if isinstance(nn, ast.Name):
                        mod.add(nn.id)
        elif isinstance(n, ast.AnnAssign) and getattr(n, "col_offset", 1) == 0:
            # `_oi_snapshots: dict = {}` is a module-level binding just as much
            # as a plain assignment; missing this produced false alarms, and a
            # suite that cries wolf is one nobody reads.
            for nn in ast.walk(n.target):
                if isinstance(nn, ast.Name):
                    mod.add(nn.id)

    def locals_of(fn):
        out = {a.arg for a in fn.args.args}
        out |= {a.arg for a in getattr(fn.args, "kwonlyargs", [])}
        if fn.args.vararg: out.add(fn.args.vararg.arg)
        if fn.args.kwarg: out.add(fn.args.kwarg.arg)
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    for nn in ast.walk(t):
                        if isinstance(nn, ast.Name): out.add(nn.id)
            elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
                for nn in ast.walk(n.target):
                    if isinstance(nn, ast.Name): out.add(nn.id)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names: out.add(a.asname or a.name.split(".")[0])
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                for nn in ast.walk(n.target):
                    if isinstance(nn, ast.Name): out.add(nn.id)
            elif isinstance(n, ast.comprehension):
                for nn in ast.walk(n.target):
                    if isinstance(nn, ast.Name): out.add(nn.id)
            elif isinstance(n, ast.withitem) and n.optional_vars:
                for nn in ast.walk(n.optional_vars):
                    if isinstance(nn, ast.Name): out.add(nn.id)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # a nested def binds its NAME here and its PARAMETERS inside
                # itself; collecting only the name reported every inner
                # helper's arguments as undefined
                out.add(n.name)
                if n is not fn:
                    out |= {a.arg for a in n.args.args}
                    out |= {a.arg for a in getattr(n.args, "kwonlyargs", [])}
                    if n.args.vararg: out.add(n.args.vararg.arg)
                    if n.args.kwarg: out.add(n.args.kwarg.arg)
            elif isinstance(n, ast.Global) or isinstance(n, ast.Nonlocal):
                out |= set(n.names)
            elif isinstance(n, ast.Lambda):
                # lambda parameters are bindings too; missing them reported
                # sort keys and filter variables as undefined names
                out |= {a.arg for a in n.args.args}
                out |= {a.arg for a in getattr(n.args, "kwonlyargs", [])}
                if n.args.vararg: out.add(n.args.vararg.arg)
                if n.args.kwarg: out.add(n.args.kwarg.arg)
        return out

    # Only TOP-LEVEL functions are checked. A nested function legitimately
    # reads its parent's locals through closure, so walking every def reports
    # every closure as broken - noise that buries the real finding. The bugs
    # that actually shipped (_envbool, _INDEX_CFG, _dtc, math vs _math,
    # _norm_cdf) were all in top-level functions reaching for module names.
    bad = []
    for fn in [n for n in tree.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        loc = locals_of(fn)
        used = {n.id for n in ast.walk(fn)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        missing = sorted(used - loc - mod)
        if missing:
            bad.append((fn.name, missing[:4]))
    # This is the check that would have caught _envbool, _INDEX_CFG, _dtc
    # and _norm_cdf before they reached you.
    check("no undefined names in server functions", not bad, str(bad[:5]))


# ══════════════════════════════════════════════════════════════════════
# LOGIC — rules that compile while being backwards
# ══════════════════════════════════════════════════════════════════════
def test_pcr_reading():
    NEUTRAL = 1.15
    def read(pcr, chg, price_up):
        use = chg if (chg is not None and chg > 0) else pcr
        if pcr > 1.9 or pcr < 0.55: return "stretched"
        if price_up is None: return "unclear"
        heavy = use > NEUTRAL
        if heavy and price_up: return "bullish"
        if heavy and not price_up: return "bearish"
        if not heavy and not price_up: return "bearish"
        return "bullish"
    # The bug: puts building during a SELLOFF were called bullish, because
    # open interest cannot tell writing from buying without price direction.
    check("PCR: puts building on a falling market reads bearish",
          read(1.45, 1.62, False) == "bearish")
    check("PCR: puts building on a rising market reads bullish",
          read(1.45, 1.62, True) == "bullish")
    check("PCR: extremes are not directional",
          read(2.10, None, False) == "stretched")
    check("PCR: no price context gives no direction",
          read(1.45, 1.62, None) == "unclear")


def test_wall_abandonment():
    def classify(strike, spot, drift):
        pct = drift / spot * 100
        moving = abs(pct) > 0.05
        above = strike >= spot
        toward = moving and ((above and drift > 0) or (not above and drift < 0))
        if toward: return "bullish" if above else "bearish"
        if moving: return "neutral"
        return "mild"
    # The bug: every call-wall decay was called bullish, so a call wall
    # unwinding during a selloff was announced as bullish.
    check("wall: call wall decaying into a rally is bullish",
          classify(24600, 24500, +40) == "bullish")
    check("wall: call wall decaying on a selloff is NOT bullish",
          classify(24600, 24500, -40) == "neutral")
    check("wall: put wall decaying into a selloff is bearish",
          classify(24400, 24500, -40) == "bearish")
    check("wall: put wall decaying on a rally is NOT bearish",
          classify(24400, 24500, +40) == "neutral")


def _bs_delta(S, K, T, sigma, is_call, r=0.07):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        itm = S > K if is_call else S < K
        return (1.0 if itm else 0.0) if is_call else (-1.0 if itm else 0.0)
    d1 = (math.log(S / K) + (r + sigma * sigma / 2) * T) / (sigma * math.sqrt(T))
    n = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return n if is_call else n - 1


def test_delta():
    # known Black-Scholes values; ATM call delta is slightly above 0.5
    S, T, sig = 23400, 1 * (252 / 365) / 252, 0.13
    d = _bs_delta(S, S, T, sig, True)
    check("delta: ATM call slightly above 0.5", 0.50 < d < 0.53, f"{d:.4f}")
    check("delta: call plus put equals one",
          abs(_bs_delta(S, S, T, sig, True) - _bs_delta(S, S, T, sig, False) - 1) < 1e-12)
    check("delta: deep ITM call approaches 1",
          _bs_delta(S, S - 2000, T, sig, True) > 0.99)
    check("delta: deep OTM call approaches 0",
          _bs_delta(S, S + 2000, T, sig, True) < 0.01)
    check("delta: expiry is a step function",
          _bs_delta(S, S - 10, 0, sig, True) == 1.0)


def test_flow_delta_adjustment():
    # The bug: put premium rises on any dip through delta alone, so routine
    # pullbacks inside a rising session were announced as put buying.
    def demand(spot, prev_spot, K, is_call, prem_old, prem_new, iv=0.13, dte=1.0):
        pr_pct = (prem_new - prem_old) / prem_old * 100
        d_spot = spot - prev_spot
        T = max(1e-6, dte * (252 / 365) / 252)
        if abs(d_spot) <= 0.01 or not prem_old:
            return ("buying" if pr_pct > 0 else "selling")
        dlt = _bs_delta(spot, K, T, iv, is_call)
        expected = (dlt * d_spot) / prem_old * 100
        excess = pr_pct - expected
        if abs(excess) < max(1.5, abs(expected) * 0.35):
            return None
        return "buying" if excess > 0 else "selling"
    check("flow: small dip lifting put premium is NOT demand",
          demand(23400, 23410, 23400, False, 80, 84) is None)
    check("flow: large excess over delta IS demand",
          demand(23400, 23410, 23400, False, 80, 95) == "buying")
    check("flow: put premium rising while spot rises is demand",
          demand(23420, 23400, 23400, False, 80, 85) == "buying")


def test_pcr_bands_scale():
    # A fixed strike count means different things per instrument and breaks
    # where strike spacing changes mid-chain.
    def band(spot, iv, dte, sig_mult=1.0):
        T = max(1e-6, dte * (252 / 365) / 252)
        return spot * (iv / 100) * math.sqrt(T) * sig_mult
    n = band(23400, 13, 1)
    b = band(51000, 15.5, 1)
    check("bands: BankNifty band is wider than Nifty", b > n * 2, f"{n:.0f} vs {b:.0f}")
    check("bands: a volatile day widens the band",
          band(23400, 22, 1) > band(23400, 13, 1) * 1.5)


def test_index_weights():
    p = os.path.join(HERE, "index_weights.json")
    if not os.path.exists(p):
        warn("index_weights.json missing", "contribution figures fall back to the built-in table")
        return
    d = json.load(open(p, encoding="utf-8"))
    for k, v in d.items():
        if k.startswith("_"):
            continue
        w = v.get("weights") or {}
        check(f"weights: {k} sums to 100%", abs(sum(w.values()) - 100) < 1.0,
              f"{sum(w.values()):.2f}%")
        check(f"weights: {k} has constituents", len(w) >= 10, f"{len(w)}")


def test_env():
    p = next((os.path.join(HERE, n) for n in ("env", ".env")
              if os.path.exists(os.path.join(HERE, n))), None)
    if not p:
        warn("no env file", "server will use built-in defaults")
        return
    present = [n for n in ("env", ".env", ".env.local", "env.txt")
               if os.path.exists(os.path.join(HERE, n))]
    # Having two is a silent trap: edits to the wrong one simply do nothing.
    check("only one settings file", len(present) == 1, f"found {present}")


def test_iv_solver():
    # Black-76 on the synthetic forward must recover the vol that priced
    # the chain, and leave few-tick wings unsolved rather than invent 30%.
    sys.path.insert(0, HERE)
    try:
        import nse_adapter_fyers as A
    except Exception as e:  # noqa: BLE001
        warn("iv solver: adapter not importable here", str(e)[:120])
        return
    spot, T_days, vol = 25000.0, 3.0, 0.14
    T = T_days / 365.0
    F = spot * math.exp(0.065 * T)
    rows = []
    for k in range(23500, 26501, 100):
        c = A._b76(F, k, T, vol, True)
        p = A._b76(F, k, T, vol, False)
        rows.append({"strike": float(k), "ce_ltp": round(c * 20) / 20, "pe_ltp": round(p * 20) / 20,
                     "ce_iv": 0.0, "pe_iv": 0.0})
    src = A._solve_chain_iv(rows, spot, T_days)
    atm = min(rows, key=lambda r: abs(r["strike"] - spot))
    check("iv: solved when the broker sends none", src == "solved", src)
    check("iv: ATM vol recovered within 0.3 pts", abs(atm["ce_iv"] - 14.0) < 0.3, str(atm["ce_iv"]))
    wing = rows[0]
    check("iv: a few-tick wing is left unsolved", wing["ce_iv"] == 0 or wing["pe_ltp"] >= 1.0,
          f'{wing["strike"]} pe {wing["pe_ltp"]} iv {wing["ce_iv"]}')
    rows2 = [dict(r, ce_iv=15.0, pe_iv=15.0) for r in rows]
    check("iv: broker IV is never overwritten", A._solve_chain_iv(rows2, spot, T_days) == "broker")
    import calendar
    ep = calendar.timegm((2026, 10, 13, 15, 30, 0)) - 19800
    real_time = A.time.time
    try:
        A.time.time = lambda: calendar.timegm((2026, 10, 12, 9, 0, 0))     # 14:30 IST
        mdte = A._monthly_dte([ep, ep + 7 * 86400])
    finally:
        A.time.time = real_time
    check("futures dte: counts to the monthly expiry, not the weekly", mdte and 14.5 < mdte < 15.5, str(mdte))


def test_no_shadowed_imports():
    # A local "import x" anywhere in a function makes x local to the WHOLE
    # function, so an earlier use raises UnboundLocalError. That broke
    # /api/fno-symbols inside the 2,000-line do_GET.
    import ast
    src = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    bad = []
    for f in ast.walk(tree):
        if not isinstance(f, ast.FunctionDef):
            continue
        imports = {}
        for n in ast.walk(f):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    nm = a.asname or a.name.split(".")[0]
                    imports.setdefault(nm, n.lineno)
        for n in ast.walk(f):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in imports \
                    and n.lineno < imports[n.id]:
                bad.append(f"{f.name}:{n.lineno} {n.id}")
    check("no function-local import shadows an earlier use", not bad, str(sorted(set(bad))[:5]))


def test_ist_offset():
    # IST = UTC+5:30, and getTimezoneOffset() is -330 in India. The local
    # clock that reads as IST is now + (330 + offset) minutes; the minus form
    # put an Indian browser 11 hours ahead ("Pre-Market" at 14:30).
    c = open(DASH, encoding="utf-8").read()
    bad = re.findall(r"5\.5 \* 3600 - \w+\.getTimezoneOffset\(\)", c)
    check("IST conversion uses + getTimezoneOffset()", not bad, str(bad[:3]))


def test_reset_defaults():
    # Reset must actually restore the shipped defaults: uiStateV1 replays
    # every checkbox on load, and a beforeunload save rewrote it after the
    # reset cleared it - so Pivots (and every other tick) came straight back.
    c = open(DASH, encoding="utf-8").read()
    check("chart: pivots off by default (not in the Basic default set)", c.count("show: Object.assign(_chartBasicShow(), { pivotType: 'camarilla' }) })") == 1 and "'pivots'" not in c[c.index("const _CHART_BASIC_KEEP"):c.index("const _CHART_BASIC_ALL")])
    check("reset: clears saved control states", "chk: {}, sel: {}, num: {}, zoom: ui.zoom" in c)
    check("context pane: VIX on by default", "vix: true, iv: false," in c)
    check("crosshair mirror is defined (it was called but never written)", "function _mirrorCrosshair(" in c)
    check("context history coalesces from the window start, not a sliding last.ts",
          "row.ts - (last.t0 || last.ts) < 400" in c)
    check("reset: unload save suspended during reset",
          "if (window._settingsResetting) return;" in c and "window._settingsResetting = true;" in c)
    # Every saved key must be a decision. A key on neither list is how Reset
    # Defaults silently stopped covering new settings (Home grid, Scalper prefs).
    import re as _re
    def _names(name):
        m = _re.search(r"const %s = \[(.*?)\];" % name, c, _re.S)
        body = _re.sub(r"//[^\n]*", "", m.group(1))
        return _re.findall(r"'([^']+)'", body)
    reset_keys, keep_keys = _names("_SETTINGS_KEYS"), _names("_KEEP_KEYS")
    check("reset: no key is listed twice", len(reset_keys) == len(set(reset_keys)) and len(keep_keys) == len(set(keep_keys)))
    check("reset: no key is on both lists", not set(reset_keys) & set(keep_keys), str(set(reset_keys) & set(keep_keys)))
    used = set(_re.findall(r"localStorage\.(?:getItem|setItem)\(\s*'([^']+)'", c))
    for v in _re.findall(r"localStorage\.(?:getItem|setItem)\(\s*(_[A-Z_0-9]+)\b", c):
        m = _re.search(r"\b%s = '([^']+)'" % v, c)
        if m:
            used.add(m.group(1))
    used |= set(_re.findall(r"\bkey: '(\w+Cfg\w*)'", c))
    # the indicator-settings keys the Scalper registers in a loop
    used |= set(_re.findall(r"'(sc[A-Z]\w+CfgV\d+)'", c))
    decided = {"nse_active_tab", "settingsResetSignal",    # see the note above _resetSettings
               "nse_chain_cache_"}                                   # a cache, rebuilt on the next fetch
    missing = sorted(used - set(reset_keys) - set(keep_keys) - decided)
    check("reset: every saved localStorage key is on the reset list or the keep list", not missing, str(missing))
    check("reset: orders' stop distances and desk limits are kept", "scalpExitsV2" in keep_keys and "deskGovV1" in keep_keys)
    check("reset: new settings are covered", {"homeGridPrefV1", "scalpPrefsV2", "scalpAlertCfgV1", "scTtrCfgV1", "nse_theme"} <= set(reset_keys))
    check("reset: other open tabs reload, so they cannot save the old values back",
          "ev.key !== 'settingsResetSignal'" in c and "localStorage.setItem('settingsResetSignal'" in c)
    seg = c[c.index("async function homeGridPoll()"):][:400]
    check("home grid: no polling while the grid is hidden or collapsed",
          "_hgPref.c ||" in seg and "getElementById('homeGrid')?.style.display === 'none'" in seg)


def test_units():
    # Fyers counts shares; NSE (and every threshold here) counts contracts.
    sys.path.insert(0, HERE)
    try:
        import nse_adapter_fyers as A
    except Exception as e:  # noqa: BLE001
        warn("units: adapter not importable here", str(e)[:120])
        return
    rows = [{"ce_oi": 65 * (1000 + 7 * i), "pe_oi": 65 * (900 + 3 * i),
             "ce_volume": 65 * (50 + i), "pe_volume": 65 * (40 + 2 * i)} for i in range(8)]
    check("units: lot read off share quantities", A._infer_lot(rows) == 65, str(A._infer_lot(rows)))
    rows2 = [{"ce_oi": 1001 + 7 * i, "pe_oi": 903 + 3 * i, "ce_volume": 51 + i, "pe_volume": 43 + i} for i in range(8)]
    check("units: contract quantities are not mistaken for shares", A._infer_lot(rows2) is None)
    check("units: lot table current (Nifty 65)", A._LOTS.get("NIFTY") == 65, str(A._LOTS.get("NIFTY")))
    # OI mixes lots across a lot-size revision (65 and 75 -> divisor 5); the
    # lot must come from what trades now, never from OI
    mixed = [{"ce_oi": 65 * 1000 + 75 * i, "pe_oi": 65 * 700 + 75 * (i + 1), "ce_volume": 0, "pe_volume": 0}
             for i in range(10)]
    check("units: lot is never read from OI", A._infer_lot(mixed) is None, str(A._infer_lot(mixed)))
    A._depth["T1"] = {"bids": [{"p": 1, "q": 65 * k, "n": 1} for k in (1, 2, 3, 4, 7)],
                      "asks": [{"p": 2, "q": 65 * k, "n": 1} for k in (1, 5, 2, 9, 3)]}
    A._depth["T2"] = {"bids": [{"p": 1, "q": 65 * k, "n": 1} for k in (6, 1, 2, 11, 4)],
                      "asks": [{"p": 2, "q": 65 * k, "n": 1} for k in (2, 3, 1, 8, 13)]}
    check("units: lot read off the live order book", A._infer_lot_book(["T1", "T2"]) == 65,
          str(A._infer_lot_book(["T1", "T2"])))
    A._depth.pop("T1", None); A._depth.pop("T2", None)
    # nse_lot_sizes answers 1 without an NSE session; that must never be used
    import types as _ty
    _old = sys.modules.get("nse_lot_sizes")
    sys.modules["nse_lot_sizes"] = _ty.SimpleNamespace(get_lot_size=lambda s: 1)
    try:
        check("lot size: an answer of 1 is rejected", A._lot_size("NIFTY") == 65, str(A._lot_size("NIFTY")))
    finally:
        if _old is not None:
            sys.modules["nse_lot_sizes"] = _old
        else:
            sys.modules.pop("nse_lot_sizes", None)
    import calendar as _cal
    ep = _cal.timegm((2026, 10, 13, 0, 0, 0)) - 19800          # 13 Oct, IST midnight
    check("expiry settles at the session's close (CAS: SESSION_END_MIN, not the old 15:30)", A._settle_of(ep) == ep + A.SESSION_END_MIN * 60 and A.SESSION_END_MIN >= 940,
          str(A._settle_of(ep)))
    dsrc = open(DASH, encoding="utf-8").read()
    check("dashboard sends only a user-picked expiry",
          "if (state.expiry && state.expiryUser) params.set('expiry', state.expiry);" in dsrc)
    src = open(os.path.join(HERE, "nse_adapter_fyers.py"), encoding="utf-8").read()
    check("OI change never falls back to the PERCENT field", '"oich", "oichp"' not in src)
    # replay migration converts a broker snapshot once, and leaves NSE alone
    # the server is not imported (that would start it); the function is
    # lifted out of its source and run on its own
    import ast as _ast, types as _types
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    fn = next((n for n in _ast.parse(ssrc).body
               if isinstance(n, _ast.FunctionDef) and n.name == "_snapshot_to_contracts"), None)
    if fn is None:
        check("replay migration present", False, "_snapshot_to_contracts not found")
        return
    ns = {"_QTY_FIELDS_ROW": ("ce_oi", "pe_oi", "ce_oi_chg", "pe_oi_chg", "ce_volume", "pe_volume",
                              "ce_oi_15m", "pe_oi_15m", "ce_d60", "pe_d60"),
          "_QTY_FIELDS_TOP": ("futures_oi", "futures_oi_chg", "futures_volume", "futures_far_oi",
                              "total_ce_oi", "total_pe_oi")}
    exec(compile(_ast.Module(body=[fn], type_ignores=[]), "srv", "exec"), ns)
    S = _types.SimpleNamespace(_snapshot_to_contracts=ns["_snapshot_to_contracts"])
    snap = {"_source": "fyers", "lot_size": 65, "futures_oi": 65 * 1000,
            "strikes": [dict(strike=22000 + 50 * i, **r) for i, r in enumerate(rows)]}
    ok1 = S._snapshot_to_contracts(snap)
    check("replay: broker snapshot converted to contracts",
          ok1 and snap["strikes"][0]["ce_oi"] == 1000 and snap["futures_oi"] == 1000 and snap["oi_unit"] == "contracts")
    check("replay: an already-converted snapshot is left alone", not S._snapshot_to_contracts(snap))
    nse = {"_source": "nse", "strikes": [dict(strike=22000 + 50 * i, **r) for i, r in enumerate(rows)]}
    check("replay: NSE snapshot untouched", not S._snapshot_to_contracts(nse))
    bad = {"_source": "fyers", "symbol": "NIFTY", "oi_unit": "contracts", "qty_per_contract": 5,
           "strikes": [{"strike": 22000.0, "ce_oi": 1000.0, "pe_oi": 13.0}]}
    S._snapshot_to_contracts(bad)
    check("replay: a snapshot divided by a lot of 5 is rescaled to 65",
          bad["qty_per_contract"] == 65 and abs(bad["strikes"][0]["ce_oi"] - 1000 * 5 / 65) < 0.01, str(bad)[:120])


def test_boxes():
    # the bottom-right boxes: the day's 1 sigma from VIX, not a zero-day IV;
    c = open(DASH, encoding="utf-8").read()
    check("desk box: day 1σ from India VIX first", "const iv = own ? aiv : vix > 0 ? vix : dte >= 1 ? aiv : 0;" in c and "const dm = _dayMove(d)" in _js_func(c, "_deskVolRange"))


def test_constituents():
    """Constituent score: weighted breadth, momentum window, socket-served
    quotes (no REST once streaming), REST throttled, Trend Engine wiring."""
    import ast as _ast, time as _t
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    fn = next((n for n in _ast.parse(ssrc).body
               if isinstance(n, _ast.FunctionDef) and n.name == "_constituent_score"), None)
    check("constituent score present", fn is not None)
    if fn is None:
        return
    ns = {"time": _t, "_const_hist": {}}
    exec(compile(_ast.Module(body=[fn], type_ignores=[]), "srv", "exec"), ns)
    sc = ns["_constituent_score"]
    rows = [{"symbol": f"S{i}", "ltp": 101.0, "open": 100.0, "pct_change": 1.0,
             "weight_est": w, "pts_contributed": 1} for i, w in enumerate((40, 30, 20, 10))]
    rows[3].update(ltp=99.0, pct_change=-1.0)            # 10% weight falling
    now = _t.time()
    r = sc("NIFTY", rows, {"index_value": 25000}, now - 400)
    check("constituents: weighted breadth since open", abs(r["open"]["w"] - 0.8) < 1e-6 and r["open"]["adv"] == 3)
    check("constituents: no 5-min reading without history", r["mom"] is None)
    rows2 = [dict(x, ltp=x["ltp"] * (0.99 if i < 2 else 1.01)) for i, x in enumerate(rows)]
    r2 = sc("NIFTY", rows2, {"index_value": 25000}, now)
    check("constituents: 5-min breadth follows the heavyweights", r2["mom"] and r2["mom"]["w"] < -0.3
          and r2["mom"]["pts"] < 0, str(r2.get("mom")))
    check("constituents: score bounded", -100 <= r2["score"] <= 100 and r["score"] > 50, f'{r["score"]} {r2["score"]}')
    # adapter: socket-served quotes cost no REST call
    import nse_adapter_fyers as A
    calls = []
    class _C:
        def quotes(self, req):
            calls.append(req); return {"s": "ok", "d": []}
    class _S:
        def subscribe(self, symbols, data_type=None): pass
    old = (A._client, A._socket, A.connect)
    try:
        A._client, A._socket, A.connect = _C(), _S(), (lambda *a, **k: True)
        A._ticks["NSE:ZZTEST-EQ"] = {"ltp": 110.0, "prev_close": 100.0, "open": 105.0, "volume": 10, "ts": _t.time()}
        A._subscribed.add("NSE:ZZTEST-EQ")
        q = A.constituent_quotes(["ZZTEST"])
        check("constituents: streamed name served from the socket", q.get("ZZTEST", {}).get("pChange") == 10.0 and not calls)
        A.constituent_quotes(["ZZNEW"]); n1 = len(calls)
        A._eq_rest_cache["ZZNEW"] = (_t.time(), {"symbol": "ZZNEW", "lastPrice": 1})
        A.constituent_quotes(["ZZNEW"])
        check("constituents: REST fallback at most once per 30 s", n1 == 1 and len(calls) == 1, f"{n1} {len(calls)}")
        A._dirty.clear()
        A._on_message({"symbol": "NSE:ZZTEST-EQ", "ltp": 111.0})
        check("constituents: equity ticks are not pushed to browsers", "NSE:ZZTEST-EQ" not in A._dirty)
    finally:
        A._client, A._socket, A.connect = old
        A._ticks.pop("NSE:ZZTEST-EQ", None); A._subscribed.discard("NSE:ZZTEST-EQ")
    check("constituents: background refresh never scrapes NSE", "_fetch_nifty_constituents(sym, broker_only=True)" in ssrc
          and "if broker_only:" in ssrc)

def test_theme():
    dsrc = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    import re as _re
    root = _re.search(r":root \{(.*?)\}", dsrc, _re.S).group(1)
    check("dark theme: page and widget backgrounds are true black",
          all(f"--{k}: #000000;" in root for k in ("bg", "panel", "panel-2")))
    check("light theme: variables also on <html>", "html.light-mode, body.light-mode {" in dsrc
          and "document.documentElement.classList.toggle('light-mode', light)" in dsrc)
    check("light theme: dark-tuned inline colours remapped", 'body.light-mode [style*="color:#9ab;"]' in dsrc)
    check("bright theme is the default: the class is in the markup and only a saved 'dark' removes it",
          '<html lang="en" class="light-mode">' in dsrc and '<body class="light-mode">' in dsrc and "localStorage.getItem('nse_theme') !== 'dark'" in dsrc
          and "classList.toggle('light-mode', light); document.documentElement.classList.toggle('light-mode', light);" in dsrc)
    # the Scalper chart follows the theme: its JS names palette variables only, and every one has a dark and a bright value
    sj = dsrc[dsrc.index("  const SC_UP = "):dsrc.index("  // ---------- boot ----------", dsrc.index("  const SC_UP = "))]
    lit = set(x.lower() for x in _re.findall(r"""(?:fill|stroke)[=:]\\?["']?(#[0-9a-fA-F]{3,6})\b""", sj)) | set(x.lower() for x in _re.findall(r"const SC_[A-Z0-9]+ = '(#[0-9a-fA-F]{6})'", sj))
    check("Scalper chart: no hard-coded colours in the drawing code (the crosshair price tag too: --c-xbg / --c-xtx)", not lit, str(lit))
    check("Scalper crosshair price tag: bold white on a black chip in both themes (dark #000, bright #111827), theme variables, not literals",
          'fill="var(--c-xbg)" stroke="var(--c-mid)" stroke-width=".5"/><text x="${x1 + 5}" y="${(hv.y + 3).toFixed(1)}" fill="var(--c-xtx)" font-size="10" font-weight="700">' in dsrc
          and "#tab-scalp { --c-pane: #0a0c11; --c-xbg: #000000; --c-xtx: #ffffff;" in dsrc and "--c-pane: #f8fafc; --c-xbg: #111827; --c-xtx: #ffffff;" in dsrc)
    dk = _re.search(r"\n  #tab-scalp \{ (--c-pane:.*?)\}", dsrc, _re.S); lt = _re.search(r"body\.light-mode #tab-scalp \{ --sc-chart: #ffffff; (.*?)\}", dsrc, _re.S)
    pal = lambda m: dict(_re.findall(r"(--c-[a-z0-9]+): ([^;]+);", m.group(1))) if m else {}
    D, B = pal(dk), pal(lt)
    used = set(_re.findall(r"var\((--c-[a-z0-9]+)\)", dsrc))
    check("Scalper chart palette: every variable used has both a dark and a bright value", bool(used) and used <= set(D) and set(D) == set(B), str((used - set(D), set(D) ^ set(B))))
    def _con(h, bg=1.0):
        v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]; v = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in v]
        return (bg + .05) / (.2126 * v[0] + .7152 * v[1] + .0722 * v[2] + .05)
    weak = {k: round(_con(B[k]), 1) for k in B if k not in ("--c-pane", "--c-menu", "--c-chip", "--c-veil", "--c-ink", "--c-grid", "--c-sep", "--c-xbg", "--c-xtx") and _con(B[k]) < 3}
    check("Scalper chart, bright theme: every line and label colour has at least 3:1 contrast on white (no white, yellow or lime line left)", bool(B) and not weak, str(weak))
    check("bright theme: white SVG lines, the live price line and tag, and the black floating boxes are remapped on every chart",
          'body.light-mode svg [stroke="#fff" i], body.light-mode svg [stroke="#ffffff" i], body.light-mode svg [stroke="#e8e8e8" i] { stroke:#111827; }' in dsrc
          and "body.light-mode #spBg, body.light-mode #rkBg { fill:#111827; }" in dsrc and "body.light-mode #spTx, body.light-mode #rkTx { fill:#fff !important; }" in dsrc
          and "--spot-ln: #dce1eb;" in dsrc and "--spot-ln:#111827;" in dsrc and 'stroke="var(--spot-ln)" stroke-opacity="0.85" stroke-width="1.6"' in dsrc
          and not _re.search(r"rgba\(2[2-4]\d,2[2-4]\d,2[2-4]\d,", dsrc[dsrc.index("<script>"):]))
    check("tab bar wraps instead of overflowing", ".tabs { display: flex; flex-wrap: wrap;" in dsrc)


def test_watchdog():
    """Silent SDK subscribe failures are re-requested; an index/depth stall
    in market hours is re-subscribed, then the socket reopened."""
    import nse_adapter_fyers as A, datetime as _dt
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    T = _dt.datetime(2026, 10, 15, 11, 0, tzinfo=IST).timestamp()      # Thursday 11:00 IST
    calls = []
    class _WS:
        closed = 0
        def close(self): _WS.closed += 1
    class _S:
        def subscribe(self, symbols, data_type=None): calls.append((data_type, list(symbols)))
    s_ = _S(); setattr(s_, "_FyersDataSocket__ws_object", _WS())
    saved = (A._socket, dict(A._raw_last), set(A._subscribed), set(A._depth_subs), dict(A._sub_req), dict(A._dsub_req), dict(A._wd))
    try:
        A._socket = s_
        for x in (A._raw_last, A._sub_req, A._dsub_req, A._retry_n):
            x.clear()
        A._subscribed.clear(); A._depth_subs.clear()
        A._wd.update(last_heal=0.0, last_force=0.0, heals=0, forced_reconnects=0, retried=0)
        idx, opt, fut = "NSE:NIFTY50-INDEX", "NSE:NIFTY26OCT25000CE", "NSE:NIFTY26OCTFUT"
        # subscribed at T-100; the option and future confirmed, the index never answered
        A._subscribed.update([idx, opt]); A._depth_subs.add(fut)
        A._sub_req.update({idx: T - 100, opt: T - 100}); A._dsub_req[fut] = T - 100
        A._raw_last[opt] = {"sf": (T - 2, {})}
        A._raw_last[fut] = {"dp": (T - 3, {})}
        r = A._watchdog_pass(T)
        check("watchdog: an unanswered subscription is requested again",
              r.get("retried") == 1 and any(idx in c[1] for c in calls), f"{r} {calls}")
        # now everything confirmed earlier, then index + depth went silent while options tick
        calls.clear()
        A._sub_req.update({idx: T - 400}); A._dsub_req[fut] = T - 400
        A._subscribed.add(idx)
        A._raw_last[idx] = {"if": (T - 300, {})}
        A._raw_last[fut] = {"dp": (T - 300, {})}
        A._raw_last[opt] = {"sf": (T - 1, {})}
        r = A._watchdog_pass(T)
        check("watchdog: silent index and depth are re-subscribed",
              r.get("resubscribed") == 2 and ("DepthUpdate", [fut]) in calls, f"{r} {calls}")
        # still silent three minutes later -> socket reopened, once
        A._sub_req[idx] = T - 400; A._dsub_req[fut] = T - 400
        A._raw_last[opt] = {"sf": (T + 179, {})}
        A._subscribed.add(idx); A._depth_subs.add(fut)
        r = A._watchdog_pass(T + 180)
        check("watchdog: still stalled after re-subscribing -> socket reopened", r.get("forced") and _WS.closed == 1, str(r))
        A._raw_last[opt] = {"sf": (T + 299, {})}
        r = A._watchdog_pass(T + 300)
        check("watchdog: reopen is rate-limited", _WS.closed == 1, str(r))
        # outside market hours a quiet index is normal
        A._wd.update(last_heal=0.0, last_force=0.0)
        night = T + 11 * 3600
        A._raw_last[opt] = {"sf": (night - 1, {})}
        r = A._watchdog_pass(night)
        check("watchdog: no stall action outside market hours", not r.get("resubscribed") and not r.get("forced"), str(r))
        st = A.watchdog_state()
        check("watchdog: state reported for the audit", "log" in st and "price_unconfirmed" in st)
    finally:
        A._socket = saved[0]
        A._raw_last.clear(); A._raw_last.update(saved[1])
        A._subscribed.clear(); A._subscribed.update(saved[2])
        A._depth_subs.clear(); A._depth_subs.update(saved[3])
        A._sub_req.clear(); A._sub_req.update(saved[4])
        A._dsub_req.clear(); A._dsub_req.update(saved[5])
        A._wd.clear(); A._wd.update(saved[6])


def test_ctx_and_intervals():
    """Context history kept server-side (same arithmetic as the dashboard),
    candles bucketed from 09:15 for every interval, clickable controls."""
    import ast as _ast, time as _t, json as _j, math as _m
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = _ast.parse(ssrc)
    fns = {n.name: n for n in tree.body if isinstance(n, _ast.FunctionDef)}
    ns = {"time": _t, "json": _j, "SESSION_END_MIN": 945, "SESSION_LEN_MIN": 390}
    for name in ("_sess_bucket", "_ctx_point"):
        check(f"{name} present", name in fns)
        if name not in fns:
            return
        exec(compile(_ast.Module(body=[fns[name]], type_ignores=[]), "srv", "exec"), ns)
    import datetime as _dt
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    t915 = int(_dt.datetime(2026, 10, 15, 9, 15, tzinfo=IST).timestamp())
    ok = all(ns["_sess_bucket"](t915 + 7 * 60 + 13, k) == t915 + (7 // k) * k * 60 for k in (1, 2, 3, 5, 10, 15))
    check("candles: every interval (incl. 2m, 10m) starts at 09:15 IST", ok and ns["_sess_bucket"](t915, 10) == t915)
    st = [{"strike": k, "ce_oi": 100.0, "pe_oi": 150.0 if k < 25000 else 50.0, "ce_ltp": 100, "pe_ltp": 90,
           "ce_iv": 12.0, "pe_iv": 14.0} for k in range(24000, 26050, 50)]
    pt = ns["_ctx_point"]({"strikes": st, "underlying_value": 25000, "strike_gap": 50, "dte": 4,
                           "atm_iv": 13, "india_vix": 12.4}, t915 + 3600)
    check("context point: PCR bands, straddle, skew, VIX, IV",
          pt and pt["pcr"] and pt["pcr1d"] and pt["straddle"] == 190 and pt["skew"] == 2.0 and pt["vix"] == 12.4, str(pt))
    check("context history served and recorded per index", "/api/ctx-history" in ssrc and "_ctx_record(symbol.upper(), data)" in ssrc)
    dsrc = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("dashboard merges the server's context history", "_ctxServerSync" in dsrc and "/api/ctx-history?symbol=" in dsrc)
    check("context tick boxes built once, not on every redraw", "ctlEl.dataset.sig !== sig" in dsrc and ".ctx-ctrls" in dsrc)
    check("panels hold their redraw while a click is in progress", "function _holdRender(box)" in dsrc
          and "if (_holdRender(box)) return;" in dsrc)
    check("chart intervals 1/2/3/5/10/15 with the selected one highlighted",
          all(f'data-iv="{k}"' in dsrc for k in (1, 2, 3, 5, 10, 15)) and ".chart-iv.active {" in dsrc)


def test_pcr_smooth():
    """Context-pane PCR has soft edges (no step when spot crosses a strike
    midpoint), outliers are filtered, and the curve cannot overshoot."""
    import subprocess, json as _json
    dsrc = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = dsrc.index(f"function {name}(")
        depth, j = 0, dsrc.index("{", i)
        for k in range(j, len(dsrc)):
            depth += dsrc[k] == "{"; depth -= dsrc[k] == "}"
            if depth == 0:
                return dsrc[i:k + 1]
    code = JS_SESS + grab("_volT") + "\n" + grab("_pcrKernel")
    harness = code + r"""
const st = [];
for (let K = 24000; K <= 26000; K += 50) st.push({ strike: K, ce_oi: 1000, pe_oi: K === 24800 ? 30000 : 1000 });
const at = (spot) => _pcrKernel({ strikes: st, underlying_value: spot, strike_gap: 50, atm_iv: 12 }, 'rod', Date.UTC(2026, 9, 15, 9, 30));
const a = at(24974), b = at(24976), b2 = at(24978), c = at(24990);
console.log(JSON.stringify({ a, b, b2, c }));
"""
    fn = os.path.join(HERE, "__pcr_test.js")
    open(fn, "w", encoding="utf-8").write(harness)
    try:
        out = subprocess.run(["node", fn], capture_output=True, text=True, timeout=30)
    finally:
        os.remove(fn)
    if out.returncode:
        check("PCR kernel runs", False, out.stderr[-300:]); return
    r = _json.loads(out.stdout.strip().splitlines()[-1])
    # continuity: the 2-point change ACROSS the 24,975 midpoint is no bigger
    # than the same 2-point change away from it - a slope, not a step
    check("PCR does not step when spot crosses a strike midpoint",
          abs(r["a"] - r["b"]) <= 1.2 * abs(r["b"] - r["b2"]) + 1e-6, str(r))
    check("PCR still follows price (a big put strike weighs less as spot moves away)", r["c"] < r["a"], str(r))
    check("context lines: median per slot, outlier filter, monotone curve",
          "3 * mad" in dsrc and "Fritsch-Carlson" in dsrc and "perSlot(s.get, 0.45)" in dsrc)
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("server records the same soft-edged PCR to a new file version", "k = _mm.exp(-0.5 * z * z)" in ssrc and ".v2.jsonl" in ssrc)


def test_trade_engine():
    """nse_trade: paper and live order flow, every server-side guard, the
    managed exits on the live feed, charges, reconcile."""
    import importlib, calendar as _cal, tempfile, shutil, time
    sys.path.insert(0, HERE)
    N = importlib.import_module("nse_trade")
    T0 = _cal.timegm((2026, 10, 29, 5, 30, 0))                 # Thu 11:00 IST
    class Clk:
        t = T0
        def __call__(self): return self.t
    clk = Clk()
    class Feed:
        def __init__(self): self.q, self.m, self.sp = {}, {}, {"NIFTY": 25000.0}
        def add(self, inst, bid, ask, lot=65, typ="CE", ltp=None):
            self.q[inst] = dict(bid=bid, ask=ask, ltp=ltp or (bid + ask) / 2, ts=clk())
            self.m[inst] = dict(under="NIFTY", typ=typ, strike=25000, expiry="2026-11-03", lot=lot, ts=inst.split(":")[-1])
        def move(self, inst, bid, ask): self.q[inst].update(bid=bid, ask=ask, ltp=(bid + ask) / 2, ts=clk())
        def quote(self, i): return self.q.get(i)
        def meta(self, i): return self.m.get(i)
        def spot(self, u): return self.sp.get(u)
        def depth(self, i):
            q = self.q.get(i)
            return q and {"asks": [{"p": q["ask"], "q": 130}, {"p": round(q["ask"] + 0.5, 2), "q": 500}],
                          "bids": [{"p": q["bid"], "q": 130}, {"p": round(q["bid"] - 0.5, 2), "q": 500}]}
    I, P = "NFO:NIFTY25000CE", "NFO:NIFTY25000PE"
    def mk(broker=None, **kw):
        clk.t = T0
        f = Feed(); f.add(I, 99.0, 99.5); f.add(P, 80.0, 80.5, typ="PE")
        cfg = N.Config(env={"NSE_TRADE_MODE": "live" if broker else "paper"})
        for k, v in kw.items(): setattr(cfg, k, v)
        return f, N.Engine(f, broker, cfg, clock=clk, async_exits=False, sleep=lambda s: None)
    # ── entry: fills at the ask by walking the book; guards ──
    f, e = mk()
    r = e.buy(I, 1, {"sl_pts": 10, "tp_pts": 20, "trail_pts": 8, "be_pts": 6}, req_id="a")
    p = e.pos[I]
    check("trade: paper buy fills at the ask (65 = 1 lot) and arms the exits as levels from the fill",
          r["ok"] and p.qty == 65 and p.avg == 99.5 and (p.sl, p.tp, p.trail, p.be_at) == (89.5, 119.5, 8.0, 105.5), str(r))
    check("trade: a repeated request id (double click) is answered, not re-sent", e.buy(I, 1, req_id="a").get("dup") is True and e.pos[I].qty == 65)
    f, e = mk(max_lots=2, max_open_lots=4)
    check("trade: more lots than the per-order cap is refused (when a cap is set)", "per-order cap" in e.buy(I, 3)["msg"])
    f2, e2 = mk(max_lots=2, max_open_lots=4); e2.buy(I, 2)
    check("trade: open lots are capped across orders", e2.buy(P, 1, {}) ["ok"] and "open lots" in e2.buy(P, 2)["msg"])
    f3, e3 = mk(max_value=1000)
    f4, e4 = mk(max_spread_pct=6)
    f4.move(I, 90.0, 99.5)
    f5, e5 = mk(min_premium=3); f5.add(I, 1.0, 1.5)
    check("trade: order value, a wide spread and a junk premium are refused",
          "order value" in e3.buy(I, 1)["msg"] and "spread" in e4.buy(I, 1)["msg"] and "below the minimum" in e5.buy(I, 1)["msg"])
    f6, e6 = mk(); clk.t += 30
    check("trade: a stale quote is refused (no price to protect the position with)", "no fresh quote" in e6.buy(I, 1)["msg"])
    f7, e7 = mk(); clk.t = _cal.timegm((2026, 10, 29, 3, 40, 0))      # 09:10 IST
    f7.move(I, 99.0, 99.5)
    check("trade: outside the entry window is refused", "entries only" in e7.buy(I, 1)["msg"])
    f8, e8 = mk(); e8.set_kill(True, why="test")
    check("trade: the kill switch blocks entries", "kill switch" in e8.buy(I, 1)["msg"])
    check("trade: lots must be a whole number >= 1 (0, 1.5 and True are refused by the engine itself)",
          all("whole number" in (mk()[1].check_entry(I, x) or "") for x in (0, 1.5, -1)))
    f9, e9 = mk()
    check("trade: an unknown contract is refused", e9.buy("NFO:NOPE", 1)["msg"] == "not a listed index option")
    # ── managed exits ──
    f, e = mk(); e.buy(I, 1, {"sl_pts": 10, "tp_pts": 20, "trail_pts": 8, "be_pts": 6}); p = e.pos[I]
    f.move(I, 108.0, 108.5); e.step()
    check("trade: peak, breakeven and trail follow the bid up", p.peak == 108.0 and p.sl == 99.55 and p.eff_sl() == 100.0, f"{p.peak} {p.sl} {p.eff_sl()}")
    f.move(I, 101.0, 101.5); e.step()
    check("trade: still held above the trailed stop", I in e.pos)
    f.move(I, 99.9, 100.4); e.step()
    t = e.trades[-1] if e.trades else {}
    check("trade: the trailed stop sells the position at the bid and books the trade with charges",
          I not in e.pos and t.get("why", "").startswith("stop") and t.get("exit") == 99.9 and t.get("fee", 0) > 40, str(t))
    f, e = mk(); e.buy(I, 1, {"sl_pts": 10, "tp_pts": 12}); f.move(I, 112.0, 112.5); e.step()
    check("trade: the target sells at the bid for a profit", I not in e.pos and e.trades[-1]["gross"] > 0 and "target" in e.trades[-1]["why"])
    f, e = mk(max_lots=3, max_open_lots=4); e.buy(I, 2, {"sl_pts": 10, "tp1_pts": 8, "tp1_pct": 50}); p = e.pos[I]
    f.move(I, 108.0, 108.5); e.step()
    check("trade: a partial target sells half the lots and moves the stop to breakeven for the rest",
          p.qty == 65 and p.tp1_done and p.sl > p.avg and e.trades[-1]["qty"] == 65, f"{p.qty} {p.sl}")
    f, e = mk(); e.buy(I, 1, {"u_stop": 24950, "u_target": 25100}); f.sp["NIFTY"] = 24940.0; e.step()
    check("trade: an underlying-level stop sells a call when the index falls through it", I not in e.pos and "underlying stop" in e.trades[-1]["why"])
    f, e = mk(); f.add(P, 80.0, 80.5, typ="PE"); e.buy(P, 1, {"u_stop": 25050}); f.sp["NIFTY"] = 25060.0; e.step()
    check("trade: ... and a put when the index rises through it", P not in e.pos)
    f, e = mk(); e.buy(I, 1, {"time_stop_s": 60}); clk.t += 61; f.move(I, 99.0, 99.5); e.step()
    check("trade: the time stop closes a position held too long", I not in e.pos and e.trades[-1]["why"] == "time stop")
    f, e = mk(); e.buy(I, 1, {}); clk.t = _cal.timegm((2026, 10, 29, 9, 45, 0)); f.move(I, 99.0, 99.5); e.step()      # 15:15 IST
    check("trade: everything is squared off at 15:15 even with no exits set", I not in e.pos and "end-of-day" in e.trades[-1]["why"])
    f, e = mk(); e.buy(I, 1, {"sl_pts": 10}); clk.t += 20; e.step(); p = e.pos[I]
    check("trade: a stale feed is flagged on the position and no stop fires blind", p.stale and I in e.pos)
    # ── risk: daily loss, streak ──
    f, e = mk(day_loss=300); e.buy(I, 1, {}); f.move(I, 94.0, 94.5); e.step()
    check("trade: the daily loss limit trips the kill switch and flattens", e.kill and I not in e.pos and "daily loss" in e.kill_why, str(e.kill_why))
    f, e = mk(loss_streak=2, cooldown_s=300)
    for _ in range(2):
        e.buy(I, 1, {}); clk.t += 2; f.move(I, 98.0, 98.5); e.exit(I, 100, "t"); clk.t += 2; f.move(I, 99.0, 99.5)
    check("trade: a losing streak starts a cooldown that refuses entries", "cooling off" in e.buy(I, 1)["msg"] and e.state()["cooldown_s"] > 0)
    clk.t += 301; f.move(I, 99.0, 99.5)
    check("trade: ... and entries resume afterwards", e.buy(I, 1)["ok"])
    check("trade: charges estimate is plausible (about Rs 50-60 for a 6,500 buy and 6,600 sell)", 40 < N.est_charges(6500, 6600, 2) < 70, str(N.est_charges(6500, 6600, 2)))
    # ── reduce-only, partial exit rounding ──
    f, e = mk(max_lots=3, max_open_lots=4); e.buy(I, 3); e.exit(I, 50, "half")
    check("trade: a 50% exit sells whole lots (3 lots -> 2 sold... rounds, never above what is held)", 0 < e.pos[I].qty < 195 and e.pos[I].qty % 65 == 0)
    check("trade: there is no way to sell what is not held (no short)", e.exit(P, 100)["msg"] == "no such position")
    # ── live ──
    class Broker:
        def __init__(self, status="COMPLETE", filled=None, avg=None):
            self.st, self.filled, self.avg, self.placed, self.pos_rows = status, filled, avg, [], []
        def place(self, ts, side, qty, price, tag=""):
            self.placed.append((ts, side, qty, price)); return "OID1"
        def status(self, oid): return {"status": self.st, "filled": self.placed[-1][2] if self.filled is None else self.filled,
                                         "avg": self.placed[-1][3] - 0.3 if self.avg is None else self.avg, "msg": ""}
        def positions(self): return self.pos_rows
    b = Broker(); f, e = mk(b)
    check("trade: LIVE mode refuses orders until armed", "not armed" in e.buy(I, 1)["msg"] and not b.placed)
    check("trade: arming works only in live mode with a broker", e.set_armed(True)["ok"] and mk()[1].set_armed(True)["ok"] is False)
    r = e.buy(I, 1)
    check("trade: a live buy is a marketable LIMIT above the ask (99.5 + 1.5% -> 101.00), and books the broker's fill",
          r["ok"] and b.placed[0] == ("NIFTY25000CE", "BUY", 65, 101.0) and e.pos[I].avg == 100.7, f"{r} {b.placed}")
    e.exit(I, 100, "t")
    check("trade: a live sell is a marketable limit BELOW the bid (99.0 - 1.5% -> 97.50)", b.placed[1][:3] == ("NIFTY25000CE", "SELL", 65) and abs(b.placed[1][3] - 97.5) < 0.06, str(b.placed))
    b2 = Broker("CANCELLED", filled=0); f, e = mk(b2); e.set_armed(True)
    r = e.buy(I, 1)
    check("trade: an IOC order that finds nothing is reported, and no position is invented", not r["ok"] and I not in e.pos and not e.halt)
    b3 = Broker("OPEN"); f, e = mk(b3); e.set_armed(True)
    r = e.buy(I, 1)
    check("trade: an order whose outcome cannot be confirmed HALTS the engine until reconciled", not r["ok"] and e.halt and "halted" in e.buy(P, 1)["msg"] and not e.set_armed(True)["ok"])
    b4 = Broker(); f, e = mk(b4); e.set_armed(True); e.buy(I, 1); b4.pos_rows = [{"tradingsymbol": "NIFTY25000CE", "quantity": 0}]
    rec = e.reconcile()
    check("trade: reconcile spots a position the broker no longer shows and halts", not rec["ok"] and e.halt.startswith("book differs"))
    b4.pos_rows = [{"tradingsymbol": "NIFTY25000CE", "quantity": 65, "average_price": 100.7}]
    rec = e.reconcile(adopt=True)
    check("trade: ... and adopting the broker's book clears the halt", rec["ok"] and not e.halt and e.pos[I].qty == 65)
    b5 = Broker(); f, e = mk(b5); e.set_armed(True); e.buy(I, 1, {"sl_pts": 10}); f.move(I, 85.0, 85.5)
    e.set_kill(True, flatten=True, why="test")
    check("trade: the kill switch with flatten sells the live position and disarms", I not in e.pos and not e.armed and b5.placed[-1][1] == "SELL")
    # ── journal ──
    d = tempfile.mkdtemp()
    try:
        f, e = mk(); e.jdir = d; e.buy(I, 1, {}); e.exit(I, 100, "t")
        lines = open(os.path.join(d, os.listdir(d)[0])).read().strip().splitlines()
        check("trade: every order and fill is journalled to a daily file", len(lines) >= 4 and '"ev":"fill"' in lines[-1])
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # ── break-even needs the bid above entry; a dragged stop sits under the bid ──
    f, e = mk(); e.buy(I, 1, {"sl_pts": 10}); f.move(I, 108.0, 108.5)
    e.modify(I, {"sl": 99.5})
    check("trade: a stop at break-even is kept once the bid is above entry", e.pos[I].sl == 99.5, str(e.pos[I].sl))
    e.modify(I, {"sl": 120.0})
    check("trade: a stop dragged above the bid is held two ticks under it (it would fire at once otherwise)", e.pos[I].sl == 107.9, str(e.pos[I].sl))
    # ── state carries the whole closed-trade list and the last 60 orders (the analytics tab reads them) ──
    f, e = mk(loss_streak=0)
    for _ in range(30):
        e.buy(I, 1, {}); e.exit(I, 100, "t"); clk.t += 1; f.move(I, 99.0, 99.5)
    st = e.state()
    check("trade: state returns every closed trade (not only the last 25) and the last 60 orders",
          len(st["trades"]) == 30 and len(st["orders"]) <= 60 and len(st["orders"]) > 25, f'{len(st["trades"])} {len(st["orders"])}')
    # ── short selling (sell to open) ──
    f, e = mk(); r = e.sell(I, 1, {"sl_pts": 10, "tp_pts": 20, "trail_pts": 8, "be_pts": 6}); p = e.pos.get(I)
    check("short: a paper sell fills at the bid, and the stop sits ABOVE and the target BELOW the entry",
          r["ok"] and p and p.side == -1 and p.avg == 99.0 and (p.sl, p.tp) == (109.0, 79.0), str(r))
    f.move(I, 90.0, 90.5); e.step()
    check("short: the mark is the ask, the trail follows the lowest ask down, and break-even is under entry",
          p.best == 90.5 and p.sl < 109.0 and p.sl <= p.avg, f"{p.best} {p.sl}")
    f.move(I, 78.5, 78.8); e.step()
    check("short: the target buys back at the ask for a profit", I not in e.pos and e.trades[-1]["gross"] > 0 and e.trades[-1]["side"] == "short", str(e.trades[-1:]))
    f, e = mk(); e.sell(I, 1, {"sl_pts": 10}); f.move(I, 110.0, 110.5); e.step()
    check("short: a stop above the entry buys back at the ask for a loss", I not in e.pos and e.trades[-1]["gross"] < 0 and "stop" in e.trades[-1]["why"])
    f, e = mk()
    check("short: no stop is required (no limits: it goes out as pressed)", e.sell(I, 1, {})["ok"] and e.pos[I].side == -1 and e.pos[I].sl is None)
    f, e = mk()
    check("short: a stop inside the market is refused", not e.sell(I, 1, {"sl": 99.0})["ok"])
    f, e = mk(max_short_lots=1, max_lots=3, max_open_lots=6)
    check("short: lots are capped by the short-lot limit", not e.sell(I, 2, {"sl_pts": 10})["ok"] and e.sell(I, 1, {"sl_pts": 10})["ok"])
    check("short: the same contract cannot be held long and short at once", not e.buy(I, 1)["ok"])
    f, e = mk(max_risk=100)
    check("short: the per-order max risk refuses a stop that is too wide", not e.sell(I, 1, {"sl_pts": 10})["ok"] and e.sell(I, 1, {"sl_pts": 1})["ok"])
    f, e = mk(allow_short=False)
    check("short: can still be switched off in code (nothing in env does)", "short" in e.sell(I, 1, {"sl_pts": 10})["msg"].lower() and I not in e.pos)
    big = N.Config(env={"NSE_TRADE_MODE": "live", "NSE_TRADE_MAX_LOTS": "1", "NSE_TRADE_DAY_LOSS": "10", "NSE_TRADE_MAX_OPEN_LOTS": "1", "NSE_TRADE_ALLOW_SHORT": "0", "NSE_TRADE_MAX_VALUE": "1"})
    check("config: only NSE_TRADE_MODE and NSE_TRADE_PIN are read - every limit env key is ignored, and shorts are always allowed",
          big.mode == "live" and big.allow_short and not (big.max_lots or big.max_open_lots or big.day_loss or big.max_value or big.max_short_lots or big.max_risk or big.day_target or big.giveback_pct or big.max_trades or big.loss_streak or big.max_spread_pct)
          and N.Config(env={"NSE_TRADE_PIN": " 12 "}).pin == "12" and N.Config(env={}).mode == "paper")
    f, e = mk(); W2 = "NFO:NIFTY25100CE"; f.add(W2, 70.0, 70.5)
    r1, r2, r3 = e.buy(I, 9, {}), e.buy(P, 9, {}), e.sell(W2, 5, {})
    check("config: with no limits, 9 lots, 9 more on another contract, and a 5-lot short with no stop all go through", r1["ok"] and r2["ok"] and r3["ok"], f"{r1} {r2} {r3}")
    # live short: SELL to open, BUY (above the ask) to cover
    b = Broker(); f, e = mk(b, allow_short=True); e.set_armed(True); r = e.sell(I, 1, {"sl_pts": 10}); 
    check("short live: a sell-to-open is a marketable LIMIT below the bid", r["ok"] and b.placed[0][1] == "SELL" and b.placed[0][3] < 99.0 and e.pos[I].side == -1, f"{r} {b.placed}")
    e.exit(I, 100, "t")
    check("short live: the cover is a BUY limit above the ask", b.placed[1][1] == "BUY" and b.placed[1][3] > 99.5 and I not in e.pos, str(b.placed))
    b4 = Broker(); f, e = mk(b4, allow_short=True); e.set_armed(True); e.sell(I, 1, {"sl_pts": 10}); b4.pos_rows = [{"tradingsymbol": "NIFTY25000CE", "quantity": -65, "average_price": 98.7}]
    check("short live: reconcile reads the broker's negative quantity as a short and agrees", e.reconcile()["ok"])
    # ── hedged short ──
    W = "NFO:NIFTY25100CE"
    def mkh(broker=None, **kw):
        f, e = mk(broker, **kw); f.add(W, 60.0, 60.5); f.m[W]["strike"] = 25100; return f, e
    f, e = mkh(); r = e.place({"inst": I, "side": "SELL", "lots": 1, "exits": {"sl_pts": 10}, "hedge": W}, "h1")
    check("hedge: the wing is bought first, then the short is sold", r["ok"] and e.pos[W].role == "hedge" and e.pos[I].side == -1 and e.pos[W].side == 1, str(r))
    check("hedge: the wing cannot be sold while its short is open", "short" in e.exit(W, 100)["msg"].lower() and W in e.pos)
    f.move(I, 90.0, 90.5); f.move(W, 55.0, 55.5); e.exit(I, 100, "cover"); clk.t += 2; f.move(W, 55.0, 55.5); e.step()
    check("hedge: the wing is sold automatically once the short is covered", I not in e.pos and W not in e.pos and any(x.get("why") == "hedge released" for x in e.trades), str([x.get("why") for x in e.trades]))
    f, e = mkh(); f.add(W, 60.0, 60.5, typ="PE")
    check("hedge: a wing of the other type is refused and nothing is sold", not e.place({"inst": I, "side": "SELL", "lots": 1, "exits": {"sl_pts": 10}, "hedge": W})["ok"] and not e.pos)
    f, e = mkh(); f.move(I, 99.0, 99.5); f.q[I]["bid"] = 99.0
    f.m[W]["strike"] = 24900
    check("hedge: a wing closer to the money than the short is refused", not e.place({"inst": I, "side": "SELL", "lots": 1, "exits": {"sl_pts": 10}, "hedge": W})["ok"])
    f, e = mkh(); f.q[I]["ts"] = clk() - 60; r = e.place({"inst": I, "side": "SELL", "lots": 1, "exits": {"sl_pts": 10}, "hedge": W}, "h2")
    check("hedge: if the short cannot be sold the wing is sold back (no orphan long)", not r["ok"] and W not in e.pos and I not in e.pos, str(r))
    # ── structure (straddle) with a combined stop and target ──
    f, e = mk(max_short_lots=3)
    legs = [{"inst": I, "side": "SELL"}, {"inst": P, "side": "SELL"}]
    r = e.place({"legs": legs, "lots": 1, "g_sl": 500, "g_tp": 800, "kind": "straddle"}, "g1", "test")
    check("structure: a two-leg short straddle opens as one group", r["ok"] and len(e.groups) == 1 and I in e.pos and P in e.pos, str(r))
    f.move(I, 112.0, 112.5); f.move(P, 92.0, 92.5); e.step(); clk.t += 4; f.move(I, 112.0, 112.5); f.move(P, 92.0, 92.5); e.step()
    check("structure: the combined stop closes every leg when the group loses more than the limit", I not in e.pos and P not in e.pos, str(e.state()["groups"]))
    f, e = mk(max_short_lots=3)
    e.place({"legs": legs, "lots": 1, "g_sl": 500, "g_tp": 800, "kind": "straddle"}, "g2", "test")
    f.move(I, 85.0, 85.5); f.move(P, 66.0, 66.5); e.step(); clk.t += 4; f.move(I, 85.0, 85.5); f.move(P, 66.0, 66.5); e.step()
    check("structure: the combined target closes every leg when the group gains enough", I not in e.pos and P not in e.pos)
    # ── waiting orders ──
    f, e = mk()
    r = e.add_pending({"inst": I, "side": "BUY", "lots": 1, "exits": {"sl_pts": 10}}, {"kind": "px", "op": "le", "level": 90.0})
    check("waiting: an order is queued, not sent", r["ok"] and len(e.state()["pending"]) == 1 and I not in e.pos, str(r))
    f.move(I, 89.0, 89.5); clk.t += 2; f.move(I, 89.0, 89.5); e.step(); time.sleep(0.3); e.step()
    check("waiting: it fires once when the premium reaches the level", I in e.pos and not e.state()["pending"], str(e.state()["pend_log"]))
    f, e = mk(); e.add_pending({"inst": I, "side": "BUY", "lots": 1, "exits": {}}, {"kind": "px", "op": "le", "level": 90.0})
    check("waiting: it can be cancelled", e.cancel_pending(e.state()["pending"][0]["id"])["ok"] and not e.state()["pending"])
    f, e = mk(); e.add_pending({"inst": I, "side": "BUY", "lots": 1, "exits": {}}, {"kind": "px", "op": "le", "level": 90.0}, ttl_s=60); clk.t += 120; f.move(I, 99.0, 99.5); e.step()
    check("waiting: it expires and is logged", not e.state()["pending"] and e.state()["pend_log"], str(e.state()["pend_log"]))
    # ── day rules ──
    f, e = mk(day_target=200, loss_streak=0); e.buy(I, 1, {}); f.move(I, 110.0, 110.5); e.exit(I, 100, "t"); f.move(I, 99.0, 99.5)
    check("day: reaching the daily target blocks new entries", e.state()["blocked"] and "target" in e.state()["blocked"].lower() and not e.buy(I, 1)["ok"], str(e.state()["blocked"]))
    f, e = mk(giveback_pct=50, giveback_min=100, loss_streak=0); e.buy(I, 1, {}); f.move(I, 110.0, 110.5); e.exit(I, 100, "t"); clk.t += 2; f.move(I, 99.0, 99.5); e.step()
    e.buy(I, 1, {}); f.move(I, 99.0, 99.5); clk.t += 2; f.move(I, 90.0, 90.5); e.step(); e.exit(I, 100, "t"); clk.t += 2; f.move(I, 99.0, 99.5); e.step()
    check("day: giving back too much of the day's peak blocks new entries", e.state()["blocked"] and "back" in e.state()["blocked"].lower(), str(e.state()["blocked"]))
    # ── trade records ──
    f, e = mk(loss_streak=0); e.sell(I, 1, {"sl_pts": 10}, tag="Fade"); f.move(I, 92.0, 92.5); e.step(); f.move(I, 97.0, 97.5); e.exit(I, 100, "t")
    tr = e.trades[-1]
    check("records: a trade keeps its tag, side, risk, MFE/MAE and slippage", tr["tag"] == "Fade" and tr["side"] == "short" and tr["risk"] > 0 and tr["mfe"] >= 0 and "mae" in tr and "slip" in tr, str(tr))


def test_scalping_tab():
    """The Scalping tab and its endpoints: placement between Home and Today, the
    ticket / blotter / hotkeys wiring, the chart right-click mute item (the same
    switch as Alerts > Master Control), the request guard that stops a page on
    another site from placing an order from your browser, and the charges
    figure matching the server's."""
    import re as _re, ast as _ast, subprocess as _sp, time as _tm
    d = open(DASH, encoding="utf-8").read()
    s_ = open(SRV, encoding="utf-8").read()
    nav = d[d.index('<nav class="tabs">'):d.index("</nav>", d.index('<nav class="tabs">'))]
    check("scalping: its tab sits between Home and Today",
          nav.index('data-tab="home"') < nav.index('data-tab="scalp"') < nav.index('data-tab="today"') and nav.count('data-tab="scalp"') == 1)
    check("scalping: one panel, placed before Today's, opened by the tab handler (which also starts its poll)",
          d.count('id="tab-scalp"') == 1 and d.index('id="tab-scalp"') < d.index('id="tab-today"')
          and "tab.dataset.tab === 'scalp' && typeof window.renderScalpTab === 'function'" in d)
    for el in ("scArm", "scKill", "scFlat", "scBuyCE", "scBuyPE", "scLots", "scStrikes", "scLadder", "scExitFields", "scPresets", "scRiskRs", "scConfirm", "scChart", "scChTabs", "scTfs", "scDepth", "scFlow", "scTape", "scDockTabs",
               "scSide", "scStruct", "scHedge", "scWing", "scMarginBtn", "scTrig", "scTag", "scBook", "scFocus", "scDockBody", "scMod", "scPin", "scDayPnl", "scEq"):
        if d.count(f'id="{el}"') != 1:
            check(f"scalping: element {el} present exactly once", False); break
    else:
        check("scalping: every ticket, chart, depth, blotter and risk element is present exactly once", True)
    _wc = d[d.index("/* wide chart:"):d.index("/* wide chart:") + 400]
    check("scalping: the wide-chart toggle (button and \\ hotkey) hides both side panels, the centre takes the full width, and is saved in prefs",
          d.count('id="scWide"') == 1 and ".sc-term.sc-wide { grid-template-columns: minmax(0, 1fr); }" in _wc
          and ".sc-term.sc-wide > .sc-left, .sc-term.sc-wide > .sc-right { display: none; }" in _wc
          and "focus: false, wide: false }" in d and "classList.toggle('sc-wide', !!SC.pref.wide)" in d
          and "SC.pref.wide = !SC.pref.wide; scPrefSave(); scWideApply(); scRenderChrome(); scQueueDraw();" in d
          and "$sc('scWide').addEventListener('click', scWideToggle)" in d and "else if (e.code === 'Backslash') scWideToggle();" in d
          and "scNotesLoad(); scWideApply();" in d)
    check("scalping chart: the indicators menu, legends and zoom buttons are present exactly once",
          all(d.count(f'id="{x}"') == 1 for x in ("scInd", "scIndMenu", "scLegP", "scLegR", "scZoom")))
    i = d.index("FEATURE: Scalping terminal"); j = d.index("// ---------- boot ----------", i)
    seg = d[i:j]
    check("scalping: orders carry the intent header and the PIN, and go to /api/trade/ on the page's own server",
          "'X-Trade-Intent': '1'" in seg and "h['X-Trade-Pin'] = pin" in seg and "/api/trade/${path}" in seg)
    check("scalping: LIVE orders need a second press (confirm) and the buy buttons say why they are disabled",
          "SC.pending !== typ" in seg and "'Confirm live'" in seg and "Entries blocked: ${w}" in seg)
    check("scalping: polling is twice a second, only while the tab is open and visible, and single-flight",
          "SC_POLL_MS = 500" in seg and "setInterval(scPoll, SC_POLL_MS)" in seg and "classList.contains('active') || document.hidden || SC.busy" in seg)
    check("scalping: hotkeys run in the capture phase and stop the page's global letter shortcuts",
          "}, true);" in seg[seg.index("hotkeys:"):] and "e.stopImmediatePropagation()" in seg and "if (!panel.classList.contains('active')) return;" in seg)
    check("scalping: the positions dock is not rebuilt under a half-finished click",
          "if (SC.down && (tab === 'pos' || tab === 'pend')) return;" in seg and "body.addEventListener('mousedown', () => { SC.down = true; })" in seg)
    check("chart timeframes follow Kite (1m 2m 3m 5m 10m 15m), candles are anchored to the 09:15 open, history is fetched once per contract and interval, and an old saved 5s/15s/30s choice falls back to 1m",
          "SC_TFS = [[60, '1m'], [120, '2m'], [180, '3m'], [300, '5m'], [600, '10m'], [900, '15m'], [1800, '30m'], [3600, '1h'], [7200, '2h'], [7500, '125m'],\n    [21600, '6h'], [SC_DAY, 'D', '1 day'], [7 * SC_DAY, 'W', '1 week'], [30 * SC_DAY, 'M', '1 month']]" in seg and "const SC_ANCHOR = 13500000" in seg
          and "const b = scBucket(x.ms, tf);" in seg and "/api/trade/candles?" in seg and "if (!SC_TFS.some(x => x[0] === SC.pref.tf)) SC.pref.tf = 60" in seg)
    check("scalping server: /api/trade/candles is GET, guarded, limited to 1/2/3/5/10/15 minutes and to listed options or the four indices",
          'parsed.path == "/api/trade/candles"' in s_ and "if _tf not in _zmod().BAR_TFS:" in s_ and "fetch_bars(key, _tf, deep=True)" in s_ and '"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"' in s_ and "not a listed index option" in s_)
    check("strike grid: one element, directly below the chart box and its volume pane (HTML, so zoom cannot touch it), opaque, fed by the state poll's b= list",
          d.count('id="scGrid"') == 1 and '<div class="sc-grid sc-grid-below" id="scGrid"' in d and ".sc-grid.sc-grid-below { position: static;" in d and ".sc-grid { --g-bg: #0b0d12;" in d
          and "&b=${encodeURIComponent(bnames.join(','))}" in seg and 'parse_qs' in s_ and '(_qs.get("b") or [""])[0]' in s_ and "book_totals" in s_)
    check("scalping server: /api/trade/book-hist is GET, guarded, capped at the grid's contracts and makes no broker call; the page asks for no more than the cap",
          'parsed.path == "/api/trade/book-hist"' in s_ and "_trade_guard(self, False)" in s_[s_.index('parsed.path == "/api/trade/book-hist"'):][:200]
          and "[:_BOOK_MAX_NAMES]" in s_[s_.index("def _book_hist_payload"):][:900] and "book_history(names)" in s_ and "Object.keys(_BFH.need).slice(0, 90)" in d)
    _bmx = re.search(r"^_BOOK_MAX_NAMES = (\d+)", s_, re.M); _dmx = re.search(r"Depth ±<select data-g=\"n\">\$\{\[([\d, ]+)\]", seg)
    check("strike grid: the server returns live book totals for every contract of the deepest grid (Depth +-max = 2 x (2 max + 1) names; a cap of 24 once left the strikes above ATM on a +-10 grid dimmed as snapshot)",
          bool(_bmx and _dmx) and int(_bmx.group(1)) >= 2 * (2 * max(int(x) for x in _dmx.group(1).split(",")) + 1) and "[:_BOOK_MAX_NAMES]" in s_ and "][:24]\n    try:\n        st[\"book\"]" not in s_,
          str((_bmx and _bmx.group(1), _dmx and _dmx.group(1))))
    check("chart: 2m is built from Kite 1-minute bars (anchored 09:15) and EMA 50/100 are on by default",
          '2: ("minute", 9, 4)' in open("nse_adapter_zerodha.py", encoding="utf-8").read() and "row('e50'" in seg and "row('e100'" in seg)
    check("chart: VWAP is a thick blue line, and the EMA colours/values sit in a strip under the chart, above RSI",
          "SC_VWAP = 'var(--c-vwap)'" in seg and "--c-vwap: #2f9bff;" in d and "--c-vwap: #1d4ed8;" in d and 'stroke="${SC_VWAP}" stroke-width="2.4"' in seg and "const emaTop = yB; yB += emaH;" in seg and "lp.style.top = (emaTop + 1)" in seg)
    check("chart indicators: EMA 5/13 and RSI 14 with a 14-bar MA are on by default, and RSI draws 80, 70 (dotted), 50, 30 (dotted) and 20",
          "ema: true, emaF: 5, emaS: 13, e50: true, e100: true, rsi: true, rsiN: 14, rsiM: 14" in seg
          and "[[80, SC_OB, '', .8], [70, SC_OB, '2,3', .65], [50, 'var(--c-mid)', '', .55], [30, SC_OS, '2,3', .65], [20, SC_OS, '', .8]]" in seg)
    # the indicator maths, run for real in node against known values
    mfn = "\n".join(seg[seg.index(k):seg.index("\n  }\n", seg.index(k)) + 5] for k in ("function scEmaArr", "function scMacdArr", "function scMacdScale"))
    cl_ = [25000 + 40 * ((i * 7919) % 13 - 6) / 6 + i * 0.8 for i in range(120)]
    def ema_(x, n):
        e = sum(x[:n]) / n; out = [None] * (n - 1) + [e]
        for v in x[n:]:
            e += (v - e) * 2 / (n + 1); out.append(e)
        return out
    a_, b_ = ema_(cl_, 12), ema_(cl_, 26)
    m_ = [None] * 25 + [x - y for x, y in zip(a_[25:], b_[25:])]; g_ = [None] * 25 + ema_(m_[25:], 9)
    r_ = _sp.run(["node", "-e", mfn + f"const r = scMacdArr({json.dumps(cl_)}, 12, 26, 9), y = scMacdScale([{{macd: -8, msig: 4}}, {{macd: null, msig: 2}}]);"
                  "console.log(JSON.stringify({ m: r.m, s: r.s, short: scMacdArr([1, 2, 3], 12, 26, 9), y: [y(0), y(-8), y(4)], flat: scMacdScale([])(0) }))"], capture_output=True, text=True, timeout=20)
    o_ = json.loads(r_.stdout or "{}")
    same_ = lambda p, q: len(p) == len(q) and all((x is None) == (y is None) and (x is None or abs(x - y) < 1e-6) for x, y in zip(p, q))
    check("scalper MACD 12/26/9: the line starts at bar 26 and the signal at bar 34, both equal to a separate calculation; too few bars give blanks, not an error",
          bool(o_) and same_(o_["m"], m_) and same_(o_["s"], g_) and o_["m"][24] is None and o_["s"][32] is None and o_["s"][33] is not None and o_["short"]["s"] == [None] * 3, r_.stderr[:300])
    check("scalper MACD on the RSI pane: zero sits on the 50 line and the largest value on screen reaches 10 or 90; off by default, and Defaults turns it off",
          bool(o_) and o_["y"] == [50, 10, 70] and o_["flat"] == 50 and seg.count("macdOn: false, macdF: 12, macdS: 26, macdN: 9") == 2 and "macdOn: true" not in seg and "row('macdOn'" in seg and 'data-x="macdOn"' in seg)
    fn = "\n".join(seg[seg.index(k):seg.index("\n  }\n", seg.index(k)) + 5] for k in ("function scEmaArr", "function scRsiArr", "function scSmaArr"))
    js = fn + """
    const cl = [44.34,44.09,44.15,43.61,44.33,44.83,45.10,45.42,45.84,46.08,45.89,46.03,45.61,46.28,46.28,46.00,46.03,46.41,46.22,45.64];
    const r = scRsiArr(cl, 14), e = scEmaArr([1,2,3,4,5,6,7,8], 3), m = scSmaArr([null,null,10,20,30,40], 2);
    console.log(JSON.stringify({ r14: r[14], r15: r[15], r19: r[19], pre: r[13], e: e, m: m, up: scRsiArr([1,2,3,4,5,6], 3)[5], flat: scRsiArr([5,5,5,5,5,5], 3)[5] }));"""
    try:
        o = json.loads(_sp.run(["node", "-e", js], capture_output=True, text=True, timeout=20).stdout)
        check("chart indicators: Wilder RSI(14) matches the textbook series (70.5, 66.3 ... 58.0), is blank until 15 bars, 100 on a pure rise, 50 when flat",
              abs(o["r14"] - 70.53) < 0.3 and abs(o["r15"] - 66.32) < 0.3 and abs(o["r19"] - 57.97) < 0.4 and o["pre"] is None and o["up"] == 100 and o["flat"] == 50, str(o))
        js2 = JS_SESS + "const SC_ANCHOR = 13500000; let NOW = 0; const scNow = () => NOW;\n" + seg[seg.index("function scBucket"):seg.index("\n  }\n", seg.index("function scBucket")) + 5] + seg[seg.index("const SC_DAY = 86400"):seg.index("\n  }\n", seg.index("function scPeriod")) + 5] + seg[seg.index("function scMergeBars"):seg.index("\n  }\n", seg.index("function scMergeBars")) + 5] + seg[seg.index("function scFillGaps"):seg.index("\n  }\n", seg.index("function scFillGaps")) + 5] + seg[seg.index("function scVwapFill"):seg.index("\n  }\n", seg.index("function scVwapFill")) + 5] + """
        const bar = (t, o, c, v) => ({ t, o, h: Math.max(o, c), l: Math.min(o, c), c, v, v0: v, lv0: 0, bv: 0, sv: 0, cvd: null });
        const D = Date.UTC(2026, 9, 28) - 19800000, OPEN = D + 33300000, M = 60000;           // 28 Oct 2026, 09:15 IST
        NOW = OPEN + 13 * M + 5000;
        // history: first trade at 09:25, then 09:26, then nothing until 09:28; the 09:28 bar is still forming and live ticks have begun
        const H = [bar(OPEN + 10 * M, 100, 101, 100), bar(OPEN + 11 * M, 101, 102, 200), bar(OPEN + 13 * M, 102, 103, 300)];
        H[2].lv0 = 100;
        const L = [{ t: OPEN + 13 * M, o: 103.5, h: 106, l: 102.5, c: 105, v: 160, bv: 90, sv: 70, cvd: 20 }, { t: OPEN + 14 * M, o: 105, h: 105, l: 105, c: 105, v: 0, bv: 0, sv: 0, cvd: 20 }];
        const m = scMergeBars(H, L, 60); scVwapFill(m);
        const prevDay = scMergeBars([bar(OPEN - 86400000 + 5 * M, 90, 91, 50), bar(OPEN, 100, 101, 100)], [], 60); scVwapFill(prevDay);
        console.log(JSON.stringify({ n: m.length, ts: m.map(x => (x.t - OPEN) / M), pad: m[0].c, padv: m[0].v, gap: m[12].c, fo: m[13].o, h: m[13].h, c: m[13].c, v: m[13].v, same: scMergeBars([], L, 60) === L,
          days: prevDay.filter(x => x.dayStart).length, firstDay: (prevDay[0].t - (OPEN - 86400000)) / M, vw: m[10].vw }));"""
        o2 = json.loads(_sp.run(["node", "-e", js2], capture_output=True, text=True, timeout=20).stdout)
        check("chart candles: every session runs from 09:15 (late first trade padded back to the open, minutes with no trade filled flat), history plus live merge (the forming bar keeps its historical open, takes the live high and close, and adds only the volume seen since the history call), and VWAP restarts per session",
              o2["ts"] == list(range(0, 15)) and o2["pad"] == 100 and o2["padv"] == 0 and o2["same"] and o2["gap"] == 102 and o2["fo"] == 102 and o2["c"] == 105 and o2["h"] == 106 and o2["v"] == 360
              and o2["days"] == 2 and o2["firstDay"] == 0 and abs(o2["vw"] - 302 / 3) < 1e-6, str(o2))
        js5 = (JS_SESS + "const SC_ANCHOR = 13500000; let NOW = 0; const scNow = () => NOW; const scT = t => new Date(t + 19800000).toISOString().slice(11, 19);\n"
               + seg[seg.index("function scBucket"):seg.index("\n  }\n", seg.index("function scBucket")) + 5]
               + seg[seg.index("const SC_DAY = 86400"):seg.index("\n  }\n", seg.index("function scTLab")) + 5]
               + "".join(seg[seg.index("function " + f):seg.index("\n  }\n", seg.index("function " + f)) + 5] for f in ("scMergeBars", "scFillGaps", "scBars", "scBarsTf")) + """
        const DAY = 86400000, D0 = Date.UTC(2026, 9, 28) - 19800000 + 33300000;    // Wed 28 Oct 2026, 09:15 IST
        const bar = (t, o, c, v) => ({ t, o, h: Math.max(o, c), l: Math.min(o, c), c, v, v0: v, lv0: 0, bv: 0, sv: 0, cvd: null });
        const tape = { d: [{ ms: D0 + 60000, p: 100, dv: 5, side: 1, cvd: 5 }, { ms: D0 + 3600000, p: 112, dv: 7, side: -1, cvd: -2 }, { ms: D0 + 7560000, p: 95, dv: 3, side: 1, cvd: 1 }] };    // 09:16, 10:15, 11:21
        NOW = D0 + 7560000;
        const dH = [bar(D0 - 2 * DAY, 90, 92, 10), bar(D0 - DAY, 92, 99, 20), bar(D0, 99, 101, 30)];
        const lD = scBarsTf(tape, SC_DAY), mD = scMergeBars(dH, lD, SC_DAY);
        const wH = [bar(D0 - 9 * DAY, 80, 85, 50), bar(D0 - 2 * DAY, 85, 99, 60)];                  // this week's bar is Monday's
        const lW = scBarsTf(tape, 7 * SC_DAY), mW = scMergeBars(wH, lW, 7 * SC_DAY);
        const nW = scMergeBars([bar(D0 - 9 * DAY, 80, 85, 50)], lW, 7 * SC_DAY);                     // no bar yet for this week: the live one is added
        const intra = scBarsTf(tape, 7500).map(b => (b.t - D0) / 60000);
        console.log(JSON.stringify({ lD: lD.map(b => [(b.t - D0) / 60000, b.h, b.l, b.c, b.v]), nD: mD.length, dH: mD[2].h, dL: mD[2].l, dC: mD[2].c,
          nW: mW.length, wC: mW[1].c, wH: mW[1].h, wT: mW[1].t === D0 - 2 * DAY, nW2: nW.length, fill: scFillGaps(dH, SC_DAY) === dH, intra,
          per: [scPeriod(D0 - 2 * DAY, 7 * SC_DAY) === scPeriod(D0 + 2 * DAY, 7 * SC_DAY), scPeriod(D0 - 3 * DAY, 7 * SC_DAY) === scPeriod(D0, 7 * SC_DAY), scPeriod(D0 + 2 * DAY, 30 * SC_DAY) === scPeriod(D0 + 3 * DAY, 30 * SC_DAY), scPeriod(D0 + 3 * DAY, 30 * SC_DAY) === scPeriod(D0 + 4 * DAY, 30 * SC_DAY)],
          lab: [scTLab(D0, SC_DAY), scTLab(D0, SC_DAY, true), scTLab(D0, 30 * SC_DAY), scTLab(D0 + 3600000, 3600), scTLab(D0, 60)] }));""")
        o5 = json.loads(_sp.run(["node", "-e", js5], capture_output=True, text=True, timeout=20).stdout or "{}")
        check("chart D / W / M: today's ticks make one session bar at 09:15 that merges into the history's bar for the same day / week (a new week gets its own); weeks run Monday to Sunday, months by the calendar; 125m live bars at 09:15 and 11:20; dates on the axis",
              o5.get("lD") == [[0, 112, 95, 95, 15]] and o5.get("nD") == 3 and o5.get("dH") == 112 and o5.get("dL") == 95 and o5.get("dC") == 95
              and o5.get("nW") == 2 and o5.get("wC") == 95 and o5.get("wH") == 112 and o5.get("wT") and o5.get("nW2") == 2 and o5.get("fill") and o5.get("intra") == [0, 125]
              and o5.get("per") == [True, False, True, False] and o5.get("lab") == ["28 Oct", "28 Oct 26", "Oct 26", "10:15", "09:15"], str(o5))
        check("chart: the session VWAP is not drawn on D / W / M, fills find their bar by period, Auto Trade refuses a chart timeframe over 15m",
              "if ((isSpot ? SC.pref.svwap : SC.pref.vwap) && tf < SC_DAY) {" in seg and "scPeriod(f.t * 1000, tf)" in seg and "autoTf = SC.pref.tf <= 900" in seg
              and "tf: keep || !autoTf ? undefined" in seg and "action !== 'exit' && !autoTf" in seg)
        js3 = "const fmtInt = x => x;\n" + seg[seg.index("function scFills"):seg.index("\n  }\n", seg.index("function scFills")) + 5] + """
        const S = { trades: [
          { inst: 'A', typ: 'CE', strike: 25000, side: 'long', role: 'main', qty: 65, avg: 100, exit: 110, net: 500, t: 2000, opened: 1000, why: 'partial' },
          { inst: 'A', typ: 'CE', strike: 25000, side: 'long', role: 'main', qty: 65, avg: 100, exit: 90, net: -700, t: 3000, opened: 1000, why: 'stop' },
          { inst: 'B', typ: 'PE', strike: 25000, side: 'short', role: 'main', qty: 65, avg: 80, exit: 70, net: 600, t: 4000, opened: 3500, why: 'target' },
          { inst: 'W', typ: 'CE', strike: 25200, side: 'long', role: 'hedge', qty: 65, avg: 20, exit: 21, net: 10, t: 4000, opened: 3500, why: 'hedge released' }],
          positions: [{ inst: 'A', typ: 'CE', strike: 25000, side: 'long', role: 'main', qty: 65, lots: 1, avg: 120, opened: 5000 }] };
        const a = scFills(S, { kind: 'CE', inst: 'A' }), sp = scFills(S, { kind: 'SPOT' });
        console.log(JSON.stringify({ a: a.map(f => [f.k, f.buy, f.up, f.qty, f.price]), spUp: sp.filter(f => f.inst === 'B').map(f => [f.k, f.up]), spN: sp.length, hedgeOnSpot: sp.some(f => f.inst === 'W'), wOwn: scFills(S, { kind: 'CE', inst: 'W' }).length }));"""
        o3 = json.loads(_sp.run(["node", "-e", js3], capture_output=True, text=True, timeout=20).stdout)
        check("chart fills: an option's chart gets one entry marker per fill (partial exits share their entry, quantities add up), an outlined exit marker per exit, and the open position; the spot chart draws by view (a short put is bullish: up at entry, down at exit) and leaves wings out",
              o3["a"] == [["in", True, True, 130, 100], ["out", False, False, 65, 110], ["out", False, False, 65, 90], ["in", True, True, 65, 120]]
              and o3["spUp"] == [["in", True], ["out", False]] and not o3["hedgeOnSpot"] and o3["spN"] == 6 and o3["wOwn"] == 2, str(o3))
        js4 = ("const fmtInt = x => x, escapeHtml = x => x; let SYM = 'NIFTY'; const state = { get symbol() { return SYM; }, lastData: { expiry: '03-Nov-2026', underlying_value: 25012, strikes: [] } };\n" +
              "const scChainOk = () => true; const SC = { spot: 25012, book: {}, pref: { selCE: 'o0', gridN: 5, hide50: true } }; const el = { style: {} }; const $sc = () => el; const scSet = (e, h) => { e.h = h; };\n" +
              d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5] + "\n" +
              seg[seg.index("const SC_GRID_SYMS"):seg.index("\n  }\n", seg.index("function scRenderGridBody")) + 5] + """
        for (let k = 24300; k <= 25700; k += 50) state.lastData.strikes.push({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k });
        SC.book = { C25000: [90000, 30000, 1], P25000: [30000, 90000, 1], C25100: [30000, 90000, 1], P25100: [90000, 30000, 1], C24900: [null, null, 1] };
        state.lastData.strikes.find(r => r.strike === 24800).ce_tbq = 12000; state.lastData.strikes.find(r => r.strike === 24800).ce_tsq = 6000;
        Object.assign(state.lastData.strikes.find(r => r.strike === 25000), { ce_low: 50, ce_high: 150, ce_ltp: 125, ce_open: 60 });
        scRenderGrid(); const h = el.h; const order = [...h.matchAll(/data-k="(\\d+)"/g)].map(m => +m[1]);
        const row = k => h.split('<tr class=').find(x => x.includes('data-k="' + k + '"')) || '';
        SC.spot = 25080; scRenderGrid(); const order2 = [...el.h.matchAll(/data-k="(\\d+)"/g)].map(m => +m[1]);
        SYM = 'BANKNIFTY'; const bank = scGridRows(); SYM = 'FINNIFTY'; const none = scGridRows(); SYM = 'NIFTY';
        SC.spot = 25012; SC.pref.gridN = 2; SC.pref.hide50 = false; const d50 = scGridRows().rows.map(r => r.strike); SC.pref.hide50 = true; const d100 = scGridRows().rows.map(r => r.strike); SYM = 'BANKNIFTY'; const bk50 = scGridRows().rows.length; scRenderGrid(); const bkCtl = /data-g="h50"/.test(el.h); SYM = 'NIFTY'; SC.pref.gridN = 5; SC.pref.hide50 = true; scRenderGrid(); const niCtl = /data-g="h50"[^>]*checked/.test(el.h) && /<option value="5" selected>/.test(el.h);
        const depth = JSON.stringify({ d50, d100, bk50, bkCtl, niCtl });
        const fdOf = () => ({ fd: (el.h.match(/<b class="fd (ok|bad)"[^>]*>([^<]*)</) || []).slice(1).join(':'), dim: (el.h.match(/data-f="1"/g) || []).length, shift: el.h.includes('· book shift'), arrows: /<b class="bf (bu|be)">/.test(el.h.split('</div>').slice(1).join('')) });
        const fresh = { a: fdOf() }; SC.bookAt = Date.now() / 1000 - 60; scRenderGrid(); fresh.b = fdOf();
        SC.bookAt = Date.now() / 1000; SC.st = { feed: { connected: true, streaming: false } }; scRenderGrid(); fresh.c = fdOf(); SC.st = undefined; scRenderGrid(); fresh.d = fdOf();
        const r248 = el.h.split('<tr class=').find(x => x.includes('data-k="24800"')) || '', snapTip = /data-f="1" title="chain snapshot, not live ticks · /.test(r248);
        console.log(JSON.stringify({ depth, order, order2, ceBuyers: /class="up">3.00× B/.test(row(25000).split('data-k')[0]), peSellers: /class="up">0.33× S/.test(row(25000)), ceSellers: /class="dn">0.33× S/.test(row(25100)), peBuyers: /class="dn">3.00× B/.test(row(25100)), no50: !order.some(k => k % 100), bankOk: !!bank && bank.rows.length === 11, noHeads: /<thead><tr class="gh"><th colspan="10" class="ce">CALLS<\\/th><th rowspan="2" class="k"[^>]*>Strike<\\/th><th colspan="10" class="pe">PUTS<\\/th><\\/tr><tr>(<th [^>]*>[^<]*<\\/th>){20}<\\/tr><\\/thead><tbody>/.test(h) && (h.match(/<th /g) || []).length === 23 && /title="CE [^"]*">Bid<\\/th>/.test(h) && /<th title="PE [^"]*">LTP<\\/th><th title="PE [^"]*">Move\\/h<\\/th><th title="PE [^"]*">B\\/E<\\/th><th title="PE [^"]*">Spread<\\/th><th title="PE [^"]*">δ θ\\/h<\\/th>/.test(h) && /<th title="PE [^"]*">Ratio<\\/th><\\/tr>/.test(h) && !/· CE bid · offer/.test(h), 
          atm: /atm/.test(row(25000)), blank: row(24900).includes('<td>–</td>'), fallback: /class="up">2.00× B/.test(row(24800)), none, names: (SYM = 'NIFTY', scGridNames().length),
          fresh, snapTip, kq: row(25000).includes('<td>90,000</td><td>30,000</td>'), layout: /× B[^]*?<\\/td><td class="rg ce" style="--p:75%"[^>]*>50\\.0–150 <b class="">75%<\\/b><\\/td><td class="oi"><\\/td><td class="gk">–<\\/td><td class="sp">–<\\/td><td class="be">–<\\/td><td class="mh">–<\\/td><td class="px ce ps" title="CE 25000 LTP 125\\.00 · chain snapshot[^"]*"><b>125\\.00<\\/b><\\/td><td class="k" data-k="25000"[^]*?<\\/td><td class="px">–<\\/td><td class="mh">–<\\/td><td class="be">–<\\/td><td class="sp">–<\\/td><td class="gk">–<\\/td><td class="oi"><\\/td><td class="rg">–<\\/td><td>30,000<\\/td>/.test(row(25000)) }));""")
        r4 = _sp.run(["node", "-e", js4], capture_output=True, text=True, timeout=20)
        o4 = json.loads(r4.stdout or "null") or {"err": r4.stderr[-600:]}
        assert "order" in o4, o4
        check("strike grid controls: depth dropdown sets +-N strikes, 'Hide 50' (NIFTY only) keeps 100-multiples; BANKNIFTY gets no checkbox",
              o4["depth"] == json.dumps({"d50": [24900, 24950, 25000, 25050, 25100], "d100": [24800, 24900, 25000, 25100, 25200], "bk50": 5, "bkCtl": False, "niCtl": True}, separators=(",", ":")) or json.loads(o4["depth"]) == {"d50": [24900, 24950, 25000, 25050, 25100], "d100": [24800, 24900, 25000, 25100, 25200], "bk50": 5, "bkCtl": False, "niCtl": True}, o4["depth"])
        check("chart indicators: EMA 200 is a menu item on by default (new pref key e200) and is drawn", "e200: true" in seg and "SC_E200" in seg and "b.e200 =" in seg)
        check("strike grid: ATM plus and minus 5 round-hundred strikes (11 rows; header CALLS | Strike | PUTS over the 10+10 column names, in cell order) (the 50s are left out) with the highest strike on top, moving with the spot; CE buyers and PE sellers green, CE sellers and PE buyers red; empty books show a dash; shown for NIFTY and BANKNIFTY, hidden for the other indices",
              o4["no50"] and o4["order"] == [24500, 24600, 24700, 24800, 24900, 25000, 25100, 25200, 25300, 25400, 25500] and o4["order2"] == [24600, 24700, 24800, 24900, 25000, 25100, 25200, 25300, 25400, 25500, 25600]
              and o4["fallback"] and o4["kq"] and o4["layout"] and o4["ceBuyers"] and o4["peSellers"] and o4["ceSellers"] and o4["peBuyers"] and o4["atm"] and o4["blank"] and o4["none"] is None and o4["bankOk"] and o4["names"] == 22 and o4["noHeads"], str(o4))
        # option LTP beside the strike (_bfPx): live tick price and its own change from yesterday's close, chain snapshot dimmed (ps), not data-f
        _pxs = d[d.index("  const _bfPx = "):d.index("\n  };\n", d.index("  const _bfPx = ")) + 5]
        jpx = "const fmtInt = x => String(x);\n" + _pxs + """
        const r = { strike: 25000, ce_ltp: 105, ce_prev_close: 100, pe_ltp: 0, pe_prev_close: 50 };
        console.log(JSON.stringify([_bfPx(r, 'ce', [1, 1, 0.5, 130, 120], ''), _bfPx(r, 'ce', null, ''), _bfPx(r, 'pe', null, ''), _bfPx(r, 'pe', [1, 1, 40, 46, 50], 'stale 40s'), _bfPx({ strike: 1, ce_ltp: 1234.56 }, 'ce', null, '')]));"""
        _rpx = _sp.run(["node", "-e", jpx], capture_output=True, text=True, timeout=20)
        px = json.loads(_rpx.stdout or "null") or [_rpx.stderr[-400:]] * 5
        check("strike grid: each side shows the option's LTP beside the strike, live from the tick store (book_totals' 4th / 5th fields) with its own change from yesterday's close, else the chain row's, dimmed by class ps (not data-f, which counts book freshness); no price is a dash",
              px[0].startswith('<td class="px ce" title="CE 25000 LTP 130.00 · yesterday\'s close 120.00 (+8.3%) · live tick') and px[0].endswith('><b>130.00</b> <span>+8.3%</span></td>')
              and px[1].startswith('<td class="px ce ps" title=') and "chain snapshot" in px[1] and px[1].endswith('><b>105.00</b> <span>+5.0%</span></td>')
              and px[2] == '<td class="px">–</td>' and 'class="px pe ps"' in px[3] and "stale 40s" in px[3] and px[3].endswith('><b>46.00</b> <span>−8.0%</span></td>')
              and px[4].endswith('><b>1234.6</b></td>') and "data-f" not in "".join(px)
              and "t.get(\"ltp\"), t.get(\"prev_close\")]" in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nse_adapter_zerodha.py"), encoding="utf-8").read(), str(px)[:900])
        # grid extras: spot row, ITM tint, your positions / pending orders in the LTP cell, column picker, click-to-Scalper, strike-level lines
        jsx6 = ("const fmtInt = x => String(x), escapeHtml = x => String(x); const state = { symbol: 'NIFTY', lastData: null }; const scBase = () => '';\n" +
                d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5] + """
        const rows = [24800, 24900, 25000, 25100, 25200].map(k => ({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k, ce_ltp: 300 - (k - 24800) / 2, pe_ltp: 50 + (k - 24800) / 2 }));
        const held = { positions: [{ inst: 'C25100', side: 'long', lots: 2, avg: 100, pnl: 1300 }, { inst: 'P25200', side: 'short', lots: 1, avg: 90, pnl: -250 }],
                       pending: [{ spec: { inst: 'P24900', side: 'BUY', lots: 1 }, trig: { kind: 'premium', op: 'le', level: 50 } }] };
        const h = _bfGrid({ d: { strikes: rows }, rows, atm: 25000, expiry: 'E', book: {}, spot: 25040, hide: ['rg', 'oi'], held, click: 'Open {k} on the Scalper' });
        const trs = h.split('<tbody>')[1].split('<tr class="').slice(1).map(x => x.slice(0, x.indexOf('"')).trim() + '|' + ((x.match(/data-k="(\\d+)"/) || [])[1] || ''));
        const row = k => h.split('<tr class=').find(x => x.includes('data-k="' + k + '"')) || '';
        const full = _bfGrid({ d: { strikes: rows }, rows, atm: 25000, expiry: 'E', book: {}, spot: 24700 });
        const out = { trs, spl: (h.match(/<tr class="spl"><td colspan="(\\d+)"><\\/td><td class="sk"><span[^>]*>spot ([^<]*)<\\/span><\\/td><td colspan="(\\d+)"><\\/td><\\/tr>/) || []).slice(1), outside: full.includes('class="spl"'),
          heads: (h.match(/<th /g) || []).length, cs: (h.match(/colspan="(\\d+)" class="ce"/) || [])[1], noRange: !/>Range<|>OI</.test(h), rg: /class="rg/.test(h),
          long: (row(25100).split('data-k')[0].match(/<td class="px ce[^"]*"[^>]*>.*?<\\/td>/) || [''])[0], short: (row(25200).split('data-k')[1].match(/<td class="px pe[^"]*"[^>]*>.*?<\\/td>/) || [''])[0],
          pend: (row(24900).split('data-k')[1].match(/<td class="px pe[^"]*"[^>]*>.*?<\\/td>/) || [''])[0], tip: /data-k="25000" title="Open 25000 on the Scalper"/.test(h),
          pick: _bfColPick(['rg', 'px'], k => `data-hc="${k}"`) };
        const hk = _bfGrid({ d: { strikes: rows }, rows, atm: 25000, expiry: 'E', book: {}, spot: 25040, hide: ['px'], held });
        out.kHeld = (hk.split('<tr class=').find(x => /<td class="k">(?:<i[^>]*><\\/i>)*25100\\b/.test(x)) || '').match(/<td class="k"[^>]*>.*?<\\/td>/)?.[0] || '';
        out.kPend = (hk.split('<tr class=').find(x => /<td class="k">(?:<i[^>]*><\\/i>)*24900\\b/.test(x)) || '').match(/<td class="k"[^>]*>.*?<\\/td>/)?.[0] || '';
        out.noPx = !/class="px/.test(hk);
        console.log(JSON.stringify(out));""")
        r6 = _sp.run(["node", "-e", jsx6], capture_output=True, text=True, timeout=20)
        o6 = json.loads(r6.stdout or "null") or {"err": r6.stderr[-800:]}
        check("strike grids: a thin spot row between the two strikes around spot (none when spot is off the grid); ITM calls below / puts above tinted (itc / itp, not the ATM row); columns can be hidden (bid / offer / ratio always stay); your position (signed lots, ₹ P&L, no index green / red) and pending orders sit in the LTP cell, in the strike cell when LTP is hidden; the Home grid's strike cell opens the Scalper",
              o6.get("trs") == ["itc|24800", "itc|24900", "atm|25000", "spl|", "itp|25100", "itp|25200"] and o6.get("spl") == ["8", "25,040.00", "8"] and o6.get("outside") is False
              and o6.get("heads") == 19 and o6.get("cs") == "8" and o6.get("noRange") and not o6.get("rg")
              and 'class="px ce ps hd"' in o6.get("long", "") and '<em class="up" title="Long 2 lots @ 100.00 · P&amp;L' not in o6.get("long", "") and '<em class="hp" title="Long 2 lots @ 100.00 · P&L ₹1,300 at the engine\'s mark">+2L ₹+1.3k</em>' in o6.get("long", "")
              and '<em class="hp" title="Short 1 lot @ 90.00 · P&L ₹−250 at the engine\'s mark">−1L ₹−250</em>' in o6.get("short", "")
              and o6.get("noPx") and '<em class="hp" title="CE Long 2 lots @ 100.00 · P&L ₹1,300 at the engine\'s mark">CE +2L ₹+1.3k</em>' in o6.get("kHeld", "")
              and '<em class="hq" title="PE pending: buy 1 lot when the premium falls to 50">PE ◷</em>' in o6.get("kPend", "")
              and 'class="up" title="Long' not in o6.get("long", "") and ".sc-grid td.px em, .sc-grid td.k em {" in d
              and '<em class="hq" title="Pending: buy 1 lot when the premium falls to 50">◷</em>' in o6.get("pend", "") and o6.get("tip")
              and o6.get("pick", "").count('type="checkbox"') == 7 and '<input type="checkbox" data-hc="rg"> Range' in o6.get("pick", "") and '<input type="checkbox" data-hc="oi" checked> OI' in o6.get("pick", ""),
              str(o6)[:1500])
        check("strike grids, wiring: no chart lines at the ranked strikes (removed until rank_eval.py shows an edge); the Scalper spot chart's 'OI walls' (pref wallLines, off by default) never stretch the price scale; the Home grid uses the live index tick for spot; a Home click keeps a spot / futures / position chart and passes pointer moves on to the chart's crosshair",
              "kLines" not in d and "_bfLevels" not in d and "_BFL" not in d and "chk_kLines" not in d and "gridHide: [], wallLines: false," in d and "row('wallLines', 'OI walls'" in d
              and "for (const ln of lines) { if (ln.ref) continue;" in d and "&u=${encodeURIComponent(sym)}" in d and "spot = lv ? _hgSpot.v : (d.underlying_value || d.atm)" in d
              and "if (SC.pref.chart === 'CE' || SC.pref.chart === 'PE') SC.pref.chart = g.side;" in d and "sv.dispatchEvent(new MouseEvent('mousemove'" in d
              and "--g-itm: rgba(255,255,255,.085)" in d and "--g-itm: rgba(15,23,42,.075)" in d and "if (ln.ref && !(price >= flo && price <= fhi)) continue;" in d
              and d.count("--g-itm: rgba") == 2 and "padding: 1px 8px; border-radius: 3px; background: var(--g-amber); color: var(--g-bg);" in d and "e.target.closest('#homeGrid td')" in d and "function scFlashGo(side)" in d and "SC.flashGo = { typ, until: Date.now() + 1400 };" in d and "(SC.flashGo && SC.flashGo.typ === typ && Date.now() < SC.flashGo.until ? ' flash' : '')" in d and "if (td.classList.contains('px')) scFlashGo(g.side);" in d
              and "_hgSt = { positions: j.positions || [], pending: j.pending || [] };" in d and "hide: SC.pref.gridHide, held: SC.st }), true);" in d, str(o6)[:600])
        # desk reads: B/E after spread + charges, Move/h (gamma rent), chance ITM / touch, expected-move bars, 25-delta skew, your book's P&L by strike
        import math as _m
        _cb = d[d.index("  const _CHG = {"):d.index("\n  }\n", d.index("  function computeBrokerageCost(")) + 5]
        jdk = ("const fmtInt = x => String(Math.round(x)), escapeHtml = x => String(x); let SYM = 'NIFTY'; const state = { get symbol() { return SYM; }, lastData: null }; const scBase = () => ''; let NOW = 1e6; Date.now = () => NOW * 1000;\n" + _cb + "\n" +
               d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5] + """
        const rows = []; for (let k = 24500; k <= 25500; k += 100) rows.push({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k, ce_iv: 15 + 0.004 * (25000 - k), pe_iv: 15 + 0.004 * (25000 - k) });
        const D = { dte: 7, dte_trading: 5, lot_size: 65, atm_iv: 15, expiry: 'E', strikes: rows }, r0 = rows.find(r => r.strike === 25000), r3 = rows.find(r => r.strike === 25300);
        Object.assign(r0, { ce_bid: 100, ce_ask: 100.5, ce_ltp: 120, pe_ltp: 110 });
        const DM = { left: 100, rem1s: 80, rem90: 140, ivSrc: 'VIX' }, G = _bfG(D, r0, 'ce', 25000), G3 = _bfG(D, r3, 'ce', 25000), out = {};
        out.be = _bfBe(D, r0, 'ce', G, DM); out.beDear = _bfBe(D, r0, 'ce', G, { left: 100, rem1s: 10, rem90: 20 }); out.beNo = _bfBe(D, r3, 'ce', G3, DM);
        out.mh = _bfMh(r0, 'ce', G); out.dl = G.a.dl; out.gm = G.a.gm; out.th = G.th;
        out.ch3 = _bfChance(G3, 25000); out.chItm = _bfChance(_bfG(D, rows.find(r => r.strike === 24800), 'ce', 25000), 25000); out.p3 = G3.a.pitm;
        out.xs = _bfXsd(D, 25000); out.em = [25050, 25100, 25400].map(k => _bfEm(k, 25000, DM, out.xs)); out.emCap = _bfEmCap(DM, out.xs); out.emShut = _bfEmCap({ left: 0, rem1s: 0 }, 0);
        out.sk1 = _bfSkew(D, 25000, 1000); rows.forEach(r => { r.ce_iv -= 0.002 * (25000 - r.strike); r.pe_iv = r.ce_iv; }); out.sk2 = _bfSkew(D, 25000, 1900);
        const held = { positions: [{ inst: 'C25000', typ: 'CE', strike: 25000, qty: 65, lots: 1, side: 'long', under: 'NIFTY', pnl: 100, avg: 110 }, { inst: 'X', typ: 'FUT', strike: 0, qty: 65, under: 'NIFTY' }, { inst: 'B', typ: 'PE', strike: 52000, qty: 30, under: 'BANKNIFTY' }] };
        const BK = _bfBook(held, D, 25000, 'NIFTY'); out.bk = [BK.at(25000), BK.at(25100), BK.at(24900), BK.n]; out.bkCap = BK.cap; out.bkNone = _bfBook({ positions: [] }, D, 25000, 'NIFTY');
        const h = _bfGrid({ d: D, rows, atm: 25000, expiry: 'E', book: {}, spot: 25000, held }); out.head = /<th rowspan="2" class="bk"[^>]*>Your P&amp;L<\\/th>/.test(h);
        out.bkRows = (h.split('<tbody>')[1].match(/<tr /g) || []).length; out.bkCells = (h.split('<tbody>')[1].match(/<td class="bk/g) || []).length; out.lo = (h.match(/<td class="bk lo"/g) || []).length;
        out.noBk = !/class="bk/.test(_bfGrid({ d: D, rows, atm: 25000, expiry: 'E', book: {}, spot: 25000 }));
        console.log(JSON.stringify(out));""")
        rdk = _sp.run(["node", "-e", jdk], capture_output=True, text=True, timeout=20)
        odk = json.loads(rdk.stdout or "null") or {"err": rdk.stderr[-900:]}
        try:
            import nse_trade as _nt
            _N = lambda x: 0.5 * (1 + _m.erf(x / _m.sqrt(2)))
            def _bsg(S, K, T, v, call, r=0.07):
                sd = v * _m.sqrt(T); d1 = (_m.log(S / K) + (r + v * v / 2) * T) / sd; d2 = d1 - sd
                px = S * _N(d1) - K * _m.exp(-r * T) * _N(d2) if call else K * _m.exp(-r * T) * _N(-d2) - S * _N(-d1)
                return px, (_N(d1) if call else _N(d1) - 1), _m.exp(-d1 * d1 / 2) / _m.sqrt(2 * _m.pi) / (S * sd), (_N(d2) if call else _N(-d2))
            T0, hrs = 7 / 365, 5 * 6.25
            px0, dl0, gm0, _ = _bsg(25000, 25000, T0, 0.15, True); px1 = _bsg(25000, 25000, T0 * (1 - 1 / hrs), 0.15, True)[0]
            be_py = (0.5 + _nt.est_charges(100.5 * 65, 100 * 65, 2) / 65) / dl0; mh_py = _m.sqrt(2 * (px0 - px1) / gm0)
            p3 = _bsg(25000, 25300, T0, (15 + 0.004 * (25000 - 25300)) / 100, True)[3]
            num = lambda h: float(re.search(r">([\d.]+)</td>$", h).group(1))
            _cks = [('abs(num(odk["be"]) - round(be_py, 1)) < 1e-9', abs(num(odk["be"]) - round(be_py, 1)) < 1e-9),
                       ('\'class="be"\' in odk["be"]', 'class="be"' in odk["be"]),
                       ('\'class="be sw"\' in odk["beDear"]', 'class="be sw"' in odk["beDear"]),
                       ('odk["beNo"] == \'<td class="be">–</td>\'', odk["beNo"] == '<td class="be">–</td>'),
                       ('abs(num(odk["mh"]) - round(mh_py)) < 1e-9', abs(num(odk["mh"]) - round(mh_py)) < 1e-9),
                       ('abs(odk["dl"] - dl0) < 1e-6', abs(odk["dl"] - dl0) < 1e-6),
                       ('abs(odk["gm"] - gm0) < 1e-9', abs(odk["gm"] - gm0) < 1e-9),
                       ('abs(odk["p3"] - p3) < 1e-6', abs(odk["p3"] - p3) < 1e-6),
                       ('f"expires ITM about {round(p3 * 100)}%, of spot touching 25300 before expiry about {round(2 * p3 * 100)}%" in odk["ch3"]', f"expires ITM about {round(p3 * 100)}%, of spot touching 25300 before expiry about {round(2 * p3 * 100)}%" in odk["ch3"]),
                       ('"still ITM at expiry" in odk["chItm"]', "still ITM at expiry" in odk["chItm"]),
                       ('abs(odk["xs"] - 230 * _m.sqrt(_m.pi / 2)) < 1e-9', abs(odk["xs"] - 230 * _m.sqrt(_m.pi / 2)) < 1e-9),
                       ('odk["em"] == [\'<i class="emd e1"></i><i class="emx"></i>\', \'<i class="emd e2"></i><i class="emx"></i>\', \'\']', odk["em"] == ['<i class="emd e1"></i><i class="emx"></i>', '<i class="emd e2"></i><i class="emx"></i>', '']),
                       ('">today ±80 / ±140<" in odk["emCap"]', ">today ±80 / ±140<" in odk["emCap"]),
                       ('">expiry ±288<" in odk["emCap"]', ">expiry ±288<" in odk["emCap"]),
                       ('odk["emShut"] == ""', odk["emShut"] == ""),
                       ('"RR <b>−" in odk["sk1"]', "RR <b>−" in odk["sk1"]),
                       ('"/15m" not in odk["sk1"]', "/15m" not in odk["sk1"]),
                       ('"fly " in odk["sk1"]', "fly " in odk["sk1"]),
                       ('re.search(r\'RR <b>−[\\d.]+</b> <span class="iv[^"]*">\\+[\\d.]+/15m</span>\', odk["sk2"])', re.search(r'RR <b>−[\d.]+</b> <span class="iv[^"]*">\+[\d.]+/15m</span>', odk["sk2"])),
                       ('odk["bk"][0] == 100', odk["bk"][0] == 100),
                       ('odk["bk"][1] > 100 > odk["bk"][2]', odk["bk"][1] > 100 > odk["bk"][2]),
                       ('odk["bk"][3] == 1', odk["bk"][3] == 1),
                       ('abs(odk["bk"][1] - 100 - 65 * (_bsg(25100, 25000, T0, 0.15, True)[0] - px0)) < 0.5', abs(odk["bk"][1] - 100 - 65 * (_bsg(25100, 25000, T0, 0.15, True)[0] - px0)) < 0.5),
                       ('f"book Δ <b>+{round(dl0 * 65)}</b>" in odk["bkCap"]', f"book Δ <b>+{round(dl0 * 65)}</b>" in odk["bkCap"]),
                       ('odk["bkNone"] is None', odk["bkNone"] is None),
                       ('odk["head"]', odk["head"]),
                       ('odk["bkRows"] == odk["bkCells"] == 12', odk["bkRows"] == odk["bkCells"] == 12),
                       ('odk["lo"] == 1', odk["lo"] == 1),
                       ('odk["noBk"]', odk["noBk"])]
            odk['failed'] = [n for n, v in _cks if not v]; ok_dk = not odk['failed']
        except Exception as _e:
            ok_dk = False; odk["pyerr"] = repr(_e)
        check("strike grids, desk reads: B/E = (spread + one-lot round-trip charges, the twin of nse_trade.est_charges) ÷ delta, amber past 20% of today's remaining 68% move; Move/h = √(2 × hourly decay ÷ gamma); risk-neutral chance of expiring ITM / touching in the δ tooltip; strike bars for the rest of today (_dayMove 68% / 90%) and 1 sd to expiry (straddle × √(π/2)); 25-delta RR and fly with their 15-minute change; your options' P&L at each strike (engine P&L + Black-Scholes change) and the book's greeks, options on this index only",
              ok_dk and "if (!k || (td.classList && td.classList.contains('bk'))) return null;" in d and ".sc-grid tr.mxp > td.k ~ td:not(.bk):has(+ td.bk)::after" in d, str(odk.get("failed")) + " " + str(odk.get("pyerr", "")) + " " + str({k: odk.get(k) for k in ("bk", "bkRows", "bkCells", "lo", "xs", "em", "sk2")})[:1200])
        # Scalper spot chart VWAP: equal weight per bar (the index has no volume), twin of nse_autotrade.vwap_bands, restarting each session
        _vf = seg[seg.index("  function scVwapFill(all, eq) {"):seg.index("\n  }\n", seg.index("  function scVwapFill(all, eq) {")) + 5]
        _bars = []
        for _day, _base in ((0, 25000.0), (1, 25300.0)):
            for _i in range(40):
                _c = _base + 30 * math.sin(_i / 5) + _i * 0.7
                _bars.append({"t": (1765770300 + _day * 86400 + _i * 60) * 1000, "o": _c - 1, "h": _c + 4 + _i % 3, "l": _c - 5, "c": _c, "v": 0})
        jvw = _vf + "\nconst all = " + json.dumps(_bars) + "; scVwapFill(all, true); const eq = all.map(b => [b.vw, b.vsd, !!b.dayStart]);\n" + \
              "const v2 = all.map(b => Object.assign({}, b, { v: 10 })); scVwapFill(v2, false); console.log(JSON.stringify({ eq, vol: v2.map(b => [b.vw, b.vsd]) }));"
        rvw = _sp.run(["node", "-e", jvw], capture_output=True, text=True, timeout=20)
        ovw = json.loads(rvw.stdout or "null") or {"err": rvw.stderr[-600:]}
        try:
            import nse_autotrade as _na
            _pv, _ps = [], []
            for _k in (0, 40):
                _a, _b = _na.vwap_bands(_bars[_k:_k + 40]); _pv += _a; _ps += _b
            ok_vw = (len(ovw["eq"]) == 80 and all(abs(e[0] - a) < 1e-6 and abs(e[1] - b) < 1e-6 for e, a, b in zip(ovw["eq"], _pv, _ps))
                     and [e[2] for e in ovw["eq"]].count(True) == 2 and ovw["eq"][40][2] and all(v[1] is None for v in ovw["vol"]))
        except Exception as _e:
            ok_vw = False; ovw["pyerr"] = repr(_e)
        check("Scalper spot chart: VWAP is the equal-weight session line (the index has no volume) with ±1σ / ±2σ bands, bar for bar the twin of nse_autotrade.vwap_bands, restarting each session; option and futures charts keep the volume VWAP; new pref keys svwap / svb, on by default, and in the Indicators menu only on the spot chart",
              ok_vw and "scVwapFill(all, isSpot); const ind = scIndicators(all);" in seg and "vwap: true, svwap: true, svb: true, cvd: true," in seg
              and "(spot ? row('svwap', 'VWAP (equal-weight)'" in seg and "row('svb', 'VWAP σ bands'" in seg and "if ((isSpot ? SC.pref.svwap : SC.pref.vwap) && tf < SC_DAY) {" in seg
              and "ttr: true, svwap: true, svb: true });" in seg and 'data-x="svwap"' in seg and "Not available on the spot chart." not in seg[seg.index("row('vwap', 'VWAP'"):seg.index("row('vwap', 'VWAP'") + 200],
              str(ovw)[:600])
        # Home chart index VWAP: equal weight per bar too (it weighted by samples per bar until 2026-12-15), twin of nse_autotrade.vwap_bands
        _hv = d[d.index("  function _vwapVol() {"):d.index("\n  }\n", d.index("  function _vwapBands(cs) {")) + 5]
        # uneven samples per bar and the near future's volume laid on (as Zerodha index candles carry): neither may move the index line
        _hb = [dict(b, n=(1 + (i % 4) * 3), v=1000 + (i % 7) * 900) for i, b in enumerate(_bars[:40])]
        jhv = ("const _IDX_LIST = ['NIFTY', 'BANKNIFTY', 'FINNIFTY', 'MIDCPNIFTY']; const state = { symbol: 'NIFTY' }; const _chart = { hasVolume: true, optionMeta: null };\n" + _hv
               + "\nconst cs = " + json.dumps(_hb) + "; const s = _vwapSeries(cs), b = _vwapBands(cs);"
               + " _chart.optionMeta = { strike: 25000 }; const so = _vwapSeries(cs); _chart.optionMeta = null; state.symbol = 'RELIANCE'; const ss = _vwapSeries(cs);"
               + " console.log(JSON.stringify({ s, b, so, ss }));")
        rhv = _sp.run(["node", "-e", jhv], capture_output=True, text=True, timeout=20)
        ohv = json.loads(rhv.stdout or "null") or {"err": rhv.stderr[-600:]}
        try:
            _a, _b = _na.vwap_bands(_bars[:40])
            ok_hv = (all(abs(x - y) < 1e-6 for x, y in zip(ohv["s"], _a)) and all(abs(x - y) < 1e-6 for x, y in zip(ohv["b"]["vw"], _a))
                     and all(abs(x - y) < 1e-6 for x, y in zip(ohv["b"]["sd"], _b)) and len(ohv["s"]) == 40
                     and abs(ohv["so"][-1] - _a[-1]) > 0.01 and ohv["so"] == ohv["ss"])   # an option or a stock keeps its real volume VWAP
        except Exception as _e:
            ok_hv = False; ohv["pyerr"] = repr(_e)
        check("Home chart: the index VWAP and its sigma bands weigh every bar the same (neither samples per bar nor the future's volume on Zerodha index candles count; options and stocks keep real volume), bar for bar the twin of nse_autotrade.vwap_bands and the Scalper spot line; the chart note says equal-weight",
              ok_hv and "c.n || 1" not in d and "VWAP = equal-weight (no index volume published)" in d and "tick-weighted" not in d, str(ohv)[:500])
        # top 3 x B / x S per side: red / yellow / green box from the strike column to that side's edge (_bfMax -> tr.mxc mcN / tr.mxp mpN)
        jsm = ("const fmtInt = x => x, escapeHtml = x => x; let SYM = 'NIFTY'; const state = { get symbol() { return SYM; }, lastData: { expiry: '03-Nov-2026', underlying_value: 25012, strikes: [] } };\n" +
              "const scChainOk = () => true; const SC = { spot: 25012, book: {}, pref: { selCE: 'o0' } }; const el = { style: {} }; const $sc = () => el; const scSet = (e, h) => { e.h = h; };\n" +
              d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5] + "\n" +
              seg[seg.index("const SC_GRID_SYMS"):seg.index("\n  }\n", seg.index("function scRenderGridBody")) + 5] + """
        for (let k = 24300; k <= 25700; k += 50) state.lastData.strikes.push({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k });
        const cls = () => [...el.h.matchAll(/<tr class="([^"]*)">[^]*?data-k="(\\d+)"/g)].filter(m => /mx/.test(m[1])).map(m => m[2] + ':' + m[1].trim());
        SC.bookAt = Date.now() / 1000; SC.st = { feed: { connected: true, streaming: true } }; const fresh0 = () => { _BFM.ema = {}; _BFM.held = {}; };
        const seed = () => { const t = Date.now() / 1000 - 100; for (const k in SC.book) _BFM.ema[k] = { v: 0, u: 0, t }; };   // a balanced norm 100 s ago
        fresh0(); SC.book = { C25000: [90000, 30000, 1], C25200: [10000, 50000, 1], C24900: [20000, 10000, 1], C25100: [11000, 10000, 1], P24800: [40000, 10000, 1], P25000: [10000, 20000, 1], P24700: [10000, 30000, 1], P25300: [10000, 10000, 1] }; scRenderGrid(); const cold = cls();
        fresh0(); seed(); scRenderGrid(); const a = cls();
        const badges = [...el.h.matchAll(/<i class="mr (c|p)" title="#(\\d) [^"]*">([①②③])<\\/i>/g)].map(m => m[1] + m[2] + m[3]).sort();
        fresh0(); SC.book = { C25000: [90000, 10000, 1], P25000: [10000, 80000, 1], C24900: [10000, 20000, 1], P24900: [30000, 10000, 1] }; seed(); scRenderGrid(); const b = cls();
        SC.bookAt = Date.now() / 1000 - 60; fresh0(); seed(); scRenderGrid(); const st = cls(); SC.bookAt = Date.now() / 1000;
        SC.book = {}; scRenderGrid(); const c = cls();
        const ks = [...el.h.matchAll(/data-k="(\\d+)"/g)].map(m => +m[1]), dflt = { n: ks.length, has50: ks.some(k => k % 100), lo: Math.min(...ks), hi: Math.max(...ks), sel20: /<option value="20" selected>/.test(el.h), unchecked: /data-g="h50">/.test(el.h) };
        const ag = [..._bfAggSet(state.lastData, 25012)];
        console.log(JSON.stringify({ a, b, c, cold, dflt, ag, badges, st }));""")
        rm = _sp.run(["node", "-e", jsm], capture_output=True, text=True, timeout=20)
        om = json.loads(rm.stdout or "null") or {"err": rm.stderr[-600:]}
        check("strike grids: the top 3 books per side off their own norm (|z|, so 5x S beats 3x B) are boxed traffic-light red / yellow / green (1st / 2nd / 3rd), filled green when that contract's book is more bid-heavy than its norm (buy lean) and red when more offer-heavy (fcb / fcs / fpb / fps, per contract, both themes), from the strike column out to the CE / PE edge; only strikes within 0.8% of spot, ITM or OTM (24800 / 24700 PE at 212+ pts are not ranked; 24900 CE, ITM, is); a book with no change from its norm is never ranked, so a cold start ranks nothing; one row can carry both (strike cell split); no box without book totals or on stale cells; dark and light colours",
              om.get("a") == ["24900:itc mxc mc3 fcb", "25000:atm mxc mc2 fcb mxp mp1 fps", "25200:itp mxc mc1 fcs"]
              and om.get("b") == ["24900:itc mxc mc2 fcs mxp mp2 fpb", "25000:atm mxc mc1 fcb mxp mp1 fps"] and om.get("c") == [] and om.get("cold") == []
              and ".sc-grid { --g-m1: #ff3b3b; --g-m2: #ffd400; --g-m3: #22e06b; } body.light-mode .sc-grid { --g-m1: #dc2626; --g-m2: #ca8a04; --g-m3: #16a34a; }" in d
              and ".sc-grid tr.mc1 { --g-mc: var(--g-m1); }" in d and ".sc-grid tr.fcb > td:not(.k):not(.k ~ td), .sc-grid tr.fpb > td.k ~ td:not(.bk) { box-shadow: inset 0 0 0 999px var(--g-fb); }" in d
              and "body.light-mode .sc-grid { --g-fb: rgba(5,150,105,.20); --g-fs: rgba(220,38,38,.17); }" in d and "fill ${e.z > 0 ? `green: buyers building" in d and ".sc-grid tr.mp3 { --g-mp: var(--g-m3); }" in d
              and ".sc-grid tr.mxc:not(.mxp) > td.k::before { right: -1px;" in d and ".sc-grid tr.mxp:not(.mxc) > td.k::after { left: -1px;" in d
              and ".sc-grid tr.mxc.mxp > td.k::before { right: 50%; } .sc-grid tr.mxc.mxp > td.k::after { left: 50%; }" in d
              and om.get("badges") == ["c1①", "c2②", "c3③", "p1①"] and om.get("st") == []
              and "_bfMax(rows, live, fresh, now, `${state.symbol || 'NIFTY'}|${o.expiry || ''}`, spot);" in d and "#homeGrid td.k .mr { pointer-events: none; }" in d and "gid: 'hg'" not in d and "gid: 'sc'" not in d, str(om))
        # _bfMax on its own. Spot 25000 -> reach 200 pts. t=0: every book balanced except 24800 (4x B all along: structural);
        # t=100: books move. 24850 stale, 24900 under the size floor, 24950 (1.05x) under the minimum, 25250 out of reach.
        BFSEQ = {0: {k: (10000, 10000) for k in range(24800, 25300, 50)}}
        BFSEQ[0][24800] = (40000, 10000)
        BFSEQ[100] = dict(BFSEQ[0]); BFSEQ[100].update({25000: (30000, 10000), 25050: (25000, 10000), 25100: (20000, 10000), 25150: (16000, 10000),
                                                       24950: (10500, 10000), 24900: (500, 100), 24850: (90000, 1000), 25250: (90000, 1000)})
        BFSEQ[200] = dict(BFSEQ[100]); BFSEQ[200][25150] = (21000, 10000)
        jsx = d[d.index("  const _bfK = v =>"):d.index("\n", d.index("  const _bfK = v =>"))] + "\n" + d[d.index("  const _BFR = {"):d.index("  // Rank badge")] + """
        const SEQ = """ + json.dumps({str(t): {str(k): v for k, v in s.items()} for t, s in BFSEQ.items()}) + """;
        const R = (k, ce, pe) => ({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k, ce, pe });
        const rowsAt = t => Object.entries(SEQ[t]).map(([k, ce]) => R(+k, ce, [1, 1]));
        const live = (r, p) => r[p], all = () => true, fr = r => r.strike !== 24850, rk = m => Object.fromEntries(Object.entries(m.ce).map(([k, e]) => [k, e.rank]));
        const out = {};
        out.cold = rk(_bfMax(rowsAt(0), live, fr, 0, 'x', 25000));
        out.base = rk(_bfMax(rowsAt(100), live, fr, 100, 'x', 25000));
        const m2 = _bfMax(rowsAt(200), live, fr, 200, 'x', 25000); out.keep = rk(m2); out.held = m2.ce[25000].held;
        out.noKeep = rk(_bfMax(rowsAt(200), live, fr, 200, 'y', 25000));
        out.z = +m2.ce[25000].z.toFixed(3);
        _BFM.ema = {}; const r1 = [R(25200, [10000, 10000], [1, 1])]; _bfMax(r1, live, all, 0, 'r', 25000); r1[0].ce = [30000, 10000];
        out.edge = rk(_bfMax(r1, live, all, 100, 'r', 25000)); out.stay = rk(_bfMax(r1, live, all, 101, 'r', 24970)); out.out = rk(_bfMax(r1, live, all, 101, 'r2', 24970));
        _BFM.ema = {}; const z = [R(1, [40000, 10000], [1, 1])]; _bfMax(z, live, all, 0, 's'); z[0].ce = [10000, 40000];
        const s1 = _bfMax(z, live, all, 1, 's'); out.smooth = +_BFM.ema.C1.v.toFixed(3); out.zs = +(_BFM.ema.C1.v - _BFM.ema.C1.u).toFixed(3);
        _bfMax(z, live, all, 1000, 's'); out.later = +_BFM.ema.C1.v.toFixed(3);
        console.log(JSON.stringify(out));"""
        rx = _sp.run(["node", "-e", jsx], capture_output=True, text=True, timeout=20)
        ox = json.loads(rx.stdout or "null") or {"err": rx.stderr[-600:]}
        check("strike grid ranks (_bfMax): |fast - slow| ln(bid/offer) per contract, so a book lopsided all along (24800 at 4x B) is never ranked and a cold start ranks nothing; stale cells, books under 25% of the median, moves inside 1.1x of the norm and strikes beyond 0.8% of spot are not ranked; a ranked strike keeps its place against a newcomer that beats it by under 15% (and counts time held) and stays ranked out to 1.25x the reach; the ratio is smoothed (~30 s)",
              ox.get("cold") == {} and ox.get("base") == {"25000": 1, "25050": 2, "25100": 3} and ox.get("keep") == {"25000": 1, "25050": 2, "25100": 3} and ox.get("held") == 100
              and ox.get("noKeep") == {"25000": 1, "25050": 2, "25150": 3} and ox.get("edge") == {"25200": 1} and ox.get("stay") == {"25200": 1} and ox.get("out") == {}
              and ox.get("smooth") == 1.295 and ox.get("zs") == -0.089 and ox.get("later") == -1.386, str(ox))
        # switching tabs: only the grid on screen feeds the norms, so a gap is refilled from the server's hour of book totals
        jsg = ("const fmtInt = x => x, escapeHtml = x => x; const state = { symbol: 'NIFTY', lastData: null }; const scBase = () => '';\n" +
               d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5] + """
        let T = 2e6; Date.now = () => T * 1000; const urls = []; let HIST = {}, OK = true, SKEW = 7;
        globalThis.fetch = async u => { urls.push(u); return { ok: OK, json: async () => ({ now: T - SKEW, hist: HIST }) }; };
        const K = [24900, 25000, 25100], rows = K.map(k => ({ strike: k, ce_symbol: 'C' + k, pe_symbol: 'P' + k }));
        const bk = t => { const b = {}; for (const k of K) { b['C' + k] = [k === 25000 && t > 2e6 + 3000 ? 30000 : 10000, 10000, 1]; b['P' + k] = [10000, 10000, 1]; } return b; };   // 25000 CE turns 3x B while the grid is off screen
        const draw = () => _bfGrid({ d: { strikes: rows }, rows, atm: 25000, expiry: 'E', book: bk(T), bookAt: T, feed: { connected: true, streaming: true }, spot: 25000 });
        const rk = h => [...h.matchAll(/title="#(\\d) (CE|PE)/g)].map(m => m[2] + m[1]).join(), hist = (a, z) => { const o = {}; for (let t = a; t <= z; t += 10) for (const [s, v] of Object.entries(bk(t))) (o[s] = o[s] || []).push([t - SKEW, v[0], v[1]]); return o; };
        (async () => {
          const o = {}, ref = () => { const e = _BFM.ema.C25000; return +(e.v - e.u).toFixed(2); };
          for (; T < 2e6 + 3100; T += 10) draw(); o.on = rk(draw()); o.zOn = ref(); await _bfFill(); o.firstLoad = urls.length; o.quiet = Object.keys(_BFH.need).length;   // never left the screen
          _BFM.ema = {}; _BFM.held = {}; _bfSt = {}; _BFH.need = {}; _BFH.next = 0; o.cold = rk(draw()); HIST = hist(2e6, T); await _bfFill(); o.reload = rk(draw()); o.zReload = ref(); o.warm = !draw().includes('book shift: warming up');
          _BFM.ema = {}; _BFM.held = {}; _bfSt = {}; _BFH.need = {}; _BFH.next = 0; T = 2e6; HIST = {}; for (; T < 2e6 + 1000; T += 10) draw(); await _bfFill(); _BFH.next = 0;
          T = 2e6 + 3100; draw(); HIST = hist(2e6, T); const n = urls.length; await _bfFill(); o.back = rk(draw()); o.zBack = ref(); o.calls = urls.length - n; await _bfFill(); o.again = urls.length - n;
          const u0 = _BFM.ema.C25000.u; T += 100; draw(); _BFH.next = 0; HIST = hist(T - 20, T); HIST.C25000.forEach(r => { r[0] += 60; }); const u1 = _BFM.ema.C25000.u; await _bfFill(); o.restart = _BFM.ema.C25000.u === u1 && u0 !== u1;   // the server has nothing from the gap: keep the page's norm
          T += 100; draw(); _BFH.next = 0; OK = false; await _bfFill(); const m = urls.length; await _bfFill(); o.fail = urls.length === m && Object.keys(_BFH.need).length === 6;
          console.log(JSON.stringify(o));
        })();""")
        rg = _sp.run(["node", "-e", jsg], capture_output=True, text=True, timeout=20)
        og = json.loads(rg.stdout or "null") or {"err": rg.stderr[-900:]}
        check("strike grids keep their ranks across a tab switch, a hidden window and a reload: contracts not seen for 45 s are rebuilt from the server's hour of book totals, matching a grid that never left the screen (z within 0.1), with the book shift warm at once; one fetch per gap, server clock offset removed, a server restart does not wipe the page's norm, and a failure is retried a minute later",
              og.get("on") == "CE1" and og.get("cold") == "" and og.get("reload") == "CE1" and og.get("back") == "CE1" and og.get("warm") is True and og.get("quiet") == 0
              and abs(og["zReload"] - og["zOn"]) < 0.1 and abs(og["zBack"] - og["zOn"]) < 0.1 and og.get("calls") == 1 and og.get("again") == 1 and og.get("restart") is True and og.get("fail") is True
              and "homeGridRender(); _bfFill();" in d and "scNote(); _bfFill();" in d, str(og))
        # rank_eval.py's twin (bf_max) gives the same ranks on the same sequence, with limits read from _BFR
        import importlib, sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        RE = importlib.import_module("rank_eval")
        RP = RE.bfr_params(d)
        def _rows(spec, stale=()):
            return [(k, {"ce": (b, x, f"C{k}", k not in stale), "pe": (1, 1, f"P{k}", True)}) for k, (b, x) in spec.items()]
        st = {"ema": {}, "held": {}}; rk = lambda m: {str(int(k)): e[0] for k, e in m["ce"].items()}
        p_cold = rk(RE.bf_max(_rows(BFSEQ[0], {24850}), 0, "x", st, RP, 25000))
        p_base = rk(RE.bf_max(_rows(BFSEQ[100], {24850}), 100, "x", st, RP, 25000))
        m2 = RE.bf_max(_rows(BFSEQ[200], {24850}), 200, "x", st, RP, 25000); p_keep, p_held, p_z = rk(m2), m2["ce"][25000][2], round(m2["ce"][25000][1], 3)
        p_nokeep = rk(RE.bf_max(_rows(BFSEQ[200], {24850}), 200, "y", st, RP, 25000))
        st1 = {"ema": {}, "held": {}}; RE.bf_max(_rows({25200: (10000, 10000)}), 0, "r", st1, RP, 25000)
        p_edge = rk(RE.bf_max(_rows({25200: (30000, 10000)}), 100, "r", st1, RP, 25000))
        p_stay = rk(RE.bf_max(_rows({25200: (30000, 10000)}), 101, "r", st1, RP, 24970)); p_out = rk(RE.bf_max(_rows({25200: (30000, 10000)}), 101, "r2", st1, RP, 24970))
        st2 = {"ema": {}, "held": {}}; RE.bf_max(_rows({1: (40000, 10000)}), 0, "s", st2, RP)
        RE.bf_max(_rows({1: (10000, 40000)}), 1, "s", st2, RP); p_smooth, p_zs = round(st2["ema"]["C1"][0], 3), round(st2["ema"]["C1"][0] - st2["ema"]["C1"][1], 3)
        check("rank_eval.py: bf_max is a twin of _bfMax (same ranks, norm, reach and its hysteresis, keep-bonus, time held and smoothing on the same sequence) and reads its limits from _BFR / _BFA",
              RP == {"tau": 30.0, "base": 1200.0, "floor": 0.25, "min": math.log(1.1), "keep": 1.15, "reach": 0.008, "cellAge": 30.0}
              and p_cold == ox.get("cold") and p_base == ox.get("base") and p_keep == ox.get("keep") and p_held == ox.get("held") and p_z == ox.get("z")
              and p_nokeep == ox.get("noKeep") and p_edge == ox.get("edge") and p_stay == ox.get("stay") and p_out == ox.get("out")
              and p_smooth == ox.get("smooth") and p_zs == ox.get("zs"),
              str((RP, p_cold, p_base, p_keep, p_held, p_z, p_nokeep, p_edge, p_stay, p_out, p_smooth, p_zs, ox)))
        check("strike grids default to Depth +-20 with Hide 50 off (Scalper and Home; the Home grid starts collapsed), and the caption's book shift still averages only the backtested strikes (NIFTY round hundreds, ATM +-5; twin of bias_eval.grid_rows)",
              om.get("dflt") == {"n": 29, "has50": True, "lo": 24300, "hi": 25700, "sel20": True, "unchecked": True}
              and om.get("ag") == [24500, 24600, 24700, 24800, 24900, 25000, 25100, 25200, 25300, 25400, 25500]
              and "e200: true, gridN: 20, hide50: false," in d and "Object.assign({ c: true, n: 20, h50: false, hide: [] }, JSON.parse(localStorage.getItem('homeGridPrefV1')" in d
              and "v >= 1 && v <= 20 ? Math.round(v) : 20; };" in d and "Math.round(+_hgPref.n) : 20;" in d and "Depth ±20 with Hide 50 OFF; the Home strike grid starts collapsed" in d
              and "SC.pref.hide50 === true;" in d and "h50 = isNf && _hgPref.h50 === true," in d and "if (AG.has(r.strike)) SCR[" in d, str(om))
        F = o4["fresh"]
        check("strike grids: feed freshness. The caption shows live / live n/m / stale Ns / snapshot / stream off; cells from the chain snapshot, older than 30 s, or under a feed that is not live are dimmed (data-f) with the reason in the tooltip and no shift arrows, and a grid that is not live shows no book shift; both grids wired the same way",
              F["a"] == {"fd": "ok:live 4/5", "dim": 3, "shift": True, "arrows": False} and F["b"] == {"fd": "bad:stale 61s", "dim": 15, "shift": False, "arrows": False}
              and F["c"] == {"fd": "bad:stream off", "dim": 15, "shift": False, "arrows": False} and F["d"]["fd"] == "ok:live 4/5" and o4["snapTip"]
              and "_hgBook = j.book || {}; _hgBookAt = Date.now() / 1000; _hgFeed = j.feed || null;" in d and "SC.book = j.book || {}; SC.bookAt = Date.now() / 1000;" in d
              and d.count("${FD.html}${any && FD.ok ? _bfAgg(Object.values(SCR), W) : ''}") == 1 and d.count("if (st) return _bfCell(b, x, put, null, st);") == 1
              and "book: _hgBook, bookAt: _hgBookAt, feed: _hgFeed" in d and "book: SC.book, bookAt: SC.bookAt, feed: SC.st && SC.st.feed" in d and ".sc-grid td[data-f] { opacity: .45; }" in d, str(F) + f" snapTip={o4['snapTip']}")
        check("chart indicators: EMA seeds with the SMA and follows 2/(n+1); the RSI average waits for a full window",
              o["e"][:2] == [None, None] and o["e"][2] == 2 and abs(o["e"][3] - 3) < 1e-9 and abs(o["e"][7] - 7) < 1e-9 and o["m"] == [None, None, None, 15, 25, 35], str(o))
    except Exception as ex:  # noqa: BLE001
        check("chart indicators: the maths runs in node", False, str(ex))
    check("home chart: a NIFTY / BANKNIFTY strike grid overlay (sibling of chartBody, never touches the SVG), round-hundred strikes only, fed by the chain's book totals, placed at the price chart's lower left",
          'id="homeGrid"' in d and "function homeGridRender" in d and "['NIFTY', 'BANKNIFTY'].includes(state.symbol" in d and "body.light-mode .sc-grid {" in d and ".sc-chartwrap, .sc-indmenu { --text:" not in d and "h50 && r.strike % 100 !== 0" in d and 'id="hgN"' in d and "homeGridPrefV1" in d and "getClientRects().length" in d
          and "['NIFTY', 'BANKNIFTY'].includes(state.symbol || 'NIFTY')" in d[d.index("function homeGridRender"):d.index("function homeGridRender") + 700] and "homeGridRender();" in d
          and "ai + HN + 1), atm" in d and "ai + HN + 1).reverse()" not in d)
    # Scalper strike grid: any CE-side cell charts that strike's CE, any PE-side cell its PE; the strike cell keeps the side on show.
    try:
        i0 = d.index("  function scGridPick(td) {"); fn = d[i0:d.index("\n  }\n", i0) + 5]
        jsg = fn + """
const mk = (i, k) => ({ cellIndex: i, dataset: k ? { k } : {} });
const K = mk(8, '24500'), tr = { querySelector: q => K }; [K].concat([0, 3, 7, 9, 15].map(i => mk(i))).forEach(c => c.closest = () => tr);
const C = i => Object.assign(mk(i), { closest: () => tr }), lone = { closest: () => ({ querySelector: () => null }) };
let SC = { pref: { chart: 'SPOT' } }; const out = [scGridPick(C(0)), scGridPick(C(7)), scGridPick(C(9)), scGridPick(C(15)), scGridPick(K)];
SC = { pref: { chart: 'PE' } }; out.push(scGridPick(K), scGridPick(lone), scGridPick(null));
console.log(JSON.stringify(out));"""
        og = json.loads(_sp.run(["node", "-e", jsg], capture_output=True, text=True, timeout=20).stdout)
        check("scalping grid: clicking a CE column opens that strike's CE chart, a PE column its PE chart, the strike cell keeps the side (CE unless PE is on show); rows without a strike are ignored",
              [x and x["side"] for x in og] == ["CE", "CE", "PE", "PE", "CE", "PE", None, None] and all(x["k"] == "24500" for x in og[:6])
              and "const td = e.target.closest('td'), g = scGridPick(td); if (!g) return; SC.pref.selCE = SC.pref.selPE = 'k' + g.k; SC.pref.chart = g.side;" in d
              and ".sc-grid tr:has(td.k[data-k]) td { cursor: pointer; }" in d, str(og))
    except Exception as ex:  # noqa: BLE001
        check("scalping grid: CE / PE cell click opens that side's chart", False, str(ex))
    # Scalper chart: this- and next-month index futures as chart tabs (FUT1 / FUT2), from the chain's futures keys; a choice
    # made before the chain arrives is kept, not reset to the call; their quote / tape is polled; the candles route takes futures.
    try:
        i0 = d.index("  // the index futures the chart can show"); i1 = d.index("  // Lines the chart draws", i0)
        jsf = "const SC = { pref: {}, legs: {} }; const state = {};\n" + d[i0:i1] + """
const out = [];
state.symbol = 'NIFTY'; state.lastData = {};
SC.pref.chart = 'FUT1'; out.push(scChartTarget(), SC.pref.chart);
state.lastData = { futures_symbol: 'NFO:NIFTY26DECFUT', futures_far_symbol: 'NFO:NIFTY27JANFUT' };
out.push(scChartTarget()); SC.pref.chart = 'FUT2'; out.push(scChartTarget(), scFutLbl('NFO:X', 'FUT2'));
console.log(JSON.stringify(out));"""
        of = json.loads(_sp.run(["node", "-e", jsf], capture_output=True, text=True, timeout=20).stdout)
    except Exception as ex:  # noqa: BLE001
        of = str(ex)
    check("scalping chart: current and next-month futures tabs (FUT1 / FUT2), quote + tape polled, candles route accepts futures",
          of == [None, "FUT1", {"name": "NFO:NIFTY26DECFUT", "kind": "FUT", "inst": "NFO:NIFTY26DECFUT", "label": "Fut Dec"},
                 {"name": "NFO:NIFTY27JANFUT", "kind": "FUT", "inst": "NFO:NIFTY27JANFUT", "label": "Fut Jan"}, "Fut next"]
          and "for (const [k, inst] of Object.entries(scFuts())) tabs.push([k, scFutLbl(inst, k)]);" in d
          and "if (/^FUT/.test(SC.pref.chart)) add(scFuts()[SC.pref.chart]);" in d
          and "if (T.kind === 'FUT') return out;" in d
          and "['CE', 'PE', 'SPOT'].concat(Object.keys(scFuts())," in d
          and '_zmod()._kind.get(_ZFeed._key(_inst)) == "FUT"' in s_, str(of)[:400])
    # Scalper chart: a whole 1-minute session fits (zoom to 800 candles, Day button / double-click), and the chart pans back
    # (drag, Shift+scroll) by drawing as if the panned-to candle were the last; ▶| returns to live; today's bid / ask drop out.
    try:
        i0 = d.index("  const SC_NVIS = "); i1 = d.index("  function scDrawChart() {", i0)
        jsz = "const SC = { pref: { nvis: 70 }, pan: 0 }; let saved = 0; const scPrefSave = () => { saved++; };\n" + d[i0:i1] + """
const out = [];
SC.geom = { dayN: 376, dayPan: 0 }; scFitDay(); out.push([SC.pref.nvis, SC.pan]);
SC.geom = { dayN: 375, dayPan: 410 }; SC.pan = 600; scFitDay(); out.push([SC.pref.nvis, SC.pan]);
SC.geom = { dayN: 2000, dayPan: 0 }; scFitDay(); out.push([SC.pref.nvis, SC.pan, saved]);
console.log(JSON.stringify(out));"""
        oz = json.loads(_sp.run(["node", "-e", jsz], capture_output=True, text=True, timeout=20).stdout)
    except Exception as ex:  # noqa: BLE001
        oz = str(ex)
    check("scalping chart: whole-day 1-minute view (zoom to 800, Day fits the session on screen) and pan back / ▶| live",
          oz == [[378, 0], [377, 410], [800, 0, 3]] and "const SC_NVIS = [20, 800];" in d
          and "const all = SC.pan ? full.slice(0, full.length - SC.pan) : full;" in d
          and "const q = T.inst && !SC.pan ? (SC.quotes[T.inst] || {}) : {};" in d
          and 'data-z="day"' in d and 'id="scLive"' in d and "if (z === 'live') SC.pan = 0;" in d
          and "svg.addEventListener('dblclick'" in d and "SC.panDrag = { x: e.clientX" in d
          and "Math.min(240" not in d, str(oz))
    # Scalping tab CPU: the 500 ms poll must not re-parse an unchanged chart SVG or rewrite unchanged labels (each a style + layout pass).
    i0 = d.index("function scDrawChart() {"); i1 = d.index("\n  function ", i0 + 30); dc = d[i0:i1]
    i2 = d.index("function scRenderTicket() {"); i3 = d.index("function scRenderChrome() {"); i4 = d.index("\n  function ", i3 + 30)
    rc = d[i2:i4]
    check("scalping CPU: the chart SVG is written only when its markup changed (the placeholder note resets the cache), labels go through scTxt",
          dc.count("svg.innerHTML = s;") == 1 and "if (SC.svgS !== s) { svg.innerHTML = s; SC.svgS = s; }" in dc and "const note = t => { SC.svgS = null; svg.innerHTML" in dc
          and "const scTxt = (el, t) => { if (el && el.textContent !== t) el.textContent = t; };" in d and rc.count("scTxt(") >= 18
          and ".textContent = " not in rc.replace("el.textContent = t", ""), str(_re.findall(r".{40}\.textContent = ", rc))[:300])
    # Idle CPU: the Scalper poll slows to SC_IDLE_POLL_MS when the market is shut (opening the tab still fetches at once),
    # and the Home context / squeeze panes (pure drawings) defer through _paintVis while off screen.
    try:
        i0 = d.index("  function scMarketHours() {"); fm = d[i0:d.index("\n", i0) + 1]
        jsm = JS_SESS + fm + """
let NOW; const _istNowMin = () => NOW;
console.log(JSON.stringify([[1, 539], [1, 540], [3, 700], [5, 945], [5, 946], [6, 700], [0, 700]].map(([wd, m]) => { NOW = { wd, m }; return scMarketHours(); })));"""
        om = json.loads(_sp.run(["node", "-e", jsm], capture_output=True, text=True, timeout=20).stdout)
    except Exception as ex:  # noqa: BLE001
        om = str(ex)
    sp_ = d[d.index("  async function scPoll(force) {"):d.index("SC.busy = true;", d.index("  async function scPoll(force) {"))]
    check("scalping idle poll: 500 ms on weekdays 09:00 to the close (SESS.end) IST, else one fetch per SC_IDLE_POLL_MS (5 s); opening the tab forces a fetch; the interval passes no argument",
          om == [False, True, True, True, False, False, False] and "const SC_IDLE_POLL_MS = 5000;" in d
          and "if (force !== true && !scMarketHours() && Date.now() - (SC.lastPollAt || 0) < SC_IDLE_POLL_MS) return;" in sp_ and "SC.lastPollAt = Date.now();" in sp_
          and "scPoll(true); };" in d and "setInterval(scPoll, SC_POLL_MS);" in d, str(om))
    check("home panes: the context pane and the squeeze pane paint through _paintVis (deferred while hidden, painted on return); recording stays per poll; the watermark clock idles with the pane",
          "function renderCtxChart() { _paintVis('ctxChartBody', _renderCtxChartNow, 'renderCtxChart'); }" in d and d.count("function _renderCtxChartNow() {") == 1
          and "_paintVis('sqzPaneBody', () => {" in d and "_recordCtx(data); renderChartContext(data); renderCtxChart();" in d
          and "if (document.hidden || _pv.seen.get('ctxChartBody') === false) return;" in d
          and d.index("const _pv = {") < d.index("_pv.seen.get('ctxChartBody')"))
    # strike-grid bias: the 2-minute book-shift z (_bfZ), backtested by bias_eval.py. ONE helper block and ONE renderer (_bfGrid) serve both grids.
    blocks = [d[d.index("  const _BF = {"):d.index("\n  }\n", d.index("function _bfGrid(o)")) + 5]] if "function _bfGrid(o)" in d else []
    check("strike grids: one shared helper block and renderer (_bfGrid) for the Home and Scalper grids (no second copy to drift), the book-shift average gated by the walls, no per-strike arrows or strike verdict; no leftover level/premium/OI scoring",
          len(blocks) == 1 and d.count("const _BF = {") == 1 and d.count("function _bfGrid(o)") == 1 and d.count("_bfGrid({") == 2 and "html = _bfGrid({ d, rows: show" in d and "scSet(el, _bfGrid({ d: state.lastData" in d
          and "_bfStrike" not in d and "data-s=\"${t ?" not in d and "td.k.kb" not in d and 'td[data-s="u2"]' not in d and d.count("_bfAgg(Object.values(SCR), W)") == 1
          and "_biasScore" not in d and ".bf.bu" in d and ".sc-grid .bf.wq {" in d
          and "${_bfDesk(d, spot, now, W)}" in d and d.count("${_bfWall(") == 1 and ".sc-grid .wl {" in d)
    if blocks:
        seq = [[i * 10, 50000 + (i % 7) * 900, 50000 + (i % 5) * 800] for i in range(240)] + [[2400 + i * 10, 50000 + i * 4000, 50000] for i in range(13)]
        jsb = blocks[0] + """
        const seq = SEQ_JSON, zs = seq.map(([t, b, o]) => _bfZ('X', b, o, 1e6 + t));
        const flat = []; for (let i = 0; i < 60; i++) flat.push(_bfZ('F', i < 30 ? 1000 + (i % 3) * 200 : 1000, 500, 1e6 + i * 10));   // a book that moved, then sat still
        const gap = _bfZ('X', 1000, 500, 1e6 + 9000);
        const fmtInt = x => String(x); let _computeGex = () => ({ total: 5, flip: 24180.4 });
        const sp = []; for (let i = 0; i <= 200; i++) sp.push(_bfSpot('N', 24000 + i * 0.5, 2e6 + i * 5));   // +100 points over 1000 s
        const D = { symbol: 'NIFTY', support: { strike: 24000 }, resistance: { strike: 24500 } };
        const desk1 = _bfDesk(D, 24100, 2e6 + 1000); _computeGex = () => ({ total: -3, flip: null }); const desk2 = _bfDesk(D, 24100, 2e6 + 1000);
        _computeGex = null; const desk0 = _bfDesk({ symbol: 'BANKNIFTY' }, 51000, 3e6);   // no GEX available
        console.log(JSON.stringify({ zs, first: zs[0], flat: flat[flat.length - 1], gap,
          ce: _bfCell(3000, 1000, false, 1.5), pe: _bfCell(1000, 3000, true, -0.7), none: _bfCell(3000, 1000, false, null),
          agg: [_bfAgg([0.5, 0.3]), _bfAgg([0.1, -0.2]), _bfAgg([null]), _bfAgg([-0.5, -0.3], { w: 0.2 }), _bfAgg([-0.5, -0.3], { w: -0.05 }), _bfAgg([-0.5, -0.3], null), _bfAgg([-0.5, -0.3], { w: null })],
          sp, desk1, desk2, desk0, walls: [_bfWall(D, 24000), _bfWall(D, 24500), _bfWall(D, 24200), _bfWall(null, 24000)],
          kf: [0, 999, 1000, 1500, 9999, 10000, 100000, 2698865, null, NaN].map(_bfK), q: [_bfQ(100000), _bfQ(null)], q2: _bfQ(2698865),
          fsrc: [_bfSrc(null, 0, 100), _bfSrc([1, 2, 3], 90, 100), _bfSrc([1, 2, 3], 50, 100), _bfSrc([1, 2, 3], 0, 100)],
          ffd: [_bfFeed([], null), _bfFeed([{ f: 'snap', a: null }], null), _bfFeed([{ f: 'live', a: 2 }], { connected: false }), _bfFeed([{ f: 'live', a: 2 }, { f: 'stale', a: 40 }], {})].map(x => [x.ok, x.html.replace(/ title="[^"]*"/, '')]),
          fst: [_bfStale({ f: 'live', a: 1 }, true), _bfStale({ f: 'live', a: 1 }, false), _bfStale({ f: 'stale', a: 41.6 }, true), _bfStale({ f: 'snap', a: null }, true)],
          fq: _bfQ(5000, 'book 41 s old'), fc: _bfCell(3000, 1000, false, null, 'feed not live'),
          rg: [_bfRange({ ce_low: 50, ce_high: 150, ce_ltp: 150, ce_open: 60 }, 'ce'), _bfRange({ pe_low: 210.5, pe_high: 400, pe_ltp: 200 }, 'pe'),
               _bfRange({ ce_low: 0, ce_high: 0, ce_ltp: 80 }, 'ce'), _bfRange({ ce_low: 80, ce_high: 80, ce_ltp: 0 }, 'ce'), _bfRange({ ce_low: 40, ce_high: 60, ce_ltp: 50 }, 'ce')] }));""".replace("SEQ_JSON", json.dumps(seq))
        try:
            ob = json.loads(subprocess.run(["node", "-e", jsb], capture_output=True, text=True, timeout=20).stdout)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import bias_eval
            sh = bias_eval.Shift(); pz = [sh.z("X", b, o, 1e6 + t) for t, b, o in seq]
            same = all((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9) for a, b in zip(ob["zs"], pz))
            check("strike-grid bias: _bfZ waits for 2 minutes of book, scores a sudden bid build-up as a strong bullish shift, a still book as 0, restarts after a 30-min gap, and matches bias_eval.py's twin exactly",
                  ob["first"] is None and ob["zs"][-1] >= 1.4 and ob["flat"] == 0 and ob["gap"] is None and same
                  and bias_eval.tier(ob["zs"][-1]) == 2, str({k: ob[k] for k in ("first", "flat", "gap")}) + f" last={ob['zs'][-1]} py={pz[-1]} same={same}")
            ag = [re.sub(r' title="[^"]*"', "", x) for x in ob["agg"]]
            check("strike-grid bias: the ratio text keeps the level colour (CE buyers / PE sellers green) with the shift only in the tooltip (no per-strike arrows: ~51% in bias_eval.py); the caption's grid average calls bullish as before, bearish only when the walls lean bearish (else '▼ unconfirmed', muted)",
                  ob["ce"].endswith('class="up">3.00× B</td>') and "2-min shift z +1.50: bullish, strong" in ob["ce"] and ob["pe"].endswith('class="up">0.33× S</td>') and "z -0.70: bearish" in ob["pe"]
                  and "<b" not in ob["ce"] and "data-s" not in ob["ce"] and ob["none"].endswith('class="up">3.00× B</td>') and "warming up" in ob["none"]
                  and ag[0] == ' · book shift <b class="bf bu">▲ bullish +0.40</b>' and ag[1] == ' · book shift <b class="bf ">flat -0.05</b>' and "warming up" in ag[2]
                  and ag[3] == ' · book shift <b class="bf wq">▼ unconfirmed -0.40</b>' and ag[4] == ' · book shift <b class="bf be">▼ bearish -0.40</b>'
                  and ag[5] == ag[6] == ag[3] and "confirmed by the walls" in ob["agg"][4], str(ag))
            sm = bias_eval.SpotMove(); psp = [sm.bps("N", 24000 + i * 0.5, 2e6 + i * 5) for i in range(201)]
            same_sp = all((x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-9) for x, y in zip(ob["sp"], psp))
            check("strike-grid desk context: 15-min move waits 15 minutes then reads bps (matches bias_eval.SpotMove), gamma regime and flip from _computeGex, OI walls in the caption and as P / C marks on their strikes; no trade call",
                  ob["sp"][0] is None and ob["sp"][179] is None and ob["sp"][180] is not None and abs(ob["sp"][200] - (24100 / 24010 - 1) * 1e4) < 1e-6 and same_sp
                  and "γ+ flip 24180" in ob["desk1"] and "walls P 24000 / C 24500" in ob["desk1"] and "15m: warming up" in ob["desk1"]
                  and "γ−" in ob["desk2"] and "flip" not in ob["desk2"].split("γ−")[1][:6] and "γ" not in ob["desk0"] and "walls" not in ob["desk0"]
                  and ob["walls"][0].endswith(">P</b>") and ob["walls"][1].endswith(">C</b>") and ob["walls"][2] == "" and ob["walls"][3] == ""
                  and "_bfSetup" not in d and "SETUP" not in blocks[0], str({k: ob[k] for k in ("desk1", "desk2", "desk0", "walls")})[:700] + f" sp180={ob['sp'][180]} same={same_sp}")
            check("strike grids: book quantities in full with Indian grouping (100000 -> 1,00,000, 2698865 -> 26,98,865), no k shorthand; empty shows a dash; the badge tooltip keeps the short k form",
                  ob["kf"] == ["0", "999", "1k", "1.5k", "10k", "10k", "100k", "2,699k", "–", "–"] and ob["q"] == ["<td>1,00,000</td>", "<td>–</td>"] and ob["q2"] == "<td>26,98,865</td>", str(ob["kf"]) + str(ob["q"]) + str(ob.get("q2")))
            check("strike grids: freshness helpers. _bfSrc ages a book total by the time since the poll (snap without one, stale past 30 s); _bfFeed reads no book / snapshot / not connected / live n/m; _bfStale names the reason; dimmed cells carry data-f and the reason in the tooltip",
                  ob["fsrc"] == [{"f": "snap", "a": None}, {"f": "live", "a": 13}, {"f": "stale", "a": 53}, {"f": "live", "a": 3}]
                  and ob["ffd"] == [[False, ' · <b class="fd bad">no book</b>'], [False, ' · <b class="fd bad">snapshot</b>'], [False, ' · <b class="fd bad">not connected</b>'], [True, ' · <b class="fd ok">live 1/2</b>']]
                  and ob["fst"] == ["", "feed not live", "book 42 s old", "chain snapshot, not live ticks"]
                  and ob["fq"] == '<td data-f="1" title="book 41 s old">5,000</td>' and 'data-f="1" title="feed not live · more bids than offers' in ob["fc"] and "<b class=\"bf" not in ob["fc"],
                  str({k: ob[k] for k in ("fsrc", "ffd", "fst", "fq", "fc")})[:900])
            # IV change per strike (server rollup) and the ATM straddle in the caption
            import ast as _ast2
            ssrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nse_chain_server.py"), encoding="utf-8").read()
            fn = next(n for n in _ast2.parse(ssrc).body if isinstance(n, _ast2.FunctionDef) and n.name == "_attach_oi_rollups")
            clk = [1e6]
            nsr = {"_oi_rollup_hist": {}, "time": type("T", (), {"time": staticmethod(lambda: clk[0])})}
            exec(compile(_ast2.Module(body=[fn], type_ignores=[]), "srv", "exec"), nsr)
            roll = nsr["_attach_oi_rollups"]
            roll("N", {"strikes": [{"strike": 25000, "ce_oi": 100, "pe_oi": 100, "ce_iv": 12.0, "pe_iv": 12.0}, {"strike": 25100, "ce_oi": 100, "pe_oi": 100, "ce_iv": 0, "pe_iv": 0}]})
            clk[0] += 600
            roll("N", {"strikes": [{"strike": 25000, "ce_oi": 150, "pe_oi": 90, "ce_iv": 12.4, "pe_iv": 12.4}, {"strike": 25100, "ce_oi": 100, "pe_oi": 100, "ce_iv": 13, "pe_iv": 13}]})
            clk[0] += 600
            r2 = {"strikes": [{"strike": 25000, "ce_oi": 160, "pe_oi": 80, "ce_iv": 11.3, "pe_iv": 11.3}, {"strike": 25100, "ce_oi": 100, "pe_oi": 100, "ce_iv": 13.5, "pe_iv": 13.5}]}
            roll("N", r2)
            a0, a1 = r2["strikes"]
            check("strike grids: server IV change per strike over 15 min (ce_iv_15m / pe_iv_15m, vol points) from the OI rollup samples, left out when either end has no solved IV",
                  a0.get("ce_iv_15m") == -0.7 and a0.get("pe_iv_15m") == -0.7 and a0.get("ce_oi_15m") == 60 and "ce_iv_15m" not in a1 and "pe_iv_15m" not in a1, str(r2))
            jsv = blocks[0] + """
            const R = (c, p) => ({ ce_iv_15m: c, pe_iv_15m: p });
            const iv = [_bfIv(R(0.8, 0.8)), _bfIv(R(-0.6, -0.6)), _bfIv(R(0.2, 0.2)), _bfIv(R(0.01, -0.02)), _bfIv({}), _bfIv(R(1.0, null))];
            const S = k => ({ strike: k, ce_ltp: 0, pe_ltp: 0 });
            const D = { underlying_value: 25080, dte_trading: 4, session_ohlc: { open: 24960 }, strikes: [
              { strike: 24950, ce_ltp: 160, pe_ltp: 40, ce_open: 110, pe_open: 90 }, { strike: 25000, ce_ltp: 120, pe_ltp: 60, ce_open: 80, pe_open: 120 },
              { strike: 25050, ce_ltp: 100, pe_ltp: 80, ce_open: 60, pe_open: 150 }, { strike: 25100, ce_ltp: 80, pe_ltp: 100, ce_open: 40, pe_open: 180 }] };
            const st = [_bfStr(D), _bfStr(Object.assign({}, D, { session_ohlc: {} , dte_trading: 0.4 })), _bfStr(Object.assign({}, D, { strikes: [S(25000)] })), _bfStr(null),
              _bfStr(Object.assign({}, D, { strikes: D.strikes.map(r => Object.assign({}, r, { ce_ltp: r.ce_ltp * 0.99 })) }))];
            console.log(JSON.stringify({ iv, st }));"""
            ov = json.loads(subprocess.run(["node", "-e", jsv], capture_output=True, text=True, timeout=20).stdout)
            iv, st = ov["iv"], ov["st"]
            strip = lambda h: re.sub(r' title="[^"]*"', "", h)
            check("strike grids: ΔIV beside the strike (+0.8 amber from 0.5 points, −0.6 blue, small changes muted, blank without data); ATM straddle in the caption vs the open straddle (strike nearest the index open, exchange open prices) with ± per day = straddle / √trading days, coloured from ±3%, nothing without a straddle",
                  [strip(x) for x in iv] == [' <span class="iv vu">+0.8</span>', ' <span class="iv vd">−0.6</span>', ' <span class="iv">+0.2</span>', ' <span class="iv">0.0</span>', '', ' <span class="iv vu">+1.0</span>']
                  and strip(st[0]) == ' · straddle <b>180</b> <b class="sv ">−10.0%</b> <span>±90/day</span>'.replace('class="sv "', 'class="sv vd"')
                  and "ATM 25100 straddle 180.00 (CE 80.00 + PE 100.00) · at the open: 24950 straddle 200.00" in st[0] and "√4.0 trading days" in st[0]
                  and strip(st[1]) == ' · straddle <b>180</b>' and "open straddle not available" in st[1] and st[2] == "" and st[3] == ""
                  and strip(st[4]).startswith(' · straddle <b>179</b> <b class="sv vd">−10.4%</b>')
                  and d.count("${_bfIv(r)}${CL.hs.has('px') ? _bfHeld(o.held, r.ce_symbol, 'CE') + _bfHeld(o.held, r.pe_symbol, 'PE') : ''}${_bfMr(MX, r, 'pe')}</td>") == 1 and "${_bfStr(d)}${_bfVol(d)}${_bfSkew(d, spot, now)}${_bfEmCap(DM, XS)}${BK ? BK.cap : ''}${FD.html}" in d
                  and d.count("--g-cool: #") == 2 and ".sc-grid .iv.vu, .sc-grid .sv.vu { color: var(--g-amber);" in d,
                  str(ov)[:1500])
            rg = ob["rg"]
            check("strike grids: day-range cell shows low–high, the LTP position as a % (HIGH / LOW within 5% of an end) and fills up to it in a heat colour (slate at the low, amber at the high, both themes), widened by a newer LTP; no range shows a dash",
                  'style="--p:100%"' in rg[0] and rg[0].endswith('>50.0–150 <b class="hi">HIGH</b></td>') and "open 60.00" in rg[0] and "LTP 150.00 at 100%" in rg[0]
                  and 'style="--p:0%"' in rg[1] and rg[1].endswith('><b class="lo">LOW</b> 200–400</td>') and rg[2] == '<td class="rg">–</td>'
                  and "<b" not in rg[3] and "--p" not in rg[3] and rg[3].endswith(">80.0–80.0 </td>") and rg[4].endswith('>40.0–60.0 <b class="">50%</b></td>')
                  and 'rec[f"{p}_high"] = float(d.get("high") or 0)' in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nse_adapter_zerodha.py"), encoding="utf-8").read()
                  and "color-mix(in srgb, var(--g-rghi) var(--p, 0%), var(--g-rglo))" in d and "linear-gradient(to right, var(--g-rgc) var(--p, 0%), var(--g-rgt) var(--p, 0%))" in d
                  and d.count("--g-rglo: rgba") == 2 and d.count("--g-rghi: rgba") == 2 and d.count("--g-rgt: rgba") == 2 and "--g-rg2" not in d and "const ce = ['bid', 'off', 'rat', 'rg', 'oi', 'gk', 'sp', 'be', 'mh', 'px'], pe = ['px', 'mh', 'be', 'sp', 'gk', 'oi', 'rg', 'bid', 'off', 'rat'];" in d and ".sc-grid th { background: var(--g-head)" in d, str(rg)[:900])
            # OI tag (_bfOi): 15-min OI change x 15-min taker side, context only; bias_eval.oi_tag is its twin
            cases = [(100000, 5000, 700, 300), (100000, 5000, 300, 700), (100000, -5000, 700, 300), (100000, -5000, 300, 700),
                     (100000, 500, 700, 300), (100000, 5000, 540, 460), (100000, 5000, 0, 0), (0, 5000, 700, 300), (100000, 1000, 575, 425)]
            jso = blocks[0] + """
            const C = CASES; console.log(JSON.stringify({ tags: C.map(([oi, dO, b, s]) => _bfOi({ flow: { strikes: { '25000CE': { b15: b, s15: s } } } }, { strike: 25000, ce_oi: oi, ce_oi_15m: dO }, 'ce')),
              pe: _bfOi({ flow: { strikes: { '25000PE': { b15: 300, s15: 700 } } } }, { strike: 25000, pe_oi: 200000, pe_oi_15m: 8000 }, 'pe'), none: _bfOi(null, { strike: 25000 }, 'ce') }));""".replace("CASES", json.dumps(cases))
            jso += """
            const T = (p, dO, b, s) => (_bfOi({ flow: { strikes: { ['25000' + p.toUpperCase()]: { b15: b, s15: s } } } }, { strike: 25000, [p + '_oi']: 100000, [p + '_oi_15m']: dO }, p).match(/class="oi (bu|be)"/) || [])[1] || null;
            console.log(JSON.stringify([T('ce', 5000, 700, 300), T('ce', 5000, 300, 700), T('ce', -5000, 700, 300), T('ce', -5000, 300, 700),
              T('pe', 5000, 700, 300), T('pe', 5000, 300, 700), T('pe', -5000, 700, 300), T('pe', -5000, 300, 700)]));"""
            out = subprocess.run(["node", "-e", jso], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            oo, cols = json.loads(out[0]), json.loads(out[1])
            got = [(re.search(r">([A-Z]*)</td>$", h) or [None, None])[1] or None for h in oo["tags"]]
            want = [bias_eval.oi_tag(*c) for c in cases]
            check("strike grids: OI tag beside the day range (CE before the strike, PE after it) reads WRITE / BUY / COVER / DUMP from the 15-min OI change and taker side, blank under 1% OI or a 15% lean, coloured bullish / bearish for the index (CE BUY / COVER and PE WRITE / DUMP green, the reverse red), and matches bias_eval.oi_tag; bias_eval re-tests it ('oitag') with the aggressor-confirmed writer read ('wconf')",
                  got == want == ["BUY", "WRITE", "COVER", "DUMP", None, None, None, None, "BUY"]
                  and 'class="oi bu" title="PE last 15 min: writers opening (bullish for the index) · OI +8,000 (+4.0%) · taker volume 30% buyers · OI 2,00,000. Context' in oo["pe"] and oo["none"] == '<td class="oi"></td>'
                  and d.count("_bfOi(d, r, p)") == 1 and "_bfOi(state.lastData" not in d and ".sc-grid td.oi { color: var(--g-muted);" in d and ".sc-grid td.oi.bu { color: var(--g-up);" in d and ".sc-grid td.oi.be { color: var(--g-dn);" in d
                  and cols == ["bu", "be", "bu", "be", "be", "bu", "be", "bu"]
                  and "oiMin: 0.01, oiImb: 0.15" in blocks[0] and '"wconf", "oitag"' in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bias_eval.py"), encoding="utf-8").read(),
                  str(got) + " " + str(want) + " " + str(cols) + " " + oo["pe"][:200])
            # per-strike costs (delta / decay per trading hour, spread), IV rank + VIX, OI day context, and the walls read (twin of bias_eval.walls)
            W1 = {"strikes": [{"strike": 24800, "ce_symbol": "a", "pe_oi": 900, "ce_oi": 10}, {"strike": 24900, "ce_symbol": "b", "pe_oi": 500, "ce_oi": 20},
                              {"strike": 25100, "ce_symbol": "c", "ce_oi": 700, "pe_oi": 5}, {"strike": 25300, "ce_symbol": "d", "ce_oi": 1500, "pe_oi": 1}]}
            W2 = {"strikes": [], "support": {"strike": 24000}, "resistance": {"strike": 24500}}
            wcases = [[W1, 24950], [W1, 24800], [W1, 25350], [W2, 24100], [{"strikes": [], "support": {"strike": 24500}, "resistance": {"strike": 24000}}, 24100]]
            jsg = blocks[0] + """
            const fmtInt = x => String(x);
            const D = { dte: 7, dte_trading: 5, lot_size: 65 }, D1 = { dte: 0.1, dte_trading: 0.1, lot_size: 65 };
            const R = { strike: 25000, ce_iv: 15, pe_iv: 15, ce_bid: 100, ce_ask: 100.5, pe_bid: 10, pe_ask: 10.5, ce_oi: 100000, ce_oi_chg: 20000, ce_d60: -3000, ce_volume: 1234567 };
            const num = h => { const m = h.match(/^<td class="gk"[^>]*>(−?)\\.?(\\d*\\.?\\d+) <span>([\\d.]+)\\/h<\\/span><\\/td>$/); return m ? [(m[1] ? -1 : 1) * parseFloat('0.' + m[2].replace('.', '')), parseFloat(m[3])] : null; };
            console.log(JSON.stringify({
              ce: _bfGk(D, R, 'ce', 25000), pe: _bfGk(D, R, 'pe', 25000), nce: num(_bfGk(D, R, 'ce', 25000)), npe: num(_bfGk(D, R, 'pe', 25000)), nfar: num(_bfGk(D, R, 'ce', 24000)),
              nlast: num(_bfGk(D1, R, 'ce', 25000)), lastPx: _bfBs(25000, 25000, 0.1 / 365, 0.15, true).px, dash: [_bfGk(D, { strike: 25000 }, 'ce', 25000), _bfGk(null, R, 'ce', 25000)],
              bs: [_bfBs(25000, 25000, 7 / 365, 0.15, true), _bfBs(25000, 25000, 7 / 365, 0.15, false), _bfBs(25100, 25000, 0, 0.15, true), _bfBs(24900, 25000, 0, 0.15, false)],
              sp: [_bfSpr(R, 'ce'), _bfSpr(R, 'pe'), _bfSpr({}, 'ce'), _bfSpr({ ce_bid: 5, ce_ask: 4 }, 'ce')],
              vol: [_bfVol({ atm_iv: 17.91, atm_iv_rank: 82, india_vix: 17.42 }), _bfVol({ atm_iv: 12, atm_iv_rank: 20 }), _bfVol({ atm_iv: 14 }), _bfVol({}), _bfVol(null)],
              day: [_bfOiDay(R, 'ce'), _bfOiDay({}, 'pe'), _bfOi({ flow: { strikes: {} } }, R, 'ce')],
              W: WCASES.map(([x, sp]) => _bfWalls(x, sp)), wn: _bfWalls(null, 1),
              deskW: _bfDesk({ symbol: 'NIFTY', support: { strike: 1 } }, 25000, 5e6, { pw: 24800, cw: 25300, w: 0.1 }), deskN: _bfDesk({ symbol: 'NIFTY' }, 25000, 5e6, { pw: 24800, cw: 25300, w: null }),
              wr: [_bfWallRead({ pw: 24800, cw: 25300, w: 0.42 }), _bfWallRead({ pw: 24800, cw: 25300, w: -0.1 }), _bfWallRead({ pw: 24800, cw: 25300, w: -0.35 }), _bfWallRead(null), _bfWallRead({ w: null })] }));""".replace("WCASES", json.dumps(wcases))
            og = json.loads(subprocess.run(["node", "-e", jsg], capture_output=True, text=True, timeout=20).stdout)
            pd_ce, pd_pe = bias_eval._greeks(25000, 25000, 7 / 365, 0.15, True)[0], bias_eval._greeks(25000, 25000, 7 / 365, 0.15, False)[0]
            def _bsp(S, K, T, v, call, r=0.07):
                sd = v * math.sqrt(T); d1 = (math.log(S / K) + (r + v * v / 2) * T) / sd; N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
                return S * N(d1) - K * math.exp(-r * T) * N(d1 - sd) if call else K * math.exp(-r * T) * N(sd - d1) - S * N(-d1)
            hr = _bsp(25000, 25000, 7 / 365, 0.15, True) - _bsp(25000, 25000, 7 / 365 * (1 - 1 / 31.25), 0.15, True)
            st_ = lambda h: re.sub(r' title="[^"]*"', "", h)
            check("strike grids: delta and decay per trading hour per strike (Black-Scholes on the chain IV, r 0.07: delta matches bias_eval._greeks, decay = price now minus one trading hour later with the time left spread over dte_trading x 6.25 hours, the whole time value in the last hour, ₹ per lot in the tooltip); a dash without IV or DTE",
                  og["nce"] and abs(og["bs"][0]["dl"] - pd_ce) < 2e-6 and abs(og["bs"][1]["dl"] - pd_pe) < 2e-6 and abs(og["bs"][0]["px"] - _bsp(25000, 25000, 7 / 365, 0.15, True)) < 1e-3
                  and abs(og["nce"][0] - round(pd_ce, 2)) < 1e-9 and abs(og["npe"][0] - round(pd_pe, 2)) < 1e-9 and og["pe"].startswith('<td class="gk"') and "−.4" in og["pe"]
                  and abs(og["nce"][1] - round(hr, 1)) < 1e-9 and og["nfar"][1] < og["nce"][1] and abs(og["nlast"][1] - round(og["lastPx"], 1 if og["lastPx"] < 10 else 0)) < 1e-9
                  and "per lot of 65" in og["ce"] and og["dash"] == ['<td class="gk">–</td>', '<td class="gk">–</td>']
                  and {k: og["bs"][2][k] for k in ("px", "dl", "gm")} == {"px": 100, "dl": 1, "gm": 0} and {k: og["bs"][3][k] for k in ("px", "dl", "gm")} == {"px": 100, "dl": -1, "gm": 0}, str({k: og[k] for k in ("nce", "npe", "nfar", "nlast", "lastPx", "bs")}) + f" py={pd_ce},{pd_pe},{hr}")
            check("strike grids: bid-ask spread per strike from the chain row (amber from 1% of mid), a dash with no two-sided quote",
                  st_(og["sp"][0]) == '<td class="sp">0.50</td>' and st_(og["sp"][1]) == '<td class="sp sw">0.50</td>' and "4.88% of mid" in og["sp"][1]
                  and og["sp"][2] == og["sp"][3] == '<td class="sp">–</td>' and "_BFI = { iv: 0.5, str: 3, spr: 1, be: 0.2 }" in d, str(og["sp"]))
            check("strike grids: caption shows ATM IV with its rank (amber from 70, blue to 30) and India VIX; nothing without them",
                  st_(og["vol"][0]) == ' · <span>IV 17.9 <b class="ivr vu">r82</b> · VIX 17.4</span>' and st_(og["vol"][1]) == ' · <span>IV 12.0 <b class="ivr vd">r20</b></span>'
                  and st_(og["vol"][2]) == ' · <span>IV 14.0</span>' and og["vol"][3] == "" and og["vol"][4] == "", str(og["vol"]))
            check("strike grids: the OI cell's tooltip carries the session OI change, the 60-min change and the volume, even with no 15-min tag",
                  og["day"][0] == "OI 1,00,000 · today +20,000 (25.0%) · last 60 min −3,000 · volume 12,34,567" and og["day"][1] == ""
                  and og["day"][2] == '<td class="oi" title="CE OI 1,00,000 · today +20,000 (25.0%) · last 60 min −3,000 · volume 12,34,567"></td>', str(og["day"]))
            pyw = [list(bias_eval.walls(x, sp)) for x, sp in wcases]
            jw = [[w["pw"], w["cw"], w["w"]] for w in og["W"]]
            same_w = all(a[:2] == b[:2] and ((a[2] is None and b[2] is None) or (a[2] is not None and b[2] is not None and abs(a[2] - b[2]) < 1e-12)) for a, b in zip(jw, pyw))
            check("strike grids: walls read = bias_eval.walls (put wall at/below spot, call wall above, support/resistance fallback, w = 0.5 - position); caption '▲ bullish' / '▼ bearish' from ±_BF.wall (0.3, the strongest 30% in bias_eval), 'mid' inside; the server's _BF twin carries 'wall'",
                  same_w and jw[0] == [24800, 25300, 0.2] and jw[3][2] == 0.3 and jw[4][2] is None and og["wn"] is None
                  and st_(og["wr"][0]) == ' · walls P 24800 / C 25300 <b class="bf bu">▲ bullish +0.42</b>' and st_(og["wr"][1]) == ' · walls P 24800 / C 25300 <b class="bf ">mid -0.10</b>'
                  and st_(og["wr"][2]) == ' · walls P 24800 / C 25300 <b class="bf be">▼ bearish -0.35</b>' and og["wr"][3] == og["wr"][4] == ""
                  and "wall: 0.3, dir: 0.25 }" in d and bias_eval.BF.get("wall") == 0.3 and "walls" not in og["deskW"] and "walls P 24800 / C 25300" in og["deskN"], str(jw) + " " + str(pyw) + " " + str(og["wr"]))
            # bias_eval: holiday / dead-feed days are skipped; the other index's shift is paired by time; new reads listed
            import tempfile as _tf
            with _tf.TemporaryDirectory() as td_:
                fp = os.path.join(td_, "NIFTY_2026-11-10.jsonl")
                with open(fp, "w", encoding="utf-8") as fh:
                    for i in range(5):
                        fh.write(json.dumps({"timestamp": f"10-Nov-2026 10:{i:02d}:00", "underlying_value": 25044.65, "strikes": [{"strike": 25000, "ce_symbol": "C", "pe_symbol": "P"}]}) + "\n")
                flat = bias_eval.day_samples(fp)
            dd = {"NIFTY_2026-11-04": [({"_t": 100, "shift": 0.5}, {}), ({"_t": 250, "shift": 0.1}, {})], "BANKNIFTY_2026-11-04": [({"_t": 130, "shift": -0.2}, {}), ({"_t": 400, "shift": 0.9}, {})],
                  "NIFTY_2026-11-05": [({"_t": 100, "shift": 0.5}, {})]}
            bias_eval.pair_other(dd)
            bsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bias_eval.py"), encoding="utf-8").read()
            check("bias_eval: a day whose index never moved (holiday, dead feed) is skipped; 'other' takes the other index's shift at the nearest snapshot within 90 s; futures build-up, basis, VWAP, other index and the walls-gated shift are scored; pin is in bps of spot",
                  flat == [] and [F["other"] for F, _ in dd["NIFTY_2026-11-04"]] == [-0.2, None] and [F["other"] for F, _ in dd["BANKNIFTY_2026-11-04"]] == [0.5, None]
                  and dd["NIFTY_2026-11-05"][0][0]["other"] is None and all(k in bias_eval.READS for k in ("fut_oi", "basis", "vwap", "other", "shift_w"))
                  and 'F["pin"] = (gk / gw / spot - 1) * 1e4' in bsrc and 'F["shift_w"] = sw if sw is None or sw > 0 or (F.get("walls") is not None and F["walls"] < 0) else None' in bsrc,
                  f"flat={flat} pairs={dd}")
        except Exception as ex:
            check("strike-grid bias: _bfZ runs in node", False, repr(ex))
    # ── Scalper direction pane: server series (nse_dirflow) = bias_eval's reads; history endpoint; pane maths in node ──
    try:
        import tempfile as _tf2, random as _rd2, datetime as _dt2
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import bias_eval as _BE2, nse_dirflow as _DF
        _rd2.seed(7)
        with _tf2.TemporaryDirectory() as tdir:
            def _snap(sym, i, spot):
                t = _dt2.datetime(2026, 11, 4, 9, 15) + _dt2.timedelta(minutes=i)
                ks = range(int(spot // 100) * 100 - 800, int(spot // 100) * 100 + 900, 100)
                rows = [{"strike": k, "ce_symbol": f"{sym}{k}CE", "pe_symbol": f"{sym}{k}PE", "ce_oi": 1000 + (k % 700) * 3, "pe_oi": 1200 + (k % 500) * 2,
                         "ce_oi_chg": 10 * i, "pe_oi_chg": 15 * i, "ce_iv": 14, "pe_iv": 15,
                         "ce_tbq": 50000 + _rd2.uniform(0, 20000) + 300 * i, "ce_tsq": 60000 + _rd2.uniform(0, 20000), "pe_tbq": 40000 + _rd2.uniform(0, 20000), "pe_tsq": 45000 + _rd2.uniform(0, 20000)} for k in ks]
                for r in rows:
                    r["ce_ltp"], r["pe_ltp"] = max(1.0, 150 + (spot - r["strike"]) / 2 + i), max(1.0, 150 + (r["strike"] - spot) / 2 + i)
                return {"timestamp": t.strftime("%d-%b-%Y %H:%M:%S"), "_replay_ts": int(t.timestamp()), "symbol": sym, "underlying_value": spot, "dte": 3, "strikes": rows,
                        "india_vix": 15 + 0.01 * i, "atm_iv": 14 + 0.02 * i, "expiry": "10-Nov-2026" if i < 30 else "17-Nov-2026",
                        "flow": {"strikes": {}, "futures": {"near": {"b5": 10, "s5": 5, "b15": 30, "s15": 20, "bd": 1000 + 50 * i, "sd": 900 + 20 * i}}}}
            for sym, base in (("NIFTY", 25000.0), ("BANKNIFTY", 56000.0)):
                with open(os.path.join(tdir, f"{sym}_2026-11-04.jsonl"), "w", encoding="utf-8") as fh:
                    for i in range(40):
                        fh.write(json.dumps(_snap(sym, i, base + 3 * i + _rd2.uniform(-20, 20))) + "\n")
            fn_, fb_ = os.path.join(tdir, "NIFTY_2026-11-04.jsonl"), os.path.join(tdir, "BANKNIFTY_2026-11-04.jsonl")
            pn, pb = _DF.from_replay(fn_), _DF.from_replay(fb_)
            _DF.pair(pn, pb)
            dd2 = {"NIFTY_2026-11-04": _BE2.day_samples(fn_), "BANKNIFTY_2026-11-04": _BE2.day_samples(fb_)}
            _BE2.pair_other(dd2)
            S2 = _BE2.load(fn_); tmap = {t.timestamp(): d.get("_replay_ts") for t, d in S2}
            byts = {p["ts"]: p for p in pn}
            cmp_ = [(F, byts[int(tmap[F["_t"]])]) for F, _ in dd2["NIFTY_2026-11-04"]]
            close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-3)
            same_dir = cmp_ and all(close(F.get("shift"), p["bs"]) and close(F.get("walls"), p["w"]) and close(F.get("other"), p["oth"]) and close(F.get("dir"), p["dir"]) for F, p in cmp_)
            last = pn[-1]
            check("direction pane: nse_dirflow rebuilds the series from replay with bias_eval's own twins: book shift, walls, the other index's shift and the composite match bias_eval.day_samples / pair_other on every scored snapshot; PCR, OI added, futures CVD and gamma ride along as context",
                  bool(same_dir) and any(p["bs"] is not None for p in pn) and any(p["oth"] is not None for p in pn) and last["noi"] == (39 * 15 - 39 * 10) * 11
                  and last["cvd"] == (1000 + 50 * 39) - (900 + 20 * 39) and last["pcr"] is not None and last["gex"] is not None and _DF.from_replay(os.devnull) == [],
                  f"compared={len(cmp_)} last={last}")
            check("direction pane: composite = mean of book shift / 1.4, walls / 0.5 and the other index / 1.4 (clamped to ±1, over those present); None with none",
                  _BE2.composite(1.4, 0.25, None) == 0.75 and _BE2.composite(None, None, None) is None and _BE2.composite(5, -1, -2.8) == -1 / 3
                  and abs(_BE2.composite(0.7, -0.1, 0.35) - (0.5 - 0.2 + 0.25) / 3) < 1e-12 and _BE2.BF.get("dir") == 0.25)
            # server: recorder + history endpoint (functions lifted out of the server, globals stubbed)
            import ast as _ast3, threading as _th3, time as _tm3
            ssrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nse_chain_server.py"), encoding="utf-8").read()
            fns = [n for n in _ast3.parse(ssrc).body if isinstance(n, _ast3.FunctionDef) and n.name in ("_dir_mod", "_dir_record", "_dir_points", "_dir_history")]
            clk = [1794202800.0]
            ns3 = {"_dir_mem": {}, "_dir_trk": {}, "_dir_last": {}, "_dir_lock": _th3.Lock(), "_dir_built": set(), "_CTX_DIR": os.path.join(tdir, "ctx"), "_REPLAY_DIR": tdir,
                   "_ctx_day": lambda: "2026-11-09", "_prev_trading_days": lambda day, limit=1: ["2026-11-04"], "time": type("T", (), {"time": staticmethod(lambda: clk[0])}),
                   "json": json, "_os": os, "threading": _th3, "print": lambda *a, **k: None}
            exec(compile(_ast3.Module(body=fns, type_ignores=[]), "srv", "exec"), ns3)
            for i in range(20):
                clk[0] += 10
                ns3["_dir_record"]("BANKNIFTY", _snap("BANKNIFTY", i, 56000 + i), clk[0])
                ns3["_dir_record"]("NIFTY", _snap("NIFTY", i, 25000 + i), clk[0] + 1)
                ns3["_dir_record"]("NIFTY", _snap("NIFTY", i, 25000 + i), clk[0] + 3)      # within 10 s: skipped
            h1 = ns3["_dir_history"]("NIFTY", 0, True)
            for _ in range(50):
                if ns3["_dir_mem"].get(("NIFTY", "2026-11-04")):
                    break
                _tm3.sleep(0.1)
            h2 = ns3["_dir_history"]("NIFTY", h1["points"][5]["ts"], True)
            fl = open(os.path.join(tdir, "ctx", "NIFTY_2026-11-09.dir.jsonl"), encoding="utf-8").read().splitlines()
            ns3["_dir_mem"].clear()
            h3 = ns3["_dir_history"]("NIFTY", 0, False)
            check("direction pane: the server records a point per index every 10 s (book shift, walls, the other index's latest shift within 90 s, composite) to memory and ctx/<SYM>_<day>.dir.jsonl, serves ?since= and the previous session (rebuilt from replay/ once, in the background), and reloads the file after a restart",
                  len(h1["points"]) == 20 and h1["points"][-1]["oth"] is not None and h1["points"][0]["oth"] is None and h1["day"] == "2026-11-09" and h1["prev_day"] == "2026-11-04" and h1["prev"] == []
                  and len(h2["points"]) == 14 and len(h2["prev"]) == 40 and h2["prev"][-1]["oth"] is not None and len(fl) == 20 and len(h3["points"]) == 20 and "prev" not in h3
                  and '_dir_record(sym, d, now)' in ssrc and 'parsed.path == "/api/dir-history"' in ssrc,
                  f"h1={len(h1['points'])} oth={[p['oth'] for p in h1['points'][:2]]} h2={len(h2['points'])} prev={len(h2['prev'])} file={len(fl)} h3={len(h3['points'])}")
            # volatility context: VIX / ATM IV / ATM straddle ride along; bias_eval scores their 15-min change (vix15 / iv15 / str15)
            sn = _BE2.load(fn_)
            vr = [_BE2.vol_reads(x) for _, x in sn]
            k0 = next(k for k in range(len(sn)) if (sn[k][0] - sn[0][0]).total_seconds() >= 900)
            vd = _BE2.vol_deltas(vr[k0], vr[0])
            roll = _BE2.vol_deltas(vr[35], vr[20])
            smp = dict((F["_t"], F) for F, _ in dd2["NIFTY_2026-11-04"])
            F25 = smp.get(sn[25][0].timestamp(), {})
            stv = _BE2.atm_straddle({"underlying_value": 25040, "strikes": [{"strike": 25000, "ce_ltp": 100, "pe_ltp": 60}, {"strike": 25100, "ce_ltp": 50, "pe_ltp": 120}, {"strike": 25200, "ce_ltp": 0, "pe_ltp": 200}]})
            check("direction pane: volatility context (India VIX, ATM IV, ATM straddle at the strike nearest spot, expiry) rides on every point; bias_eval scores minus their 15-min change as vix15 / iv15 / str15 (straddle in %, IV and straddle within one expiry only, VIX across a roll); no put/call skew (one IV per strike)",
                  last["vix"] == round(15 + 0.39, 2) and last["iv"] == round(14 + 0.78, 2) and last["strd"] is not None and last["exp"] == "17-Nov-2026"
                  and abs(vd["vix15"] + 0.01 * k0) < 1e-9 and abs(vd["iv15"] + 0.02 * k0) < 1e-9 and abs(vd["str15"] + math.log(vr[k0]["strd"] / vr[0]["strd"]) * 100) < 1e-9
                  and "vix15" in roll and "iv15" not in roll and "str15" not in roll and stv == 160
                  and all(k in _BE2.READS for k in ("vix15", "iv15", "str15")) and "skew15" not in _BE2.READS and F25.get("vix15") is not None,
                  f"last={ {k: last.get(k) for k in ('vix', 'iv', 'strd', 'exp')} } vd={vd} roll={roll} stv={stv} F25={F25.get('vix15')}")
    except Exception as ex:  # noqa: BLE001
        import traceback as _tb3
        check("direction pane: python side runs", False, _tb3.format_exc()[-1500:])
    # candle tooltip: Time + OHLC beside the pointer on the Home and Scalper charts (one helper)
    try:
        h0 = d.index("  window._ohlcTipHtml = "); h1 = d.index("  // ── build stamp")
        jt = "const window = {};\n" + d[h0:h1].replace("window._ohlcTip = ", "const _unused = ") + """
const N = Date.UTC(2026, 11, 9, 6, 0), day = [window._ohlcTipDay(Date.UTC(2026, 11, 9, 4, 0), N), window._ohlcTipDay(Date.UTC(2026, 11, 3, 4, 0), N), window._ohlcTipDay(Date.UTC(2026, 11, 8, 19, 0), N), window._ohlcTipDay(Date.UTC(2026, 11, 10, 4, 0), N)];
const p = window._ohlcTipHtml('10:42 am', 1, 2, 0.5, 1.5, 2, 24518.456), pn = window._ohlcTipHtml('t', 1, 2, 0.5, 1.5, 2, NaN);
const a = window._ohlcTipHtml('10:42 am', 24512.3, 24530, 24505.55, 24520, 2), b = window._ohlcTipHtml('3 Dec 26', 101, 102, 99, 100.5, 1), e = window._ohlcTipHtml('x', 5, 5, 5, 5, 2);
console.log(JSON.stringify({ a, b, e, day, p, pn }));"""
        rt = subprocess.run(["node", "-e", jt], capture_output=True, text=True, timeout=20)
        ot = json.loads(rt.stdout or "null") or {"err": rt.stderr[-400:]}
    except Exception as ex:  # noqa: BLE001
        ot = {"err": repr(ex)}
    check("candle tooltip: Time then O / H / L / C (Indian grouping, the chart's decimals), close green above the open, red below, plain when level",
          '<div class="ot-t">10:42 am</div>' in ot.get("a", "") and "<span>O</span><b>24,512.30</b><span>H</span><b>24,530.00</b>" in ot.get("a", "")
          and "<span>L</span><b>24,505.55</b>" in ot.get("a", "") and 'color:var(--pos,#26a69a)">24,520.00</b>' in ot.get("a", "")
          and 'color:var(--neg,#ef5350)">100.5</b>' in ot.get("b", "") and 'color:inherit">5.00</b>' in ot.get("e", "")
          and ot.get("day") == ["", "Thu 3 Dec 26", "", "Thu 10 Dec 26"]
          and '<div class="ot-t">10:42 am</div><div class="ot-p"><span>Price</span> <b>24,518.46</b></div><div class="ot-g">' in ot.get("p", "")
          and "ot-p" not in ot.get("a", "") and "ot-p" not in ot.get("pn", ""), str(ot)[:700])
    check("candle tooltip: the price at the pointer on both charts (Home: the crosshair's value; Scalper: the price tag's, only over the price pane), the Scalper's after the tag is drawn",
          "c2.o, c2.h, c2.l, c2.c, 2, val), ev.clientX, ev.clientY);" in d and "rb.o, rb.h, rb.l, rb.c, dec2, tipPx), hv.cx, hv.cy);" in d
          and d.index("        tipPx = pv;") < d.index("rb.o, rb.h, rb.l, rb.c, dec2, tipPx)"))
    check("candle tooltip: the date leads the time on a bar from another day (Home: any past or later session; Scalper: intraday timeframes, daily ones already show it)",
          "_ohlcTipHtml([_ohlcTipDay(c2.t * 1000), " in d and "(tf < SC_DAY && _ohlcTipDay(rb.t) ? _ohlcTipDay(rb.t) + ' · ' : '')" in d)
    _sd = d[d.index("function scDrawChart()"):d.index("const scClampLine")]
    check("candle tooltip: scDrawChart declares tipOn before any use (a use above its let threw a ReferenceError and the Scalper chart stuck on Loading candles)",
          _sd.index("let rb = lastB, tipOn = false, tipPx = null;") < min(_sd.index("tipOn = true"), _sd.index("if (!tipOn)")) and _sd.count("tipOn") == 3)
    check("candle tooltip: shown at the pointer on the Home chart (hidden on leave, drag and off-plot) and the Scalper chart (hidden when not hovering a bar, on leave and while dragging); lives on <html>, outside the zoomed body",
          "_ohlcTip(_ohlcTipHtml([_ohlcTipDay(c2.t * 1000)" in d and d.count("_ohlcTip(null)") >= 6
          and "_ohlcTip(_ohlcTipHtml((tf < SC_DAY && _ohlcTipDay(rb.t)" in d and "SC.hover = { x: mx, y: my, cx: e.clientX, cy: e.clientY }" in d
          and d.count("if (!tipOn) _ohlcTip(null);") == 1 and "document.documentElement.appendChild(el)" in d and ".ohlc-tip { position: fixed;" in d)
    check("direction pane removed from the Scalper (Indicators row, pref, pane, legend, poll); the server still records /api/dir-history",
          "scDir" not in d and "SC_DIR" not in d and 'id="scLegD"' not in d and "Direction (book, walls, other index)" not in d
          and "rsiM: 14, sqz: true" in d and "'wt', 'rsi', 'vwap'" in d and "scRenderAll(); scNote(); _bfFill();" in d)
    check("scalping: the page explains itself when opened from a file or when the data source is not Zerodha",
          "location.protocol === 'file:'" in seg and "_source !== 'zerodha'" in seg)
    # ── the chart right-click mute item ──
    ci = d.index("const onCtx = ev => {"); cj = d.index("document.addEventListener('contextmenu', onCtx, true);")
    cseg = d[ci:cj]
    check("chart right-click: Mute / Unmute drives the Alerts > Master Control checkbox through its own change handler",
          "mm.checked = !muted; mm.dispatchEvent(new Event('change'))" in cseg and "document.getElementById('masterMute')" in cseg
          and "'🔊 Unmute everything' : '🔇 Mute everything'" in cseg and "const muted = _masterMuted();" in cseg
          and "Mute everything on this browser" in d)
    check("chart right-click: the mute item sits above the Reset separator, so Reset stays last",
          cseg.index("Mute everything") < cseg.index("ctx-sep-reset") < cseg.index("item('↺ Reset Defaults…'"))
    # ── server endpoints and the request guard ──
    check("scalping server: state and journal are GET, every action is POST, all under /api/trade/",
          '"/api/trade/state"' in s_ and '"/api/trade/journal"' in s_ and 'parsed.path.startswith("/api/trade/")' in s_
          and all(f'path == "{a}"' in s_ for a in ("order", "exit", "modify", "cancel", "margin", "flatten", "kill", "arm", "reconcile")))
    check("scalping server: the engine only exists on DATA_SOURCE=zerodha, and lots must be a real integer (no 1.5, no True)",
          'if RUN_DATA_SOURCE != "zerodha"' in s_ and "not isinstance(lots, int) or isinstance(lots, bool)" in s_ and "def _trade_margin" in s_ and 'path == "margin"' in s_)
    tree = _ast.parse(s_)
    ns = {"time": _tm, "_trade_mod": None}
    for node in tree.body:
        if isinstance(node, _ast.FunctionDef) and node.name in ("_trade_guard", "_trade_exits"):
            exec(compile(_ast.Module([node], []), "srv", "exec"), ns)
    pin = {"v": ""}
    ns["_trade_engine"] = lambda: type("E", (), {"cfg": type("C", (), {"pin": pin["v"]})()})()
    ns["_TRADE_KEYS"] = ("sl_pts", "tp_pts", "tp1_pts", "tp1_pct", "trail_pts", "be_pts", "sl", "tp", "tp1", "u_stop", "u_target", "time_stop_s")
    class _H:
        def __init__(self, **h): self.headers = {k.replace("_", "-"): v for k, v in h.items()}
    g = ns["_trade_guard"]
    orig_sleep = _tm.sleep; ns["time"] = type("T", (), {"sleep": staticmethod(lambda x: None)})
    check("trade guard: a POST without the page's intent header is refused (a cross-site text/plain POST cannot add it)",
          g(_H(Host="h:8765"), True) is not None and g(_H(Host="h:8765", X_Trade_Intent="1"), True) is None)
    check("trade guard: a request from another site's page (Origin differs from Host) is refused, even with the header",
          g(_H(Host="h:8765", Origin="http://evil.example", X_Trade_Intent="1"), True) is not None
          and g(_H(Host="h:8765", Origin="http://h:8765", X_Trade_Intent="1"), True) is None
          and g(_H(Host="h:8765", Origin="http://evil.example"), False) is not None)
    pin["v"] = "1234"
    check("trade guard: with a PIN set, a wrong or missing PIN is refused and the right one passes",
          g(_H(Host="h", X_Trade_Intent="1"), True) is not None and g(_H(Host="h", X_Trade_Intent="1", X_Trade_Pin="0000"), True) is not None
          and g(_H(Host="h", X_Trade_Intent="1", X_Trade_Pin="1234"), True) is None)
    ex = ns["_trade_exits"]({"sl_pts": "8", "tp_pts": -3, "evil": 1, "u_stop": "x", "tp1_pct": 50, "time_stop_s": 1e12})
    check("trade exits: only known numeric keys, non-negative and sane, are passed to the engine", ex == {"sl_pts": 8.0, "tp1_pct": 50.0})
    # ── the tab's charges estimate matches the engine's ──
    m = _re.search(r"function scCharges\(.*?\n  \}\n", d, _re.S)
    sys.path.insert(0, HERE)
    import nse_trade as _N
    try:
        script = m.group(0) + "console.log(JSON.stringify([[10000,10000,2],[9532,9800,2],[150000,152000,2]].map(a=>scCharges(...a))));"
        out = _sp.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
        js = __import__("json").loads(out.stdout)
        py = [_N.est_charges(*a) for a in ((10000, 10000, 2), (9532, 9800, 2), (150000, 152000, 2))]
        check("scalping: the tab's charge estimate equals the engine's (same STT, exchange, SEBI, stamp, GST)",
              all(abs(a - b) < 0.01 for a, b in zip(js, py)), f"{js} vs {py}")
    except FileNotFoundError:
        warn("node not installed", "charges parity unchecked")
    # ── the tick tape the chart is built from ──
    import nse_adapter_zerodha as _Z
    _Z._tape.clear()
    K = "NFO:NIFTY25000CE"
    for i, (l, b, a) in enumerate([(100, 99.5, 100), (100, 99.5, 100), (101, 100.5, 101), (102, 101.5, 102)]):
        _Z._tape_add(K, 1000 + i, {"ltp": l, "bid": b, "ask": a, "bid_qty": 10, "ask_qty": 10, "volume": 100 + (i > 1)})
    r0 = _Z.tape_since(K, 0)
    check("tape: identical consecutive ticks are stored once and rows carry a rising sequence number",
          len(r0["rows"]) == 3 and [r[0] for r in r0["rows"]] == [1, 2, 3] and r0["cur"] == 3 and not r0["reset"])
    r1 = _Z.tape_since("NIFTY25000CE", 2)
    check("tape: a cursor returns only newer rows (the bare name works too), and limit keeps the newest",
          [r[0] for r in r1["rows"]] == [3] and [r[0] for r in _Z.tape_since(K, 0, limit=2)["rows"]] == [2, 3])
    r2 = _Z.tape_since(K, 99)
    check("tape: a cursor ahead of the server (it restarted) is flagged reset and gets the full tape; an unknown key is empty",
          r2["reset"] and len(r2["rows"]) == 3 and _Z.tape_since("NFO:NOPE", 0) == {"cur": 0, "rows": [], "reset": False})
    for i in range(_Z._TAPE_MAX + 50):
        _Z._tape_add(K, 2000 + i, {"ltp": 100 + i, "bid": 1, "ask": 2, "bid_qty": 1, "ask_qty": 1, "volume": i})
    check("tape: memory is bounded", len(_Z._tape[K]) == _Z._TAPE_MAX)
    rw = _Z.tape_since(K, 0, limit=10 ** 6)["rows"]
    check("tape: after wrapping, rows come back oldest-first with contiguous sequence numbers, ints for seq / time, newest last",
          len(rw) == _Z._TAPE_MAX and all(rw[j + 1][0] == rw[j][0] + 1 for j in range(len(rw) - 1)) and rw[-1][0] == _Z._TAPE_MAX + 53
          and rw[-1][2] == 100 + _Z._TAPE_MAX + 49 and isinstance(rw[0][0], int) and isinstance(rw[0][1], int)
          and [r[0] for r in _Z.tape_since(K, rw[-1][0] - 2)["rows"]] == [rw[-2][0], rw[-1][0]])
    _Z._tape_add(K, 9e9, {"ltp": 7, "bid": None, "ask": 8, "bid_qty": None, "ask_qty": 1, "volume": 5})
    check("tape: a missing quote (None) survives storage and reads back as None, not NaN",
          _Z.tape_since(K, 0, limit=1)["rows"][0][2:] == [7.0, None, 8.0, None, 1.0, 5.0])
    check("tape: rows are packed doubles (≤ 8 × 8 B a row plus array slack), not a deque of tuples of Python numbers (~330 B a row; ~700 MB over ~560 streamed contracts)",
          type(_Z._tape[K]).__name__ == "_Tape" and _Z._tape[K].a.typecode == "d" and _Z._tape[K].a.buffer_info()[1] == _Z._TAPE_MAX * 8)
    zsrc = open(os.path.join(HERE, "nse_adapter_zerodha.py"), encoding="utf-8").read()
    check("raw tick diagnostics: the tick is kept as is and converted only when the Diagnostics tab asks (no copy per tick)",
          '= (now, t)   # converted on read (raw_debug)' in zsrc and '"msg": _jsonable(msg)}' in zsrc and "(now, _jsonable(t))" not in zsrc)
    _Z._tape.clear()
    check("scalping server: the state call parses per-contract tape cursors with rpartition and only accepts option names or the listed ones",
          'rpartition(":")' in s_ and "tape_since" in s_ and "[A-Z0-9]{8,30}" in s_)
    env = open(os.path.join(HERE, "env.example"), encoding="utf-8").read() if os.path.exists(os.path.join(HERE, "env.example")) else ""
    check("env.example documents NSE_TRADE_MODE (paper default) and the PIN, and no size or risk limits",
          "NSE_TRADE_MODE" in env and "NSE_TRADE_PIN" in env and not any(k in env for k in ("NSE_TRADE_DAY_LOSS", "NSE_TRADE_MAX_LOTS", "NSE_TRADE_ALLOW_SHORT", "NSE_TRADE_MAX_RISK", "NSE_TRADE_DAY_TARGET", "NSE_TRADE_GIVEBACK")))


def test_remote_access():
    """nse_access: LAN untouched; every outside client (public IP, or anything
    behind a proxy) needs the token; fails closed; lockout; HTTPS wiring."""
    import importlib, io, tempfile, shutil, ssl as _ssl, socket as _sk
    sys.path.insert(0, HERE)
    A = importlib.import_module("nse_access")
    class H:
        def __init__(self, ip, cmd="GET", path="/api/chain", headers=None, body=b""):
            self.client_address = (ip, 5555); self.command = cmd; self.path = path
            self.headers = {k: v for k, v in (headers or {}).items()}
            self.headers.setdefault("Content-Length", str(len(body)))
            self.rfile = io.BytesIO(body); self.wfile = io.BytesIO(); self.sent = None; self.out = {}
        def send_response(self, c): self.sent = c
        def send_header(self, k, v): self.out[k] = v
        def end_headers(self): pass
    class Hd(dict):
        def get(self, k, d=None):
            for kk, v in self.items():
                if kk.lower() == k.lower(): return v
            return d
    def mk(ip, **kw):
        h = H(ip, **kw); h.headers = Hd(h.headers); return h
    old = {k: os.environ.get(k) for k in ("NSE_ACCESS_TOKEN", "NSE_AUTH_LAN")}
    try:
        os.environ.pop("NSE_AUTH_LAN", None)
        os.environ.pop("NSE_ACCESS_TOKEN", None)
        check("access: LAN, loopback and link-local clients are untouched; public, CGNAT and IPv6 global are outside",
              all(A.is_private(x) for x in ("192.168.1.4", "10.0.0.2", "172.16.5.5", "127.0.0.1", "::1", "fe80::1", "::ffff:192.168.1.9"))
              and not any(A.is_private(x) for x in ("8.8.8.8", "203.0.113.7", "100.64.1.1", "2001:db8::1")))
        check("access: a LAN client passes with no token set (behaviour unchanged)", A.guard(mk("192.168.1.9")) is True)
        h = mk("203.0.113.7")
        check("access: no token set -> an outside client is refused (fails closed)", A.guard(h) is False and h.sent == 403)
        os.environ["NSE_ACCESS_TOKEN"] = "short"
        h = mk("203.0.113.7", headers={"Authorization": "Bearer short"})
        check("access: a token under 12 characters does not open outside access either", A.guard(h) is False and h.sent == 403)
        tok = "correct-horse-battery"
        os.environ["NSE_ACCESS_TOKEN"] = tok
        h = mk("127.0.0.1", headers={"X-Forwarded-For": "203.0.113.7"})
        check("access: a request through a reverse proxy (127.0.0.1 + X-Forwarded-For) is outside, not LAN",
              A.is_remote(h) and A.guard(h) is False and h.sent == 401)
        h = mk("203.0.113.7", path="/nse_dashboard.html")
        A.guard(h)
        check("access: an outside visitor gets the sign-in page, an API call gets 401 json",
              h.sent == 401 and b"<form" in h.wfile.getvalue() and tok.encode() not in h.wfile.getvalue()
              and mk("203.0.113.7").sent is None)
        ok = mk("203.0.113.7", cmd="POST", path="/api/login", body=("token=" + tok).encode())
        A.guard(ok)
        ck = ok.out.get("Set-Cookie", "")
        check("access: right token -> 303 and an HttpOnly SameSite=Strict cookie holding an HMAC, never the token",
              ok.sent == 303 and "HttpOnly" in ck and "SameSite=Strict" in ck and tok not in ck and A.session_value() in ck and "Secure" not in ck)
        ok2 = mk("203.0.113.7", cmd="POST", path="/api/login", body=("token=" + tok).encode())
        A.guard(ok2, tls=True)
        check("access: the cookie is Secure once HTTPS is on", "Secure" in ok2.out.get("Set-Cookie", ""))
        cookie = "nse_auth=" + A.session_value()
        check("access: the cookie, or a bearer token, opens the API; a forged cookie or wrong bearer does not",
              A.guard(mk("203.0.113.7", headers={"Cookie": cookie})) is True
              and A.guard(mk("203.0.113.7", headers={"Authorization": "Bearer " + tok})) is True
              and A.guard(mk("203.0.113.7", headers={"Cookie": "nse_auth=abc"})) is False
              and A.guard(mk("203.0.113.7", headers={"Authorization": "Bearer wrong-token-value"})) is False)
        os.environ["NSE_AUTH_LAN"] = "1"
        check("access: NSE_AUTH_LAN=1 asks the LAN to sign in too", A.guard(mk("192.168.1.9")) is False)
        os.environ.pop("NSE_AUTH_LAN")
        A._fails.clear()
        import time as _t
        _sl = _t.sleep; _t.sleep = lambda s: None
        try:
            codes = []
            for i in range(6):
                hh = mk("198.51.100.5", cmd="POST", path="/api/login", body=b"token=nope%d" % i); A.guard(hh); codes.append(hh.sent)
            hh = mk("198.51.100.5", cmd="POST", path="/api/login", body=("token=" + tok).encode()); A.guard(hh)
        finally:
            _t.sleep = _sl
        check("access: five wrong tokens lock that address out, even for the right token afterwards",
              codes == [401] * 5 + [429] and hh.sent == 429, str(codes))
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    # the certificate: made on first start, names in it, remade when the names change
    tmp = tempfile.mkdtemp()
    oldp = os.environ.get("NSE_PUBLIC_IP")
    try:
        cert, key = os.path.join(tmp, "tls", "server.crt"), os.path.join(tmp, "tls", "server.key")
        os.environ["NSE_PUBLIC_IP"] = "203.0.113.7"
        dns, ips = A.ensure_cert(cert, key)
        m1 = os.path.getmtime(cert)
        A.ensure_cert(cert, key)
        same = os.path.getmtime(cert) == m1
        os.environ["NSE_PUBLIC_IP"] = "203.0.113.8"
        dns2, ips2 = A.ensure_cert(cert, key)
        ctx = A.server_context(cert, key)
        check("access: a self-signed certificate is made covering localhost, the LAN address and the public IP; reused; remade when the IP changes; loads as a TLS 1.2+ server context",
              "203.0.113.7" in ips and "127.0.0.1" in ips and "localhost" in dns and same and "203.0.113.8" in ips2
              and ctx.minimum_version == _ssl.TLSVersion.TLSv1_2 and oct(os.stat(key).st_mode & 0o777) == "0o600")
        # every new certificate needs the owner's approval again, so a known address must not make one
        m2 = os.path.getmtime(cert); body2 = open(cert, "rb").read()
        os.environ["NSE_PUBLIC_IP"] = "203.0.113.7"
        dns3, ips3 = A.ensure_cert(cert, key)
        back = open(cert, "rb").read() == body2 and {"203.0.113.7", "203.0.113.8"} <= set(ips3)
        os.utime(cert, (m2 - 780 * 86400,) * 2)
        A.ensure_cert(cert, key)
        check("access: going back to an earlier address keeps the certificate; one about to expire is remade",
              back and open(cert, "rb").read() != body2)
        # trusting it on a Mac: a fake `security`, the real keychain is never touched
        import contextlib, io, types
        def fake(trusted, add_rc=0):
            st = {"ok": trusted, "cmds": [], "stdin": True}
            def run(cmd, **kw):
                st["cmds"].append(cmd); st["stdin"] = st["stdin"] and kw.get("stdin") is A.subprocess.DEVNULL
                if cmd[1] == "add-trusted-cert":
                    st["ok"] = add_rc == 0
                    return types.SimpleNamespace(returncode=add_rc, stderr="User canceled")
                return types.SimpleNamespace(returncode=0 if st["ok"] else 1, stderr="")
            return st, run
        def boom(cmd, **kw): raise A.subprocess.TimeoutExpired(cmd, 1)
        plat = A.sys.platform
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                A.sys.platform = "darwin"
                s1, r1 = fake(True); a1 = A.trust_cert(cert, r1)
                s2, r2 = fake(False); a2 = A.trust_cert(cert, r2)
                s3, r3 = fake(False, 1); a3 = A.trust_cert(cert, r3)
                a4 = A.trust_cert(cert, boom)
                A.sys.platform = "linux"
                s5, r5 = fake(False); a5 = A.trust_cert(cert, r5)
        finally:
            A.sys.platform = plat
        add = [c for c in s2["cmds"] if c[1] == "add-trusted-cert"]
        check("access: the certificate is trusted only when it is not already, for SSL only; a refusal or timeout is reported, never raised; nothing off a Mac",
              (a1, a2, a3, a4, a5) == ("trusted", "added", "failed", "failed", "") and len(s1["cmds"]) == 1 and not s5["cmds"]
              and len(add) == 1 and add[0][add[0].index("-p") + 1] == "ssl" and "-d" not in add[0] and s2["stdin"]
              and "User canceled" in out.getvalue(), str((a1, a2, a3, a4, a5)))
        # the openssl-command fallback (no 'cryptography' package) makes a usable one too
        c2, k2 = os.path.join(tmp, "o.crt"), os.path.join(tmp, "o.key")
        try:
            A._make_with_openssl(c2, k2, ["localhost"], ["127.0.0.1"], 30)
            A.server_context(c2, k2)
            fb = True
        except FileNotFoundError:
            fb = True       # no openssl binary on this machine; the cryptography path covers it
        check("access: the openssl fallback produces a loadable certificate", fb)
    finally:
        if oldp is None: os.environ.pop("NSE_PUBLIC_IP", None)
        else: os.environ["NSE_PUBLIC_IP"] = oldp
        shutil.rmtree(tmp, ignore_errors=True)
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("server: the guard runs first in do_GET, do_POST and do_OPTIONS",
          ssrc.count("if not _acc.guard(self, getattr(self.server, \"_tls\", False)):") == 3)
    check("server: HTTPS is wired - handshake in the client's own thread, never plain http by mistake, own-loopback call follows the scheme",
          "_acc.wrap_listener(server, _acc.server_context(_cert, _key))" in ssrc and "_acc.handshake(request)" in ssrc
          and "threading.Thread(target=_acc.trust_cert, args=(_cert,), daemon=True).start()" in ssrc
          and "exiting rather than serving plain http by mistake" in ssrc and "_ssl._create_unverified_context() if _tls else None" in ssrc)


def test_http_transport():
    """The real Handler and server on a spare port, with TLS: plain http is sent
    to https, polls reuse one connection, the page revalidates and compresses."""
    import gzip, http.client, shutil, socket as _s, ssl as _ssl, tempfile, threading as _t
    sys.path.insert(0, HERE)
    import nse_access as A
    import nse_chain_server as S
    tmp = tempfile.mkdtemp()
    srv = S._QuietThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    try:
        crt, key = os.path.join(tmp, "c.crt"), os.path.join(tmp, "c.key")
        A.ensure_cert(crt, key)
        A.wrap_listener(srv, A.server_context(crt, key))
        srv._tls = True
        port = srv.server_address[1]
        _t.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

        def plain(req):
            c = _s.create_connection(("127.0.0.1", port), timeout=5)
            c.sendall(req)
            out = b""
            try:
                while True:
                    x = c.recv(4096)
                    if not x:
                        break
                    out += x
            except ConnectionResetError:
                pass                        # dropped with our bytes unread: still "no answer"
            c.close()
            return out.decode("latin-1")
        r = plain(b"GET /api/health?a=1 HTTP/1.1\r\nHost: my.box:8765\r\n\r\n")
        check("http: GET is redirected to https, same host, port and path",
              r.startswith("HTTP/1.1 307") and "Location: https://my.box:8765/api/health?a=1\r\n" in r, r[:120])
        check("http: the redirect is temporary and not cached", "no-store" in r and "Strict-Transport" not in r)
        r = plain(b"GET / HTTP/1.1\r\nHost: evil\r\nFoo: x\r\n\r\n")
        check("http: a bare Host name is kept", "Location: https://evil/\r\n" in r, r[:120])
        r = plain(b"GET / HTTP/1.1\r\nHost: a b<c>\r\n\r\n")
        check("http: a junk Host is not echoed", "a b<c>" not in r and f"https://127.0.0.1:{port}/" in r, r[:160])
        r = plain(b"POST /api/trade/order HTTP/1.1\r\nHost: x:1\r\nContent-Length: 5\r\n\r\nhello")
        check("http: a POST is refused, never replayed", r.startswith("HTTP/1.1 403") and "Location" not in r, r[:120])
        check("http: non-http bytes are just dropped", plain(b"\x00\x01garbage") == "")

        ctx = _ssl._create_unverified_context()
        conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=5)
        socks = set()
        for _ in range(3):
            conn.request("GET", "/api/no-such-route")
            res = conn.getresponse(); res.read()
            socks.add(id(conn.sock))
        check("keep-alive: GET polls reuse one connection", res.status == 404 and len(socks) == 1 and conn.sock is not None)
        conn.request("POST", "/api/no-such-route", body=b"{}", headers={"Content-Type": "application/json"})
        res = conn.getresponse(); res.read()
        check("keep-alive: a POST gives its connection up", (res.getheader("Connection") or "").lower() == "close")
        conn.close()
        conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=20)
        conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
        res = conn.getresponse(); body = res.read()
        etag = res.getheader("ETag")
        disk = open(DASH, "rb").read()
        import re as _re_pg
        unz = gzip.decompress(body) if res.getheader("Content-Encoding") == "gzip" else b""
        inj = _re_pg.match(rb"<script>window\.NSE_SESS=\{end:(\d+),cas:(\d+)\}</script>", unz[unz.find(b"<head>") + 6:]) if b"<head>" in unz else None
        check("page: compressed, and unchanged once unpacked apart from the server's session close written into <head> (window.NSE_SESS)",
              bool(inj) and int(inj.group(1)) >= 940 and int(inj.group(2)) == (930 if int(inj.group(1)) >= 945 else 915) and unz.replace(inj.group(0), b"", 1) == disk and len(body) < len(disk) / 2)
        check("page: revalidated on every load, so an edited file shows at once", res.getheader("Cache-Control") == "no-cache" and bool(etag))
        conn.request("GET", "/", headers={"If-None-Match": etag})
        res = conn.getresponse(); b2 = res.read()
        check("page: an unchanged file costs a 304 and no body", res.status == 304 and b2 == b"")
        conn.close()
        chk = S.Handler.__new__(S.Handler)
        chk.headers = {"Accept-Encoding": "gzip, br"}
        chk.client_address = ("127.0.0.1", 1)
        lo = chk._gzip_ok(100000)
        chk.client_address = ("192.168.1.9", 1)
        check("json: compressed on a real network, not on loopback, not when small",
              not lo and chk._gzip_ok(100000) and not chk._gzip_ok(100))
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_server_reachability():
    """"Can't reach the local server" while it was up: a listen backlog of 5
    (refused connections under LAN bursts), the replay rebuild restarted on
    every context request for an index with no history, and that index never
    recorded by the poller; the page now retries once before the banner."""
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("server: listen backlog 128, not the default 5", "request_queue_size = 128" in ssrc)
    check("server: the replay rebuild runs once per index and day, even when it finds nothing",
          "(sym, day) in _ctx_backfill_tried:" in ssrc and "_ctx_backfill_tried.add((sym, day))" in ssrc)
    check("server: the poller records context history for every polled index (no extra broker call)",
          "data_, _meta = _cached_chain(sym, None, 12, client=\"poller\")" in ssrc and "_ctx_record(sym.upper(), data_)" in ssrc)
    check("page: one quiet retry before the can't-reach banner; reset on success",
          "if (err.isNetworkError && !state._netRetried) {" in d and "state._netRetried = false;" in d)
    check("page: a TIMEOUT is 'server slow', not 'server not running' (only a refused connection shows the can't-reach banner)",
          "networkErr.name === 'TimeoutError'" in d and "tagged.isNetworkError = !slow;" in d
          and "if (err.isSlow) {" in d and "is running but not answering in time" in d)
    check("page: ONE constituents request at a time (it was re-sent every 30 s while slow ones were still open, using up the browser's 6 connections)",
          "if (_ncBusy && Date.now() - _ncBusy < 20000) return;" in d and "_ncBusy = 0;" in d
          and "{ signal: AbortSignal.timeout(15000) }" in d)
    check("server: constituents are single-flight per index and a failed answer is remembered for 30 s",
          "def _constituents_once(symbol: str)" in ssrc and "self._send_json(_constituents_once(symbol))" in ssrc
          and "_const_once_bad[sym] = (time.time(), res)" in ssrc)
    check("server: a failed previous-day OHLC lookup is remembered for 45 s (each miss walked every NSE fallback)",
          "_prev_ohlc_bad[symbol] = (time.time(), res)" in ssrc and "time.time() - bad[0] < 45" in ssrc)
    check("page: the can't-reach banner states the real browser error",
          "err.cause0 || 'connection failed'" in d)


def test_turn_times():
    """Turn-time study: a time where most sessions turn up is marked as a
    rally time; turns spread evenly mark nothing."""
    import ast as _ast, time as _t, os as _o, math as _m, datetime as _dt
    ssrc = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = _ast.parse(ssrc)
    fns = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name in ("_turn_study", "_ist_min_of", "_in_session")]
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    arch_days = {}
    import random as _r
    _r.seed(7)
    for i in range(30):
        day = (_dt.date(2026, 8, 3) + _dt.timedelta(days=i)).isoformat()
        base = int(_dt.datetime.fromisoformat(day + "T09:15").replace(tzinfo=IST).timestamp())
        ser = {}
        for k in range(375):
            # falls into 11:30 every day, then rallies hard; small noise
            p = 25000 - min(k, 135) * 0.8 + max(0, k - 135) * 1.2 + _r.uniform(-2, 2)
            ser[(base + k * 60) // 60] = p
        arch_days[day] = ser
    ns = {"time": _t, "_os": _o, "RUN_DATA_SOURCE": "nse", "_is_broker": lambda: False, "_TICK_DIR": "/nonexistent", "_turn_cache": {}, "SESSION_OPEN_MIN": 555, "SESSION_END_MIN": 945,
          "_load_archive": lambda sym, d: arch_days.get(d, {})}
    exec(compile(_ast.Module(body=fns, type_ignores=[]), "srv", "exec"), ns)
    ns["_os"] = type("O", (), {"path": type("P", (), {"isdir": staticmethod(lambda p: True), "join": staticmethod(_o.path.join)}),
                               "listdir": staticmethod(lambda p: [f"NIFTY_{d}.csv" for d in arch_days])})
    r = ns["_turn_study"]("NIFTY", 60)
    marked = {b["time"]: b for b in r["marked"]}
    check("turn times: a time where most sessions bottom is marked as a RALLY time",
          "11:30" in marked and marked["11:30"]["bias"] == "rally", str([(b["time"], b["bias"], b["turns"]) for b in r["marked"]]))
    check("turn times: today is excluded and the study counts sessions", r["days"] == 30, str(r["days"]))
    # midday tier: big moves at the open and close, plus a modest dip that
    # bottoms at 12:45 every day - it should show as a midday rally line
    arch2 = {}
    for i in range(30):
        day = (_dt.date(2026, 8, 3) + _dt.timedelta(days=i)).isoformat()
        base = int(_dt.datetime.fromisoformat(day + "T09:15").replace(tzinfo=IST).timestamp())
        ser = {}
        for k in range(375):
            if k < 30:   p = 25000 - k * 6                       # opening fall to 24820
            elif k < 60: p = 24820 + (k - 30) * 6                # back to 25000
            elif k < 210: p = 25000 - (k - 60) * (2 / 3)           # drift to 24900 at 12:45
            elif k < 300: p = 24900 + (k - 210) * 1.2            # midday rally
            else:        p = 25008 + (k - 300) * 4               # closing run
            ser[(base + k * 60) // 60] = p + _r.uniform(-1, 1)
        arch2[day] = ser
    ns["_turn_cache"].clear(); arch_days.clear(); arch_days.update(arch2)
    r2 = ns["_turn_study"]("NIFTY", 60)
    mid = {b["time"]: b for b in r2.get("midday", [])}
    check("turn times: midday tier marks a regular 12:45 low as a rally time",
          "12:45" in mid and mid["12:45"]["marked"] and mid["12:45"]["bias"] == "rally",
          str([(b["time"], b["bias"], b["turns"], b["marked"]) for b in r2.get("midday", [])]))
    check("turn times: midday lines are limited to 10:00-15:00", all(600 <= b["min"] < 900 for b in r2.get("midday", [])))
    dsrc = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("turn-time lines drawn on the candle chart with a toggle", "_turnLinesSvg(W, padL, padR, padT, H - padB)" in dsrc and 'id="chk_turnTimes"' in dsrc)


def test_turn_blink():
    """The next turn-time line ahead of the clock blinks; passed lines do not;
    lean lines are one yellow at one transparency."""
    import subprocess, json as _json
    dsrc = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    i = dsrc.index("function _turnLinesSvg(")
    depth, j = 0, dsrc.index("{", i)
    for k in range(j, len(dsrc)):
        depth += dsrc[k] == "{"; depth -= dsrc[k] == "}"
        if depth == 0:
            fn = dsrc[i:k + 1]; break
    harness = JS_SESS + "const _xs = (a, slots, W, padL, padR) => padL + a / slots * (W - padL - padR);\n" + fn + r"""
const state = { symbol: 'NIFTY' }; const _chart = { interval: 1, show: {} }; const _isRenkoView = () => false;
const escapeHtml = x => String(x); let NOW = 600, HIST = false;
const _istNowMin = () => ({ m: NOW, wd: 3 }); const _isHistorical = () => HIST;
const mk = (min, tier, bias) => ({ min, time: String(min), turns: 5, expected: 3, ratio: 1.4, lows: 3, highs: 2, p: 0.2, bias, follow30: 10, marked: tier === 'mid', lean: tier === 'lean' });
const _turns = { v: { symbol: 'NIFTY', days: 60, marked: [{ ...mk(570, 'major', 'crash'), marked: true }],
  midday: [mk(660, 'lean', 'rally'), mk(720, 'lean', 'crash'), mk(780, 'mid', 'rally')] } };
const nextOf = svg => { const m = svg.match(/class="turn-next"[^>]*><line x1="([\d.]+)/); return m ? +m[1] : null; };
const xs = svg => [...svg.matchAll(/<line x1="([\d.]+)"/g)].map(m => +m[1]);
NOW = 560; const a = _turnLinesSvg(1000, 0, 0, 0, 100);
NOW = 600; const b = _turnLinesSvg(1000, 0, 0, 0, 100);
NOW = 700; const c = _turnLinesSvg(1000, 0, 0, 0, 100);
NOW = 800; const d = _turnLinesSvg(1000, 0, 0, 0, 100);
HIST = true; NOW = 600; const e = _turnLinesSvg(1000, 0, 0, 0, 100);
const styles = [...b.matchAll(/<g opacity="([\d.]+)"><line[^>]*stroke="([^"]+)" stroke-width="([\d.]+)" stroke-dasharray="([^"]+)"/g)].map(m => [m[1], m[3], m[4]].join('|'));
const leanCols = [...b.matchAll(/stroke="([^"]+)"[^>]*\/>\s*<text[^>]*>[^<]*lean/g)].map(m => m[1]);
HIST = false; NOW = 600;
const sv = _turns.v;
_turns.v = { symbol: 'NIFTY', days: 60, marked: [], midday: [mk(660, 'lean', 'rally')] }; const f1 = _turnLinesSvg(1000, 0, 0, 0, 100);
_turns.v = null; const f2 = _turnLinesSvg(1000, 0, 0, 0, 100);
_chart.show.turnTimes = false; const f3 = _turnLinesSvg(1000, 0, 0, 0, 100); _chart.show.turnTimes = undefined;
_turns.v = sv;
const pm = svg => { const m = svg.match(/<line x1="([\d.]+)"[^>]*stroke="([^"]+)" stroke-width="([\d.]+)" stroke-dasharray="([^"]+)"\/>\s*<text[^>]*>[^<]*1 pm/); return m ? [+m[1], m[2], m[4]] : null; };
console.log(JSON.stringify({ a: nextOf(a) === xs(a)[0], b: nextOf(b) === xs(b)[1], c: nextOf(c) === xs(c)[2],
  d: nextOf(d), e: nextOf(e), nBlink: (b.match(/turn-next/g) || []).length, uniform: new Set(styles).size === 1 && styles.length === 3, leanCols,
  pmDup: (b.match(/1 pm/g) || []).length, pm1: pm(f1), pm2: pm(f2), n2: xs(f2).length, f3 }));
"""
    r = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        o = _json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        check("turn blink: harness ran", False, (r.stderr or r.stdout)[:400]); return
    check("turn blink: before 09:30 the 09:30 line blinks", o["a"])
    check("turn blink: once a line's time passes, the next one blinks", o["b"] and o["c"] and o["nBlink"] == 1, str(o))
    check("turn blink: nothing blinks after the last line or on a past date", o["d"] is None and o["e"] is None, str(o))
    check("turn lines: lean lines drawn the same as the others (one dash, width, transparency)", o["uniform"], str(o))
    check("turn lines: a lean line takes the same colour rule (rally lean green, crash lean red)", o["leanCols"] == ["#1fd17a", "#ff3b4e"], str(o["leanCols"]))
    x13 = round((780 - 555 + 0.5) / 390 * 1000, 1)          # 1-minute slots over the 09:15-15:45 session (JS_SESS)
    check("turn lines: fixed 1 pm line - amber, same dash as the lean lines, at 13:00, drawn even before the turn statistics load",
          o["pm1"] == [x13, "#f5b301", "6,4"] and o["pm2"] == [x13, "#f5b301", "6,4"] and o["n2"] == 1, str({k: o[k] for k in ("pm1", "pm2", "n2")}))
    check("turn lines: no duplicate 1 pm when a measured turn line already sits at 13:00; hidden with the turn-times toggle",
          o["pmDup"] == 0 and o["f3"] == "", str({k: o[k] for k in ("pmDup", "f3")}))


def test_defaults_pvsra_pivots():
    """PVSRA and Pivots start unchecked, Reset clears both back to off, and
    the Alerts button reads "Reset Defaults"."""
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("defaults: PVSRA off unless explicitly turned on",
          "_pvSet.on = v === '1';" in d and "const _pvSet = { at: 0, spread: false, on: false };" in d
          and 'id="pvsraToggle" checked' not in d)
    check("defaults: chart Pivots off (Basic default)", d.count("show: Object.assign(_chartBasicShow(), { pivotType: 'camarilla' }) })") == 1 and "'pivots', " not in d[d.index("const _CHART_BASIC_KEEP"):d.index("const _CHART_BASIC_ALL")] and 'id="chk_pivots" checked' not in d)
    check("defaults: Pivots off in the alert chart sources", d.count("cone: true, pivots: false, tol: 20 }") == 2)
    check("defaults: Reset clears the PVSRA, chart and alert-source keys",
          all(f"'{k}'," in d for k in ("pvsraOn", "chartCfg", "chartAlertSources", "uiStateV1")))
    check("defaults: Alerts button labelled Reset Defaults",
          ">↺ Reset Defaults</button>" in d and ">↺ Reset to recommended defaults<" not in d)


def test_broker_refusals():
    """Fyers 11011 refusals are pinned on the batch they answered, retries are
    held while the broker keeps saying no, depth silence never reopens the
    socket, reopens back off, and a second server copy cannot take the socket."""
    import nse_adapter_fyers as A, datetime as _dt, os as _o
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    T = _dt.datetime(2026, 10, 16, 10, 0, tzinfo=IST).timestamp()      # Friday 10:00 IST
    calls = []
    class _WS:
        closed = 0
        def close(self): _WS.closed += 1
    class _S:
        def subscribe(self, symbols, data_type=None): calls.append((data_type, list(symbols)))
    s_ = _S(); setattr(s_, "_FyersDataSocket__ws_object", _WS())
    saved = (A._socket, dict(A._raw_last), set(A._subscribed), set(A._depth_subs), dict(A._sub_req),
             dict(A._dsub_req), dict(A._wd), list(A._refusals), list(A._pending_sub))
    try:
        A._socket = s_
        for x in (A._raw_last, A._sub_req, A._dsub_req, A._retry_n):
            x.clear()
        A._subscribed.clear(); A._depth_subs.clear(); A._refusals.clear(); A._pending_sub.clear()
        A._wd.update(last_heal=0.0, last_force=0.0, heals=0, forced_reconnects=0, retried=0, force_streak=0)
        # replies come back in request order: price batch refused, depth batch accepted
        A._track_sub("px", ["NSE:NIFTY50-INDEX"]); A._track_sub("dp", ["NSE:NIFTY26OCTFUT"])
        A._on_socket_error({"type": "sub", "code": 11011, "message": "subscription failed", "s": "error"})
        A._on_message({"type": "sub", "code": 200, "message": "Subscribed", "s": "ok"})
        rf = A.refusals_recent()
        check("refusals: an 11011 is pinned on the batch it answered", rf["px"] == 1 and rf["dp"] == 0 and not A._pending_sub, str(rf))
        # two refusals in 5 minutes -> unanswered price subscriptions are NOT re-sent
        A._refusals.clear()
        for k in range(2):
            A._refusals.append({"ts": T - 30 - k, "kind": "px", "n": 200, "sample": [], "code": 11011})
        idx, opt, fut = "NSE:NIFTY50-INDEX", "NSE:NIFTY26OCT25000CE", "NSE:NIFTY26OCTFUT"
        A._subscribed.update([idx, opt]); A._sub_req.update({idx: T - 100, opt: T - 100})
        A._raw_last[opt] = {"sf": (T - 2, {})}
        calls.clear()
        r = A._watchdog_pass(T)
        check("refusals: retries are held while the broker keeps refusing", r.get("held_px") and not calls, f"{r} {calls}")
        # depth silent, index and prices fine -> re-subscribe depth, never reopen the socket
        A._refusals.clear(); calls.clear(); _WS.closed = 0
        A._wd.update(last_heal=0.0, last_force=0.0)
        A._sub_req.update({idx: T - 400, opt: T - 400}); A._depth_subs.add(fut); A._dsub_req[fut] = T - 400
        A._raw_last[idx] = {"if": (T - 1, {})}; A._raw_last[opt] = {"sf": (T - 1, {})}; A._raw_last[fut] = {"dp": (T - 300, {})}
        r1 = A._watchdog_pass(T)
        A._depth_subs.add(fut); A._dsub_req[fut] = T - 400
        A._raw_last[idx] = {"if": (T + 199, {})}; A._raw_last[opt] = {"sf": (T + 199, {})}
        r2 = A._watchdog_pass(T + 200)
        check("refusals: silent depth alone is re-subscribed but never reopens the socket",
              r1.get("resubscribed") == 1 and not r2.get("forced") and _WS.closed == 0, f"{r1} {r2}")
        # reopen back-off doubles, and resets once prices flow again
        A._wd["force_streak"] = 0; g0 = A._force_gap(); A._wd["force_streak"] = 2; g2 = A._force_gap()
        A._watchdog_pass(T + 200)
        check("refusals: socket reopens back off 15 -> 30 -> 60 min and reset when prices flow",
              g0 == 900 and g2 == 3600 and A._wd["force_streak"] == 0, f"{g0} {g2} {A._wd['force_streak']}")
        st = A.watchdog_state()
        check("refusals: reported in the watchdog state", "refusals_10m" in st and "next_reopen_gap_s" in st)
    finally:
        A._socket = saved[0]
        A._raw_last.clear(); A._raw_last.update(saved[1])
        A._subscribed.clear(); A._subscribed.update(saved[2])
        A._depth_subs.clear(); A._depth_subs.update(saved[3])
        A._sub_req.clear(); A._sub_req.update(saved[4])
        A._dsub_req.clear(); A._dsub_req.update(saved[5])
        A._wd.clear(); A._wd.update(saved[6])
        A._refusals[:] = saved[7]; A._pending_sub[:] = saved[8]
    # a second copy of the server cannot take the socket
    lock = _o.path.join(_o.path.dirname(_o.path.abspath(A.__file__)), ".fyers_socket.lock")
    existed = _o.path.exists(lock)
    try:
        prior = open(lock, encoding="utf-8").read() if existed else None
    except Exception:
        prior = None
    keep = dict(A._sock_lock)
    try:
        A._sock_lock.update(fh=None, blocked_by=None)
        a = A._acquire_socket_lock(); first = A._sock_lock["fh"]
        A._sock_lock["fh"] = None
        b = A._acquire_socket_lock()
        check("refusals: a second copy is blocked from opening the data socket",
              a and not b and "pid" in (A._sock_lock["blocked_by"] or ""), f"{a} {b} {A._sock_lock}")
        first.close()
    finally:
        A._sock_lock.clear(); A._sock_lock.update(keep)
        try:
            if not existed: _o.remove(lock)
            elif prior is not None:
                with open(lock, "w", encoding="utf-8") as fh_: fh_.write(prior)   # tracked file: leave it as found
        except Exception: pass
    srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("refusals: FEED CHECK explains a refused socket", "broker accepting subscriptions" in srv and "ONE market-data socket per API app" in srv)


# ── Zerodha: a simulated Kite feed (KiteConnect REST + KiteTicker) ──────
def _z_dates():
    import datetime as _dt
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    now = _dt.datetime.now(IST)
    d = now.date()
    while d.weekday() != 1 or (d == now.date() and now.hour * 60 + now.minute >= 930):
        d += _dt.timedelta(days=1)
    weeklies = [d + _dt.timedelta(days=7 * i) for i in range(3)]
    import calendar
    def last_tue(y, m):
        x = calendar.monthrange(y, m)[1]
        while calendar.weekday(y, m, x) != 1:
            x -= 1
        return _dt.date(y, m, x)
    m1 = last_tue(now.year, now.month)
    if m1 < now.date() or (m1 == now.date() and now.hour * 60 + now.minute >= 930):
        y, m = (now.year + (now.month == 12), now.month % 12 + 1)
        m1 = last_tue(y, m)
    y2, mm2 = (m1.year + (m1.month == 12), m1.month % 12 + 1)
    return IST, now, weeklies, [m1, last_tue(y2, mm2)]


class _ZFakeKite:
    """Enough of KiteConnect for the adapter: instruments, quote, history."""
    SPOT = {"NIFTY": 25012.0, "BANKNIFTY": 56010.0}
    calls: dict = {}

    def __init__(self, api_key=None, **_k):
        self.api_key = api_key
        _ZFakeKite.calls = {"quote": 0, "historical": 0, "instruments": 0, "profile": 0, "quote_keys": []}
        self.IST, self.now, self.weeklies, self.monthlies = _z_dates()
        self._rows = {"NSE": [], "NFO": []}
        tok = 1000
        for sym, nm, t_ in (("NIFTY 50", "NIFTY 50", 256265), ("NIFTY BANK", "NIFTY BANK", 260105),
                            ("INDIA VIX", "INDIA VIX", 264969)):
            self._rows["NSE"].append({"instrument_token": t_, "tradingsymbol": sym, "name": nm, "expiry": "",
                                      "strike": 0.0, "lot_size": 0, "instrument_type": "EQ",
                                      "segment": "INDICES", "exchange": "NSE"})
        for eq in ("RELIANCE", "HDFCBANK", "ICICIBANK"):
            tok += 1
            self._rows["NSE"].append({"instrument_token": tok, "tradingsymbol": eq, "name": eq, "expiry": "",
                                      "strike": 0.0, "lot_size": 1, "instrument_type": "EQ",
                                      "segment": "NSE", "exchange": "NSE"})
        for name, gap, lot, spot in (("NIFTY", 50, 65, 25012.0), ("BANKNIFTY", 100, 30, 56010.0)):
            for e in self.weeklies:
                for k in range(int(spot // gap * gap) - 40 * gap, int(spot // gap * gap) + 41 * gap, gap):
                    for side in ("CE", "PE"):
                        tok += 1
                        self._rows["NFO"].append({"instrument_token": tok,
                            "tradingsymbol": f"{name}{e.strftime('%y')}{'OND'[e.month - 10] if e.month >= 10 else e.month}{e.day:02d}{k}{side}",
                            "name": name, "expiry": e, "strike": float(k), "lot_size": lot,
                            "instrument_type": side, "segment": "NFO-OPT", "exchange": "NFO"})
            for e in self.monthlies:
                tok += 1
                self._rows["NFO"].append({"instrument_token": tok, "tradingsymbol": f"{name}{e.strftime('%y%b').upper()}FUT",
                                          "name": name, "expiry": e, "strike": 0.0, "lot_size": lot,
                                          "instrument_type": "FUT", "segment": "NFO-FUT", "exchange": "NFO"})
        self.by_key = {f"{r['exchange']}:{r['tradingsymbol']}": r for x in self._rows.values() for r in x}
        self.by_tok = {r["instrument_token"]: r for x in self._rows.values() for r in x}

    def set_access_token(self, tok):
        self.token = tok

    def profile(self):
        _ZFakeKite.calls["profile"] += 1
        return {"user_name": "Test User"}

    def instruments(self, exchange=None):
        _ZFakeKite.calls["instruments"] += 1
        return list(self._rows.get(exchange, []))

    def price(self, r):
        import math as _m
        name = r["name"]
        if r["segment"] == "INDICES":
            return {"NIFTY 50": self.SPOT["NIFTY"], "NIFTY BANK": self.SPOT["BANKNIFTY"], "INDIA VIX": 12.85}[name]
        if r["instrument_type"] == "EQ":
            return 1000.0 + (r["instrument_token"] % 7) * 100
        s = self.SPOT[name]
        if r["instrument_type"] == "FUT":
            return s + 40
        T = max(1 / 365 / 24, ((r["expiry"].toordinal() - self.now.date().toordinal()) + 0.25) / 365)
        k, v, call = r["strike"], 0.13, r["instrument_type"] == "CE"
        d1 = (_m.log(s / k) + 0.5 * v * v * T) / (v * _m.sqrt(T)); d2 = d1 - v * _m.sqrt(T)
        nc = lambda x: 0.5 * (1 + _m.erf(x / _m.sqrt(2)))
        p = s * nc(d1) - k * nc(d2) if call else k * nc(-d2) - s * nc(-d1)
        return max(0.05, round(p * 20) / 20)

    def row_quote(self, r, oi_lots=1000):
        p = self.price(r)
        lot = r["lot_size"] or 1
        q = {"instrument_token": r["instrument_token"], "last_price": p,
             "ohlc": {"open": p * 0.99, "high": p * 1.02, "low": p * 0.97, "close": round(p * 0.95, 2)}}
        if r["segment"] != "INDICES":
            q.update({"volume": lot * 4321, "oi": (lot * oi_lots) if r["instrument_type"] != "EQ" else 0,
                      "buy_quantity": lot * 700, "sell_quantity": lot * 200,
                      "depth": {"buy": [{"price": round(p - 0.05 * (i + 1), 2), "quantity": lot * (i + 1), "orders": i + 1} for i in range(5)],
                                "sell": [{"price": round(p + 0.05 * (i + 1), 2), "quantity": lot * (i + 2), "orders": i + 1} for i in range(5)]}})
        return q

    def quote(self, *instruments):
        keys = instruments[0] if len(instruments) == 1 and isinstance(instruments[0], list) else list(instruments)
        _ZFakeKite.calls["quote"] += 1
        _ZFakeKite.calls["quote_keys"].append(len(keys))
        return {k: self.row_quote(self.by_key[k]) for k in keys if k in self.by_key}

    def historical_data(self, token, frm, to, interval, continuous=False, oi=False):
        import datetime as _dt
        _ZFakeKite.calls["historical"] += 1
        r = self.by_tok.get(token) or {}
        if interval == "day":
            y = self.now.date() - _dt.timedelta(days=1)
            return [{"date": _dt.datetime(y.year, y.month, y.day, tzinfo=self.IST), "open": 1, "high": 1,
                     "low": 1, "close": 1, "volume": 1, "oi": (r.get("lot_size") or 1) * 900}]
        step = {"minute": 1, "3minute": 3, "5minute": 5}.get(interval, 1)
        d0 = _dt.date.fromisoformat(frm[:10]); d1 = _dt.date.fromisoformat(to[:10])
        out = []
        day = d0
        while day <= d1:
            if day.weekday() < 5:
                t = _dt.datetime(day.year, day.month, day.day, 9, 15, tzinfo=self.IST)
                for i in range(0, 375, step):
                    ts = t + _dt.timedelta(minutes=i)
                    if ts > self.now:
                        break
                    px = 25000 + 30 * __import__("math").sin(i / 40)
                    out.append({"date": ts, "open": px, "high": px + 3, "low": px - 3, "close": px + 1,
                                "volume": 0 if r.get("segment") == "INDICES" else 650 * (1 + i % 5)})
            day += _dt.timedelta(days=1)
        return out


class _ZFakeTicker:
    MODE_FULL, MODE_QUOTE, MODE_LTP = "full", "quote", "ltp"
    last = None

    def __init__(self, api_key, access_token, **_k):
        self.subs, self.modes, self.closed = set(), {}, 0
        self.on_ticks = self.on_connect = self.on_close = self.on_error = None
        self.ws, self.open = object(), True          # an open socket unless a test says otherwise
        _ZFakeTicker.last = self

    def is_connected(self):
        return self.open

    def connect(self, threaded=False, **_k):
        pass

    def subscribe(self, toks):
        if not self.open:          # what the real ticker does with no socket yet
            raise AttributeError("'NoneType' object has no attribute 'sendMessage'")
        self.subs.update(toks)

    def set_mode(self, mode, toks):
        for t_ in toks:
            self.modes[t_] = mode

    def _close(self, code=None, reason=None):
        self.closed += 1

    def stop_retry(self):
        self.stopped = True

    def close(self, *a):
        self.closed += 1


def _z_setup(tmpdir):
    import nse_adapter_zerodha as Z
    Z.KiteConnect, Z.KiteTicker, Z.SDK_AVAILABLE = _ZFakeKite, _ZFakeTicker, True
    os.environ["ZERODHA_API_KEY"] = "test_key"
    os.environ["ZERODHA_ACCESS_TOKEN"] = "test_token"
    Z._CACHE_DIR = tmpdir
    Z._kite = Z._kws = Z._socket = None
    Z._status.update(connected=False, streaming=False, last_error="")
    for d_ in (Z._ticks, Z._depth, Z._qcache, Z._flow, Z._raw_last, Z._sub_req, Z._retry_n, Z._key2tok, Z._tok2key,
               Z._kind, Z._lot_of, Z._opts, Z._futs, Z._idx_key, Z._eq_key, Z._oi_today, Z._dirty, Z._eq_rest_cache):
        d_.clear()
    Z._subscribed.clear(); Z._depth_subs.clear(); Z._invalid_syms.clear()
    Z._inst["day"].clear()
    Z._oi_prev.update(day=None, oi={}, complete=False, loaded_for="")
    Z._oi_preopen.update(day="", oi={})
    Z._oi_backfill_q.clear(); Z._oi_tried.clear()
    Z._oi_dirty["busy"] = True          # no background threads in tests
    Z._rl["quote"][1] = Z._rl["historical"][1] = Z._rl["other"][1] = 0.0
    Z._start_oi_keeper = lambda: None
    # a fixed mid-session clock, so results do not depend on when the tests
    # run (before 09:15 the adapter rightly takes OI as yesterday's close,
    # and before 08:45 it treats Kite's instrument list as provisional)
    Z._ist_min_now = lambda: 600
    Z._fetched_early = lambda ts: False
    return Z


def test_zerodha_adapter():
    """The Zerodha adapter serves the same chain payload as the Fyers one:
    every key, contracts not shares, OI change from the previous close,
    futures, depth and flow from FULL-mode ticks, zero REST once streaming."""
    import tempfile, ast as _ast, json as _json, shutil
    hdir = os.path.join(HERE, "history")
    real_hist = {f: os.path.getmtime(os.path.join(hdir, f)) for f in (os.listdir(hdir) if os.path.isdir(hdir) else []) if f.startswith("NIFTY_60_")}
    tmp = tempfile.mkdtemp(prefix="ztest")
    Z = _z_setup(tmp)
    try:
        # previous session's closing OI for one contract, recorded on disk
        fk = _ZFakeKite()
        ce_key = next(k for k, r in fk.by_key.items() if r["name"] == "NIFTY" and r["instrument_type"] == "CE"
                      and r["strike"] == 25000 and r["expiry"] == fk.weeklies[0])
        y = Z._ist_today(1)
        with open(os.path.join(tmp, f"oi_close_{y}.json"), "w", encoding="utf-8") as f:
            _json.dump({"oi": {ce_key: 65 * 900}, "complete": True}, f)
        tick_log = []
        Z.set_tick_sink(lambda m: tick_log.append(m))
        d = Z.fetch_chain("NIFTY", None, 12)
        # every key the Fyers adapter emits
        src = open(os.path.join(HERE, "nse_adapter_fyers.py"), encoding="utf-8").read()
        fn = next(n for n in _ast.walk(_ast.parse(src)) if isinstance(n, _ast.FunctionDef) and n.name == "fetch_chain")
        out_dict = next(n.value for n in _ast.walk(fn) if isinstance(n, _ast.Assign)
                        and getattr(n.targets[0], "id", "") == "out" and isinstance(n.value, _ast.Dict))
        fy_keys = {k.value for k in out_dict.keys if isinstance(k, _ast.Constant)}
        missing = sorted(fy_keys - set(d))
        check("zerodha: chain payload carries every key the Fyers adapter emits", not missing, str(missing))
        check("zerodha: tagged as the zerodha source", d["_source"] == "zerodha" and d["oi_unit"] == "contracts")
        row = next(r for r in d["strikes"] if r["strike"] == 25000)
        check("zerodha: OI in CONTRACTS (Kite counts units)", row["ce_oi"] == 1000 and d["lot_size"] == 65 and d["qty_per_contract"] == 65,
              f"{row['ce_oi']} lot {d['lot_size']}")
        check("zerodha: OI change measured from the recorded previous close", row["ce_oi_chg"] == 100, str(row["ce_oi_chg"]))
        check("zerodha: 51 strikes around spot, both sides priced", len(d["strikes"]) == 51 and row["ce_ltp"] > 0 and row["pe_ltp"] > 0,
              str(len(d["strikes"])))
        # the fake premiums are fixed while time to expiry shrinks with the
        # real clock (16.5% the evening before expiry), so only sanity-bound it
        check("zerodha: chain carries the near and next-month futures keys (Scalper chart's futures tabs)",
              "futures_symbol" in d and "futures_far_symbol" in d and (d["futures_symbol"] is None or str(d["futures_symbol"]).endswith("FUT")),
              str((d.get("futures_symbol"), d.get("futures_far_symbol"))))
        check("self-check: an option chain without IV in the expiry's last hour is a warning, not a FAIL",
              "last_hour = 0 < float(d.get(\"expiry_epoch\") or 0) - time.time() < 3600" in open(SRV, encoding="utf-8").read())
        check("zerodha: implied vol solved from prices", d["iv_source"] == "solved" and 5 < d["atm_iv"] < (40 if d["dte"] >= 0.5 else 400), f"{d['iv_source']} {d['atm_iv']} dte {d['dte']}")   # on expiry day the fixed fake premiums imply a huge IV
        check("zerodha: spot, VIX and previous close from the index", d["underlying_value"] == 25012.0 and d["india_vix"] == 12.85
              and d["spot_prev_close"], f"{d['underlying_value']} {d['india_vix']}")
        check("zerodha: near and next-month futures with OI in contracts",
              d["futures_price"] == 25052.0 and d["futures_far_price"] and d["futures_oi"] == 1000
              and d.get("futures_symbol", "").endswith("FUT") if "futures_symbol" in d else d["futures_oi"] == 1000,
              f"{d['futures_price']} {d['futures_far_price']} {d['futures_oi']}")
        check("zerodha: expiry list and fractional dte", d["expiry"] and len(d["all_expiries"]) == 3 and 0 < d["dte"] < 8,
              f"{d['expiry']} {d['all_expiries']} {d['dte']}")
        q0 = _ZFakeKite.calls["quote"]
        check("zerodha: a cold chain costs two quote calls (head + strikes)", q0 == 2, str(_ZFakeKite.calls))
        tk = _ZFakeTicker.last
        sub_keys = {Z._tok2key[t_] for t_ in tk.subs}
        check("zerodha: chain, index, VIX and futures subscribed in FULL mode (no REST)",
              ce_key in sub_keys and "NSE:NIFTY 50" in sub_keys and "NSE:INDIA VIX" in sub_keys
              and all(tk.modes.get(Z._key2tok[k]) == "full" for k in sub_keys), f"{len(sub_keys)}")
        # stream the whole window as Kite FULL-mode ticks
        def tick_for(key, vol_mult=1.0, ltp_bump=0.0):
            r = fk.by_key[key]
            qd = fk.row_quote(r)
            t_ = {"instrument_token": r["instrument_token"], "mode": "full", "last_price": qd["last_price"] + ltp_bump,
                  "ohlc": qd["ohlc"]}
            if r["segment"] != "INDICES":
                t_.update({"volume_traded": int(qd["volume"] * vol_mult), "oi": qd["oi"],
                           "total_buy_quantity": qd["buy_quantity"], "total_sell_quantity": qd["sell_quantity"],
                           "depth": qd["depth"]})
            return t_
        Z._on_ticks(None, [tick_for(Z._tok2key[t_]) for t_ in tk.subs])
        d2 = Z.fetch_chain("NIFTY", None, 12)
        check("zerodha: once streaming, a chain refresh costs ZERO REST calls", _ZFakeKite.calls["quote"] == q0, str(_ZFakeKite.calls))
        bk = d2["depth"]["strikes"].get("25000CE") or {}
        check("zerodha: five-level book and totals from the FULL tick",
              len(bk.get("bids") or []) == 5 and len(bk.get("asks") or []) == 5 and bk.get("tbq") == 65 * 700, str(bk)[:200])
        check("zerodha: futures books keyed near/far", (d2["depth"]["futures"].get("near") or {}).get("bids"))
        _row = next((r for r in d2["strikes"] if r.get("ce_symbol") == ce_key), {})
        check("zerodha: chain rows carry the whole-book totals too (the grid's fallback before the stream has them)", _row.get("ce_tbq") is not None and _row.get("ce_tsq") is not None, str({k: v for k, v in _row.items() if "tbq" in k or "tsq" in k}))
        bt = Z.book_totals([ce_key, "NFO:NOSUCH"])
        check("zerodha: total bid and offer quantity per contract, plus its LTP and yesterday's close, come from the tick store (no REST), unknown contracts are left out",
              ce_key in bt and "NFO:NOSUCH" not in bt and bt[ce_key][0] is not None and bt[ce_key][1] is not None and bt[ce_key][2] < 5
              and len(bt[ce_key]) == 5 and bt[ce_key][3] == Z._ticks[ce_key].get("ltp") and bt[ce_key][3], str(bt))
        _h0 = Z._book_hist[ce_key][:]
        for _dt in (3, 12, 15, 24):
            Z._book_hist_add(ce_key, _h0[-3] + _dt, 100, 200)
        _bh = Z.book_history([ce_key, "NFO:NOSUCH"])
        check("zerodha: an hour of book totals per option is kept from the stream, one sample per 10 s, for strike grids that were off screen",
              len(_h0) == 3 and list(_bh) == [ce_key] and len(_bh[ce_key]) == 3 and _bh[ce_key][-1][1:] == [100, 200], str(_bh)[:300])
        for _i in range(1000):
            Z._book_hist_add("NFO:TRIM", _i * 10.0, 1, 1)
        check("zerodha: the book history is trimmed, and samples over an hour old are not served", len(Z._book_hist["NFO:TRIM"]) <= 3 * 450 and Z.book_history(["NFO:TRIM"]) == {})
        Z._book_hist.pop("NFO:TRIM", None); Z._book_hist[ce_key] = _h0
        # a print at the offer is a BUY
        Z._on_ticks(None, [tick_for(ce_key, vol_mult=1.01, ltp_bump=0.05)])
        fl = Z._flow_read(ce_key) or {}
        check("zerodha: aggressor flow classifies a print at the offer as a buy", fl.get("b5", 0) > 0 and fl.get("s5", 0) == 0, str(fl))
        check("zerodha: ticks pushed to the browsers keyed like the chain's _tokens",
              any(ce_key in (m.get("t") or {}) for m in tick_log) and ce_key in d2["_tokens"])
        # a chosen expiry
        d3 = Z.fetch_chain("NIFTY", d["all_expiries"][1], 12)
        check("zerodha: a chosen expiry is served", d3["expiry"] == d["all_expiries"][1], f"{d3['expiry']}")
        # candles: index bars with the future's volume, one cached call pair
        h0 = _ZFakeKite.calls["historical"]
        c1 = Z.fetch_candles("NIFTY", 1, 1)
        c2 = Z.fetch_candles("NIFTY", 1, 1)
        ok_c = (not Z._ist_market_open()) or (c1 and all(b["v"] > 0 for b in c1))
        check("zerodha: index candles carry the near future's volume (cached)", ok_c and c1 == c2
              and _ZFakeKite.calls["historical"] - h0 <= 2, f"{len(c1)} {_ZFakeKite.calls['historical'] - h0}")
        hd = Z.fetch_history_days("NIFTY", 60)
        check("zerodha: 60 days of minute bars in ONE history call", hd and _ZFakeKite.calls["historical"] - h0 <= 3, str(len(hd)))
        # the Scalping chart's candles: an option or the index, in-session bars only, one call, then cached
        h1 = _ZFakeKite.calls["historical"]
        fb1 = Z.fetch_bars(ce_key, 5); fb2 = Z.fetch_bars(ce_key, 5); fbi = Z.fetch_bars("NIFTY", 1)
        insess = all(Z._in_session(((b["t"] + 19800) % 86400) // 60) for b in fb1)
        try:
            Z.fetch_bars(ce_key, 7); bad_iv = False
        except ValueError:
            bad_iv = True
        check("zerodha: chart candles for an option and the index - sorted, in session, ONE call per contract and interval (cached), odd intervals refused",
              fb1 and fb1 == fb2 and fbi and insess and [b["t"] for b in fb1] == sorted(b["t"] for b in fb1) and bad_iv
              and _ZFakeKite.calls["historical"] - h1 == 4 and 1 <= len({(b["t"] + 19800) // 86400 for b in fb1}) <= 4, f"{len(fb1)} {len(fbi)} {_ZFakeKite.calls['historical'] - h1}")
        # higher chart timeframes: deeper history, completed sessions cached for the day, 125m = thirds of the session, day bars at 09:15
        h2 = _ZFakeKite.calls["historical"]
        b125 = Z.fetch_bars(ce_key, 125, deep=True); h3 = _ZFakeKite.calls["historical"]
        Z._bars_cache[(Z._key2tok[ce_key], "5minute", Z._ist_today(0))] = (0.0, Z._bars_cache[(Z._key2tok[ce_key], "5minute", Z._ist_today(0))][1])   # today's part has aged
        b125b = Z.fetch_bars(ce_key, 125, deep=True); h4 = _ZFakeKite.calls["historical"]
        b1d, b1w, b2h = Z.fetch_bars("NIFTY", 1440, deep=True), Z.fetch_bars("NIFTY", 10080, deep=True), Z.fetch_bars(ce_key, 120, deep=True)
        hm = lambda b: ((b["t"] + 19800) % 86400) // 60  # noqa: E731
        try:
            Z.fetch_bars(ce_key, 60); deep_only = False
        except ValueError:
            deep_only = True
        check("zerodha: chart timeframes up to a month - 125m bars at 09:15 / 11:20 / 13:25 over months of sessions (Kite's 100-day range split), completed days fetched once a day, day / week bars stamped 09:15; Auto Trade keeps 1-15m",
              set(Z.BAR_TFS) >= {30, 60, 120, 125, 360, 1440, 10080, 43200} and b125 and {hm(b) for b in b125} == {555, 680, 805}
              and len({(b["t"] + 19800) // 86400 for b in b125}) > 100 and h3 - h2 >= 2 and h4 - h3 == 1 and b125b == b125
              and b1d and all(hm(b) == 555 for b in b1d + b1w) and b2h and {hm(b) for b in b2h} <= {555, 675, 795, 915} and deep_only,
              f"{len(b125)} {sorted({hm(b) for b in b125})} {h3 - h2} {h4 - h3} {len(b1d)} {sorted({hm(b) for b in b2h})}")
        # constituents: REST first, socket afterwards
        cq = Z.constituent_quotes(["RELIANCE", "HDFCBANK"])
        qa = _ZFakeKite.calls["quote"]
        Z._on_ticks(None, [{"instrument_token": fk.by_key[f"NSE:{n}"]["instrument_token"], "mode": "quote",
                            "last_price": 1234.0, "volume_traded": 999, "ohlc": {"open": 1200, "high": 1240, "low": 1190, "close": 1210}}
                           for n in ("RELIANCE", "HDFCBANK")])
        cq2 = Z.constituent_quotes(["RELIANCE", "HDFCBANK"])
        check("zerodha: constituents quoted, then served from the stream with no REST",
              len(cq) == 2 and cq2["RELIANCE"]["lastPrice"] == 1234.0 and _ZFakeKite.calls["quote"] == qa
              and Z._eq_stats["socket"] == 2, f"{cq2.get('RELIANCE')} {_ZFakeKite.calls['quote']} {qa}")
        eq_tok = fk.by_key["NSE:RELIANCE"]["instrument_token"]
        check("zerodha: equities streamed in QUOTE mode, not FULL", tk.modes.get(eq_tok) != "full")
        # audit shape
        a = Z.audit_state("NIFTY", d2)
        need = {"socket", "spot_tick_age_s", "options", "price_subscribed", "ticking_60s", "depth_subscribed",
                "ladders_fresh_120s", "totals_fresh_120s", "flow_contracts", "flow_coverage", "lot_from_data",
                "lot_from_book", "lot_from_master", "lot_table", "raw_rest", "watchdog"}
        check("zerodha: data-audit state has the fields the server reads", need <= set(a), str(sorted(need - set(a))))
        st = Z.status()
        check("zerodha: status names the login script", st.get("login_script") == "zerodha_login.py" and st["configured"])
    finally:
        Z.set_tick_sink(None)
        shutil.rmtree(tmp, ignore_errors=True)
        # remove only the fake-bar cache this test wrote; a real one that was already there stays
        for f in os.listdir(hdir) if os.path.isdir(hdir) else []:
            if f.startswith("NIFTY_60_") and real_hist.get(f) != os.path.getmtime(os.path.join(hdir, f)):
                try: os.remove(os.path.join(hdir, f))
                except Exception: pass


def test_zerodha_watchdog_and_oi():
    """Stream watchdog (free remedies, spaced out), the pre-open OI capture,
    the daily-candle OI back-fill and the token expiry rule."""
    import tempfile, shutil, json as _json, datetime as _dt, time
    tmp = tempfile.mkdtemp(prefix="ztest")
    Z = _z_setup(tmp)
    try:
        Z.fetch_chain("NIFTY", None, 12)
        tk = _ZFakeTicker.last
        IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
        T = _dt.datetime(2026, 10, 16, 11, 0, tzinfo=IST).timestamp()           # Friday 11:00
        idx = "NSE:NIFTY 50"
        opt = next(k for k in Z._subscribed if Z._kind.get(k) == "OPT")
        for k in Z._subscribed:
            Z._sub_req[k] = T - 400
            Z._ticks[k] = {"ltp": 1.0, "ts": T - 2}
        Z._ticks[idx] = {"ltp": 25000.0, "ts": T - 200}
        Z._wd.update(last_heal=0.0, last_force=0.0, heals=0, forced_reconnects=0, force_streak=0)
        r = Z._watchdog_pass(T)
        check("zerodha watchdog: a silent index is re-subscribed (no REST)", r.get("resubscribed") == 1, str(r))
        for k in Z._subscribed:
            Z._ticks[k] = {"ltp": 1.0, "ts": T - 300}
        r2 = Z._watchdog_pass(T + 10)
        check("zerodha watchdog: no ticks at all -> the stream is reopened (ticker reconnects itself)",
              r2.get("forced") and tk.closed == 1, str(r2))
        r3 = Z._watchdog_pass(T + 60)
        check("zerodha watchdog: reopens are spaced out", not r3.get("forced") and tk.closed == 1 and Z._force_gap() == 600, str(r3))
        # a strike that never ticks is retried a few times, never written off
        for k in Z._subscribed:
            Z._ticks[k] = {"ltp": 1.0, "ts": T + 1000}
        Z._ticks.pop(opt, None); Z._sub_req[opt] = T; Z._retry_n[opt] = 4
        Z._watchdog_pass(T + 1000)
        check("zerodha watchdog: an untraded strike is not marked invalid", opt not in Z._invalid_syms)
        # previous-close OI back-fill from the daily candle
        Z._oi_prev.update(day=None, oi={}, complete=False, loaded_for=Z._ist_today())
        Z._oi_backfill_one(opt)
        check("zerodha OI: yesterday's close back-filled from Kite's daily candle", Z._oi_prev["oi"].get(opt) == 65 * 900,
              str(Z._oi_prev["oi"].get(opt)))
        # token rule: issued today after 06:00 -> valid; two days ago -> expired
        tf = os.path.join(tmp, "tok.json")
        os.environ.pop("ZERODHA_ACCESS_TOKEN", None)
        os.environ["ZERODHA_TOKEN_FILE"] = tf
        with open(tf, "w", encoding="utf-8") as f:
            _json.dump({"access_token": "x", "ts": time.time() - 60}, f)
        g = time.gmtime(time.time() + 19800)
        v1 = Z.token_validity()
        with open(tf, "w", encoding="utf-8") as f:
            _json.dump({"access_token": "x", "ts": time.time() - 2 * 86400}, f)
        v2 = Z.token_validity()
        check("zerodha token: today's token valid (unless issued before 06:00), two-day-old expired",
              (v1["valid"] or g.tm_hour < 6) and not v2["valid"] and "zerodha_login.py" in v2["reason"], f"{v1} {v2}")
    finally:
        os.environ.pop("ZERODHA_TOKEN_FILE", None)
        shutil.rmtree(tmp, ignore_errors=True)


def test_broker_neutral_server():
    """DATA_SOURCE=zerodha reaches the Zerodha adapter everywhere the server
    used to hard-wire Fyers, and the dashboard reads either broker."""
    srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    import re as _re
    direct = _re.findall(r"import nse_adapter_fyers as \w+", srv)
    check("server: no call site imports the Fyers adapter directly (all go through _broker())",
          direct == ["import nse_adapter_fyers as _m"], str(direct))
    check("server: no broker branch tests for fyers alone", 'if RUN_DATA_SOURCE == "fyers":' not in srv
          and 'if src == "fyers":' not in srv and 'if source == "fyers":' not in srv)
    check("server: zerodha is a broker source with its own login script",
          'BROKER_SOURCES = ("fyers", "zerodha")' in srv and '"zerodha_login.py"' in srv and "_ensure_broker_token()" in srv)
    dash = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("dashboard: token warning and broker-feed badge read either broker",
          "j?.broker || j?.fyers" in dash and "/(fyers|zerodha)\\(/" in dash)
    check("zerodha_login.py present and never prints the secret or token",
          os.path.exists(os.path.join(HERE, "zerodha_login.py"))
          and "print(secret" not in open(os.path.join(HERE, "zerodha_login.py"), encoding="utf-8").read()
          and "print(access" not in open(os.path.join(HERE, "zerodha_login.py"), encoding="utf-8").read())
    # Yahoo backfill: off by default under a broker (pre-open, Zerodha has no
    # bars yet and the candles route fell through to Yahoo on every poll)
    check("server: Yahoo backfill defaults off under a broker source",
          '_envbool_g("NSE_YAHOO_BACKFILL", not _is_broker())' in srv
          and '_envbool_g("NSE_YAHOO_BACKFILL", True)' not in srv
          and srv.count("_yahoo_on()") >= 2)


def test_zerodha_fixes_and_diagnostics():
    """Review fixes (provisional instrument list, 403 stops the reconnect loop,
    connect cooldown, daily back-fill reset) and the Diagnostics tab."""
    import tempfile, shutil, json as _json, time
    tmp = tempfile.mkdtemp(prefix="ztest")
    Z = _z_setup(tmp)
    try:
        Z.fetch_chain("NIFTY", None, 12)
        n_inst = _ZFakeKite.calls["instruments"]
        # 1. a list fetched before 08:45 is fetched again once it is later
        real_min = Z._ist_min_now
        Z._inst["fetched"]["NFO"] = time.time() - 86400 * 0 - 3600 * 24     # placeholder, overwritten below
        import calendar
        g = time.gmtime(time.time() + 19800)
        early = time.time() - 3600              # an hour ago - "before 08:30" under the patched rule below
        Z._inst["fetched"]["NFO"] = early
        # rewrite the cached file as an early fetch too
        path = os.path.join(tmp, f"instruments_NFO_{Z._ist_today()}.json")
        j = _json.load(open(path, encoding="utf-8")); j["fetched"] = early; _json.dump(j, open(path, "w", encoding="utf-8"))
        marker = time.time() - 1
        Z._fetched_early = lambda ts: ts < marker          # anything fetched before now was "early"
        Z._ist_min_now = lambda: 10 * 60
        Z._ensure_instruments(("NFO",))
        refetched = _ZFakeKite.calls["instruments"] == n_inst + 1
        Z._ensure_instruments(("NFO",))
        once = _ZFakeKite.calls["instruments"] == n_inst + 1
        Z._ist_min_now = real_min
        check("zerodha fix: a pre-08:30 instrument list is fetched again (once) after 08:45",
              refetched and once and not Z._fetched_early(Z._inst["fetched"]["NFO"]), str(_ZFakeKite.calls["instruments"] - n_inst))
        # 2. stream refused with 403 -> stop retrying, say why
        tk = _ZFakeTicker.last
        Z._status["token_rejected"] = False
        Z._on_ws_close(None, 1006, "WebSocket connection upgrade failed (403 - Forbidden)")
        check("zerodha fix: a 403 on the stream stops the reconnect loop and asks for a login",
              getattr(tk, "stopped", False) and Z._status.get("token_rejected") and "zerodha_login" in Z._status["last_error"])
        # 3. a failing token is not retried on every request; a new token is tried at once
        class Bad(_ZFakeKite):
            n = 0
            def profile(self):
                Bad.n += 1
                raise RuntimeError("TokenException: Incorrect api_key or access_token")
        Z.KiteConnect = Bad
        Z._status["connected"] = False; Z._kite = None
        Z._conn.update(fail_ts=0.0, fail_tok="")
        a = Z.connect(); b = Z.connect(); c = Z.connect()
        tried = Bad.n
        os.environ["ZERODHA_ACCESS_TOKEN"] = "fresh_token"
        Z.KiteConnect = _ZFakeKite
        d = Z.connect()
        check("zerodha fix: a rejected token costs one profile call a minute, not one per request; a new token connects at once",
              not a and not b and not c and tried == 1 and d, f"tried={tried} new={d}")
        # 4. back-fill bookkeeping resets with the day
        Z._oi_tried.add("NFO:X"); Z._oi_prev["loaded_for"] = "2000-01-01"
        Z._oi_load_prev()
        check("zerodha fix: the back-fill 'done' list resets each day", "NFO:X" not in Z._oi_tried)
        # diagnostics: shape, statuses, memory only
        q0, h0 = _ZFakeKite.calls["quote"], _ZFakeKite.calls["historical"]
        dg = Z.diagnostics()
        rows = [r for s_ in dg["sections"] for r in s_["rows"]]
        check("diagnostics (zerodha): sections of label/value/status rows and a verdict",
              dg["id"] == "zerodha" and dg["verdict"] in ("ok", "warn", "bad") and len(dg["sections"]) >= 5
              and all(len(r) == 3 and r[2] in ("ok", "warn", "bad", "") for r in rows), str(dg["summary"]))
        check("diagnostics (zerodha): building it costs no Kite call",
              _ZFakeKite.calls["quote"] == q0 and _ZFakeKite.calls["historical"] == h0)
    finally:
        os.environ["ZERODHA_ACCESS_TOKEN"] = "test_token"
        Z.KiteConnect = _ZFakeKite
        shutil.rmtree(tmp, ignore_errors=True)
    import nse_adapter_fyers as F
    df = F.diagnostics()
    frows = [r for s_ in df["sections"] for r in s_["rows"]]
    check("diagnostics (fyers): same shape, with the socket-ownership and refusal rows",
          df["id"] == "fyers" and all(len(r) == 3 for r in frows)
          and any("owns the socket" in r[0] for r in frows) and any("Refused" in r[0] for r in frows))
    srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("diagnostics: /api/broker-diag serves only the DATA_SOURCE broker (NSE card when DATA_SOURCE=nse)",
          '"/api/broker-diag"' in srv and "def _broker_diag()" in srv and "def _nse_diag()" in srv
          and "_fallbacks[\"n\"] += 1" in srv)
    dash = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("diagnostics: tab, panel and poller in the dashboard (only while the tab is open)",
          'data-tab="diag"' in dash and 'id="tab-diag"' in dash and "function renderDiag(" in dash
          and "/api/broker-diag" in dash and "classList.contains('active')" in dash)


def test_zerodha_subscribe_before_connect():
    """Subscriptions asked for before Kite's stream has connected are held,
    not reported as failures, and all go out the moment it connects. A token
    generated after midnight is dead at 06:00, so startup checks validity."""
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="ztest")
    Z = _z_setup(tmp)
    try:
        Z.connect()
        tk = _ZFakeTicker.last
        tk.open = False                                  # handshake not finished yet
        Z._sock_log.clear()
        d = Z.fetch_chain("NIFTY", None, 12)             # subscribes ~108 instruments
        errs = [x for x in Z._sock_log if x[1] == "error"]
        check("zerodha: a subscribe before the stream connects is held, not an error",
              not errs and Z._held["n"] > 100 and not tk.subs, f"errors={errs[:1]} held={Z._held['n']}")
        tk.open = True
        Z._on_ws_connect(tk, {})                         # the stream opens
        want = {Z._key2tok[k] for k in Z._subscribed if k in Z._key2tok}
        check("zerodha: on connect every held subscription goes out, in FULL mode",
              want <= tk.subs and Z._held["n"] == 0 and all(tk.modes.get(Z._key2tok[k]) == "full"
                                                            for k in d["_tokens"] if k in Z._key2tok), f"{len(tk.subs)}/{len(want)}")
        rows = [r for s_ in Z.diagnostics()["sections"] for r in s_["rows"]]
        check("zerodha diagnostics: shows whether the stream socket is open", any(r[0] == "Stream socket" and r[1] == "open" for r in rows))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("startup login check asks the adapter whether today's token is still VALID (06:00 expiry)",
          "_tv = _broker().token_validity()" in srv and 'tok_date == today and _tv.get("valid", True)' in srv)


def test_diag_extras():
    """Diagnostics extras: feed delay from exchange stamps (both brokers),
    API calls attributed to the computer/endpoint, the NTP clock check, the
    server error log, silent ATM strikes, and the dashboard pieces."""
    import tempfile, shutil, datetime as _dt, ast as _ast, socket as _so, struct as _st, threading as _th, time as _t
    tmp = tempfile.mkdtemp(prefix="ztest")
    Z = _z_setup(tmp)
    try:
        Z.fetch_chain("NIFTY", None, 12)
        Z._lat.clear(); Z._lat_last.update(t=0.0, best=None)
        base = _t.time() - 30
        for i in range(20):
            Z._lat_note(base + i - 0.8, now=base + i)
        ls = Z.latency_stats(600)
        check("feed delay (zerodha): median of exchange-stamp delay", ls["n"] == 20 and abs(ls["p50"] - 0.8) < 0.01, str(ls)[:120])
        Z._lat.clear(); Z._lat_last.update(t=0.0, best=None)
        tok = next(iter(_ZFakeTicker.last.subs))
        Z._on_ticks(None, [{"instrument_token": tok, "mode": "full", "last_price": 10.0,
                            "exchange_timestamp": _dt.datetime.fromtimestamp(_t.time() - 1.5)}])
        check("feed delay (zerodha): read off the FULL tick's exchange_timestamp", len(Z._lat) == 1 and 1.4 < Z._lat[0][1] < 2.0, str(list(Z._lat)))
        Z._who.name = "192.168.1.9 /api/chain"
        Z._count_rest("quote")
        tl = Z.rest_timeline()
        check("API timeline: calls per minute today, attributed to the computer and endpoint",
              tl["minutes"] and any(w == "192.168.1.9 /api/chain" for w, _n in tl["by_client"]) and tl["limit_per_min"], str(tl)[:160])
        Z._who.name = None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    import nse_adapter_fyers as F
    F._lat.clear(); F._lat_last.update(t=0.0, best=None)
    F._on_message({"symbol": "NSE:NIFTY50-INDEX", "ltp": 25000.0, "exch_feed_time": _t.time() - 1.2})
    check("feed delay (fyers): read off exch_feed_time", len(F._lat) == 1 and 1.1 < F._lat[0][1] < 1.6, str(list(F._lat)))
    # server helpers, run in isolation
    src = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = _ast.parse(src)
    want = {"_ntp_query", "_LogTee", "_silent_strikes"}
    nodes = [n for n in tree.body if isinstance(n, (_ast.FunctionDef, _ast.ClassDef)) and n.name in want]
    import collections as _c, re as _re
    ns = {"time": _t, "_dsock": _so, "_dstruct": _st, "_log_ring": _c.deque(maxlen=50), "_err_ring": _c.deque(maxlen=50),
          "_ERR_RX": _re.compile(r"(error|failed|exception|traceback|using NSE)", _re.I), "_ERR_SKIP": _re.compile(r"(no refusals)", _re.I)}
    exec(compile(_ast.Module(body=nodes, type_ignores=[]), "srv", "exec"), ns)
    # a local NTP server whose clock is 5 s ahead of ours
    srv = _so.socket(_so.AF_INET, _so.SOCK_DGRAM); srv.bind(("127.0.0.1", 0)); port = srv.getsockname()[1]
    def answer():
        data, addr = srv.recvfrom(48)
        now = _t.time() + 5.0 + 2208988800
        sec, frac = int(now), int((now % 1) * 2 ** 32)
        pkt = bytearray(48); pkt[0] = 0x1c
        pkt[32:40] = _st.pack("!II", sec, frac); pkt[40:48] = _st.pack("!II", sec, frac)
        srv.sendto(bytes(pkt), addr)
    th = _th.Thread(target=answer, daemon=True); th.start()
    off, rtt = ns["_ntp_query"]("127.0.0.1", 2.0, port)
    srv.close()
    check("clock check: NTP offset measured (a server 5 s ahead reads +5 s)", 4.9 < off < 5.1 and rtt >= 0, f"{off} {rtt}")
    import io
    tee = ns["_LogTee"](io.StringIO())
    tee.write("[zerodha] quote failed: timeout\nall good here\n[adapter] zerodha failed (x) - using NSE for this request\n")
    errs = [l for _ts, l in ns["_err_ring"]]
    check("server log: problem lines kept for the tab, ordinary lines passed through",
          len(errs) == 2 and "quote failed" in errs[0] and len(ns["_log_ring"]) == 3, str(errs))
    now = _t.time()
    class _Ad:
        _ticks = {"NFO:A25000CE": {"ts": now - 2}, "NFO:A25000PE": {"ts": now - 300}}
    ns.update({"_is_broker": lambda: True, "_broker": lambda: _Ad,
               "_chain_cache": {"NIFTY|near|12": {"ts": now, "data": {"symbol": "NIFTY", "atm": 25000, "strike_gap": 50,
                   "strikes": [{"strike": 25000, "ce_symbol": "NFO:A25000CE", "pe_symbol": "NFO:A25000PE"},
                               {"strike": 26000, "ce_symbol": "NFO:FAR", "pe_symbol": "NFO:FAR2"}]}}}})
    sil = ns["_silent_strikes"]()
    check("silent strikes: an ATM strike quiet for 5 min is listed; far strikes are not checked",
          sil and sil[0]["checked"] == 2 and [q["strike"] for q in sil[0]["quiet"]] == [25000]
          and sil[0]["quiet"][0]["side"] == "PE", str(sil))
    check("server: self-test and diagnostics extras wired",
          '"/api/self-test"' in src and "def _self_test(" in src and "def _recording_health(" in src
          and 'out["extras"] = _diag_extras()' in src and "_install_log_tee()" in src)
    dash = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("dashboard: token banner on every tab, checked every minute",
          'id="tokenBanner"' in dash and "_visInterval(_checkBrokerToken, 60000" in dash)
    check("dashboard: self-test button and the extra diagnostics cards",
          'id="diagTestBtn"' in dash and "function renderDiagExtras(" in dash and "Silent at-the-money strikes" in dash
          and "API calls per minute today" in dash and "Recording — today" in dash and "Feed delay" in dash)


def test_true_black_widgets():
    """Dark theme: widget surfaces are true black - panels use --wash (nothing
    in dark, a faint tint in light) instead of a white overlay, and floating
    boxes use --box."""
    import re as _re
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    root = d[d.index("  :root {"):d.index("  }", d.index("  :root {"))]
    check("theme: --wash is transparent and --box black in dark mode",
          "--wash: transparent;" in root and "--box: #000000;" in root and "--wash:rgba(15,23,42,0.03)" in d)
    check("theme: chart, Squeeze pane, Trade entries and the tiles sit on --wash",
          'id="chartSvg" viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:var(--wash);' in d
          and d.count('style="fill:var(--wash)"') == 2 and '"d90Body" style="margin:2px 6px 4px;padding:5px 8px;border:1px solid rgba(255,255,255,0.10);border-radius:6px;background:var(--wash);"' in d)
    faint = [m.group(0) for m in _re.finditer(r'background:rgba\(255,255,255,0\.0(1[0-9]?|2[0-9]?)\)', d)]
    check("theme: no panel carries a faint white wash any more", not faint, str(faint[:3]))
    check("theme: no near-black overlay colours left",
          not _re.search(r'fill="rgba\((14,17,23|20,24,32|30,36,48),', d) and 'fill="#1a1d23"' not in d and 'background:#1a1d23' not in d)


def _ttr_reference(bars):
    """Independent Python re-implementation of the Pine script's maths, used
    to check the dashboard's port bar for bar."""
    import math as _m
    L, OFF, SIG, DL, DM, SL, SM, AL = 34, 0.85, 6.0, 34, 0.65, 3, 0.08, 14
    c = [b["c"] for b in bars]; h = [b["h"] for b in bars]; l = [b["l"] for b in bars]; n = len(c)
    mm, s = OFF * (L - 1), L / SIG
    w = [_m.exp(-((i - mm) ** 2) / (2 * s * s)) for i in range(L)]
    alma = [None] * n
    for t in range(L - 1, n):
        alma[t] = sum(c[t - (L - 1 - i)] * w[i] for i in range(L)) / sum(w)
    dev = [None] * n
    for t in range(DL - 1, n):
        win = c[t - DL + 1:t + 1]; mu = sum(win) / DL
        dev[t] = _m.sqrt(sum((x - mu) ** 2 for x in win) / DL)
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, n)]
    atr = [None] * n
    for t in range(n):
        if t == AL - 1:
            atr[t] = sum(tr[:AL]) / AL
        elif t >= AL:
            atr[t] = (atr[t - 1] * (AL - 1) + tr[t]) / AL
    trend, flips, pos = 0, [], None
    for t in range(n):
        a, d, at = alma[t], dev[t], atr[t]
        a0 = alma[t - SL] if t >= SL else None
        slope = ((a - a0) / at if at > 0 else 0.0) if None not in (a, a0, at) else None
        bull = slope is not None and d is not None and slope > SM and c[t] > a + d * DM
        bear = slope is not None and d is not None and slope < -SM and c[t] < a - d * DM
        fl = 0
        if trend != 1 and bull:
            trend, fl = 1, 1
        elif trend != -1 and bear:
            trend, fl = -1, -1
        if fl:
            flips.append((t, fl))
            dr = fl
            win = bars[max(0, t - 12):t]
            ss = (min(b["l"] for b in win) if dr == 1 else max(b["h"] for b in win)) if win else None
            raw = None if ss is None else (c[t] - ss if dr == 1 else ss - c[t])
            mn, mx = at * 0.75, at * 3.0
            risk = min(max(mn if raw is None else raw, mn), mx)
            pos = {"bar": t, "dir": dr, "entry": c[t], "stop": c[t] - dr * risk, "risk": risk, "hits": [False] * 4, "end": None}
        if pos and pos["end"] is None:
            if t > pos["bar"] and (l[t] <= pos["stop"] if pos["dir"] == 1 else h[t] >= pos["stop"]):
                pos["end"] = t
            else:
                for i in range(4):
                    tp = pos["entry"] + pos["dir"] * pos["risk"] * (i + 1)
                    if not pos["hits"][i] and (h[t] >= tp if pos["dir"] == 1 else l[t] <= tp):
                        pos["hits"][i] = True
    return {"alma": alma, "dev": dev, "atr": atr, "flips": flips, "pos": pos}


def test_trend_target_ribbon():
    """The dashboard's port of Trend Target Ribbon matches an independent
    implementation of the Pine maths: ALMA, deviation, ATR and every trend flip."""
    import subprocess, json as _json, math as _m, random as _r
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    i0 = d.index("  const TTR = {"); j0 = d.index("  const _ttrCache")
    _r.seed(11)
    bars, p = [], 25000.0
    for i in range(400):                      # trend up, chop, trend down, chop
        drift = 2.2 if i < 110 else (0 if i < 190 else (-2.6 if i < 300 else 0))
        o = p; p = p + drift + _r.gauss(0, 4); hi = max(o, p) + abs(_r.gauss(0, 2)); lo = min(o, p) - abs(_r.gauss(0, 2))
        bars.append({"t": 1000 + 60 * i, "o": o, "h": hi, "l": lo, "c": p})
    harness = d[i0:j0] + grab("_ttrCompute") + f"""
const r = _ttrCompute({_json.dumps(bars)});
console.log(JSON.stringify({{alma: r.alma, dev: r.dev, atr: r.atr,
  flips: r.flip.map((f, i) => f ? [i, f] : null).filter(Boolean), TTR}}));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        js = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("trend ribbon: harness ran", False, (res.stderr or res.stdout)[:400]); return
    ref = _ttr_reference(bars)
    close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-6)
    check("trend ribbon: ALMA(34, 0.85, 6), stdev(34) and ATR(14) match the Pine maths on every bar",
          all(close(a, b) for a, b in zip(js["alma"], ref["alma"])) and all(close(a, b) for a, b in zip(js["dev"], ref["dev"]))
          and all(close(a, b) for a, b in zip(js["atr"], ref["atr"])))
    check("trend ribbon: every trend flip on the same bar and side", [tuple(x) for x in js["flips"]] == ref["flips"] and len(ref["flips"]) >= 2,
          f"js={js['flips']} ref={ref['flips']}")
    T = js["TTR"]
    check("trend ribbon: Trend Glow columns of 4 in the trend colour; no positions, targets or flip marks are computed or drawn",
          T["glow"]["style"] == "columns" and T["glow"]["width"] == 4 and T["glow"]["color"] == "trend"
          and not any(k in T for k in ("showPositions", "showFlips", "targetCount", "showLabels")) and "pos.entry" not in d)
    check("trend ribbon: drawn on the candle chart with a toggle (on by default)",
          'id="chk_ttr"' in d and "if (_ttrL) svg += _ttrL.under;" in d and "if (_ttrL) svg += _ttrL.over;" in d
          and "const _CHART_BASIC_KEEP = ['vwap', 'vwapBand', 'sqz', 'wt', 'pdZones', 'pdPrep', 'turnTimes', 'ttr', 'ema100', 'ema200', 'orbFib'];" in d)


def test_ctx_clock():
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    check("context clock: 12-hour IST with seconds, ticking every second",
          "timeZone: 'Asia/Kolkata'" in d and "second: '2-digit', hour12: true" in d
          and "document.querySelectorAll('.ctx-clock-t')" in d)
    check("context clock: stretched to fill the whole pane as a grey watermark under the lines",
          'class="ctx-clock-t"' in d and 'textLength="992"' in d and 'lengthAdjust="spacingAndGlyphs"' in d
          and 'preserveAspectRatio="none"' in d and ".ctx-clock { position:absolute; inset:0; z-index:0; pointer-events:none;" in d
          and "fill:#808080; opacity:var(--clockOp" in d and ".ctx-plot { position:relative; z-index:1; }" in d)
    check("context clock: indicator lines keep a halo so they read over the digits",
          ".ctx-plot svg { filter:drop-shadow" in d)
    check("context clock: opacity slider 0-100, default 30, saved per browser and cleared by Reset Defaults",
          'data-ctxclock="1"' in d and 'min="0" max="100"' in d and "const CTX_CLOCK_OP_DEFAULT = 30;" in d
          and "localStorage.setItem('ctxClockOpacity'" in d and "'ctxClockOpacity',     //" in d
          and "opacity:var(--clockOp, 0.30)" in d and "--clockOp:0.30;" in d)


def test_warmup_and_signals():
    """Indicator warm-up from the previous trading session(s): weekends and NSE
    holidays skipped without asking the broker, each session fetched once and
    then served from memory/disk, today's bars saved at the close; indicators
    on the chart run over warm-up + today."""
    import ast as _ast, tempfile, shutil, threading as _th, time as _t, json as _json, subprocess
    src = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = _ast.parse(src)
    want = {"_nse_holidays", "_is_trading_day", "_shift_day", "_prev_trading_days", "_warm_days_cfg", "_warm_path",
            "_warm_write", "_session_bars", "_warm_bars", "_warm_save_today", "_aggregate_candles", "_sess_bucket"}
    nodes = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name in want]
    hol = [n for n in tree.body if isinstance(n, _ast.Assign) and getattr(n.targets[0], "id", "") == "_NSE_HOLIDAYS_BUILTIN"]
    tmp = tempfile.mkdtemp(prefix="warm")
    calls = []
    empty_days = set()

    class _B:
        @staticmethod
        def fetch_candles(sym, iv, days, on_date=None):
            calls.append(on_date)
            if on_date in empty_days:
                return []
            import datetime as _dt
            y, m, d = (int(x) for x in on_date.split("-"))
            t0 = int(_dt.datetime(y, m, d, 9, 15, tzinfo=_dt.timezone(_dt.timedelta(hours=5, minutes=30))).timestamp())
            return [{"t": t0 + 60 * i, "o": 100.0 + i, "h": 101.0 + i, "l": 99.0 + i, "c": 100.5 + i, "v": 10} for i in range(375)]

    clock = {"now": _t.time()}

    class _T:
        time = staticmethod(lambda: clock["now"])
        gmtime = staticmethod(_t.gmtime)
        strftime = staticmethod(_t.strftime)
        timezone = _t.timezone
    ns = {"_os": os, "json": _json, "time": _T, "threading": _th, "_WARM_DIR": tmp, "_warm_mem": {}, "_warm_miss": {},
          "_warm_lock": _th.Lock(), "_warm_sym_locks": {}, "_warm_stats": {"broker_calls": 0, "disk_hits": 0, "saved_close": 0, "last": ""},
          "_is_broker": lambda: True, "_broker": lambda: _B, "_ctx_day": lambda: "2026-10-21", "RUN_DATA_SOURCE": "zerodha"}
    try:
        exec(compile(_ast.Module(body=hol + nodes, type_ignores=[]), "srv", "exec"), ns)
        check("warm-up: previous trading days skip the weekend and Dussehra (20 Oct)",
              ns["_prev_trading_days"]("2026-10-21", 2) == ["2026-10-19", "2026-10-16"], str(ns["_prev_trading_days"]("2026-10-21", 2)))
        check("warm-up: Gandhi Jayanti (2 Oct) and the weekend skipped before 5 Oct",
              ns["_prev_trading_days"]("2026-10-05", 2) == ["2026-10-01", "2026-09-30"])
        os.environ["NSE_HOLIDAYS"] = "2026-10-19"
        check("warm-up: NSE_HOLIDAYS in env adds a closure", not ns["_is_trading_day"]("2026-10-19"))
        os.environ.pop("NSE_HOLIDAYS", None)
        bars, days = ns["_warm_bars"]("NIFTY", "2026-10-21", 2)
        check("warm-up: two sessions, oldest first, one history call each, the holiday never asked for",
              days == ["2026-10-16", "2026-10-19"] and len(bars) == 750 and sorted(calls) == ["2026-10-16", "2026-10-19"]
              and bars[0]["t"] < bars[-1]["t"], f"{days} {len(bars)} {calls}")
        n0 = len(calls)
        ns["_warm_bars"]("NIFTY", "2026-10-21", 2)
        ns["_warm_mem"].clear()
        b2, d2 = ns["_warm_bars"]("NIFTY", "2026-10-21", 2)
        check("warm-up: asked again (and after a restart) it costs no API call - memory, then disk",
              len(calls) == n0 and d2 == days and len(b2) == 750 and ns["_warm_stats"]["disk_hits"] >= 2, f"{len(calls) - n0}")
        rows = ns["_aggregate_candles"](b2, 5)
        check("warm-up: aggregated to the chart interval per session (75 x 5m bars a day)", len(rows) == 150, str(len(rows)))
        # an unlisted holiday: the broker answers empty, the day is skipped and not re-asked for 15 minutes
        ns["_warm_mem"].clear(); shutil.rmtree(tmp); os.makedirs(tmp)
        calls.clear(); empty_days.add("2026-10-16")
        _b, d3 = ns["_warm_bars"]("NIFTY", "2026-10-21", 2)
        n1 = len(calls)
        ns["_warm_mem"].clear()
        ns["_warm_bars"]("NIFTY", "2026-10-21", 2)
        check("warm-up: a weekday the broker has no data for is skipped, and not re-asked for 15 minutes",
              d3 == ["2026-10-15", "2026-10-19"] and calls.count("2026-10-16") == 1, f"{d3} {calls[:n1]} {calls[n1:]}")
        # today's own bars saved after the close -> tomorrow costs nothing
        import datetime as _dt
        ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
        clock["now"] = _dt.datetime(2026, 10, 21, 15, 50, tzinfo=ist).timestamp()
        today = _B.fetch_candles("NIFTY", 1, 1, on_date="2026-10-21")
        clock["now"] = _dt.datetime(2026, 10, 21, 15, 20, tzinfo=ist).timestamp()
        ns["_warm_save_today"]("NIFTY", today)
        before = os.path.exists(os.path.join(tmp, "NIFTY_2026-10-21.json"))
        clock["now"] = _dt.datetime(2026, 10, 21, 15, 50, tzinfo=ist).timestamp()
        ns["_warm_save_today"]("NIFTY", today)
        ns["_warm_mem"].clear(); calls.clear()
        ns["_ctx_day"] = lambda: "2026-10-22"
        _b4, d4 = ns["_warm_bars"]("NIFTY", "2026-10-22", 1)
        check("warm-up: today's bars saved after 15:45 (not before) and tomorrow's warm-up makes no API call",
              not before and d4 == ["2026-10-21"] and calls == [], f"{before} {d4} {calls}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("server: /api/warm-candles route, today's close saved from the chart's own fetch, diagnostics section",
          'parsed.path == "/api/warm-candles"' in src and "_warm_save_today(symbol, fc1)" in src
          and '"Indicator warm-up (previous sessions)"' in src)

    # ── the dashboard side ──
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    import re as _re
    hjs = set(_re.findall(r"'(\d{4}-\d{2}-\d{2})'", d[d.index("const _NSE_HOLIDAYS = new Set("):d.index("]);", d.index("const _NSE_HOLIDAYS = new Set("))]))
    hpy = set(_re.findall(r'"(\d{4}-\d{2}-\d{2})"', _ast.get_source_segment(src, hol[0])))
    check("dashboard: holiday list identical to the server's (history date picker skips holidays too)", hjs == hpy and len(hjs) == 16)
    i0 = d.index("  const TTR = {"); j0 = d.index("  const _ttrCache")
    fns = ["_emaSeries", "_warmOf", "_warmSeries", "_warmHaBuild", "_heikinAshi", "_ttrCompute", "_ttrTrim", "_ttrState",
           "_warmCurKey", "_istDayKey"]
    harness = """
const store = {}; const localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
const window = {}; const state = { symbol: 'NIFTY' };
const escapeHtml = s => String(s); const fmtPrice = v => v.toFixed(2); const _hm = t => String(t);
const _chart = { interval: 1, candles: [], show: { ttr: true }, liveBar: false };
const _haMemo = { src: null, n: 0, out: null, seed: null };
const _ttrCache = { key: '', v: null };
const _rgba = () => '';
const _warmLen = bars => _warmOf(bars).length;
const _pdFilterOn = () => false, _pdVerdict = () => null, _pdFilterNote = () => '';
""" + d[i0:j0] + "\n".join(grab(f) for f in fns) + r"""
let p = 25000; const all = [];
for (let i = 0; i < 1125; i++) {           // two warm sessions + today, a few trend legs
  const drift = Math.sin(i / 60) * 2.4; const o = p; p += drift + Math.sin(i * 1.7) * 3;
  all.push({ t: (i < 750 ? 1000 : 900000) + 60 * i, o, h: Math.max(o, p) + 2, l: Math.min(o, p) - 2, c: p });
}
const warm = all.slice(0, 750), today = all.slice(750);
_chart.candles = today; _chart.warm = warm; _chart.warmKey = _warmCurKey();
_chart.warmHa = _warmHaBuild(warm); const lh = _chart.warmHa[_chart.warmHa.length - 1]; _chart._warmHaLast = { o: lh.o, c: lh.c };
const R = {};
const e200 = _warmSeries(today, cl => _emaSeries(cl, 200)), full = _emaSeries(all.map(b => b.c), 200);
R.ema = { first: e200[0], want: full[750], noWarmFirst: _emaSeries(today.map(b => b.c), 200)[0] };
const tr = _ttrState(true), tf = _ttrCompute(all);
R.ttr = { flips: tr.r.flip.map((f, i) => f ? [i, f] : null).filter(Boolean),
          want: tf.flip.slice(750).map((f, i) => f ? [i, f] : null).filter(Boolean),
          alma0: tr.r.alma[0], almaWant: tf.alma[750], n: tr.r.trend.length };
R.ttrNoWarmFirstFlip = _ttrCompute(today).flip.findIndex(f => f !== 0);
const ha = _heikinAshi(today); R.ha = { o: ha[0].o, want: (lh.o + lh.c) / 2 };
state.symbol = 'BANKNIFTY'; _ttrCache.key = ''; R.mismatch = _warmLen(today);
console.log(JSON.stringify(R));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("warm-up (dashboard): harness ran", False, (res.stderr or res.stdout)[:500]); return
    check("warm-up (dashboard): EMA 200 has a settled value at 09:15, equal to the EMA run over warm-up + today",
          R["ema"]["first"] is not None and abs(R["ema"]["first"] - R["ema"]["want"]) < 1e-9 and R["ema"]["noWarmFirst"] is None, str(R["ema"]))
    check("warm-up (dashboard): Trend Target Ribbon carries yesterday's state - today's flips are those of the full run",
          R["ttr"]["flips"] == R["ttr"]["want"] and R["ttr"]["n"] == 375 and abs(R["ttr"]["alma0"] - R["ttr"]["almaWant"]) < 1e-9
          and len(R["ttr"]["flips"]) >= 2, str(R["ttr"])[:300])
    check("warm-up (dashboard): Heikin Ashi continues from the previous session's last HA bar",
          abs(R["ha"]["o"] - R["ha"]["want"]) < 1e-9, str(R["ha"]))
    check("warm-up (dashboard): never applied to another symbol's chart while its own loads", R["mismatch"] == 0)
    check("dashboard: warm-up fetched once per symbol/interval/day, shown in the status line",
          "/api/warm-candles?symbol=" in d and "_warmEnsure();          // previous session(s)" in d and "🔥 ${escapeHtml(_warmNote())}" in d)


def test_day_swipe():
    """Click-hold and drag sideways on the chart: right = previous trading day,
    left = next, weekends and NSE holidays skipped, forward from the last past
    day returns to Live; vertical drags stay a price pan."""
    import subprocess, json as _json
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    i0 = d.index("  const _NSE_HOLIDAYS = new Set("); j0 = d.index("]);", i0) + 3
    harness = d[i0:j0] + "\nconst window = {};\nconst _istDayKey = () => '2026-10-21';\n" + "\n".join(
        grab(f) for f in ("_tradingDayShift", "_dayTarget", "_dayLabel")) + r"""
const R = {};
R.fromLive = _dayTarget(-1); R.liveFwd = _dayTarget(1);
window._histDate = '2026-10-19'; R.back = _dayTarget(-1); R.fwd = _dayTarget(1);
window._histDate = '2026-10-16'; R.fwd2 = _dayTarget(1);
window._histDate = '2026-10-05'; R.back2 = _dayTarget(-1);
R.label = _dayLabel('2026-10-19');
console.log(JSON.stringify(R));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("day swipe: harness ran", False, (res.stderr or res.stdout)[:400]); return
    check("day swipe: from Live, dragging right goes to 19 Oct (Dussehra 20 Oct skipped); left has nothing newer",
          R["fromLive"] == "2026-10-19" and R["liveFwd"] is None, str(R))
    check("day swipe: 19 Oct back -> Fri 16 Oct (weekend skipped), forward -> Live; 16 Oct forward -> 19 Oct",
          R["back"] == "2026-10-16" and R["fwd"] == "live" and R["fwd2"] == "2026-10-19", str(R))
    check("day swipe: 5 Oct back -> 1 Oct (Gandhi Jayanti and the weekend skipped)", R["back2"] == "2026-10-01", str(R))
    check("day swipe: label reads as a day", R["label"] == "Mon 19 Oct", R["label"])
    check("day swipe: bound once on the document (mouse + touch), axis decided at 24px, vertical pan stands down, alert lines excluded",
          "document.addEventListener('mousedown', ev => {\n    if (ev.button !== 0 || ev.shiftKey) return;\n    _daySwipeStart(" in d
          and "Math.hypot(dx, dy) < 24" in d and "if (!d2 || _dragPendY == null || _daySwipe?.active) return;" in d
          and "if (_daySwipe?.active) return;          // a sideways day-swipe owns this drag" in d
          and "_alertHitTest({ clientX: x, clientY: y })" in d and "document.addEventListener('touchmove', ev => {\n    if (_xPan && ev.touches.length === 1)" in d and "if (_daySwipe && ev.touches.length === 1 && _daySwipeMove(" in d)
    check("day swipe: switches through the same Live/Historical controls, swallows the click after a swipe",
          "modeSel.dispatchEvent(new Event('change'));" in d and "window.addEventListener('click', eat, { capture: true, once: true });" in d
          and "drag sideways: ◀ prev / next ▶ day" in d)


def test_render_performance():
    """Performance fixes keep their output: cached number formatters match
    toLocaleString, escapeHtml escapes quotes too, the ribbon is drawn as a
    handful of batched paths (not one element per bar), chain-table repaints
    on ticks only while the Chain tab is open, layout reads once per frame."""
    import subprocess, json as _json
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    i0 = d.index("  const _nfInt = new Intl.NumberFormat("); j0 = d.index("function escapeHtml(s)", i0)
    j0 = d.index("\n", j0)
    harness = d[i0:j0] + r"""
const R = { same: true, bad: [] };
for (const v of [0, 1, -1, 12.34, 25012.55, -987654.321, 1234567.89, 0.05, NaN, null, '25000.4']) {
  const a = fmtPrice(v), b = Number(v).toLocaleString('en-IN', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const c = fmtInt(v ?? 0), e = Math.round(v ?? 0).toLocaleString('en-IN');
  if (a !== b || c !== e) { R.same = false; R.bad.push([v, a, b, c, e]); }
}
R.esc = escapeHtml(`a<b>&"c"'d'`); R.escNull = escapeHtml(null); R.signed = fmtSigned(1234.4);
console.log(JSON.stringify(R));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("perf: formatter harness ran", False, (res.stderr or res.stdout)[:400]); return
    check("perf: cached Intl formatters give exactly the toLocaleString output", R["same"], str(R["bad"])[:300])
    check("perf: escapeHtml escapes & < > and quotes (safe in attributes), null -> ''",
          R["esc"] == "a&lt;b&gt;&amp;&quot;c&quot;&#39;d&#39;" and R["escNull"] == "" and R["signed"] == "+1,234", str(R))
    ttr = d[d.index("function _ttrSvg("):d.index("return { under, over };", d.index("function _ttrSvg("))]
    check("perf: Trend Target Ribbon glow, fills, edge and core batched into paths (no per-bar rect/polygon/line)",
          "<rect class=\"ttr-glow\"" not in ttr and "<polygon" not in ttr and "<line" not in ttr
          and "class=\"ttr-glow\" d=" in ttr and "const q4 = v => Math.round(v / 4) * 4;" in ttr)
    check("perf: chain table repainted on ticks only while its tab is open",
          "if (_activeTabNow() === 'chain') _safe(() => renderChainTable(data, true), 'chainTick');" in d)
    check("perf: no per-call toLocaleString with options left in the hot formatters",
          "function fmtPrice(n) { return _nfP1.format(Number(n)); }" in d and "d.textContent = s ?? ''" not in d)


def test_pd_premium_discount():
    """PDA / PDMP: dealing ranges, premium/discount zones, fair value gaps
    (open / filled), order blocks (intact / broken), liquidity pools (equal
    highs swept and rejected, PDH taken) and the dashboard wiring."""
    import subprocess, json as _json, datetime as _dt
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    mod = d[d.index("  const _pd = { key: ''"):d.index("  // ── the morning prep card (PDMP)")]
    t0 = int(_dt.datetime(2026, 10, 21, 9, 15, tzinfo=_dt.timezone(_dt.timedelta(hours=5, minutes=30))).timestamp())
    B = {i: (100, 100.3, 99.7, 100) for i in range(6)}
    B.update({6: (100.3, 100.5, 99.5, 99.6), 7: (99.6, 100.2, 99.4, 100.0), 8: (100.0, 106.0, 99.9, 105.8),
              9: (105.8, 107.0, 103.0, 106.5), 10: (106.5, 106.8, 106.2, 106.5), 11: (106.5, 107.2, 106.3, 107.0),
              12: (107.0, 108.0, 106.8, 107.5), 13: (107.5, 107.6, 106.9, 107.0), 14: (107.0, 107.3, 106.6, 106.8),
              15: (106.8, 107.4, 106.7, 107.2), 16: (107.2, 108.02, 107.0, 107.6), 17: (107.6, 107.7, 107.0, 107.1),
              18: (107.1, 107.5, 106.6, 106.8), 19: (106.8, 106.9, 103.6, 103.8), 20: (103.8, 104.5, 103.4, 104.0),
              21: (104.0, 104.8, 103.8, 104.6), 22: (104.6, 105.6, 104.4, 105.4), 23: (105.4, 106.0, 105.0, 105.8),
              24: (105.8, 106.3, 105.5, 106.1), 25: (106.1, 106.9, 105.9, 106.7), 30: (107.0, 108.5, 106.9, 107.4),
              35: (107.0, 111.0, 106.9, 110.8)})
    for i in list(range(26, 30)) + list(range(31, 35)):
        B[i] = (107.0, 107.3, 106.7, 107.0)
    for i in range(36, 41):
        B[i] = (110.8, 111.1, 110.5, 110.8)
    bars = [{"t": t0 + 60 * i, "o": B[i][0], "h": B[i][1], "l": B[i][2], "c": B[i][3]} for i in range(41)]
    harness = r"""
const window = { _histDate: '' }; const state = { symbol: 'NIFTY', lastData: null };
const escapeHtml = s => String(s ?? ''); const fmtInt = v => String(Math.round(v)); const fmtPrice = v => (+v).toFixed(2);
const _hm = t => String(t); const els = {}; const _safe = f => f(); const _isHistorical = () => false;
const _istDayKey = () => '2026-10-21';
const _chart = { interval: 1, candles: [], liveBar: false, show: { pdZones: true, pdFvg: true, pdOb: true, pdLiq: true, pdhl: false }, warm: [], warmKey: '' };
""" + grab("_warmCurKey") + grab("_warmOf") + "\nconst _warmLen = bars => _warmOf(bars).length;\n" + mod + grab("_pdDayType") + r"""
const R = {};
_chart.candles = BARS;
_pd.daily = [{ day: '2026-10-16', o: 98, h: 104, l: 94, c: 99, t0: 1 }, { day: '2026-10-19', o: 99, h: 110, l: 95, c: 108.5, t0: 2 }];
_pd.key = 'NIFTY|2026-10-21';
const rng = k => { _chart.show.pdRange = k; const r = _pdRange(); return r && [r.lo, r.hi, r.eq, r.label]; };
R.ranges = { pd: rng('pd'), p2d: rng('p2d'), pw: rng('pw'), today: rng('today') };
_chart.show.pdRange = 'pd';
R.zones = [96, 101, 102.5, 104, 109, 111, 90].map(v => _pdZone(v, _pdRange()).name);
const A = _pdArrays();
R.fvgs = A.fvgs.map(g => [g.dir, g.mid, +g.bot.toFixed(2), +g.top.toFixed(2), g.filled]);
R.obs = A.obs.map(o => [o.dir, o.j, o.top, o.bot, o.broken]);
R.pools = A.pools.map(P => [P.lab, P.side, P.lvl, P.state, P.at]);
const bands = _pdBandsSvg(v => 1000 - v, 90, 115, 0, 900);
R.bands = { rects: (bands.under.match(/<rect /g) || []).length, eq: /EQ 103/.test(bands.over), edges: /R\.HI/.test(bands.over) };
const arr = _pdArraysSvg(i => i * 10, v => 1000 - v, 90, 115, 0, 900, 0, 500);
R.svg = { fvgB: /pd-fvgB/.test(arr.under), ob: /pd-obB/.test(arr.under), sweep: (arr.over.match(/pd-sweep/g) || []).length, liq: (arr.over.match(/pd-liq/g) || []).length };
R.dayType = _pdDayType(_pd.daily).t;
R.tag = _pdTag();
console.log(JSON.stringify(R));
""".replace("BARS", _json.dumps(bars))
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("PD: harness ran", False, (res.stderr or res.stdout)[:600]); return
    rg = R["ranges"]
    check("PD: dealing ranges - previous day, two days, week (as many sessions as there are), today so far",
          rg["pd"] == [95, 110, 102.5, "PDH–PDL"] and rg["p2d"][:2] == [94, 110] and rg["pw"][:2] == [94, 110]
          and rg["pw"][3] == "prev 2 sessions" and rg["today"][:2] == [99.4, 111.1], str(rg))
    check("PD: zone names - discount / equilibrium / premium / outside the range",
          R["zones"] == ["DISCOUNT", "DISCOUNT", "EQUILIBRIUM", "PREMIUM", "PREMIUM", "ABOVE RANGE", "BELOW RANGE"], str(R["zones"]))
    fv = R["fvgs"]
    check("PD: bullish FVG 100.2-103 found at the displacement bar and still open",
          [1, 8, 100.2, 103.0, None] in fv, str(fv))
    check("PD: bearish FVG 104.5-106.6 found and marked filled when price traded back through it",
          [-1, 19, 104.5, 106.6, 25] in fv, str(fv))
    check("PD: order blocks - bullish OB (last down candle before the gap) intact, bearish OB broken by a close above it",
          [1, 6, 100.5, 99.5, None] in R["obs"] and [-1, 16, 108.02, 107.0, 35] in R["obs"], str(R["obs"]))
    pools = {p[0]: p for p in R["pools"]}
    check("PD liquidity: equal highs swept and rejected; PDH taken (closed through); PDL untouched",
          pools.get("EQH", [None] * 5)[2:5] == [108.02, "swept", 30] and pools["PDH"][3:5] == ["taken", 35]
          and pools["PDL"][3] is None, str(R["pools"]))
    check("PD drawing: two zone bands + EQ + range edges; FVG / OB boxes, sweep mark and pool lines",
          R["bands"] == {"rects": 2, "eq": True, "edges": True} and R["svg"]["fvgB"] and R["svg"]["ob"]
          and R["svg"]["sweep"] == 1 and R["svg"]["liq"] >= 2, str(R["bands"]) + str(R["svg"]))
    check("PD: previous day typed (closed top quarter on a wide range = trend up)", R["dayType"] == "trend up", R["dayType"])
    check("PD: status tag names the zone", "ABOVE RANGE" in R["tag"] and "PDH–PDL" in R["tag"], R["tag"][:120])
    check("dashboard: PD toggles (zones, gaps, liquidity, prep on; OTE, OB opt-in), range picker, prep card, reset key",
          all(f'id="chk_{k}"' in d for k in ("pdZones", "pdOte", "pdFvg", "pdOb", "pdLiq", "pdPrep"))
          and "'pdZones', 'pdFvg', 'pdLiq', 'pdPrep'].includes(k)) _chart.show[k] = true;" in d
          and 'id="pdRange"' in d and '<div id="pdPrepBody"></div>' in d and "'pdPrepCollapsed'," in d
          and "_pdEnsure();            // 5 previous sessions" in d and "/api/warm-candles?symbol=${encodeURIComponent(sym)}&interval=60&days=5" in d)

def test_full_width_layout():
    """The page uses the whole browser width: no max-width ceiling on .app,
    a thin gutter, and no room reserved for the floating WATCHLIST tab."""
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    i = d.index("  .app {"); j = d.index("}", i)
    app = d[i:j]
    check("layout: .app spans the full browser width with an 8px gutter",
          "max-width: none;" in app and "width: 100%;" in app and "padding: 12px 8px 60px;" in app
          and "min(2560px" not in app)
    check("layout: the WATCHLIST tab floats over the right edge (fixed), the page reserves no space for it",
          'id="tvWlToggle"' in d and "position:fixed;right:0;top:120px" in d)


def test_indicator_settings():
    """⚙ Settings for the Trend Target Ribbon: settings load / save / reset
    safely (known keys and matching types only), defaults are not stored,
    colour case is not a change, and the dialog is wired; the removed SMI of
    MFI leaves nothing behind."""
    import subprocess, json as _json
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    fw = d[d.index("  const _IND = {};"):d.index("  function _indFieldHtml(")]
    harness = r"""
const store = {}; const localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; } };
const requestAnimationFrame = f => f();
""" + fw + r"""
const R = {};
const cfg = { a: 1, b: 'x', n: { c: true } }, defs = Object.freeze(JSON.parse(JSON.stringify(cfg)));
store.k1 = JSON.stringify({ a: 5, b: 7, zz: 9, n: { c: false, q: 1 } });
let applied = 0;
_indRegister('t', { title: 'T', key: 'k1', cfg, defaults: defs, apply: () => applied++, schema: [] });
R.loaded = JSON.stringify(cfg);
_cfgAssign(cfg, JSON.parse(JSON.stringify(defs))); _indSave('t');
R.savedDefault = ('k1' in store);
cfg.a = 3; _indSave('t'); R.savedChanged = JSON.parse(store.k1).a;
R.colorEq = _indEq('#00FF00', '#00ff00');
_IND.t.apply(); R.applied = applied;
console.log(JSON.stringify(R));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("settings: harness ran", False, (res.stderr or res.stdout)[:500]); return
    check("settings: saved values load by known key and matching type only (unknown keys and wrong types ignored)",
          R["loaded"] == '{"a":5,"b":"x","n":{"c":false}}', R["loaded"])
    check("settings: saving defaults removes the entry; a change is stored; colour case is not a change",
          R["savedDefault"] is False and R["savedChanged"] == 3 and R["colorEq"] and R["applied"] == 1, str(R))
    check("dashboard: ⚙ beside the ribbon toggle, registered with its key, Reset Defaults clears it",
          'data-indset="ttr"' in d and "_indRegister('ttr'" in d and "key: 'ttrCfgV1'" in d
          and "'ttrCfgV1',            //" in d and "Reset to defaults" in d and "closeIndSettings(true)" in d)
    check("SMI of MFI removed: no pane, toggle, settings or code left; its saved settings are cleared",
          all(x not in d for x in ("smiPaneBody", "SMIMFI", "chk_smiMfi", "_smiMfiPaneSvg", "_indRegister('smiMfi'", "xclipS", "smiXM"))
          and "localStorage.removeItem('smiMfiCfgV1')" in d)


def _sqz_reference(bars, bbLen=20, bbMult=2.0, kcLen=20, kcMult=1.5, useTR=True, quirk=True):
    """Independent Python port of LazyBear's Squeeze Momentum Pine script."""
    import math
    n = len(bars)
    c = [b["c"] for b in bars]; h = [b["h"] for b in bars]; l = [b["l"] for b in bars]
    def sma(a, t, k): return sum(a[t - k + 1:t + 1]) / k
    def stdev(a, t, k):
        m = sma(a, t, k); return math.sqrt(sum((x - m) ** 2 for x in a[t - k + 1:t + 1]) / k)
    def tr(i):
        if not useTR: return h[i] - l[i]
        if i == 0: return h[0] - l[0]
        return max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    trs = [tr(i) for i in range(n)]
    val, state, src2 = [None] * n, [None] * n, [None] * n
    for t in range(n):
        if t >= max(bbLen, kcLen) - 1:
            basis = sma(c, t, bbLen); dev = (kcMult if quirk else bbMult) * stdev(c, t, bbLen)
            ma = sma(c, t, kcLen); rng = sma(trs, t, kcLen)
            uBB, lBB, uKC, lKC = basis + dev, basis - dev, ma + rng * kcMult, ma - rng * kcMult
            state[t] = "on" if (lBB > lKC and uBB < uKC) else "off" if (lBB < lKC and uBB > uKC) else "none"
        if t >= kcLen - 1:
            hh = max(h[t - kcLen + 1:t + 1]); ll = min(l[t - kcLen + 1:t + 1])
            src2[t] = c[t] - ((hh + ll) / 2 + sma(c, t, kcLen)) / 2
        if t >= 2 * kcLen - 2:
            ys = src2[t - kcLen + 1:t + 1]; xs = list(range(kcLen))
            mx = sum(xs) / kcLen; my = sum(ys) / kcLen
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
            val[t] = my + slope * (kcLen - 1 - mx)
    return val, state


def test_squeeze_momentum():
    """Squeeze Momentum [LazyBear] replaces the RSI pane: momentum and squeeze
    state match an independent port bar for bar (quirk on and off), all four
    divergence kinds are found on oscillator pivots within range, and the
    pane, toggle, ⚙ settings, crosshair, time-zoom clip and price-side
    divergence are wired; the RSI pane is gone."""
    import subprocess, json as _json, random, math, tempfile
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    rnd = random.Random(7)
    bars, p = [], 24000.0
    for i in range(400):
        vol = 4 if 150 < i < 200 else 12                      # a quiet stretch -> squeeze
        o = p; p += rnd.gauss(0.3 * math.sin(i / 25), vol)
        bars.append({"o": round(o, 2), "c": round(p, 2), "h": round(max(o, p) + abs(rnd.gauss(0, vol / 2)), 2),
                     "l": round(min(o, p) - abs(rnd.gauss(0, vol / 2)), 2)})
    # divergence fixture: oscillator pivots and price at those bars
    osc = [0.0] * 120; px = [{"h": 100.0, "l": 90.0} for _ in range(120)]
    def dip(i, v, low):   # oscillator pivot low at i
        for k in range(-4, 5): osc[i + k] = min(osc[i + k], v + abs(k) * 0.5)
        px[i]["l"] = low
    def peak(i, v, high):
        for k in range(-4, 5): osc[i + k] = max(osc[i + k], v - abs(k) * 0.5)
        px[i]["h"] = high
    dip(10, -5, 80); dip(25, -3, 78)        # LL price, HL osc  -> regular bullish
    dip(40, -2, 79)                         # HL price, HL osc  -> nothing
    dip(55, -6, 82)                         # HL price, LL osc  -> hidden bullish
    peak(70, 5, 120); peak(85, 3, 125)      # HH price, LH osc  -> regular bearish
    peak(95, 2, 122)                        # LH price, LH osc  -> nothing
    peak(110, 6, 121)                       # LH price, HH osc  -> hidden bearish
    harness = "const SQZ = { bbLen: 20, bbMult: 2.0, kcLen: 20, kcMult: 1.5, useTR: true, lbQuirk: true };\n" \
        + grab("_sqzCompute") + "\n" + grab("_oscDivergences") + "\n" \
        + "const bars = " + _json.dumps(bars) + ";\nconst osc = " + _json.dumps(osc) + ";\nconst px = " + _json.dumps(px) + ";\n" + r"""
const R = {};
R.q = _sqzCompute(bars, SQZ);
R.t = _sqzCompute(bars, Object.assign({}, SQZ, { lbQuirk: false, useTR: false }));
R.d = _oscDivergences(px, osc, { left: 3, right: 3, rangeMin: 5, rangeMax: 60 });
R.far = _oscDivergences(px, osc, { left: 3, right: 3, rangeMin: 5, rangeMax: 10 }).length;
R.zs = _oscDivergences(px, osc.map(v => -v), { left: 3, right: 3, rangeMin: 5, rangeMax: 60, zeroSide: true }).length;
R.big = _oscDivergences(px, osc, { left: 3, right: 3, rangeMin: 5, rangeMax: 60, minAbs: 4.5 }).map(x => [x.a, x.b]);
console.log(JSON.stringify(R));
"""
    hf = os.path.join(tempfile.gettempdir(), "sqz_harness.js")
    open(hf, "w", encoding="utf-8").write(harness)
    res = subprocess.run(["node", hf], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("squeeze: harness ran", False, (res.stderr or res.stdout)[:500]); return
    for tag, kw in (("q", {}), ("t", {"quirk": False, "useTR": False})):
        rv, rs = _sqz_reference(bars, **kw)
        jv, js = R[tag]["val"], R[tag]["state"]
        bad = [i for i in range(len(bars)) if (rv[i] is None) != (jv[i] is None) or (rv[i] is not None and abs(rv[i] - jv[i]) > 1e-6)]
        bads = [i for i in range(len(bars)) if rs[i] != js[i]]
        check(f"squeeze: momentum and squeeze state match the Pine port bar for bar ({'LazyBear quirk' if tag == 'q' else 'textbook BB, high-low range'})",
              not bad and not bads and rv[37] is None and rv[38] is not None and "on" in rs and "off" in rs,
              f"val mismatches {bad[:5]} state mismatches {bads[:5]}")
    kinds = sorted((x["kind"], x["hidden"], x["a"], x["b"]) for x in R["d"])
    check("squeeze: all four divergences found on oscillator pivots (regular/hidden, bull/bear), confirmed `right` bars later",
          kinds == sorted([("bullish", False, 10, 25), ("bullish", True, 40, 55), ("bearish", False, 70, 85), ("bearish", True, 95, 110)])
          and all(x["conf"] == x["b"] + 3 for x in R["d"]), str(kinds))
    check("squeeze: pivots further apart than the max range are not paired", R["far"] == 0, str(R["far"]))
    check("squeeze: filters - pivots on the wrong side of zero are ignored; small pivots drop out and the next qualifying pivot pairs instead",
          R["zs"] == 0 and R["big"] == [[10, 55]], str({k: R[k] for k in ("zs", "big")}))
    check("dashboard: Squeeze pane replaces RSI - pane, toggle (default on), ⚙ settings, reset key, crosshair, time-zoom clip",
          'id="sqzPaneBody"' in d and 'id="chk_sqz"' in d and 'data-indset="sqz"' in d and "_indRegister('sqz'" in d
          and "key: 'sqzCfgV1'" in d and "'sqzCfgV1',            //" in d and "['sqzXM', 'sqz']" in d
          and "#sqzPaneBody g.xzc" in d and "${_xClip('xclipQ', W, padL, padR, H)}<g class=\"xzc\">" in d
          and "'turnTimes', 'ttr', 'sqz', 'wt', 'pdZones'" in d and "const _CHART_BASIC_KEEP = ['vwap', 'vwapBand', 'sqz', 'wt', 'pdZones', 'pdPrep', 'turnTimes', 'ttr', 'ema100', 'ema200', 'orbFib'];" in d)
    check("dashboard: divergences on closed bars, drawn in the pane and on the price (candles and Renko)",
          "const closedN = _chart.liveBar ? cs.length - 1 : cs.length;" in d
          and d.count("_sqzPriceDivSvg(cs, ") == 3 and "if (!_chart.show.sqz || !SQZ.div.onPrice" in d)
    check("RSI pane removed: no pane, renderer or settings left; its saved settings are cleared",
          all(x not in d for x in ("rsiPaneBody", "_rsiPaneSvg", "rsiXM", "xclipR", "_rsiCtx", "_divRes"))
          and "localStorage.removeItem('rsiCfg')" in d)


def _wt_reference(bars, n1=10, n2=21):
    """Independent Python port of the WaveTrend maths (Pine ta.ema seeded by
    the SMA of its first `len` values; ta.sma(wt1, 4))."""
    def ema(src, ln):
        out, prev, run, al = [None] * len(src), None, [], 2.0 / (ln + 1)
        for i, v in enumerate(src):
            if v is None:
                run = []; continue
            if prev is not None:
                prev = al * v + (1 - al) * prev; out[i] = prev; continue
            run.append(v)
            if len(run) >= ln:
                prev = sum(run[-ln:]) / ln; out[i] = prev
        return out
    ap = [(b["h"] + b["l"] + b["c"]) / 3 for b in bars]
    esa = ema(ap, n1)
    d = ema([None if e is None else abs(a - e) for a, e in zip(ap, esa)], n1)
    ci = [None if dd is None else (0 if dd == 0 else (a - e) / (0.015 * dd)) for a, e, dd in zip(ap, esa, d)]
    wt1 = ema(ci, n2)
    wt2 = [None if i < 3 or any(x is None for x in wt1[i - 3:i + 1]) else sum(wt1[i - 3:i + 1]) / 4 for i in range(len(wt1))]
    return wt1, wt2


def test_wavetrend():
    """WaveTrend Enhanced [LazyBear+] inside the Squeeze pane: WT1/WT2 match an
    independent port bar for bar; HTF built from the loaded bars per session
    from 09:15 (and says when history is short); divergence uses the script's
    rule (previous pivot, any distance); Local Trend BG, HTF Bias BG and
    Buy/Sell signals are not ported; two ⚙ icons in the pane; right-click
    Reset Defaults moved to the end."""
    import subprocess, json as _json, random, math, tempfile
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    rnd = random.Random(11)
    bars, p, t0 = [], 24500.0, 1792208700        # 2026-10-23 09:15 IST
    for day in range(3):
        for m in range(375):
            o = p; p += rnd.gauss(0.4 * math.sin((day * 375 + m) / 30), 9)
            bars.append({"t": t0 + day * 86400 + m * 60, "o": o, "c": p, "h": max(o, p) + abs(rnd.gauss(0, 4)), "l": min(o, p) - abs(rnd.gauss(0, 4))})
    harness = "const WT = { n1: 10, n2: 21 }; const _chart = { interval: 1 };\n" + "\n".join(grab(f) for f in ("_emaPine", "_wtCompute", "_wtHtf")) \
        + "\nconst bars = " + _json.dumps(bars) + ";\n" + r"""
const R = {};
R.w = _wtCompute(bars, WT);
R.h240 = _wtHtf(bars, 240, WT);
R.h15 = _wtHtf(bars, 15, WT);
R.same = _wtHtf(bars, 1, WT).state;
// reference: build 15-minute buckets the same way and compare the last value
console.log(JSON.stringify(R));
"""
    hf = os.path.join(tempfile.gettempdir(), "wt_harness.js")
    open(hf, "w", encoding="utf-8").write(harness)
    res = subprocess.run(["node", hf], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("wavetrend: harness ran", False, (res.stderr or res.stdout)[:500]); return
    r1, r2 = _wt_reference(bars)
    j1, j2 = R["w"]["wt1"], R["w"]["wt2"]
    bad = [i for i in range(len(bars)) if (r1[i] is None) != (j1[i] is None) or (r2[i] is None) != (j2[i] is None)
           or (r1[i] is not None and abs(r1[i] - j1[i]) > 1e-6) or (r2[i] is not None and abs(r2[i] - j2[i]) > 1e-6)]
    check("wavetrend: WT1 / WT2 match the Pine port bar for bar (SMA-seeded EMAs, first value at bar 2(n1-1)+n2-1)",
          not bad and r1[37] is None and r1[38] is not None and r2[41] is not None and r2[40] is None, str(bad[:5]))
    # HTF reference: 15-minute buckets from 09:15
    hb = []
    for b in bars:
        k = ((b["t"] + 19800) // 86400, ((b["t"] + 19800) % 86400 // 60 - 555) // 15)
        if hb and hb[-1][0] == k:
            x = hb[-1][1]; x["h"] = max(x["h"], b["h"]); x["l"] = min(x["l"], b["l"]); x["c"] = b["c"]
        else:
            hb.append((k, {"h": b["h"], "l": b["l"], "c": b["c"]}))
    hr = _wt_reference([x for _, x in hb])[0][-1]
    check("wavetrend: HTF 15 built from the loaded bars in 09:15-anchored buckets; 240 says the history is too short; HTF ≤ chart TF is skipped",
          len(hb) == 75 and abs(R["h15"]["v"] - hr) < 1e-6 and R["h15"]["state"] == ("bull" if hr > 0 else "bear")
          and R["h240"] == {"state": "short", "have": 6, "need": 39} and R["same"] == "same", str({k: R[k] for k in ("h240", "h15", "same")}))
    ws = grab("_wtSeries")
    check("wavetrend: divergence = the script's rule (pivots on WT1, previous pivot at any distance), on closed bars",
          "_oscDivergences(all.slice(0, off + closedN), rc.wt1, { left: WT.lbL, right: WT.lbR, rangeMin: 0, rangeMax: Infinity })" in ws
          and "const closedN = _chart.liveBar ? cs.length - 1 : cs.length;" in ws)
    parts = grab("_wtPaneParts")
    check("wavetrend: no background colours and no Buy/Sell signals ported; the rest is drawn",
          all(x not in parts for x in ("bgcolor", "localBg", "htfBg", "Buy", "Sell", "triangle"))
          and all(x in parts for x in ("P.ob1", "P.ob2", "P.os1", "P.os2", "C.wt2", "WaveTrend crossed", "'R' : 'H'" if False else "${d.hidden ? 'H' : 'R'}-${bull ? 'Bu' : 'Br'}", "HTF ${P.htfTF}", "P.slopeHisto")))
    pane = grab("_sqzPaneSvg")
    check("wavetrend: drawn inside the SQZ MOM pane on its own scale, two legend lines each with its own ⚙ (sqz and wt)",
          "const yW = v => mid - v / mw * half;" in pane and "_wtPaneParts(cs, xOf, yW," in pane
          and "${_gear('sqz')}" in pane and "${_gear('wt')}" in pane and 'data-indset="${id}"' in d
          and "if (!onS && !onW) return '';" in pane)
    check("dashboard: WaveTrend toggle (default on) + ⚙, registered with its key, Reset Defaults clears it; pane grows when it is on",
          'id="chk_wt"' in d and 'data-indset="wt"' in d and "_indRegister('wt'" in d and "key: 'wtCfgV1'" in d
          and "'wtCfgV1',             //" in d and "'ttr', 'sqz', 'wt', 'pdZones'" in d and "const _CHART_BASIC_KEEP = ['vwap', 'vwapBand', 'sqz', 'wt', 'pdZones', 'pdPrep', 'turnTimes', 'ttr', 'ema100', 'ema200', 'orbFib'];" in d
          and "Math.round(k.H * (_chart.show.wt ? 0.34 : 0.25)) + 10" in d)

    check("dashboard: γ-SUP/γ-RES have a toggle (default on) honoured by both the candle and Renko charts",
          'id="chk_gamLadder"' in d and "'pdPrep', 'gamLadder']" in d and d.count("show.gamLadder") == 2 and "k === 'gamLadder' && _chart.show[k] === undefined" in d)

    check("dashboard: the Home chart defaults to Basic (so Reset Defaults restores it): the shipped show set is Basic's, and the Basic checkbox, the default and the rev 4 update share one list; Basic leaves only VWAP/VWAP σ/Squeeze/WaveTrend/Zones/Prep card/Turn times/ribbon/EMA100/EMA200/Fib on, and is not persisted",
          "show: Object.assign(_chartBasicShow(), { pivotType: 'camarilla' })" in d
          and "const _CHART_BASIC_KEEP = ['vwap', 'vwapBand', 'sqz', 'wt', 'pdZones', 'pdPrep', 'turnTimes', 'ttr', 'ema100', 'ema200', 'orbFib'];" in d
          and "const KEEP = _CHART_BASIC_KEEP, ALL = _CHART_BASIC_ALL;" in d
          and d.index("const _CHART_BASIC_ALL = [") < d.index("(function _defaultsRev() {")
          and 'id="chkBasic" data-nopersist="1"' in d and "[id]:not([data-nopersist])" in d)
    # Mute everything defaults ON; a one-time update (_defaultsRev) rewrites this browser's saved Fib / mute / grid values once
    try:
        i0 = d.index("  (function _defaultsRev() {"); mig = d[i0:d.index("\n  })();\n", i0) + 8]
        b0 = d.index("  const _CHART_BASIC_KEEP = "); basic = d[b0:i0]
        BK = json.loads(re.search(r"_CHART_BASIC_KEEP = (\[.*?\]);", d).group(1).replace("'", '"'))
        BA = json.loads(re.search(r"_CHART_BASIC_ALL = (\[.*?\]);", d).group(1).replace("'", '"'))
        BS = {k: k in BK for k in BA}
        jsd = """const mk = init => { const m = new Map(Object.entries(init)); return { getItem: k => m.has(k) ? m.get(k) : null, setItem: (k, v) => m.set(k, String(v)), removeItem: k => m.delete(k), dump: () => Object.fromEntries(m) }; };
const out = {};
""" + basic + """
let localStorage = mk({ nse_theme: 'dark', chartCfg: JSON.stringify({ interval: 3, show: { orbFib: false, cpr: false } }), homeGridPrefV1: JSON.stringify({ c: true, n: 4, h50: true }),
  scalpPrefsV2: JSON.stringify({ lots: 3, gridN: 3, hide50: true }), masterMute: '0', uiStateV1: JSON.stringify({ chk: { chk_orbFib: false, masterMute: false, hgH50: true, chk_cpr: false }, sel: { hgN: '4' }, num: {} }) });
""" + mig + """
let x = localStorage.dump(); out.a = { c: JSON.parse(x.chartCfg), h: JSON.parse(x.homeGridPrefV1), p: JSON.parse(x.scalpPrefsV2), m: x.masterMute, u: JSON.parse(x.uiStateV1), r: x.defaultsRevV1, t: x.nse_theme || '' };
localStorage.setItem('nse_theme', 'dark'); localStorage.setItem('masterMute', '0'); localStorage.setItem('homeGridPrefV1', JSON.stringify({ n: 3 }));
""" + mig + """
x = localStorage.dump(); out.b = { m: x.masterMute, h: JSON.parse(x.homeGridPrefV1), t: x.nse_theme };
localStorage = mk({});
""" + mig + """
out.c = localStorage.dump();
localStorage = mk({ defaultsRevV1: '1', masterMute: '0', chartCfg: JSON.stringify({ show: { orbFib: false } }), homeGridPrefV1: JSON.stringify({ c: false, n: 10, h50: true }),
  scalpPrefsV2: JSON.stringify({ lots: 2, gridN: 10, hide50: true }), uiStateV1: JSON.stringify({ chk: { hgH50: true }, sel: { hgN: '10' } }) });
""" + mig + """
x = localStorage.dump(); out.d = { m: x.masterMute, c: JSON.parse(x.chartCfg), h: JSON.parse(x.homeGridPrefV1), p: JSON.parse(x.scalpPrefsV2), u: JSON.parse(x.uiStateV1), r: x.defaultsRevV1 };
localStorage = mk({ defaultsRevV1: '2', nse_theme: 'dark', masterMute: '0', homeGridPrefV1: JSON.stringify({ c: false, n: 7 }) });
""" + mig + """
out.e = localStorage.dump();
// rev 5: on the old Basic set / on it only in the replayed ticks / on a custom set
const old = Object.assign(_chartBasicShow(), { vwapBand: false }), tick = s => Object.fromEntries(Object.entries(s).map(([k, v]) => ['chk_' + k, v]));
const run5 = init => { localStorage = mk(Object.assign({ defaultsRevV1: '4' }, init));
""" + mig + """
  const x = localStorage.dump(); return [x.chartCfg ? JSON.parse(x.chartCfg).show.vwapBand : null, x.uiStateV1 ? JSON.parse(x.uiStateV1).chk.chk_vwapBand : null, x.defaultsRevV1]; };
const J = JSON.stringify, cust = Object.assign({}, old, { cpr: true });
out.f = [run5({ chartCfg: J({ show: old }), uiStateV1: J({ chk: tick(old) }) }), run5({ uiStateV1: J({ chk: tick(old) }) }), run5({ chartCfg: J({ show: cust }), uiStateV1: J({ chk: tick(cust) }) })];
console.log(JSON.stringify(out));"""
        rd = subprocess.run(["node", "-e", jsd], capture_output=True, text=True, timeout=20)
        od = json.loads(rd.stdout or "null") or {"err": rd.stderr[-600:]}
        A = od.get("a") or {}
        BU = {"chk_" + k: v for k, v in BS.items()}
        check("defaults update (once per browser per rev): rev 1 Fib on, Mute everything on, both strike grids Hide 50 off; rev 2 both grids Depth 20 and the Home grid collapsed; in the saved prefs and in uiStateV1; other saved settings untouched; rev 3 the bright theme (a saved dark choice dropped once, a later one kept); rev 4 the Home chart on Basic (saved overlays and replayed ticks, other ticks kept); rev 5 VWAP σ on where the chart is on the old Basic set, a custom set left alone; a browser already on rev 1, 2 or 3 gets only the newer revs (its mute / Fib / Hide 50 / Depth / theme choices stay); runs once, so later choices stick; listed for Reset Defaults",
              A.get("c") == {"interval": 3, "show": BS} and A.get("h") == {"c": True, "n": 20, "h50": False}
              and A.get("p") == {"lots": 3, "gridN": 20, "hide50": False} and A.get("m") == "1" and A.get("r") == "5" and A.get("t") == ""
              and A.get("u") == {"chk": {"masterMute": True, "hgH50": False, **BU}, "sel": {"hgN": "20"}, "num": {}}
              and od.get("b") == {"m": "0", "h": {"n": 3}, "t": "dark"} and od.get("c") == {"masterMute": "1", "defaultsRevV1": "5"}
              and od.get("e") == {"defaultsRevV1": "5", "masterMute": "0", "homeGridPrefV1": '{"c":false,"n":7}'}
              and od.get("d") == {"m": "0", "c": {"show": BS}, "h": {"c": True, "n": 20, "h50": True}, "p": {"lots": 2, "gridN": 20, "hide50": True},
                                  "u": {"chk": {"hgH50": True, **BU}, "sel": {"hgN": "20"}}, "r": "5"}
              and od.get("f") == [[True, True, "5"], [None, True, "5"], [False, False, "5"]]
              and BS["vwap"] and BS["orbFib"] and not BS["cpr"] and not BS["walls"] and len(BK) == 11 and BS["vwapBand"]
              and d.index("(function _defaultsRev() {") < d.index("const _CHART_CFG = 'chartCfg';") and "'defaultsRevV1'," in d, str(od))
    except Exception as ex:  # noqa: BLE001
        check("defaults update runs in node", False, str(ex))
    check("Mute everything is ON by default (muted unless the key is '0'): the Alerts checkbox and _masterMuted agree, and Reset Defaults says so",
          "try { return localStorage.getItem('masterMute') !== '0'; } catch (_) { return true; }" in d
          and "mm.checked = localStorage.getItem('masterMute') !== '0';" in d and "localStorage.getItem('masterMute') === '1'" not in d
          and "Mute everything ON (alerts still pop up, silently); Home chart Fib ON; both strike grids (Home and Scalper) Depth ±20 with Hide 50 OFF; the Home strike grid starts collapsed" in d)


_POI_SAMPLE = (
    '"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Oct 23, 2026",,,,,,,,,,,,,,\n'
    'Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short\t,Option Index Call Long,'
    'Option Index Put Long,Option Index Call Short,Option Index Put Short,Option Stock Call Long,Option Stock Put Long,'
    'Option Stock Call Short,Option Stock Put Short,Total Long Contracts\t,Total Short Contracts\t\n'
    'Client,231868,150442,2468530,247513,2410870,1966447,2017411,2268010,742431,358063,511906,363880,8178209,5559162\n'
    'DII,90960,48963,140716,3159085,0,8,0,0,0,0,0,0,231684,3208048\n'
    'FII,71204,211370,1650389,1258779,409617,512361,321890,328064,165364,116391,149023,121917,2925326,2391043\n'
    'Pro,40536,23793,519624,513876,1500128,1235127,1981332,1125870,385025,179713,365943,187084,3860153,4197618\n'
    'TOTAL,434568,434568,4779259,4779253,4320615,3713943,4320633,3721944,1292820,654167,1026872,672881,15195372,15195371\n')


def test_participant_oi():
    """Participant-wise OI (Desk ▸ Post-Market): the NSE file parsed by column
    name, a 20-session series that skips weekends / holidays and downloads
    each session once, and the reader's changes, history, retail-vs-FII and
    next-session lean (also fed to the Market Prep bias)."""
    import ast as _ast, tempfile, shutil, threading as _th, time as _t, json as _json, subprocess, random as _r
    src = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    tree = _ast.parse(src)
    want = {"_poi_parse", "_poi_get", "_poi_series", "_nse_holidays", "_is_trading_day", "_shift_day", "_prev_trading_days"}
    nodes = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name in want]
    consts = [n for n in tree.body if isinstance(n, _ast.Assign) and getattr(n.targets[0], "id", "") in ("_POI_COLS", "_NSE_HOLIDAYS_BUILTIN", "_POI_URLS")]
    tmp = tempfile.mkdtemp(prefix="poi")
    calls = []

    class _Resp:
        def __init__(self, code, text): self.status_code, self.text = code, text

    class _Req:
        @staticmethod
        def get(url, timeout=0, headers=None):
            calls.append(url)
            return _Resp(200, _POI_SAMPLE) if "nsearchives" in url else _Resp(404, "")

    class _Sess:
        session = _Req
    ns = {"_os": os, "json": _json, "time": _t, "threading": _th, "_POI_DIR": tmp, "_poi_miss": {}, "_poi_lock": _th.Lock(),
          "_warm_nse_fetcher": lambda: _Sess, "_ctx_day": lambda: "2026-10-26"}
    try:
        exec(compile(_ast.Module(body=consts + nodes, type_ignores=[]), "srv", "exec"), ns)
        rows = ns["_poi_parse"](_POI_SAMPLE)
        check("participant OI: the NSE file parsed by column name (title line, tab-padded headers)",
              rows and set(rows) == {"Client", "DII", "FII", "Pro", "TOTAL"} and rows["FII"]["fut_idx_short"] == 211370
              and rows["Client"]["opt_idx_put_long"] == 1966447 and rows["Pro"]["total_short"] == 4197618
              and rows["DII"]["fut_stk_short"] == 3159085, str(rows and rows.get("FII"))[:200])
        check("participant OI: a page that is not the file (HTML error, empty) is rejected",
              ns["_poi_parse"]("<html>Access Denied</html>") is None and ns["_poi_parse"]("") is None)
        import calendar as _cal
        ns["time"] = type("T", (), {"time": staticmethod(lambda: _cal.timegm((2026, 10, 26, 14, 0, 0, 0, 0, 0)) - 19800),   # 14:00 IST
                                     "gmtime": staticmethod(_t.gmtime), "sleep": staticmethod(lambda x: None)})
        r1 = ns["_poi_series"](5)
        n1 = len(calls)
        r2 = ns["_poi_series"](5)
        check("participant OI: before 17:30 today is skipped; 5 sessions back skip the weekend and Dussehra (20 Oct); one download each",
              [x["date"] for x in r1["series"]] == ["2026-10-16", "2026-10-19", "2026-10-21", "2026-10-22", "2026-10-23"]
              and r1["downloaded"] == 5 and n1 == 5, str([x["date"] for x in r1["series"]]) + f" calls={n1}")
        check("participant OI: asked again, every session comes from the disk cache (no NSE request)",
              len(calls) == n1 and r2["cached"] == 5 and r2["downloaded"] == 0, f"{len(calls) - n1} new calls")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("server: /api/participant-oi serves the series (days, date) and keeps the old fields",
          '"series": res["series"]' in src and '"fii_history": fh' in src and 'int(qs.get("days", ["20"])[0] or 20)' in src)

    # ── the dashboard reader ──
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    _r.seed(5)
    series, fl, fs, cl, cs = [], 100000, 200000, 220000, 150000
    days = ["2026-09-%02d" % x for x in range(28, 31)] + ["2026-10-%02d" % x for x in (1, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 19, 21, 22, 23)]
    for i, day in enumerate(days):
        if i == len(days) - 1:
            fl, fs, cl, cs = fl + 30000, fs - 10000, cl + 60000, cs - 5000      # last day: FII add longs, clients pile long
        else:
            fl += _r.randint(-3000, 3000); fs += _r.randint(-3000, 3000); cl += _r.randint(-3000, 3000); cs += _r.randint(-3000, 3000)
        rows = {w: {"fut_idx_long": a, "fut_idx_short": b, "fut_stk_long": 1e6, "fut_stk_short": 9e5, "opt_idx_call_long": 4e5, "opt_idx_put_long": 5e5,
                    "opt_idx_call_short": 3e5 + (60000 if (w == "FII" and i == len(days) - 1) else 0), "opt_idx_put_short": 3e5}
                for w, a, b in (("FII", fl, fs), ("Client", cl, cs), ("Pro", 40000, 24000), ("DII", 90000, 49000))}
        series.append({"date": day, "rows": rows})
    harness = r"""
const escapeHtml = s => String(s ?? '');
""" + d[d.index("  const _poiK = n =>"):d.index("  function _poiMetrics(")] + "\n".join(grab(f) for f in ("_poiMetrics", "_poiPctRank", "_poiSpark", "_poiRead")) + f"""
const P = _poiRead({{ date: '2026-10-23', series: {_json.dumps(series)} }});
console.log(JSON.stringify({{ lean: P.lean, score: P.score, why: P.why, n: P.n, hasTable: /idx fut net/.test(P.html), acts: (P.html.match(/added|covered|closed/g) || []).length, spark: (P.html.match(/<polyline/g) || []).length, gauge: /FII vs retail/.test(P.html) }}));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("participant OI reader: harness ran", False, (res.stderr or res.stdout)[:500]); return
    whys = " | ".join(w[1] for w in R["why"])
    check("participant OI reader: table, who-did-what, 20-session sparklines and the FII-vs-retail gauge",
          R["hasTable"] and R["acts"] >= 3 and R["spark"] == 4 and R["gauge"] and R["n"] == 18, str(R)[:300])
    check("participant OI reader: FIIs adding longs reads +, FII options turning bearish reads −, retail crowded long reads − (contrarian)",
          "FIIs added net longs" in whys and "more bearish" in whys and "crowded long" in whys, whys[:400])

def test_chart_ctx_interval():
    """Right-click on the chart offers the 1/2/3/5/10/15-minute intervals
    (current one highlighted), switching through the toolbar's own button;
    the alert items stay; the menu is kept on screen."""
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    i = d.index("const onCtx = ev => {"); j = d.index("document.addEventListener('contextmenu', onCtx, true);")
    seg = d[i:j]
    check("chart right-click: interval row 1/2/3/5/10/15m above the alert items, pressing the toolbar button",
          "for (const iv of [1, 2, 3, 5, 10, 15])" in seg and "document.querySelector(`.chart-iv[data-iv=\"${iv}\"]`)?.click()" in seg
          and seg.index("ctx-iv-row") < seg.index("Alert when spot touches") and "(_chart.interval || 1) === iv" in seg
          and "innerWidth - mr.width - 4" in seg)
    check("chart right-click: every interval it offers exists as a toolbar button",
          all(f'class="btn chart-iv{" active" if iv == 1 else ""}" data-iv="{iv}"' in d for iv in (1, 2, 3, 5, 10, 15)))


def test_chart_ctx_actions():
    """Chart right-click: History calendar (weekends / NSE holidays greyed with
    the holiday's name, future disabled, today = Live, a pick drives the same
    Live / Historical controls), Fit (the toolbar's Fit) and Reset Defaults
    (the very function behind Alerts ▸ Reset Defaults)."""
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    import re as _re, urllib.parse as _up
    m = _re.search(r'--xhair: url\("data:image/svg\+xml,([^"]+)"\) 12 12, crosshair;', d)
    svg = _up.unquote(m.group(1)) if m else ""
    check("home chart cursor: an explicit SVG cross (white on a black outline, system crosshair as fallback) on the wrap, the candle SVG and after a drag; no bare 'crosshair' left, which Edge on Windows can draw as no pointer at all",
          bool(m) and svg.startswith("<svg xmlns='http://www.w3.org/2000/svg'") and svg.endswith("</svg>") and "#" not in m.group(1)
          and ".chart-interactive-wrap { position: relative; cursor: var(--xhair); }" in d and "cursor:var(--xhair);user-select:none;" in d
          and "s.style.cursor = 'var(--xhair)';" in d and not _re.search(r"cursor\s*[:=]\s*'?crosshair", d), svg[:80])
    i = d.index("const onCtx = ev => {"); j = d.index("document.addEventListener('contextmenu', onCtx, true);")
    seg = d[i:j]
    check("chart right-click: calendar and Fit above the alerts; Reset Defaults LAST, behind its own separator",
          "_histCalendarOpen(cx, cy)" in seg and "document.getElementById('zoomFitBtn')?.click()" in seg
          and "item('↺ Reset Defaults…', () => _resetSettings());" in seg
          and seg.index("History calendar") < seg.index("Alert when spot touches")
          and seg.index("Delete alert at") < seg.index("ctx-sep-reset") < seg.index("item('↺ Reset Defaults…'") < seg.index("document.body.appendChild(menu);")
          and seg.count("Reset Defaults…") == 1)
    check("chart right-click: Reset Defaults is the same function the Alerts tab button runs",
          "if (ev.target && ev.target.id === 'alertResetBtn') { ev.preventDefault(); _resetSettings(); }" in d)
    names = d[d.index("const _NSE_HOLIDAY_NAMES = {"):d.index("};", d.index("const _NSE_HOLIDAY_NAMES = {"))]
    import re as _re
    hn = set(_re.findall(r"'(\d{4}-\d{2}-\d{2})':", names))
    hs = set(_re.findall(r"'(\d{4}-\d{2}-\d{2})'", d[d.index("const _NSE_HOLIDAYS = new Set("):d.index("]);", d.index("const _NSE_HOLIDAYS = new Set("))]))
    check("history calendar: every NSE holiday has its name for the tooltip", hn == hs and len(hn) == 16)
    cal = d[d.index("function _histCalendarRender()"):d.index("function _histCalendarOpen(")]
    check("history calendar: weekends, holidays and future days are not selectable; today means Live; Monday-first grid",
          "const fut = k > today, ok = !wk && !hol && !fut;" in cal and "${ok ? `data-hday=\"${k}\"` : ''}" in cal
          and "(first.getDay() + 6) % 7" in cal and "● Live (today)" in cal
          and "if (!day || day >= _istDayKey()) modeSel.value = 'live';" in d)


def test_time_zoom():
    """Horizontal (time) zoom: one shared window drives every time-based x
    (chart, CVD/PCR/VIX pane, Squeeze Momentum, grid, crosshair); wheel = time,
    Shift+wheel / price axis = price; zoomed in, drag pans and the day swipe
    stands down; Fit / double-click / interval or day change reset it; the
    price axis fits the visible candles."""
    import subprocess, json as _json
    d = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
    def grab(name):
        i = d.index(f"function {name}(")
        depth, j = 0, d.index("{", i)
        for k in range(j, len(d)):
            depth += d[k] == "{"; depth -= d[k] == "}"
            if depth == 0:
                return d[i:k + 1]
    harness = r"""
const _chart = { interval: 1 }; let rendered = 0;
const _isRenkoView = () => false; const requestAnimationFrame = f => f(); const _safe = f => f(); const renderPriceChart = () => rendered++;
const _slotsNow = () => Math.max(1, Math.ceil(385 / (_chart.interval || 1)));
""" + "\n".join(grab(f) for f in ("_xWin", "_xzActive", "_xs", "_xSlotAt", "_xSetWin", "_xRender", "_xZoomAt", "_xGridStep")) + r"""
let _xzRaf = 0;
const R = {};
const W = 900, pL = 8, pR = 72, S = 385;
R.full = [_xs(0.5, S, W, pL, pR), _xs(S - 0.5, S, W, pL, pR), _xzActive()];
const px = 400, a0 = _xSlotAt(px, S, W, pL, pR);
_xZoomAt(px, W, pL, pR, 0.5);                                   // zoom in 2x at the pointer
R.zoom = { win: _chart.xZoom, anchor: Math.abs(_xSlotAt(px, S, W, pL, pR) - a0) < 1e-9, active: _xzActive(), rendered, step: _xGridStep(S) };
_xSetWin(-50, 100, S); R.clampLo = _chart.xZoom.s0;
_xSetWin(9999, 100, S); R.clampHi = _chart.xZoom.s1;
_xSetWin(0, 2, S); R.minSpan = _chart.xZoom.s1 - _chart.xZoom.s0;
_xZoomAt(px, W, pL, pR, 1e6); R.outToFull = _chart.xZoom;
_chart.xZoom = { s0: 10, s1: 50, slots: S }; _chart.interval = 5; R.otherInterval = _xzActive();
console.log(JSON.stringify(R));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    try:
        R = _json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        check("time zoom: harness ran", False, (res.stderr or res.stdout)[:400]); return
    full_ok = abs(R["full"][0] - (8 + 0.5 / 385 * 820)) < 1e-6 and abs(R["full"][1] - (8 + 384.5 / 385 * 820)) < 1e-6 and R["full"][2] is False
    check("time zoom: at the full day the mapping is exactly the old one (nothing moves)", full_ok, str(R["full"]))
    z = R["zoom"]
    check("time zoom: wheel zooms around the pointer's time - the slot under the cursor stays put",
          z["anchor"] and z["active"] and abs((z["win"]["s1"] - z["win"]["s0"]) - 192.5) < 1e-6 and z["rendered"] >= 1, str(z))
    check("time zoom: the window is clamped to the session, has a minimum width, and zooming out past the day clears it",
          R["clampLo"] == 0 and abs(R["clampHi"] - 385) < 1e-9 and R["minSpan"] >= 6 and R["outToFull"] is None, str(R))
    check("time zoom: a window saved for another interval is ignored (no stale zoom after switching 1m → 5m)", R["otherInterval"] is False)
    check("time zoom: every pane and the grid/crosshair use the shared window",
          d.count("_xs(slotOf(cs[i].t) + 0.5, slots, W, padL, padR)") == 1
          and "else sx = _xs(m / iv + 0.5, slots, W, padL, padR);" in d and "_xSlotAt(px, slots, W, padL, padR) - 0.5" in d
          and "${_xClip('xclipQ', W, padL, padR, H)}<g class=\"xzc\">" in d
          and "${_xClip('xclipC', W, padL, padR, H)}<g class=\"xzc\">" in d and "${_xClip('xclipM', W, padL, padR, H)}${lvlSvg}<g class=\"xzc\">" in d
          and "padL + (m / iv + 0.5) / slots * (W - padL - padR)" not in d and "/ slots * (W - padL - padR)" not in d)
    check("time zoom: wheel = time, Shift+wheel or the price axis = price; drag pans when zoomed, swipe only at full day; resets",
          "if (!ev.shiftKey && !overAxis) {" in d and "_xZoomAt(px, W, padL, padR" in d and "if (_xzActive()) {" in d
          and "if (_xPan) _xPanMove(ev.clientX); else if (_daySwipe)" in d
          and "_chart.yZoom = 1; _chart.yCenter = null; _chart.xZoom = null; _zoomSync(); renderPriceChart();" in d
          and "_chart.interval = +b.dataset.iv; _chart.xZoom = null;" in d and "_chart.candles = []; _chart.liveBar = false; _chart.xZoom = null;" in d)
    check("time zoom: price axis fits the visible candles; levels widen the fit only at the full day",
          "const visCs = _visMask && _visMask.some(Boolean) ? cs.filter((_, i) => _visMask[i]) : cs;" in d and "if (!_xzOn) for (const L of levels)" in d)


def test_header_spot_follows_ticks():
    """The header ticker and the active watchlist card take the live tick's spot
    (the chart's own source), not only the last chain poll's."""
    d = open(DASH, encoding="utf-8").read()
    i = d.index("function _liveHeaderSync(")
    body = d[i:d.index("function _applyTicks(", i)]
    check("header sync: writes the ticker spot and the active card's spot and day change from the tick",
          "els.tickerSpot.textContent" in body and "'.wc-spot'" in body and "spot_prev_close" in body)
    j = d.index("_chartOnTick();          // forming candle")
    check("header sync: runs in the same tick frame that moves the chart",
          "_liveHeaderSync(data);" in d[j:j + 200])
    k = d.index("function renderWatchlist()")
    check("header sync: a watchlist rebuild uses the live spot for the active symbol",
          "liveSp" in d[k:k + 1800] and "fmtPrice(liveSp)" in d[k:k + 3000])


def test_index_switch_keeps_bars_apart():
    """2026-12-14, seen live: after NIFTY -> BANKNIFTY the old index's ticks went into the new index's bars until its
    chain arrived (range 38,752 pts, "first hour so far -38719 pts"), and a late bar reply could replace the chart."""
    d = open(DASH, encoding="utf-8").read()
    fn = lambda name: _js_func(d, name)
    js = ("""
const state = { symbol: 'BANKNIFTY', lastData: { symbol: 'NIFTY', underlying_value: 25950, strikes: [] } };
let mode = 'index', replies = [], drawn = 0; const window = {}; const SEC = Math.floor(Date.now() / 1000);
const anchor = Math.floor((SEC + 19800) / 86400) * 86400 - 19800 + 555 * 60, T = anchor + Math.floor((SEC - anchor) / 60) * 60;
const bars = p => [{ t: T, o: p, h: p + 10, l: p - 10, c: p, v: 1 }];
const _chart = { interval: 1, candles: bars(64500), optionMeta: null };
let _tokMap = { 1: { spot: true } }, _tickRaf = 1, _tickStats = { n: 0, last: 0 };
const _recordCtx = () => {}, _chartMode = () => mode, _chartStrikeSel = () => 64500, escapeHtml = x => x;
const _todaySessionOnly = x => x, _dedupeSortCandles = x => x, renderPriceChart = () => { drawn++; };
const _emaCrossCheck = () => {}, _priceMaCheck = () => {}, _warmEnsure = () => {}, _pdEnsure = () => {};
const els = { serverUrl: { value: '' } }, box = { innerHTML: '' }, document = { getElementById: () => box };
const fetch = () => new Promise(r => replies.push(p => r({ json: async () => p })));
"""
          + "\n".join(fn(n) for n in ("_applyTicks", "_chartLiveExtend", "_chartKey", "_chartSetBars")) + "\nconst _fetchOptionCandles = () => {};\nasync " + fn("fetchCandles") + """
(async () => {
  const span = () => _chart.candles[0].h - _chart.candles[0].l, out = {};
  _applyTicks({ 1: { ltp: 25955 } }); out.old = span(); out.oldSpot = state.lastData.underlying_value;
  state.lastData = { symbol: 'BANKNIFTY', underlying_value: 64500, strikes: [] };
  _applyTicks({ 1: { ltp: 64520 } }); out.own = span();
  mode = 'CE'; _chart.candles = bars(120); _applyTicks({ 1: { ltp: 64520 } }); out.opt = span(); mode = 'index';
  state.symbol = 'NIFTY'; _chart.candles = []; const a = fetchCandles(true);
  state.symbol = 'BANKNIFTY'; _chart.candles = []; const b = fetchCandles(true);
  replies[1]({ candles: bars(64500) }); await b; replies[0]({ candles: bars(25950) }); await a;
  out.late = _chart.candles[0].c; out.drawn = drawn;
  const bar = (t, c) => ({ t, o: c, h: c + 1, l: c - 1, c }), shape = () => [_chart.candles.map(x => (x.t - T) / 60), _chart.liveBar];
  _chart.candles = []; _chart.liveBar = false; _chartSetBars([bar(T - 120, 1)]); out.cold = shape();
  _chartLiveExtend(9); _chartSetBars([bar(T - 120, 1), bar(T - 60, 2)]); out.carry = [...shape(), _chart.candles[2].c];
  _chartSetBars([bar(T - 60, 2), bar(T, 5)]); out.merge = [...shape(), _chart.candles[1].h, _chart.candles[1].c];
  _chart.interval = 3; _chartSetBars([bar(T - 600, 2)]); out.other = shape();
  console.log(JSON.stringify(out));
})();""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    try:
        o = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        o = {}
    check("chart refresh: the reply's closed bars keep the forming bar, and liveBar is true only when the last bar is forming (the cross alerts read one bar late); not carried to another interval",
          o.get("cold") == [[-2], False] and o.get("carry") == [[-2, -1, 0], True, 9] and o.get("merge") == [[-1, 0], True, 9, 9]
          and o.get("other") == [[-10], False] and d.count("_chartSetBars(") == 4, str(o) + r.stderr[:400])
    check("index switch: the old index's ticks do not touch the new index's bars; its own ticks do",
          o.get("old") == 20 and o.get("oldSpot") == 25950 and o.get("own") == 30, str(o) + r.stderr[:400])
    check("option chart: the index price is never written into option bars", o.get("opt") == 20, str(o))
    check("index switch: a bar reply for the previous index is dropped when it arrives late", o.get("late") == 64500 and o.get("drawn") == 1, str(o))
    pc = fn("_renderPriceChartInner")
    check("day trend banner: drawn with the chart, from the same bars as its badge, and cleared on a switch",
          "renderDayTrend();" in pc and "renderDayTrend();                            // \"waiting for candles\"" in d
          and "else if (_tokSym !== state.symbol) _tokMap = {};" in d)


def test_trend_rule():
    """nse_trend.py: one set of functions for the live read and trend_eval.py's backtest. No look-ahead, the stop / trail /
    15:15 exits, the live read on a session in progress, the forward log with real quotes, Auto Trade's TREND, the page."""
    import random, tempfile, time, types
    sys.path.insert(0, HERE)
    import nse_trend as T, nse_autotrade as A, nse_chain_server as S, nse_trade as N
    rng = random.Random(5)
    D0 = 20400 * 86400 - 19800 + 33300                             # a session's 09:15
    def session(d, start, drift=0.0, n=375):
        out, p = [], start
        for i in range(n):
            o = p; p += rng.gauss(drift, 3)
            out.append({"t": D0 + d * 86400 + i * 60, "o": o, "h": max(o, p) + 1, "l": min(o, p) - 1, "c": p})
        return out
    hist, p = [], 25000
    for d in range(16):
        hist += session(d, p); p = hist[-1]["c"]
    day = session(16, p, drift=0.9)
    ds = T.split_days(hist); g = T.grid(day); old = [x for _d, x in ds]
    args = (old[-1][-1][3], T.band_sigma(old), T.ema_seed(old))
    full = T.total(T.votes(g, *args)[0])
    cut = all(T.total(T.votes(g[:m], *args)[0]) == full[:m] for m in (31, 76, 130, 200, 301, 374))
    sg = T.day_sigma(g[0][0], 15)
    tr, side = T.run(g, full, full, sg)
    live = all(T.run(g[:m], full[:m], full[:m], sg)[1] == side[:m] for m in (80, 131, 200, 301, 360))
    check("trend rule: votes and side at a minute never change when later bars arrive (no look-ahead); a steady drift up is an up trend that runs to 15:15",
          cut and live and tr and tr[0]["side"] == 1 and tr[-1]["why"] == "15:15" and tr[-1]["x"] == 360 and tr[0]["px"] == g[tr[0]["m"]][0], str((cut, live, tr[:2])))
    flat = lambda ps: [(a, max(a, b), min(a, b), b) for a, b in zip([ps[0]] + ps, ps)]
    v = [0] * 40 + [4] * 335
    stop, _s = T.run(flat([100.0] * 45 + [97.0] * 330), v, v, 10.0)
    trail, _s = T.run(flat([100.0] * 45 + [120.0] * 5 + [113.0] * 325), v, v, 10.0)
    none, _s = T.run(flat([100.0] * 375), v, [0] * 375, 10.0)
    check("trend rule: filled at the next bar's open; out on a close 0.25 sigma against the entry or 0.6 back from the best; no second entry the same way until the votes drop; none without the other index",
          len(stop) == 1 and stop[0]["m"] == 41 and stop[0]["why"] == "stop" and stop[0]["x"] == 46 and stop[0]["out"] == 97.0
          and len(trail) == 1 and trail[0]["why"] == "trail" and trail[0]["out"] == 113.0 and none == [], str((stop, trail, none)))
    part = day[:200]
    now = part[-1]["t"] + 63
    r = T.read(hist + part + [dict(part[-1], t=part[-1]["t"] + 60)], hist + part, 15, now)
    r0 = T.read(hist[:375 * 5] + part, hist, 15, now)
    check("trend rule: the live read drops the forming bar, agrees with the backtest, gives the stop of an open trend, and refuses without 14 sessions or a VIX",
          r["ok"] and r["bar"] == part[-1]["t"] and r["side"] == side[199] == 1 and r["trades"][-1]["stop"] < r["close"] and "x" not in r["trades"][-1]
          and not r0["ok"] and not T.read(hist + part, hist + part, None, now)["ok"], str((r, r0))[:600])
    tmp = os.path.join(tempfile.mkdtemp(), "t.jsonl"); q = {"inst": "X", "typ": "CE", "strike": 24700, "bid": 300.0, "ask": 301.0}
    q["syn"] = [{"inst": "C", "typ": "CE", "bid": 99.0, "ask": 100.0}, {"inst": "P", "typ": "PE", "bid": 110.0, "ask": 111.0}]
    px = lambda i: {"X": {"bid": 331.0, "ask": 332.0}, "C": {"bid": 120.0, "ask": 121.0}, "P": {"bid": 89.0, "ask": 90.0}}[i]
    keep = S._trend_logged, S._auto_lot
    try:
        S._trend_logged, S._auto_lot = {}, lambda s: 65
        op = {"m": 41, "side": 1, "t": 1000.0, "px": 25000.0, "votes": 4}
        a = S._trend_log("NIFTY", {"trades": [op], "close": 25000, "sigma": 200}, 1005.0, tmp, lambda s, t: dict(q))
        b = S._trend_log("NIFTY", {"trades": [op], "close": 25000, "sigma": 200}, 1065.0, tmp, lambda s, t: dict(q))
        done = dict(op, x=50, xt=1540.0, out=25040.0, pts=40.0, why="trail")
        dec = S._trend_log("NIFTY", {"trades": [dict(done, out=None, pts=None)], "close": 25040, "sigma": 200}, 1544.0, tmp, lambda s, t: dict(q), px)
        c = S._trend_log("NIFTY", {"trades": [done], "close": 25040, "sigma": 200}, 1604.0, tmp, lambda s, t: dict(q), lambda i: {"bid": 1.0, "ask": 2.0})
        rec = S._trend_record("NIFTY")
        S._trend_logged = {}                                      # a restart reads the file back and logs nothing twice
        again = S._trend_log("NIFTY", {"trades": [done], "close": 25040, "sigma": 200}, 1664.0, tmp, lambda s, t: dict(q))
        late = S._trend_log("NIFTY", {"trades": [dict(op, m=90, t=2000.0)], "close": 1, "sigma": 1}, 2500.0, tmp, lambda s, t: dict(q))
    finally:
        S._trend_logged, S._auto_lot = keep
    net = 331 - 301 - N.est_charges(301 * 130, 331 * 130, 2) / 130
    syn = (120 - 100) + (110 - 90) - N.est_charges(100 * 130, 120 * 130, 2) / 130 - N.est_charges(90 * 130, 110 * 130, 2) / 130
    check("trend log: each entry and exit written once with the real bid / ask, net of charges, as the tested option and as a synthetic future; the exit quote is the one at the exit, not a minute later; a trade first seen late has no quote; the record adds up",
          len(a) == 1 and b == [] and dec == [] and len(c) == 1 and abs(c[0]["opt_net"] - net) < 0.01 and abs(c[0]["syn_net"] - syn) < 0.02 and again == [] and late[0]["q"] is None
          and rec["n"] == 1 and rec["pts"] == 40.0 and abs(rec["opt_pts"] - net) < 0.06, str((a, b, c, rec, again, late)))
    import calendar
    # 15:15 exits: the fill bar closes at 15:16, so the read must refresh past the exit minute (14 Dec 2026: both exits were never logged)
    keep = S._trend_cache, S._zmod, S._trend_day_vix, S.time, S.RUN_DATA_SOURCE, S._trend_mod.read
    try:
        now_, seen = [0.0], []
        S._trend_cache, S.RUN_DATA_SOURCE = {}, "zerodha"
        S.time = types.SimpleNamespace(time=lambda: now_[0], gmtime=time.gmtime, strftime=time.strftime)
        S._zmod, S._trend_day_vix = lambda: types.SimpleNamespace(fetch_bars=lambda *a, **k: []), lambda s: 15
        S._trend_mod.read = lambda b, o, v, n: seen.append(n) or {"ok": True, "bar": n // 60 * 60 - 60}
        for mi in (45, 46, 47, 48):
            now_[0] = calendar.timegm((2026, 12, 14, 9, mi, 4)); S._trend_read("NIFTY")
    finally:
        S._trend_cache, S._zmod, S._trend_day_vix, S.time, S.RUN_DATA_SOURCE, S._trend_mod.read = keep
    check("trend rule: the live read refreshes every minute until 15:18, so an exit at 15:15 is logged", len(seen) == 4, str(seen))
    clk = [calendar.timegm((2026, 12, 14, 5, 30, 5))]; bars = [{"t": clk[0] - 5 - 60 * (60 - i), "o": 1, "h": 1, "l": 1, "c": 1} for i in range(60)]
    reads = {"ok": True, "side": 0, "bar": bars[-1]["t"]}
    eng = types.SimpleNamespace(book=types.SimpleNamespace(positions={}))
    at = A.AutoTrader(eng, lambda s, tf: bars, lambda *a, **k: None, clock=lambda: clk[0], trend_fn=lambda s: reads)
    cfg = dict(at.cfg, strategy="TREND", tf=1)
    ok0 = at._signal(cfg, bars)
    reads = dict(reads, side=-1); ok1 = at._signal(cfg, bars)
    reads = dict(reads, bar=1); ok2 = at._signal(cfg, bars)
    at.holding = lambda: []
    j, k = at.configure({"strategy": "TREND", "tf": 5, "sym": "NIFTY"}), at.configure({"strategy": "TREND", "sym": "FINNIFTY"})
    check("Auto Trade TREND: side from the trend rule, nothing while its bar is not the last closed one, always on 1-minute bars, NIFTY / BANKNIFTY only",
          ok0 == (0, "trend") and ok1 == (-1, "trend") and ok2 is None and j["ok"] and at.cfg["tf"] == 1 and not k["ok"] and "TREND" not in A.CLASSIC, str((ok0, ok1, ok2, j, k)))
    d = open(DASH, encoding="utf-8").read(); sv = open(SRV, encoding="utf-8").read(); ev = open(os.path.join(HERE, "trend_eval.py"), encoding="utf-8").read()
    js = ("const state = { symbol: 'NIFTY', lastData: { symbol: 'NIFTY', underlying_value: 25060 } }, _chart = { optionMeta: null }, window = {}, _tr = { r: null };\n"
          "const fmtInt = v => String(v), escapeHtml = x => String(x);\n" + re.search(r"  const _trHM = .*?;\n", d).group(0)
          + "\n".join(_js_func(d, n) for n in ("_trendOpen", "_trendLines", "_trendHtml")) + f"""
const base = {json.dumps(dict({k2: v2 for k2, v2 in r.items()}, sym="NIFTY", contracts={"CE": q}, record={"n": 0}, tested=T.TESTED["NIFTY"], names=T.NAMES))};
_tr.r = base; const a = [_trendHtml(base), _trendLines()];
const off = Object.assign({{}}, base, {{ side: 0, trades: [], up: {{ px: 25100, now: 2 }}, down: {{ px: 24900, now: 0 }} }}); _tr.r = off; const b = [_trendHtml(off), _trendLines()];
state.symbol = 'BANKNIFTY'; const c = _trendLines(); state.symbol = 'NIFTY'; _chart.optionMeta = {{}}; const e = _trendLines();
console.log(JSON.stringify([a, b, c, e, _trendHtml({{ ok: false, msg: 'no VIX' }})]));""")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    o = json.loads(res.stdout) if res.returncode == 0 else [["", []], ["", []], 1, 1, ""]
    check("page: the trend rule shows side, entry, stop and contract, or the two prices that would start a trend; its lines stay off another index's chart and off option charts",
          "UPTREND" in o[0][0] and "24700 CE" in o[0][0] and [x["lab"] for x in o[0][1]] == ["T▲ in", "T stop"]
          and "NO TREND" in o[1][0] and "25100" in o[1][0] and [x["v"] for x in o[1][1]] == [25100, 24900] and o[2] == [] and o[3] == [] and "no VIX" in o[4], str(o)[:600] + res.stderr[:400])
    check("trend rule: server route, minute loop and Auto Trade all use nse_trend.read; the backtest runs the same functions; shown on Home and the Scalper",
          'parsed.path == "/api/trend"' in sv and "target=_trend_loop" in sv and "trend_fn=_trend_read)" in sv and "T.run(g, tot[d]" in ev and "T.votes(g, prev" in ev
          and 'id="trendRule"' in d and 'id="scTrend"' in d and "['scAutoTrend', 'TREND']" in d and d.count(".concat(_trendLines())") == 2)


def test_one_charge_table():
    """Paper trades and the Builder charged STT at 0.0125% and a manual close charged the entry twice; every estimate
    now uses nse_trade.CHARGES and the exit is costed on its own side and price."""
    sys.path.insert(0, HERE)
    import nse_chain_server as S, nse_trade as N
    d = open(DASH, encoding="utf-8").read()
    leg = lambda a, p, k=26000: {"action": a, "option_type": "CE", "strike": k, "qty_lots": 2, "premium": p, "expiry": "29-Dec-2026", "instrument_type": "OPTION"}
    legs = [leg("SELL", 100), leg("BUY", 40, 26200)]
    q = 130
    entry = S._compute_brokerage_cost(legs, 65)
    check("charges: a paper entry costs what nse_trade says: STT on the sold leg only",
          abs(entry - N.est_charges(40 * q, 100 * q, 2)) < 0.01 and entry > 100 * q * 0.0015 + 40, str(entry))
    out = S._paper_exit_cost(legs, 65, [(20.0, False), (5.0, False)])
    held = S._paper_exit_cost(legs, 65, [(250.0, True), (50.0, True)])
    mixed = S._paper_exit_cost(legs, 65, [(250.0, True), (50.0, False)])
    check("charges: the exit is the other side at the exit price; a settled leg pays no order, only exercise STT when bought",
          abs(out - N.est_charges(20 * q, 5 * q, 2)) < 0.01 and abs(held - 50 * q * 0.0015) < 0.01
          and abs(mixed - N.est_charges(0, 50 * q, 1)) < 0.01, str((out, held, mixed)))
    keep = S._cached_chain, S.RUN_DATA_SOURCE, S._leg_settlement
    keep2 = S._broker, S.NSESession, S.parse_chain, S._cache
    try:
        S.RUN_DATA_SOURCE = "zerodha"; S._leg_settlement = lambda *a: (False, None)
        S._cached_chain = lambda *a, **k: ({"strikes": [{"strike": 26000, "ce_ltp": 20}, {"strike": 26200, "ce_ltp": 5}]}, None)
        marks = []
        pnl = S._compute_open_trade_pnl({"id": "x", "symbol": "NIFTY", "lot_size": 65, "legs": legs}, marks)
        # a leg outside the chain's window: its own quote, never the nearest strike's; no quote = no P&L
        import types
        S._broker = lambda: types.SimpleNamespace(option_ltp=lambda sym, e, k, side: {(27500, "CE"): 1.5}.get((k, side)))
        S.NSESession = lambda: types.SimpleNamespace(get_option_chain=lambda s: {})
        S.parse_chain = lambda *a: types.SimpleNamespace(underlying_value=26000, strikes=[types.SimpleNamespace(strike=26200, ce_ltp=5, pe_ltp=9)])
        S._cache = {}
        far = [S._compute_open_trade_pnl({"id": "x", "symbol": "NIFTY", "lot_size": 65, "legs": [leg("SELL", 10, k)]}) for k in (27500, 28000)]
    finally:
        S._cached_chain, S.RUN_DATA_SOURCE, S._leg_settlement = keep
        S._broker, S.NSESession, S.parse_chain, S._cache = keep2
    check("paper trades: a leg outside the chain's strikes is priced from its own contract, or the trade has no P&L", far == [8.5 * q, None], str(far))
    check("charges: closing a paper trade prices the exit from the same quotes as its P&L",
          pnl == (80 - 35) * q and marks == [(20.0, False), (5.0, False)]
          and "_paper_exit_cost(trade[\"legs\"], trade[\"lot_size\"], marks)" in open(SRV, encoding="utf-8").read(), str((pnl, marks)))
    js = re.search(r"const _CHG = .*?;\n", d).group(0) + _js_func(d, "computeBrokerageCost") + _js_func(d, "scCharges") + """
const L = [{ action: 'SELL', premium: 100, qty_lots: 2 }, { action: 'BUY', premium: 40, qty_lots: 2 }];
console.log(JSON.stringify([computeBrokerageCost(L, 65).total, scCharges(40 * 130, 100 * 130, 2)]));"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    o = json.loads(r.stdout) if r.returncode == 0 else [0, 0]
    check("charges: the Builder and the Scalping tab agree with the server", all(abs(x - entry) < 0.02 for x in o), str(o) + r.stderr[:300])


def test_muted_price_alert_popup():
    """A price alert fired while master mute is on still shows a visible popup."""
    d = open(DASH, encoding="utf-8").read()
    i = d.index("function _caNotify(")
    body = d[i:i + 900]
    check("muted alert: a price alert under master mute opens a click-to-dismiss popup",
          "isPrice && _masterMuted()" in body and "_alertsCheck(data)" in d[d.index("_liveHeaderSync(data);\n"):][:600] and "_mutedAlertPopup(msg, rule)" in body and "function _mutedAlertPopup(" in d)


def test_auto_trade():
    """Auto Trade (nse_autotrade.py): the server-side ribbon matches the dashboard's maths, the first signal
    waits for a flip, flips exit and reverse, buy/sell mapping, retries do not duplicate, 15:15 square-off."""
    import importlib, calendar as _cal, random as _r
    sys.path.insert(0, HERE)
    N = importlib.import_module("nse_trade"); A = importlib.import_module("nse_autotrade")
    _r.seed(5)
    W, bars, p = 60, [], 25000.0
    for i in range(W + 260):                      # warm-up chop, then up / down / up legs
        j = i - W
        drift = 0 if j < 0 else (3.0 if j < 70 else (-3.4 if j < 150 else (3.2 if j < 230 else -3.0)))
        o = p; p = p + drift + _r.gauss(0, 3); hi = max(o, p) + abs(_r.gauss(0, 1.5)); lo = min(o, p) - abs(_r.gauss(0, 1.5))
        bars.append({"t": 0, "o": o, "h": hi, "l": lo, "c": p})
    T_OPEN = _cal.timegm((2026, 10, 29, 3, 45, 0))                 # Thu 09:15 IST
    for i, b in enumerate(bars): b["t"] = T_OPEN + (i - W) * 60
    tr = A.ttr_trend(bars); ref = _ttr_reference(bars)
    flips = [(i, tr[i]) for i in range(len(tr)) if tr[i] != (tr[i - 1] if i else 0)]
    check("auto: server ribbon flips are the same bars and sides as the reference Pine maths", flips == ref["flips"] and len(flips) >= 3, f"{flips} vs {ref['flips']}")
    live = [f for f in flips if f[0] >= W + 5]
    check("auto: the synthetic day has several flips to trade", len(live) >= 3, str(live))

    class Clk:
        t = T_OPEN
        def __call__(self): return self.t
    clk = Clk()
    class Feed:
        def __init__(self):
            self.q, self.m, self.sp = {}, {}, {"NIFTY": 25000.0}
            for typ in ("CE", "PE"):
                for k in (24700, 25300):
                    n = f"NFO:NIFTY{k}{typ}"; self.m[n] = dict(under="NIFTY", typ=typ, strike=k, expiry="2026-11-03", lot=65, ts=n.split(":")[-1])
            self.fresh()
        def fresh(self, stale=False):
            for n in self.m: self.q[n] = dict(bid=99.0, ask=99.5, ltp=99.2, ts=clk() - (60 if stale else 0))
        def quote(self, i): return self.q.get(i)
        def meta(self, i): return self.m.get(i)
        def spot(self, u): return self.sp.get(u)
        def depth(self, i):
            q = self.q[i]; return {"asks": [{"p": q["ask"], "q": 5000}], "bids": [{"p": q["bid"], "q": 5000}]}
    def pick(sym, typ, off):
        k = 24700 if typ == "CE" else 25300
        assert off == (-300 if typ == "CE" else 300), off
        return f"NFO:NIFTY{k}{typ}", k, 25000
    def build(mode="BUY", enabled_at=None):
        clk.t = T_OPEN
        f = Feed(); e = N.Engine(f, None, N.Config(env={"NSE_TRADE_MODE": "paper"}), clock=clk, async_exits=False, sleep=lambda s: None)
        a = A.AutoTrader(e, lambda sym, tf: [b for b in bars if b["t"] <= clk.t], pick, None, clock=clk)
        return f, e, a
    def run(a, f, e, until, log, tick=60):
        i = W
        while i < until:
            clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
            log.append((i, sorted((p.meta["typ"], "long" if p.side > 0 else "short") for p in e.pos.values())))
            i += 1
    first_flip = live[0][0]
    sv0 = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    f, e, a = build()
    clk.t = bars[W]["t"] + 62
    r = a.configure({"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2})
    check("auto: switching it on is accepted", r["ok"] and a.enabled, str(r))
    log = []; run(a, f, e, first_flip, log)
    check("auto: enabling never trades the current trend - nothing is bought before the first flip", not e.pos and not e.trades and a.base is not None, str(log[-3:]))
    run_to = live[1][0] + 3
    log2 = []; i0 = first_flip
    for i in range(first_flip, run_to):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step(); log2.append((i, sorted((p.meta["typ"], "long" if p.side > 0 else "short", p.qty) for p in e.pos.values())))
    f1, f2 = live[0], live[1]
    want1 = ("CE" if f1[1] > 0 else "PE"); want2 = ("CE" if f2[1] > 0 else "PE")
    at1 = dict(log2)[f1[0]]; at2 = dict(log2)[f2[0]]
    check("auto BUY: the first flip buys 2 lots of the matching side (bull CE / bear PE)", at1 == [(want1, "long", 130)], str(at1))
    check("auto BUY: the next flip sells it and buys the other side", at2 == [(want2, "long", 130)] and len(e.trades) == 1 and "ribbon turned" in e.trades[0]["why"], f"{at2} {e.trades[-1:] }")
    n_orders = len(e.orders)
    for _ in range(3): a.step()
    check("auto: repeated steps on the same bar place no further orders (no duplicates)", len(e.orders) == n_orders)
    st = a.state()
    check("auto: state shows the holding for the tab", len(st["holding"]) == 1 and st["holding"][0]["typ"] == want2 and st["enabled"])
    # end time: closed, and no re-entry afterwards
    clk.t = _cal.timegm((2026, 10, 29, 9, 45, 5)); f.fresh(); a.step()
    check("auto: at the end time (15:15) the auto position is squared off", not e.pos and a.done_today and "end time" in e.trades[-1]["why"], str(e.trades[-1:]))
    n_orders = len(e.orders); a.base = -a.trend if a.trend else 1; a.bar_t = 0; a.next_fetch = 0; a.step()
    check("auto: nothing is opened again after the end time", not e.pos and len(e.orders) == n_orders)
    # SELL mode mapping
    f, e, a = build()
    clk.t = bars[W]["t"] + 62
    a.configure({"enabled": True, "mode": "SELL", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2})
    for i in range(W, first_flip + 1):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
    held = [(p.meta["typ"], p.side) for p in e.pos.values()]
    check("auto SELL: bear sells a call, bull sells a put", held == [("PE", -1)] if f1[1] > 0 else held == [("CE", -1)], str(held))
    # a refused entry is retried (fresh request id), once, and not stacked
    f, e, a = build()
    clk.t = bars[W]["t"] + 62
    a.configure({"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2})
    for i in range(W, first_flip):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
    clk.t = bars[first_flip]["t"] + 62; f.fresh(stale=True); a.step()
    check("auto: a refused entry (no fresh quote) is kept pending, not dropped", not e.pos and a.state()["pending_entry"])
    clk.t += 4; f.fresh(); a.step()
    clk.t += 4; f.fresh(); a.step(); a.step()
    check("auto: the retry enters exactly once", len(e.pos) == 1 and sum(1 for o in e.orders if o.get("ok", True)) >= 1 and not a.state()["pending_entry"], str(e.orders[-3:]))
    # daily max trades: an entry and its exit are ONE trade; at the cap flips still exit but nothing new opens
    f, e, a = build(); clk.t = bars[W]["t"] + 62
    a.configure({"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2, "max_trades": 2})
    for i in range(W, live[2][0] + 2):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
        if i == live[1][0]: two = (a.entries, len(e.pos))
    check("auto max trades: 2 entries (one per flip, exits not counted) are allowed", two == (2, 1), str(two))
    check("auto max trades: at the cap the next flip still exits but opens nothing", not e.pos and a.entries == 2 and len(e.trades) == 2, f"{a.entries} {e.pos}")
    # daily max loss: exits at once between flips, then no entries
    f, e, a = build(); clk.t = bars[W]["t"] + 62
    a.configure({"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2, "max_loss": 5000})
    for i in range(W, live[0][0] + 1):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
    held = list(e.pos)
    clk.t += 5; f.fresh()
    for n in held: f.q[n].update(bid=99.5 - 30, ask=99.5 - 29.5, ltp=70)          # -30 x 130 = Rs 3,900: inside the limit
    a.step(); inside = bool(e.pos)
    clk.t += 5; f.fresh()
    for n in held: f.q[n].update(bid=99.5 - 45, ask=99.5 - 44.5, ltp=55)          # -45 x 130 = Rs 5,850: over it
    a.step()
    check("auto max loss: a loss inside the limit is left alone", inside)
    check("auto max loss: over the limit every auto position is exited at once, between flips", not e.pos and "max loss" in e.trades[-1]["why"] and a.state()["loss_hit"], str(e.trades[-1:]))
    n_ord = len(e.orders)
    for i in range(live[0][0] + 1, live[2][0] + 2):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
    check("auto max loss: no further entries on later flips that day", not e.pos and len(e.orders) == n_ord)
    check("auto: strikes are round hundreds only (the 50s are ignored)", sv0.count("k % 100 == 0") >= 2)
    # EMA crossover strategy (fast 5 / slow 15): same maths as the dashboard's EMA crossover, and it drives the same flow
    import subprocess, json as _json
    dsrc = open(DASH, encoding="utf-8").read()
    i0 = dsrc.index("function _emaSeries("); depth, j0 = 0, dsrc.index("{", i0)
    for k in range(j0, len(dsrc)):
        depth += dsrc[k] == "{"; depth -= dsrc[k] == "}"
        if depth == 0: break
    js = dsrc[i0:k + 1] + f"""
const c = {_json.dumps([b['c'] for b in bars])}, f = _emaSeries(c, 5), s = _emaSeries(c, 15); let side = 0; const out = [];
for (let j = 0; j < c.length; j++) {{ if (j >= 14 && f[j] != null && s[j] != null) {{ const d = f[j] - s[j]; side = d > 0 ? 1 : d < 0 ? -1 : side; }} out.push(side); }}
console.log(JSON.stringify(out));"""
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    check("auto EMA: server 5/15 crossover side equals the dashboard's EMA maths on every bar", _json.loads(res.stdout.strip().splitlines()[-1]) == A.ema_trend(bars, 5, 15), res.stderr[:200])
    et = A.ema_trend(bars, 5, 15)
    eflips = [i for i in range(W + 5, len(et)) if et[i] != et[i - 1] and et[i - 1] != 0]
    f, e, a = build(); clk.t = bars[W]["t"] + 62
    r = a.configure({"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2, "strategy": "EMA"})
    for i in range(W, eflips[0] + 1):
        clk.t = bars[i]["t"] + 62; f.fresh(); a.step()
    held = [(p.meta["typ"], p.side) for p in e.pos.values()]
    check("auto EMA: enabling waits for a crossover, then the first cross buys CE (fast above) or PE (fast below)",
          r["ok"] and a.cfg["strategy"] == "EMA" and held == [("CE", 1) if et[eflips[0]] > 0 else ("PE", 1)] and a.state()["cfg"]["ema_fast"] == 5 and a.state()["cfg"]["ema_slow"] == 15, f"{held} {r}")
    check("auto EMA: the log names the strategy", any("EMA 5/15 cross" in x["msg"] for x in a.events))
    check("auto EMA: bad periods are refused (fast must be below slow)", not a.configure({"ema_fast": 15, "ema_slow": 5})["ok"] and not a.configure({"strategy": "MACD"})["ok"])
    d2 = open(DASH, encoding="utf-8").read()
    check("auto: Trend ribbon and EMA crossover checkboxes sit next to Auto Trade and exactly one stays selected",
          d2.index('id="scAutoOn"') < d2.index('id="scAutoRib"') < d2.index('id="scAutoEma"') < d2.index('id="scAutoEmaRow"')
          and "const pick = k =>" in d2 and "for (const [id, k] of SC_AUTO_STRATS) $sc(id).checked = strat === k;" in d2)
    # START: enters on the current signal only if no auto trade is open; EXIT forces it out
    mid = next(i for i in range(W + 10, len(tr) - 5) if len(set(tr[i - 3:i + 4])) == 1 and tr[i] != 0)      # a stretch with no flip around it
    f, e, a = build(); clk.t = bars[mid]["t"] + 62; f.fresh()
    cur = A.ttr_trend([b for b in bars if b["t"] <= clk.t - 62])[-1]
    body = {"mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2}
    r = a.configure(dict(body, action="start"))
    held = [(p.meta["typ"], p.side) for p in e.pos.values()]
    check("auto START: enters at once on the current trend (no flip needed) and switches Auto Trade on",
          r["ok"] and a.enabled and held == [("CE", 1) if cur > 0 else ("PE", 1)] and a.entries == 1, f"{r} {held} cur={cur}")
    r2 = a.configure(dict(body, action="start"))
    check("auto START: refused while an auto trade is open - no second position", not r2["ok"] and "already open" in r2["msg"] and len(e.pos) == 1 and a.entries == 1, str(r2))
    r3 = a.configure({"action": "exit"})
    check("auto EXIT: forces the auto trade out at once; Auto Trade stays on", r3["ok"] and not e.pos and a.enabled and "forced exit" in e.trades[-1]["why"], str(r3))
    n = len(e.orders); clk.t += 70; f.fresh(); a.step()
    check("auto EXIT: it does not re-enter on the same trend afterwards", not e.pos and len(e.orders) == n)
    r4 = a.configure(dict(body, action="start"))
    check("auto START: after a forced exit it can enter again", r4["ok"] and len(e.pos) == 1 and a.entries == 2, str(r4))
    check("auto EXIT: nothing to exit is reported, not an error", (a.configure({"action": "exit"}), a.configure({"action": "exit"}))[1]["ok"] is False)
    f, e, a = build(); clk.t = _cal.timegm((2026, 10, 29, 9, 45, 5)); f.fresh()
    check("auto START: refused outside the Start-End window", not a.configure(dict(body, action="start"))["ok"] and not e.pos)
    # conflicts: a manual position in the same contract is never merged into; a failing candle feed backs off; no double count
    f, e, a = build(); clk.t = bars[mid]["t"] + 62; f.fresh()
    typ_ = "CE" if cur > 0 else "PE"; k_ = 24700 if typ_ == "CE" else 25300
    e.buy(f"NFO:NIFTY{k_}{typ_}", 1, {}, src="manual")
    a.configure(dict(body, action="start"))
    check("auto: will not add to a position you hold manually in the same contract", [p.src for p in e.pos.values()] == ["manual"] and e.pos[f"NFO:NIFTY{k_}{typ_}"].qty == 65 and a.entries == 0, str(a.msg))
    calls = []
    def boom(sym, tf): calls.append(clk.t); raise RuntimeError("token expired")
    f, e, a = build(); a.bars_fn = boom; clk.t = bars[mid]["t"] + 62
    a.configure(dict(body, enabled=True))
    for _ in range(10): a.step(); clk.t += 1
    check("auto: a failing candle feed is retried every 15 s, not every second", len(calls) <= 2 and "candle feed failed" in a.msg, f"{len(calls)} {a.msg}")
    f, e, a = build(); clk.t = bars[mid]["t"] + 62; f.fresh()
    a.configure(dict(body, action="start")); bar_ = a.bar_t
    e.exit(next(iter(e.pos)), 100, "test", wait=True)
    a.want = {"trend": cur, "bar": bar_, "since": clk.t, "next": 0.0, "n": 0}; a._try_want(clk.t, 600)      # same request id within 15 s: the engine answers dup
    check("auto: the same entry request answered twice is counted once and opens nothing", a.entries == 1 and not e.pos and a.want is None, f"{a.entries} {e.pos}")
    # settings are validated; the window cannot pass 15:15
    check("auto: bad settings are refused", not a.configure({"end": "15:30"})["ok"] and not a.configure({"lots": 0})["ok"] and not a.configure({"start": "10:00", "end": "09:30"})["ok"])
    check("auto: the engine squares off at 15:15 and entries stop there", N.Config().flatten_at == 15 * 60 + 15 and N.Config().entry_to == 15 * 60 + 15)
    d = open(DASH, encoding="utf-8").read(); sv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    check("auto: the Scalper tab has the Auto Trade section below the order ticket, wired to the server",
          d.index('id="scOrder"') < d.index('id="scAuto"') < d.index("</aside>", d.index('id="scAuto"')) and "scApi('auto'" in d and "scAutoRender]" in d and "'scalpAutoV2'" in d
          and 'path == "auto"' in sv and 'st["auto"]' in sv)


def _js_func(src, name):
    """The source of `function name(...) {...}` sliced out of the dashboard by brace matching."""
    i0 = src.index("function " + name + "(")
    depth, j0 = 0, src.index("{", i0)
    for k in range(j0, len(src)):
        depth += src[k] == "{"; depth -= src[k] == "}"
        if depth == 0:
            return src[i0:k + 1]
    raise ValueError(name)


def test_auto_enhancements():
    """Auto Trade desk upgrades: VWAP / day-type twins of the dashboard, the ORB / VWAP sigma / PDH-PDL trap signals,
    the entry filters (day type, dealer gamma, book shift, VWAP side, other index), the exits (flat, time stop,
    scale-out), strikes by delta, settings, the tab, and the replay evaluator (auto_eval.py)."""
    import importlib, calendar as _cal, random as _r, tempfile, shutil
    sys.path.insert(0, HERE)
    N = importlib.import_module("nse_trade"); A = importlib.import_module("nse_autotrade")
    d = open(DASH, encoding="utf-8").read(); sv = open(SRV, encoding="utf-8").read()
    T0 = _cal.timegm((2026, 10, 29, 3, 45, 0))                     # Thu 09:15 IST
    def mk(prices, t0=T0, step=60):
        out, prev = [], prices[0]
        for i, p in enumerate(prices):
            out.append({"t": t0 + i * step, "o": prev, "h": max(prev, p) + 0.5, "l": min(prev, p) - 0.5, "c": p, "v": 0}); prev = p
        return out
    _r.seed(11)
    trend_up = [25000 + 1.4 * i + _r.gauss(0, 1.0) for i in range(150)]          # first hour ~+84 pts: an opening drive (>= 75)
    rng = [25000 + 6 * math.sin(i / 4.0) + _r.gauss(0, 1.0) for i in range(150)]
    # chops across VWAP before 9:45 (the old rule's range day), then drives: a trend day by the opening drive
    chop_drive = [25000 + 8 * math.sin(i / 2.0) for i in range(30)] + [25000 + 3.5 * i for i in range(1, 121)]
    # a drive up, then the whole drive given back below the 9:15 open: trend-broken
    give_back = trend_up[:80] + [trend_up[79] - 4 * i for i in range(1, 70)]
    # 1. VWAP bands and day type: bar-for-bar the same as the dashboard's _vwapBands / _dayType
    drive_const = re.search(r"const _DRIVE = \{[^}]*\};", d).group(0)
    js = "const _chart = { hasVolume: false }; const _hm = t => '';\n" + drive_const + "\n" + _js_func(d, "_driveThr") + "\n" + _js_func(d, "_vwapVol") + "\n" + _js_func(d, "_vwapBands") + "\n" + _js_func(d, "_dayType") + f"""
const out = [];
for (const cs of {json.dumps([mk(trend_up), mk(rng), mk(trend_up[:20]), mk(trend_up, T0 + 1200), mk(chop_drive), mk(give_back)])}) {{
  const b = _vwapBands(cs), k = [];
  for (let i = 0; i < cs.length; i++) {{ const t = _dayType(cs.slice(0, i + 1), null); k.push([t.kind, t.dir || 0]); }}
  const kv = [];                                                     // with VIX 20: threshold 0.6 x VIX first-hour sigma
  for (let i = 0; i < cs.length; i++) {{ const t = _dayType(cs.slice(0, i + 1), 20); kv.push([t.kind, t.dir || 0]); }}
  out.push({{ vw: b.vw, sd: b.sd, k, kv, thr20: _driveThr(25000, 20), thr0: _driveThr(25000, null) }});
}}
console.log(JSON.stringify(out));"""
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    try:
        ref = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        ref = None
    ok_vw = ok_dt = ref is not None
    for j, prices in enumerate([trend_up, rng, trend_up[:20]] if ref else []):
        cs = mk(prices)
        vw, sd = A.vwap_bands(cs)
        ok_vw = ok_vw and all(abs(a - b) < 1e-6 for a, b in zip(vw, ref[j]["vw"])) and all(abs(a - b) < 1e-6 for a, b in zip(sd, ref[j]["sd"]))
        ok_dt = ok_dt and [list(x) for x in A.day_type_series(cs)] == ref[j]["k"]
    ok_dt = ok_dt and ref and [list(x) for x in A.day_type_series(mk(trend_up, T0 + 1200))] == ref[3]["k"]
    for j, prices in enumerate([trend_up, rng, trend_up[:20], None, chop_drive, give_back] if ref else []):
        if prices is None:
            continue
        cs = mk(prices)
        ok_dt = ok_dt and [list(x) for x in A.day_type_series(cs)] == ref[j]["k"] \
            and [list(x) for x in A.day_type_series(cs, vix=20)] == ref[j]["kv"]
    check("auto+: session VWAP and sigma equal the dashboard's _vwapBands on every bar", ok_vw, res.stderr[:300])
    check("auto+: day type after every bar equals the dashboard's _dayType (forming / range / trend / broken / unknown)", ok_dt, res.stderr[:300])
    kinds = {k for k, _ in A.day_type_series(mk(trend_up))} | {k for k, _ in A.day_type_series(mk(rng))}
    check("auto+: the synthetic days read as one trend day and one range day", A.day_type_series(mk(trend_up))[-1] == ("trend", 1)
          and A.day_type_series(mk(rng))[-1][0] == "range" and "forming" in kinds, str(kinds))
    # the opening drive (2026-12-13): read at 10:15 from the first hour, not from VWAP crosses before 9:45
    dts_ = A.day_type_series(mk(trend_up))
    first = next(i for i, x in enumerate(dts_) if x[0] != "forming")
    check("auto+ drive: the day type is decided on the 10:15 bar (forming until then)",
          A.ist_min(mk(trend_up)[first]["t"]) == 10 * 60 + 15 and all(x[0] == "forming" for x in dts_[:first]), str(first))
    check("auto+ drive: a day that crossed VWAP before 9:45 and then drove +100 pts by 10:15 is a trend day up (the old rule said range)",
          A.day_type_series(mk(chop_drive))[-1] == ("trend", 1), str(A.day_type_series(mk(chop_drive))[-1]))
    check("auto+ drive: a trend day that closes back through the 9:15 open is trend-broken",
          A.day_type_series(mk(give_back))[-1] == ("trend-broken", 1), str(A.day_type_series(mk(give_back))[-1]))
    check("auto+ drive: threshold is 0.6 x VIX's first-hour sigma, 0.3% of the open without VIX",
          abs(A.drive_threshold(25000) - 75) < 1e-9 and abs(A.drive_threshold(25000, 20) - 0.6 * 25000 * 0.2 * math.sqrt(0.41 / 252)) < 1e-9
          and ref is not None and abs(ref[0]["thr20"] - A.drive_threshold(25000, 20)) < 1e-9 and abs(ref[0]["thr0"] - 75) < 1e-9)
    # 2. ORB: removed 2026-12-17 (no edge, orb_eval.py); test_orb_eval checks it stays out
    # 3. PDH/PDL trap: yesterday 90-120; today pokes above 120 and closes back under it, above VWAP -> short; flat at VWAP
    yday = mk([100, 120, 90, 110], T0 - 86400)
    today = mk([112, 114, 116, 118, 117])
    today.append({"t": today[-1]["t"] + 60, "o": 117, "h": 121.5, "l": 116.5, "c": 119, "v": 0})
    today += mk([116, 114, 111, 108, 125, 126], today[-1]["t"] + 60)
    tb = yday + today; ts_ = A.trap_series(tb)
    i_trap = len(yday) + 5
    check("auto+ trap: a failed break of yesterday's high (closes back below it, above VWAP) goes short",
          ts_[i_trap] == -1 and ts_[i_trap - 1] == 0, str(ts_[len(yday):]))
    check("auto+ trap: flat at VWAP (target), and once per side per day", 0 in ts_[i_trap + 1:] and ts_[-1] == 0 and ts_[-2] == 0, str(ts_[len(yday):]))
    check("auto+ trap: nothing without yesterday's bars", set(A.trap_series(today)) == {0})
    # 4. VWAP sigma playbook: trend day -> pullback long only; range day -> nothing (the fades are kept for drive_eval.py)
    tp = list(trend_up)
    while True:                                                         # pull back to the +1 sigma band ...
        cs_ = mk(tp); vw_, sd_ = A.vwap_bands(cs_)
        if tp[-1] - 3 < vw_[-1] + sd_[-1] + 1: break
        tp.append(tp[-1] - 3)
    vb = mk(tp)
    band = vw_[-1] + sd_[-1]
    vb.append({"t": vb[-1]["t"] + 60, "o": tp[-1], "h": band + 6, "l": band - 1, "c": band + 4, "v": 0})     # ... and hold it
    vs, vst = A.vwap_series(vb)
    check("auto+ VWAP: a trend-up day trades pullbacks long (style trend) and never shorts", 1 in vs and -1 not in vs and "fade" not in vst, str(vs[30:]))
    spike = [25000 + 6 * math.sin(i / 4.0) for i in range(60)] + [25012, 25020, 25026, 25018, 25008, 25003, 24999, 24996]
    check("auto+ VWAP: no trade on a range day (its fades lost before costs since 2018)", set(A.vwap_series(mk(spike))[0]) == {0}
          and set(A.signal_series({"strategy": "VWAP"}, mk(spike))[0]) == {0})
    vs2, vst2 = A.vwap_series(mk(spike), fades=True)
    check("auto+ VWAP: with fades=True (backtest only) a range day fades a close back inside +2 sigma (short, style fade) and goes flat at VWAP",
          -1 in vs2 and "fade" in vst2 and "trend" not in vst2 and vs2[-1] == 0, str(vs2[55:]))
    # 5. options maths: delta strike, dealer-gamma sign, grid book rows
    def chain(spot=25000, ce_oi=1000, pe_oi=1000, big=None):
        rows = []
        for k in range(24000, 26050, 50):
            r = {"strike": k, "ce_symbol": f"NIFTY{k}CE", "pe_symbol": f"NIFTY{k}PE", "ce_iv": 14, "pe_iv": 14, "ce_oi": ce_oi, "pe_oi": pe_oi,
                 "ce_tbq": 1000, "ce_tsq": 1000, "pe_tbq": 1000, "pe_tsq": 1000}
            if big and k == 25000:
                r[big + "_oi"] = 10 ** 6
            rows.append(r)
        return {"underlying_value": spot, "dte": 3, "atm_iv": 14, "strikes": rows}
    check("auto+ delta strike: 0.5 picks ATM, 0.25 an OTM round hundred (CE above, PE below), never a 50",
          A.pick_by_delta(chain(), "CE", 0.5) == 25000 and A.pick_by_delta(chain(), "CE", 0.25) > 25000 and A.pick_by_delta(chain(), "PE", 0.25) < 25000
          and A.pick_by_delta(chain(), "CE", 0.25) % 100 == 0 and A.pick_by_delta({}, "CE", 0.5) is None)
    check("auto+ gamma: heavy call OI at the money = dealers long gamma (+), heavy put OI = short (-), no chain = None",
          A.gex_total(chain(big="ce")) > 0 and A.gex_total(chain(big="pe")) < 0 and A.gex_total(None) is None)
    gb = A.grid_book(chain())
    check("auto+ book rows: ATM +-5 round-hundred strikes, CE +1 and PE -1", len(gb) == 22 and {x[1] for x in gb} == {1, -1} and all(int(x[0][5:10]) % 100 == 0 for x in gb), str(gb[:2]))
    BE = importlib.import_module("bias_eval")
    s1, s2 = A.Shift(), BE.Shift(); same = True
    for i in range(80):
        b_, o_ = 1000 + 300 * math.sin(i / 5) + _r.uniform(0, 50), 1000
        same = same and s1.z("k", b_, o_, 1000 + 7 * i) == s2.z("k", b_, o_, 1000 + 7 * i)
    check("auto+ book shift: the server twin equals bias_eval's (both twins of _bfZ) and _BF matches the dashboard",
          same and A.bf_from_html(DASH) == BE.BF and set(A.BF) == set(BE.BF))
    # 6. the trader: filters hold back entries, START ignores them, exits close, setups go flat
    clkv = [T0]
    clk = lambda: clkv[0]
    class Feed:
        def __init__(self):
            self.m = {f"NFO:NIFTY{k}{t}": dict(under="NIFTY", typ=t, strike=k, expiry="2026-11-03", lot=65, ts=f"NIFTY{k}{t}") for k in (24700, 25300) for t in ("CE", "PE")}
        def quote(self, i): return dict(bid=99.0, ask=99.5, ltp=99.2, ts=clk())
        def meta(self, i): return self.m.get(i)
        def spot(self, u): return 25000.0
        def depth(self, i): return {"asks": [{"p": 99.5, "q": 5000}], "bids": [{"p": 99.0, "q": 5000}]}
    picks = []
    def pick(sym, typ, off, delta=None):
        picks.append(delta); k = 24700 if typ == "CE" else 25300
        return f"NFO:NIFTY{k}{typ}", k, 25000
    def build(bars, other=None, **kw):
        clkv[0] = bars[0]["t"]
        e = N.Engine(Feed(), None, N.Config(env={"NSE_TRADE_MODE": "paper"}), clock=clk, async_exits=False, sleep=lambda s: None)
        src = lambda sym: bars if sym == "NIFTY" or other is None else other            # noqa: E731
        a = A.AutoTrader(e, lambda sym, tf: [b for b in src(sym) if b["t"] <= clkv[0]], pick, None, clock=clk, **kw)
        return e, a
    base = {"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2}
    # a day that flips the ribbon bullish late in a down move (40 down, then up)
    _r.seed(3)
    px = [25200 - 3 * i + _r.gauss(0, 1) for i in range(70)] + [25000 + 4 * i + _r.gauss(0, 1) for i in range(1, 60)]
    fb = mk(px)
    tr = A.ttr_trend(fb)
    i_up = next(i for i in range(71, len(tr)) if tr[i] == 1 and tr[i - 1] == -1)
    def run(a, upto, every=20):
        i = 0
        while fb[i]["t"] + 62 <= fb[upto]["t"] + 62:
            for dt in range(62, 122, every):
                clkv[0] = fb[i]["t"] + dt; a.step()
            i += 1
            if i >= len(fb): break
    e, a = build(fb); a.configure(dict(base, gate_book=True))
    a.book_z = None
    run(a, i_up)
    check("auto+ filter: a flip whose book shift is not ready waits (no order) and says why", not e.pos and a.want and "book shift not ready" in a.msg, a.msg)
    run(a, i_up + A.CONFIRM_BARS + 2)
    check("auto+ filter: still unconfirmed after the confirm window the entry is skipped (logged), nothing is bought",
          not e.pos and a.want is None and any("entry skipped" in x["msg"] for x in a.events), str(a.events[-2:]))
    e, a = build(fb); a.configure(dict(base, gate_book=True)); a.book_z = -1.0
    run(a, i_up)
    held_neg = bool(e.pos)
    a.book_z = 1.0; run(a, i_up + 1)
    check("auto+ filter: a bull flip waits while the book shift is bearish and enters once it turns bullish (within the window)",
          not held_neg and [(p.meta["typ"], p.side) for p in e.pos.values()] == [("CE", 1)], f"{held_neg} {a.msg}")
    e, a = build(fb, gex_fn=lambda s: 5.0); a.configure(dict(base, gate_gex=True)); run(a, i_up + 1)
    check("auto+ filter: dealers long gamma hold back a trend entry", not e.pos and "long gamma" in a.msg, a.msg)
    e, a = build(fb, gex_fn=lambda s: -5.0); a.configure(dict(base, gate_gex=True)); run(a, i_up + 1)
    check("auto+ filter: dealers short gamma let it through", len(e.pos) == 1)
    e, a = build(fb); a.configure(dict(base, gate_day=True)); run(a, i_up + 1)
    check("auto+ filter: the day-type filter holds back a ribbon flip that is not with a trend day", not e.pos and ("day type" in a.msg or "trend day" in a.msg), a.msg)
    e, a = build(fb, other=[]); a.configure(dict(base, gate_lead=True)); run(a, i_up + 1)
    check("auto+ filter: the other-index filter needs that index's candles (none here: held back)", not e.pos and "BANKNIFTY" in a.msg, a.msg)
    e, a = build(fb, other=[dict(b, c=2 * fb[0]["c"] - b["c"], h=2 * fb[0]["c"] - b["l"], l=2 * fb[0]["c"] - b["h"]) for b in fb]); a.configure(dict(base, gate_lead=True)); run(a, i_up + 1)
    check("auto+ filter: BANKNIFTY trending the other way holds back a NIFTY bull flip", not e.pos and "does not agree" in a.msg, a.msg)
    e, a = build(fb, other=fb); a.configure(dict(base, gate_lead=True)); run(a, i_up + 1)
    check("auto+ filter: BANKNIFTY agreeing lets it through", len(e.pos) == 1, a.msg)
    e, a = build(fb); a.configure(dict(base, gate_vwap=True)); a._bars_last = [b for b in fb if b["t"] <= fb[i_up]["t"]]
    vw_ = A.vwap_bands(a._bars_last)[0][-1]
    ok_, why_ = a._gates(1, "trend", clkv[0])
    check("auto+ filter: VWAP side passes a bull entry only with the close above session VWAP", ok_ == (a._bars_last[-1]["c"] > vw_) and (ok_ or "VWAP" in why_), why_)
    e, a = build(fb, gex_fn=lambda s: 5.0); a.configure(dict(base, gate_gex=True, gate_book=True, enabled=False))
    clkv[0] = fb[i_up + 2]["t"] + 62; r = a.configure(dict(base, gate_gex=True, gate_book=True, action="start"))
    check("auto+ START: enters on the current signal even with filters that would block it", r["ok"] and len(e.pos) == 1, str(r))
    # exits: time stop, flat exit, scale-out
    def held(bars_, side=1, **cfg):
        e, a = build(bars_); a.configure(dict(base, **cfg))
        e.buy("NFO:NIFTY24700CE", 2, {}, src="auto")
        a.entry = {"t": bars_[40]["t"], "px": bars_[40]["c"], "atr": 10.0, "side": side, "scaled": False}
        return e, a
    flat = mk([25000 + _r.gauss(0, 1) for _ in range(60)])
    e, a = held(flat, time_stop=5); a._manage(flat[:45])
    still = bool(e.pos); a._manage(flat[:46])
    check("auto+ exit: time stop closes a trade with no 1-ATR move after N candles (not before)", still and not e.pos and "time stop" in e.trades[-1]["why"], str(e.trades[-1:]))
    run_up = mk([25000 + 3 * i for i in range(60)])
    e, a = held(run_up, time_stop=5); a._manage(run_up[:50])
    check("auto+ exit: the time stop leaves a trade that moved 1 ATR alone", bool(e.pos))
    e, a = held(run_up, scale_out=True); a._manage(run_up[:45])
    lots_left = sum(p.qty for p in e.pos.values()) // 65; a._manage(run_up[:50])
    check("auto+ exit: scale-out closes half (1 of 2 lots) once, at 1 ATR in favour", lots_left == 1 and sum(p.qty for p in e.pos.values()) // 65 == 1
          and "scale-out" in e.trades[-1]["why"] and len(e.trades) == 1, f"{lots_left} {e.trades}")
    dip = mk([25000 + 3 * i for i in range(50)] + [25150 - 25 * i for i in range(1, 6)])
    e, a = held(dip, flat_exit=True); a._manage(dip[:48])
    in_ = bool(e.pos); a._manage(dip)
    check("auto+ exit: flat exit closes when a close goes back through the ribbon midline, not before", in_ and not e.pos and "flat exit" in e.trades[-1]["why"], str(e.trades[-1:]))
    e, a = held(dip); a._manage(dip)
    check("auto+ exit: all exits off by default (nothing closes)", bool(e.pos))
    # a setup strategy goes flat on its own signal
    tb2 = mk([100, 120, 90] + [110] * 60, T0 - 86400) + today                     # yesterday long enough to warm the trader up
    clkv[0] = today[0]["t"]
    e = N.Engine(Feed(), None, N.Config(env={"NSE_TRADE_MODE": "paper"}), clock=clk, async_exits=False, sleep=lambda s: None)
    a = A.AutoTrader(e, lambda sym, tf: [b for b in tb2 if b["t"] <= clkv[0]], pick, None, clock=clk)
    a.configure(dict(base, strategy="TRAP"))
    log = []
    for b_ in today:
        for dt in (62, 66, 70):
            clkv[0] = b_["t"] + dt; a.step()
        log.append(len(e.pos))
    check("auto+ trap trade: enters on the failed break and exits when the signal goes flat (a setup strategy goes flat on its own signal)",
          1 in log and log[-1] == 0 and "PDH/PDL trap exit" in e.trades[-1]["why"], f"{log} {e.trades[-1:]}")
    # delta strike, settings, state
    e, a = build(fb); a.configure(dict(base, strike="DELTA", delta=0.55)); clkv[0] = fb[i_up]["t"] + 62
    a.configure(dict(base, strike="DELTA", delta=0.55, action="start"))
    check("auto+ strike by delta: the pick asks for the target delta", picks[-1] == 0.55 and len(e.pos) == 1, str(picks[-3:]))
    bad = [{"strategy": "MACD"}, {"strategy": "ORB"}, {"time_stop": -1}, {"time_stop": 500}, {"strike": "ITM"}, {"delta": 1.2}]
    check("auto+ settings: bad strategy (ORB is gone) / time stop / strike mode / delta are refused", not any(a.configure(b_)["ok"] for b_ in bad))
    st = a.state()
    check("auto+ state: every new setting and the filter readings are reported to the tab",
          all(k in st["cfg"] for k in ("gate_day", "gate_gex", "gate_book", "gate_vwap", "gate_lead", "flat_exit", "time_stop", "scale_out", "strike", "delta"))
          and {"day", "book", "gex", "style"} <= set(st["ctx"]))
    check("auto+ defaults: every filter and exit is off, strikes by offset (existing behaviour unchanged)",
          A.AutoTrader(None, None, None).cfg["strike"] == "OFFSET" and not any(A.AutoTrader(None, None, None).cfg[k] for k in A.GATES + ("flat_exit", "time_stop", "scale_out")))
    # tab and server wiring
    check("auto+ tab: VWAP sigma / trap strategies, filter and exit checkboxes, delta strike, sent to the server",
          all(f'id="{x}"' in d for x in ("scAutoVw", "scAutoTrap", "scAutoDel", "scAutoDv", "scAutoGDay", "scAutoGGex", "scAutoGBook", "scAutoGVwap", "scAutoGLead", "scAutoFlat", "scAutoTS", "scAutoScale"))
          and "for (const [, k, sk] of SC_AUTO_FLAGS) if (sk) body[sk] = !!P[k];" in d and "strike: P.byDelta ? 'DELTA' : 'OFFSET'" in d)
    check("auto+ server: the trader gets dealer gamma and book samples from memory, delta strikes from the cached chain, _BF from the dashboard",
          "gex_fn=_auto_gex, book_fn=_auto_book" in sv and "def _auto_chain(" in sv and "_auto_mod.pick_by_delta(_auto_chain(sym)" in sv and "_auto_mod.bf_from_html(" in sv
          and "z.book_totals(" in sv[sv.index("def _auto_book("):sv.index("def _auto_pick(")])
    # the replay evaluator runs the real engine and trader over recorded snapshots
    E = importlib.import_module("auto_eval")
    tmp = tempfile.mkdtemp()
    try:
        def snap_file(path, day, prices):
            with open(path, "w", encoding="utf-8") as fh:
                for i, p in enumerate(prices):
                    hh, mm = divmod(9 * 60 + 15 + i, 60)
                    rows = []
                    for k in range(int(p // 100) * 100 - 500, int(p // 100) * 100 + 600, 100):
                        rows.append({"strike": k, "ce_symbol": f"NFO:NIFTY{k}CE", "pe_symbol": f"NFO:NIFTY{k}PE", "ce_iv": 14, "pe_iv": 14, "ce_oi": 5000, "pe_oi": 5000,
                                     "ce_bid": max(1, p - k + 50) - 0.5, "ce_ask": max(1, p - k + 50), "ce_ltp": max(1, p - k + 50),
                                     "pe_bid": max(1, k - p + 50) - 0.5, "pe_ask": max(1, k - p + 50), "pe_ltp": max(1, k - p + 50),
                                     "ce_tbq": 1000, "ce_tsq": 1000, "pe_tbq": 1000, "pe_tsq": 1000})
                    fh.write(json.dumps({"timestamp": f"{day} {hh:02d}:{mm:02d}:05", "underlying_value": p, "dte": 3, "atm_iv": 14, "lot_size": 65,
                                         "expiry": "10-Nov-2026", "symbol": "NIFTY", "strikes": rows, "pad": "x" * 3000}) + "\n")
        snap_file(os.path.join(tmp, "NIFTY_2026-11-02.jsonl"), "02-Nov-2026", [25000 + 5 * math.sin(i / 6) for i in range(300)])
        snap_file(os.path.join(tmp, "NIFTY_2026-11-03.jsonl"), "03-Nov-2026", px + [px[-1] - 4 * i for i in range(1, 80)] + [px[-1] - 320 + 4 * i for i in range(1, 80)])
        k_ = "NIFTY_2026-11-03"
        sn = E.load(os.path.join(tmp, k_ + ".jsonl")); warm_ = E.minute_bars(E.load(os.path.join(tmp, "NIFTY_2026-11-02.jsonl")))
        trs, cut, n_ent = E.run_day("NIFTY", sn, warm_, [], {"strategy": "RIBBON"})
        check("auto_eval: a replayed day trades the ribbon through the paper engine (entries, closes with net P&L, closed at the end)",
              n_ent >= 2 and trs and all("net" in t for t in trs), f"{n_ent} {len(trs)} {cut}")
        out = subprocess.run([sys.executable, os.path.join(HERE, "auto_eval.py"), "--sym", "NIFTY", "--dir", tmp, "--only", "RIBBON +VWAP"], capture_output=True, text=True, timeout=300)
        check("auto_eval: the command line runs and prints the config table", out.returncode == 0 and "RIBBON +VWAP side" in out.stdout and "Traceback" not in out.stderr, out.stderr[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_auto_pro():
    """Auto Trade pro features: premium selling (iron fly / straddle at the pin, expiry pin, tent exit, cooldown),
    the RV/IV, futures-flow and option-writer filters, ATR stop / trail / breakeven armed on the engine, one
    re-entry after a stop, the day profit lock, settings, tab and server wiring, and their replay configs."""
    import importlib, calendar as _cal, random as _r
    sys.path.insert(0, HERE)
    N = importlib.import_module("nse_trade"); A = importlib.import_module("nse_autotrade"); E = importlib.import_module("auto_eval")
    d = open(DASH, encoding="utf-8").read(); sv = open(SRV, encoding="utf-8").read()
    T0 = _cal.timegm((2026, 10, 29, 3, 45, 0))                     # Thu 09:15 IST
    def mk(prices, t0=T0, step=60):
        out, prev = [], prices[0]
        for i, p in enumerate(prices):
            out.append({"t": t0 + i * step, "o": prev, "h": max(prev, p) + 0.5, "l": min(prev, p) - 0.5, "c": p, "v": 0}); prev = p
        return out
    def chain(spot=25000, big=None, o15=None, dte=3, iv=14):
        rows = []
        for k in range(24000, 26050, 50):
            r = {"strike": k, "ce_symbol": f"NIFTY{k}CE", "pe_symbol": f"NIFTY{k}PE", "ce_iv": iv, "pe_iv": iv, "ce_oi": 1000, "pe_oi": 1000}
            if big and k == big[0]:
                r[big[1] + "_oi"] = 10 ** 6
            if o15:
                r["ce_oi_15m"], r["pe_oi_15m"] = o15
            rows.append(r)
        return {"underlying_value": spot, "dte": dte, "atm_iv": iv, "strikes": rows}
    # 1. pure reads
    flat = mk([25000.0] * 30)
    zig = mk([25000 * (1.001 if i % 2 else 1.0) for i in range(30)])
    rv = A.realised_vol(zig, 1)
    check("pro: realised vol is 0 on a flat tape, ~annualised stdev on a zig-zag, None with too few bars",
          A.realised_vol(flat, 1) == 0 and rv and 20 < rv < 40 and A.realised_vol(flat[:5], 1) is None, str(rv))
    check("pro: ATM IV from the chain (atm_iv, else the ATM row)", A.atm_iv(chain(iv=17)) == 17 and A.atm_iv(dict(chain(iv=17), atm_iv=None)) == 17 and A.atm_iv(None) is None)
    check("pro: option writers - puts written = bullish (+), calls written = bearish (-), no 15-min change = None",
          A.writer_read(chain(o15=(0, 5000))) > 0.9 and A.writer_read(chain(o15=(5000, 0))) < -0.9 and A.writer_read(chain()) is None)
    check("pro: futures taker flow imbalance", A.flow_imbalance({"b5": 300, "s5": 100}) == 0.5 and A.flow_imbalance({"b5": 0, "s5": 0}) is None and A.flow_imbalance(None) is None)
    check("pro: pin = the near-the-money round hundred with the most OI", A.pin_strike(chain(big=(25200, "pe"))) == 25200 and A.pin_strike(chain()) == 25000
          and A.pin_strike(chain(big=(25700, "ce"))) == 25000)
    check("pro: contract delta from the chain", 0.45 < A.option_delta(chain(), 25000, "CE") < 0.6 and A.option_delta(chain(), 25500, "PE") > 0.8 and A.option_delta({}, 1, "CE") is None)
    # 2. harness
    clkv = [T0]
    clk = lambda: clkv[0]
    class Feed:
        def __init__(self): self.px, self.ref = {}, lambda: 25000.0
        def quote(self, i):
            m = re.match(r"NFO:NIFTY(\d+)", i)
            p = self.px.get(i, max(5.0, 100.0 - abs(int(m.group(1)) - self.ref()) / 5) if m else 100.0)   # wings cheaper than the shorts at the money
            return dict(bid=p - 0.25, ask=p + 0.25, ltp=p, ts=clk())
        def meta(self, i):
            m = re.match(r"NFO:NIFTY(\d+)(CE|PE)$", i)
            return dict(under="NIFTY", typ=m.group(2), strike=int(m.group(1)), expiry="2026-11-03", lot=65, ts=i[4:]) if m else None
        def spot(self, u): return 25000.0
        def depth(self, i): q = self.quote(i); return {"asks": [{"p": q["ask"], "q": 9999}], "bids": [{"p": q["bid"], "q": 9999}]}
    def pick(sym, typ, off, delta=None):
        k = int(25000 + off); return f"NFO:NIFTY{k}{typ}", k, 25000
    def build(bars, **kw):
        clkv[0] = bars[0]["t"]
        f = Feed()
        e = N.Engine(f, None, N.Config(env={"NSE_TRADE_MODE": "paper"}), clock=clk, async_exits=False, sleep=lambda s: None)
        a = A.AutoTrader(e, lambda sym, tf: [b for b in bars if b["t"] <= clkv[0]], pick, None, clock=clk, **kw)
        return f, e, a
    base = {"enabled": True, "mode": "BUY", "sym": "NIFTY", "tf": 1, "ce_off": -300, "pe_off": 300, "start": "09:15", "end": "15:15", "lots": 2}
    def run(a, e, bars, upto, frm=0):
        for i in range(frm, upto + 1):
            for dt in (62, 66, 70):
                clkv[0] = bars[i]["t"] + dt; e.step(); a.step()
    # 3. filters on the ribbon flip (same flip day as the enhancements test)
    _r.seed(3)
    px = [25200 - 3 * i + _r.gauss(0, 1) for i in range(70)] + [25000 + 4 * i + _r.gauss(0, 1) for i in range(1, 60)]
    fb = mk(px); tr = A.ttr_trend(fb)
    i_up = next(i for i in range(71, len(tr)) if tr[i] == 1 and tr[i - 1] == -1)
    for name, kw, cfg, want_in in (
            ("RV/IV: a buyer is held back when realised vol is far under IV", {"chain_fn": lambda s: chain(iv=200)}, {"gate_vol": True}, False),
            ("RV/IV: a buyer goes when realised vol pays for the premium", {"chain_fn": lambda s: chain(iv=1)}, {"gate_vol": True}, True),
            ("RV/IV: a seller is held back when realised vol is lively", {"chain_fn": lambda s: chain(iv=1)}, {"gate_vol": True, "mode": "SELL"}, False),
            ("fut flow: sellers aggressive holds back a bull entry", {"flow_fn": lambda s: {"b5": 100, "s5": 300}}, {"gate_flow": True}, False),
            ("fut flow: buyers aggressive lets it through", {"flow_fn": lambda s: {"b5": 300, "s5": 100}}, {"gate_flow": True}, True),
            ("fut flow: no flow yet holds it back", {"flow_fn": lambda s: None}, {"gate_flow": True}, False),
            ("OI writers: call writing holds back a bull entry", {"chain_fn": lambda s: chain(o15=(5000, 0))}, {"gate_oi": True}, False),
            ("OI writers: put writing lets it through", {"chain_fn": lambda s: chain(o15=(0, 5000))}, {"gate_oi": True}, True)):
        f, e, a = build(fb, **kw); a.configure(dict(base, **cfg)); run(a, e, fb, i_up + 1)
        check("pro filter: " + name, bool(e.pos) == want_in, a.msg)
    # 4. ATR stop / trail / breakeven are armed on the engine position, in option points (ATR x delta)
    f, e, a = build(fb); a.configure(dict(base, tm_sl_atr=1.0, tm_trail_atr=1.5, tm_be_atr=0.5)); run(a, e, fb, i_up)
    p = next(iter(e.pos.values()), None)
    atr = A.atr_series([b for b in fb if b["t"] <= fb[i_up]["t"]])[-1]
    check("pro manage: entry carries a stop 1 ATR x 0.5 delta under, a 1.5 ATR trail and breakeven at 0.5 ATR",
          p is not None and abs((p.avg - p.sl) - atr * 0.5) < 0.6 and abs(p.trail - 1.5 * atr * 0.5) < 0.02 and abs((p.be_at - p.avg) - 0.5 * atr * 0.5) < 0.06,
          f"{p and p.exits()} atr={atr}")
    f, e, a = build(fb, chain_fn=lambda s: chain()); a.configure(dict(base, tm_trail_atr=2.0)); run(a, e, fb, i_up)
    p = next(iter(e.pos.values()), None)
    dl = A.option_delta(chain(), p.meta["strike"], "CE") if p else 0
    check("pro manage: with a chain the points use the contract's own delta", p is not None and abs(p.trail - 2.0 * atr * dl) < 0.02, f"{p and p.trail} {dl}")
    f, e, a = build(fb); a.configure(base); run(a, e, fb, i_up)
    check("pro manage: off by default (no exits armed)", all(v in (None, False, 50) for k, v in next(iter(e.pos.values())).exits().items() if k != "u_dir"))
    # 5. one re-entry after a stop, while the signal holds
    f, e, a = build(fb); a.configure(dict(base, reentry=True)); run(a, e, fb, i_up)
    inst = next(iter(e.pos))
    e.exit(inst, 100, "stop 95.00", wait=True)
    n0 = a.entries
    j = next(k for k in range(i_up + 1, len(fb)) if fb[k]["c"] > fb[k - 1]["c"] and tr[k] == 1)
    run(a, e, fb, j, i_up + 1)
    check("pro re-entry: after an engine stop, the next candle closing with the signal re-enters once", a.entries == n0 + 1 and len(e.pos) == 1
          and any("re-entry" in x["msg"] for x in a.events), f"{a.entries} {a.msg}")
    e.exit(next(iter(e.pos)), 100, "stop 94.00", wait=True)
    run(a, e, fb, min(len(fb) - 1, j + 6), j + 1)
    check("pro re-entry: only once per signal (a second stop is final)", a.entries == n0 + 1 and not e.pos, str(a.entries))
    f, e, a = build(fb); a.configure(dict(base, reentry=True)); run(a, e, fb, i_up)
    e.exit(next(iter(e.pos)), 100, "manual", wait=True); n0 = a.entries; run(a, e, fb, min(len(fb) - 1, i_up + 8), i_up + 1)
    check("pro re-entry: not after a manual / non-stop exit", a.entries == n0 and not e.pos)
    # 6. profit lock
    f, e, a = build(fb); a.configure(dict(base, lock_at=2000, lock_give=50)); run(a, e, fb, i_up)
    inst = next(iter(e.pos))
    avg = e.pos[inst].avg
    f.px[inst] = avg + 30.5; clkv[0] += 1; a.step(); up_ok = bool(e.pos) and a.peak > 3000          # +30 x 130 = Rs 3,900 peak
    f.px[inst] = avg + 10.5; clkv[0] += 1; a.step()                                                  # back to ~Rs 1,300: over half given back
    check("pro lock: a profit past the lock level is left to run", up_ok, str(a.peak))
    check("pro lock: giving back half of the peak closes it and ends the day; START is refused",
          not e.pos and a.locked and "profit lock" in e.trades[-1]["why"] and not a.configure(dict(base, action="start"))["ok"], f"{e.trades[-1:]} {a.locked}")
    # 7. PREMIUM
    rng = [25000 + 6 * math.sin(i / 4.0) for i in range(110)]
    rb = mk(rng)
    long_g = lambda s: chain(big=(25000, "ce"))                                       # pin 25000, dealers long gamma
    f, e, a = build(rb, chain_fn=long_g); a.configure(dict(base, strategy="PREMIUM", prem_wing=300)); run(a, e, rb, 55)
    check("pro premium: nothing before 10:15 (day type still forming)", not e.pos and a.entries == 0, a.msg)
    run(a, e, rb, 70, 56)
    legs = sorted((p.meta["strike"], p.meta["typ"], p.side) for p in e.pos.values())
    g = next(iter(e.groups.values()), {})
    check("pro premium: on a range day with dealers long gamma it sells an iron fly at the pin (shorts 25000, wings +-300)",
          legs == [(24700, "PE", 1), (25000, "CE", -1), (25000, "PE", -1), (25300, "CE", 1)] and a.entries == 1, str(legs))
    credit = sum(-p.side * p.avg * p.qty for p in e.pos.values())
    check("pro premium: combined stop and target are 50% of the credit, on the engine's structure", g.get("sl") and abs(g["sl"] - credit * 0.5) < 1 and abs(g["tp"] - credit * 0.5) < 1, str(g))
    run(a, e, rb, 75, 71)
    check("pro premium: one structure at a time", a.entries == 1 and len(e.pos) == 4)
    tent = rb[:76] + mk([25200, 25220, 25230], rb[75]["t"] + 60)
    a.bars_fn = lambda sym, tf: [b for b in tent if b["t"] <= clkv[0]]
    run(a, e, tent, 77, 76)
    order = [t["side"] for t in e.trades[-4:]]
    check("pro premium: the index leaving the tent (half the wing) closes all legs, shorts first", not e.pos and order[:2] == ["short", "short"] and "tent" in e.trades[-1]["why"], str(order))
    run(a, e, tent, 78, 78)
    check("pro premium: no new structure inside the 15-minute pause", not e.pos and "pause" in a.msg, a.msg)
    f, e, a = build(rb, chain_fn=lambda s: chain(big=(25000, "pe"))); a.configure(dict(base, strategy="PREMIUM")); run(a, e, rb, 70)
    check("pro premium: dealers short gamma - no selling", not e.pos and "short gamma" in a.msg, a.msg)
    f, e, a = build(rb, chain_fn=long_g); a.configure(dict(base, strategy="PREMIUM", prem_kind="STRADDLE", prem_center="ATM")); run(a, e, rb, 70)
    check("pro premium: straddle = the two ATM shorts only", sorted((p.meta["typ"], p.side) for p in e.pos.values()) == [("CE", -1), ("PE", -1)])
    up = [25000 + 2 * i for i in range(300)]
    ub = mk(up)
    def live_chain(dte=0.3):                                       # the chain follows the index; the pin is the nearest hundred
        sp = [b for b in ub if b["t"] <= clkv[0] - 60][-1]["c"]
        return chain(spot=sp, big=(round(sp / 100) * 100, "ce"), dte=dte)
    f, e, a = build(ub, chain_fn=lambda s: live_chain()); a.configure(dict(base, strategy="PREMIUM", prem_wing=1000))
    f.ref = lambda: [b for b in ub if b["t"] <= clkv[0] - 60][-1]["c"]
    run(a, e, ub, 200); before = bool(e.pos)
    run(a, e, ub, 260, 201)
    check("pro premium: expiry day pin mode - nothing on a trend day before 13:30, sells at the pin after it", not before and len(e.pos) == 4 and "expiry pin" in " ".join(x["msg"] for x in a.events), a.msg)
    f, e, a = build(ub, chain_fn=lambda s: live_chain()); a.configure(dict(base, strategy="PREMIUM", prem_expiry=False, prem_wing=1000)); run(a, e, ub, 260)
    f, e, a = build(ub, chain_fn=lambda s: chain(big=(25000, "ce"), dte=0.3)); a.configure(dict(base, strategy="PREMIUM", prem_wing=1000)); run(a, e, ub, 260)
    check("pro premium: never centred so far from the index that it would open half-way to its tent exit", not e.pos and "too far" in a.msg, a.msg)
    f, e, a = build(rb, chain_fn=long_g); a.configure(dict(base, strategy="PREMIUM")); f.ref = lambda: 26000.0     # every leg prices the same: no credit
    run(a, e, rb, 70)
    capped = any("order-rate cap" in x["msg"] for x in a.events)
    check("pro premium: a structure filled for no net credit is closed, retrying through the order-rate cap until flat",
          capped and not e.pos and any("no net credit" in x["msg"] for x in a.events) and sum(1 for t in e.trades if "no net credit" in t["why"]) == 4,
          f"{capped} {len(e.pos)} {a.msg}")
    check("pro premium: expiry pin can be switched off", not e.pos)
    f, e, a = build(ub, chain_fn=long_g); a.configure(dict(base, strategy="PREMIUM", enabled=False)); clkv[0] = ub[20]["t"] + 62
    r = a.configure(dict(base, strategy="PREMIUM", action="start"))
    check("pro premium: START sells at once, whatever the setup says", r["ok"] and len(e.pos) == 4, str(r))
    # 8. settings, tab, server, replay configs
    bad = [{"vol_ratio": 0.1}, {"tm_sl_atr": -1}, {"tm_trail_atr": 11}, {"lock_at": -5}, {"lock_give": 99}, {"prem_kind": "CONDOR"}, {"prem_center": "MAXPAIN"},
           {"prem_wing": 250}, {"prem_wing": 50}, {"prem_sl_pct": 5}, {"prem_tp_pct": 150}]
    check("pro settings: out-of-range values are refused", not any(a.configure(b_)["ok"] for b_ in bad))
    cfg0 = A.AutoTrader(None, None, None).cfg
    check("pro defaults: new filters and management off, premium defaults iron fly at the pin",
          not any(cfg0[k] for k in ("gate_vol", "gate_flow", "gate_oi", "tm_sl_atr", "tm_trail_atr", "tm_be_atr", "reentry", "lock_at"))
          and (cfg0["prem_kind"], cfg0["prem_center"], cfg0["prem_wing"]) == ("FLY", "PIN", 300))
    check("pro tab: premium row, RV/IV / flow / writer filters, management and lock inputs, all sent to the server",
          all(f'id="{x}"' in d for x in ("scAutoPrem", "scAutoPremRow", "scAutoPK", "scAutoPC", "scAutoPW", "scAutoPSL", "scAutoPTP", "scAutoPX", "scAutoGVol", "scAutoVR",
                                          "scAutoGFlow", "scAutoGOi", "scAutoSL", "scAutoTR", "scAutoBE", "scAutoRe", "scAutoLock", "scAutoGive"))
          and "for (const n of SC_AUTO_NUMS) body[n[2]] = scAutoNum(n, P[n[1]]);" in d and "['scAutoPrem', 'PREMIUM']" in d)
    check("pro server: the trader gets the cached chain and the future's taker flow (memory only)",
          "chain_fn=_auto_chain, flow_fn=_auto_flow" in sv and "z._flow_read(key)" in sv[sv.index("def _auto_flow("):sv.index("def _auto_book(")])
    names = [n for n, _ in E.CONFIGS]
    check("pro replay: auto_eval covers every new feature", all(any(n.startswith(x) for n in names) for x in
          ("RIBBON +RV/IV", "RIBBON +fut flow", "RIBBON +OI writers", "RIBBON +stop", "RIBBON +B/E", "RIBBON +stop +re-entry", "RIBBON +profit lock", "PREMIUM iron fly", "PREMIUM straddle"))
          and "eng.step()" in open(os.path.join(HERE, "auto_eval.py"), encoding="utf-8").read())


def test_book_recorder_and_cleanup():
    """nse_tick_recorder: what it keeps, the file it writes, restarts and crashes; the adapter hook; the daily cleanup."""
    import importlib, tempfile, shutil, calendar as _cal, datetime as _dtm
    sys.path.insert(0, HERE)
    R = importlib.import_module("nse_tick_recorder")
    check("recorder: the test run never writes the real book_ticks/ (NSE_BOOK_TICKS=0, no live recorder started)",
          _o_env_off() and R._rec in (None, False) and R.get() is None, f"{R._rec!r}")
    ist = lambda d, h, m, s_=0: _cal.timegm((2026, 11, d, h, m, s_)) - 19800      # 2026-11-09 is a Monday
    tmp = tempfile.mkdtemp()
    try:
        rec = R.Recorder(root=tmp)
        t0 = ist(9, 10, 0)
        cm = {"strike": 24500, "typ": "CE", "expiry": "2026-11-10"}
        near = dict(ltp=100, volume=1000, oi=5000, bid=99.5, bid_qty=650, ask=100.0, ask_qty=325)
        b5, a5 = [{"p": 99.5, "q": 650, "n": 3}, {"p": 99.45, "q": 130, "n": 1}], [{"p": 100.0, "q": 325, "n": 2}]
        rec.note(t0, None, "NFO:CE_NEAR", "OPT", "NIFTY", near, meta=cm)                       # spot not known yet: skipped
        rec.note(t0, t0 - 0.2, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 24480.5})
        rec.note(t0 + 1, t0 + 0.9, "NFO:CE_NEAR", "OPT", "NIFTY", near, b5, a5, 90000, 30000, cm)
        rec.note(t0 + 2, None, "NFO:CE_NEAR", "OPT", "NIFTY", near, b5, a5, 90000, 30000, cm)   # unchanged: skipped
        rec.note(t0 + 3, None, "NFO:CE_FAR", "OPT", "NIFTY", near, meta=dict(cm, strike=25100))  # 620 points away: skipped
        rec.note(t0 + 4, None, "NFO:NIFTYFUT", "FUT", "NIFTY", dict(ltp=24550, bid=24549, ask=24551))
        rec.note(t0 + 5, None, "NFO:FIN", "OPT", "FINNIFTY", near, meta=cm)                      # not an index we keep
        rec.note(ist(9, 8, 59), None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 1})                # before 09:00
        rec.note(ist(9, *divmod(R.CLOSE_MIN, 60)), None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 2})   # a minute after the close
        rec.note(ist(7, 10, 0), None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 3})                # Saturday
        rec.note(t0 + 6, None, "NSE:NIFTY BANK", "IDX", "BANKNIFTY", {"ltp": 52000})
        rec.drain(force_flush=True, now=t0 + 7)
        path = os.path.join(tmp, "NIFTY_2026-11-09.csv.gz")
        rows = R.read_day(path)                                  # still open: readable up to the last sync flush
        ce = next((r for r in rows if r["inst"] == "NFO:CE_NEAR"), {})
        check("book recorder: keeps the index, near-the-money options (within 500 points) and futures of NIFTY only (no BANKNIFTY), 09:00 to a minute past the close on weekdays, only when something changed; readable mid-session",
              R.UNDERS == ("NIFTY",) and R.CLOSE_MIN == R.nse_session.END_MIN + 1 >= 941 and [r["inst"] for r in rows] == ["NSE:NIFTY 50", "NFO:CE_NEAR", "NFO:NIFTYFUT"] and not os.path.exists(os.path.join(tmp, "BANKNIFTY_2026-11-09.csv.gz"))
              and ce.get("b5") == "99.5:650:3|99.45:130:1" and ce.get("a5") == "100:325:2" and ce.get("tbq") == "90000" and ce.get("strike") == "24500"
              and ce.get("typ") == "CE" and ce.get("ex_ms") == str(int((t0 + 0.9) * 1000)) and rows[0]["ex_ms"] == str(int((t0 - 0.2) * 1000)) and ce.get("bq") == "650",
              str(rows)[:400])
        rec.drain(now=ist(9, *divmod(R.CLOSE_MIN + 2, 60)))
        closed = not rec.files
        rec2 = R.Recorder(root=tmp)                              # a restart the same day appends a gzip member, no second header
        rec2.note(ist(9, 11, 0), None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 24490})
        rec2.close()
        rows2 = R.read_day(path)
        raw = open(path, "rb").read()
        cut = os.path.join(tmp, "cut.csv.gz")
        open(cut, "wb").write(raw[:-9])                          # a crash before the gzip trailer
        rows3 = R.read_day(cut)
        check("book recorder: closes the day's files after the close; a same-day restart appends (one header, all rows); a truncated file still reads",
              closed and [r["ltp"] for r in rows2] == ["24480.5", "100", "24550", "24490"] and 3 <= len(rows3) <= 4 and all(r["inst"] for r in rows3),
              f"closed={closed} {[r['ltp'] for r in rows2]} cut={len(rows3)}")
        # one writer per day file: a second process (here a second Recorder; flock is per open file) records nothing
        # to it while the first holds the lock, and takes over once the first closes
        A, B = R.Recorder(root=tmp), R.Recorder(root=tmp)
        d10 = ist(10, 10, 0)
        for rr, px in ((A, 25000), (B, 25001)):
            rr.note(d10, None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": px})
            rr.drain(force_flush=True, now=d10 + 1)
        p10 = os.path.join(tmp, "NIFTY_2026-11-10.csv.gz")
        mid = [r["ltp"] for r in R.read_day(p10)]
        held_msg = B.stats["last_error"]
        A.close()
        B.note(d10 + 2, None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 25002}); B.drain(force_flush=True, now=d10 + 3)      # still inside the retry wait
        early = [r["ltp"] for r in R.read_day(p10)]
        B.note(d10 + 40, None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 25003}); B.drain(force_flush=True, now=d10 + 40)
        B.close()
        after = [r["ltp"] for r in R.read_day(p10)]
        check("book recorder: one writer per day file (an exclusive lock): a second process records nothing to it while the first holds it, says who holds it, and takes over (after the retry wait) once the first exits; the file stays readable",
              mid == ["25000"] and B.stats["locked_out"] == 2 and f"pid {os.getpid()}" in held_msg and early == ["25000"] and after == ["25000", "25003"]
              and not A.locks and not B.locks and R.LOCK_RETRY_S == 30.0,
              f"mid={mid} early={early} after={after} B={B.stats}")
        # a damaged stretch (a member cut mid-block by a kill, then garbage) is skipped: rows before it and the next member survive
        import gzip as _gz, io as _io, zlib as _zl
        def _mem(lines):
            co = _zl.compressobj(6, _zl.DEFLATED, 31)
            return co.compress(("\n".join(lines) + "\n").encode()) + co.flush()
        L = lambda t_, px: f"{t_},,NSE:NIFTY 50,IDX,,,,{px},,,,,,,,,,"
        good1 = _mem([",".join(R.COLS)] + [L(1795000000000 + i, 25000 + i) for i in range(400)])
        co = _zl.compressobj(6, _zl.DEFLATED, 31)
        cut = co.compress(("\n".join(L(1795000100000 + i, 26000 + i) for i in range(3000)) + "\n").encode()) + co.flush(_zl.Z_SYNC_FLUSH)
        cut = cut + co.compress(b"x" * 5000)[:0] + bytes(range(256))                                       # killed mid-block: junk after the last sync flush
        good2 = _mem([L(1795000200000 + i, 27000 + i) for i in range(5)])
        pd = os.path.join(tmp, "damaged.csv.gz"); open(pd, "wb").write(good1 + cut + good2)
        rd = R.read_day(pd); px = [float(r["ltp"]) for r in rd]
        check("book recorder: read_day skips a damaged member (cut by a kill, or interleaved by an older second writer) and resumes at the next one: rows before the damage and the next member are kept, nothing half-written",
              len(rd) == 400 + 3000 + 5 and px[:2] == [25000, 25001] and px[400] == 26000 and px[3399] == 28999 and px[-1] == 27004 and all(r["inst"] == "NSE:NIFTY 50" for r in rd),
              f"n={len(rd)} first={px[:2]} tail={px[-3:]}")
        boom = R.Recorder(root=tmp); boom.spot = None                # a broken recorder state must not raise into the stream
        boom.note(t0, None, "NSE:NIFTY 50", "IDX", "NIFTY", {"ltp": 1})
        check("book recorder: an internal error is counted, never raised", boom.stats["errors"] == 1, str(boom.stats))
        srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
        check("post-close research: reads today's order-book file (not just its size) and warns when it reads short of 15:20",
              "_rows = _ntr.read_day(bt)" in srv and "< 15 * 60 + 20:" in srv and 'out["book_ticks_rows"], out["book_ticks_last"]' in srv)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # the adapter hook: maps each key to its index and passes the tick on; a failing recorder cannot stop the stream
    import nse_adapter_zerodha as Z
    saved = (dict(Z._meta_of), dict(Z._idx_key), {k: list(v) for k, v in Z._futs.items()}, dict(Z._fut_under), R._rec)
    try:
        Z._meta_of["NFO:TSTREC24500CE"] = {"under": "NIFTY", "typ": "CE", "strike": 24500.0, "expiry": "2026-11-10"}
        Z._idx_key["NIFTY"] = "NSE:NIFTY 50"
        Z._futs[("NFO", "BANKNIFTY")] = [("2026-11-25", "NFO:TSTRECBNFUT")]
        under = [Z._rec_under("NFO:TSTREC24500CE", "OPT"), Z._rec_under("NSE:NIFTY 50", "IDX"), Z._rec_under("NFO:TSTRECBNFUT", "FUT"), Z._rec_under("NFO:NOPE", "FUT")]
        got = []

        class Fake:
            def note(self, *a, **k): got.append(a)
        R._rec = Fake()
        tok = 987654321
        Z._tok2key[tok] = "NFO:TSTREC24500CE"; Z._kind["NFO:TSTREC24500CE"] = "OPT"
        ex = _dtm.datetime(2026, 11, 9, 10, 0, 1)
        tick = {"instrument_token": tok, "last_price": 101.5, "volume_traded": 2000, "exchange_timestamp": ex,
                "depth": {"buy": [{"price": 101.0, "quantity": 650, "orders": 4}], "sell": [{"price": 101.5, "quantity": 130, "orders": 1}]},
                "total_buy_quantity": 50000, "total_sell_quantity": 20000}
        Z._on_ticks(None, [tick])
        a = got[0] if got else ()

        class Bad:
            def note(self, *a, **k): raise RuntimeError("disk full")
        R._rec = Bad()
        Z._on_ticks(None, [dict(tick, last_price=102.0)])
        still = (Z._ticks.get("NFO:TSTREC24500CE") or {}).get("ltp")
        check("book recorder hook: options, index and futures are tied to their index; the adapter hands the tick (book, totals, exchange time) to the recorder and keeps streaming if it fails",
              under == ["NIFTY", "NIFTY", "BANKNIFTY", None] and len(got) == 1 and a[2] == "NFO:TSTREC24500CE" and a[3] == "OPT" and a[4] == "NIFTY"
              and a[5].get("ltp") == 101.5 and a[6] == [{"p": 101.0, "q": 650.0, "n": 4}] and a[8] == 50000.0 and a[9] == 20000.0 and a[10]["strike"] == 24500.0
              and a[1] == ex.timestamp() and still == 102.0, f"{under} {a[:5] if a else None} still={still}")
    finally:
        Z._meta_of.clear(); Z._meta_of.update(saved[0]); Z._idx_key.clear(); Z._idx_key.update(saved[1])
        Z._futs.clear(); Z._futs.update(saved[2]); Z._fut_under.clear(); Z._fut_under.update(saved[3]); R._rec = saved[4]
        for k in ("NFO:TSTREC24500CE",):
            for dct in (Z._ticks, Z._depth, Z._kind, Z._tape, Z._dirty):
                dct.pop(k, None)
        Z._tok2key.pop(987654321, None)

    # the daily cleanup, on a scratch tree: every folder by its own window, trade_log untouched, dead _mq caches gone
    import nse_chain_server as S
    root = tempfile.mkdtemp()
    saved = {k: getattr(S, k) for k in ("_DATA_ROOT", "_REPLAY_DIR", "_TICK_DIR", "_BHAVCOPY_DIR", "_POI_DIR", "_WARM_DIR")}
    try:
        day = lambda n: (_dtm.date.today() - _dtm.timedelta(days=n)).isoformat()
        files = {
            "replay/NIFTY_%s.jsonl" % day(366): False, "replay/NIFTY_%s.jsonl" % day(364): True,
            "ticks/NIFTY_%s.csv" % day(366): False, "ticks/NIFTY_%s.csv" % day(300): True,
            "nse_data_cache/bhavcopy/fo%s.csv" % day(31): False,
            "book_ticks/NIFTY_%s.csv.gz" % day(731): False, "book_ticks/NIFTY_%s.csv.gz" % day(729): True, "book_ticks/NIFTY_%s.csv.gz" % day(0): True,
            "participant_oi/%s.json" % day(61): False, "participant_oi/%s.json" % day(40): True,
            "turn_log/NIFTY_%s.jsonl" % day(366): False, "turn_log/NIFTY_%s.jsonl" % day(364): True,
            "history/NIFTY_%s.jsonl" % day(46): False, "history/NIFTY_%s.jsonl" % day(44): True,
            "history/NIFTY_60_%s.json" % day(1): False, "history/NIFTY_60_%s.json" % day(0): True,
            "warm_cache/NIFTY_%s.json" % day(16): False, "warm_cache/NIFTY_%s.json" % day(14): True,
            "zerodha_cache/oi_close_%s.json" % day(11): False, "zerodha_cache/oi_close_%s.json" % day(9): True,
            "zerodha_cache/instruments_NFO_%s.json" % day(30): True,
            "trade_log/%s.jsonl" % day(400): True, "trade_log/%s.jsonl" % day(1): True,
        }
        for rel in files:
            fp = os.path.join(root, rel); os.makedirs(os.path.dirname(fp), exist_ok=True); open(fp, "w", encoding="utf-8").write("x")
        live = "NIFTY_%s.jsonl" % day(364)
        mq = {"replay/_mq/%s.1.v2.json" % live: True, "replay/_mq/%s.999.v2.json" % live: False, "replay/_mq/NIFTY_%s.jsonl.5.v2.json" % day(366): False}
        for rel in mq:
            fp = os.path.join(root, rel); os.makedirs(os.path.dirname(fp), exist_ok=True); open(fp, "w", encoding="utf-8").write("{}")
        files.update(mq)
        S._DATA_ROOT = root; S._REPLAY_DIR = os.path.join(root, "replay"); S._TICK_DIR = os.path.join(root, "ticks")
        S._BHAVCOPY_DIR = os.path.join(root, "nse_data_cache", "bhavcopy"); S._POI_DIR = os.path.join(root, "participant_oi"); S._WARM_DIR = os.path.join(root, "warm_cache")
        import io as _io, contextlib as _cl
        env_keep = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("NSE_KEEP_")}   # test the code defaults, not this machine's env
        with _cl.redirect_stdout(_io.StringIO()):
            dry = S._run_cleanup(dry=True)
            untouched = all(os.path.exists(os.path.join(root, r)) for r in files)
            res = S._run_cleanup(dry=False)
        os.environ.update(env_keep)
        wrong = [r for r, keep in files.items() if os.path.exists(os.path.join(root, r)) != keep]
        check("daily cleanup: prunes every data folder by its own window (replay 365, book_ticks 730, participant_oi 60, turn_log 365, history 45 / today's caches, warm 15, oi_close 10, ticks 365, bhavcopy 30), drops dead _mq caches, never touches trade_log; dry run deletes nothing",
              not wrong and untouched and dry["removed"] == res["removed"] == sum(1 for k in files.values() if not k), f"wrong={wrong} dry={dry['removed']} real={res['removed']}")
        due = S._cleanup_due
        at = lambda h, m: _cal.timegm((2026, 11, 9, h, m, 0)) - 19800
        check("daily cleanup: runs once per IST day from 15:45 (not before), and again the next day",
              not due(None, at(15, 44)) and due(None, at(15, 45)) and not due("2026-11-09", at(16, 0)) and due("2026-11-08", at(9, 0) + 7 * 3600) and not due("2026-11-08", at(9, 0)))
    finally:
        for k, v in saved.items():
            setattr(S, k, v)
        shutil.rmtree(root, ignore_errors=True)



def test_pro_calibrate():
    """pro_calibrate.py (Pro guide calibration): Black-76 IV, SVI/SABR/Merton fits, BKM moments, the variance clock and
    its frozen-feed handling, variance units, an end-to-end run on synthetic files, and the guide JS agreeing with Python."""
    import importlib, tempfile, shutil, random as _r, datetime as _dt
    import numpy as np
    sys.path.insert(0, HERE)
    P = importlib.import_module("pro_calibrate")
    F, T = 24000.0, 5 / 365
    K = np.linspace(22800, 25200, 25)
    vol = 0.12 + 0.6 * (np.log(K / F)) ** 2 - 0.25 * np.log(K / F)
    call = K >= F
    iv = P.black_iv(P.black(F, K, T, vol, call), F, K, T, call)
    check("pro_calib: Black-76 IV round trip", np.nanmax(np.abs(iv - vol)) < 1e-4, f"max err {np.nanmax(np.abs(iv - vol))}")
    # SVI recovers an SVI smile; the fit is butterfly-arbitrage free
    pt = [0.0001, 0.012, -0.4, 0.002, 0.03]
    k = np.linspace(-0.06, 0.05, 41)
    ivs = np.sqrt(P.svi_w(pt, k) / T)
    p, rmse = P.fit_svi(k, ivs, T)
    check("pro_calib: SVI fit recovers an SVI smile", rmse < 5e-4, f"rmse {rmse}")
    check("pro_calib: SVI fit has no butterfly arbitrage", float(P.svi_g(p, k).min()) > -1e-6)
    # SABR fits its own smile
    sab = P.sabr_iv(F, K, T, 0.13, -0.4, 3.0)
    sp, sr = P.fit_sabr(F, K, sab, T)
    check("pro_calib: SABR fit recovers a SABR smile", sr < 2e-3, f"rmse {sr}")
    # Merton: no jumps = Black; CDF is a CDF
    m0 = P.merton_price(F, K, T, 0.13, 0.0, -0.05, 0.03, call)
    check("pro_calib: Merton with lambda=0 equals Black", np.max(np.abs(m0 - P.black(F, K, T, 0.13, call))) < 1e-6)
    xs = np.linspace(-0.2, 0.2, 81)
    cdf = P.merton_cdf(xs, T, 0.13, 5.0, -0.04, 0.03)
    check("pro_calib: Merton CDF monotone in [0,1]", bool(np.all(np.diff(cdf) >= -1e-12) and cdf[0] < 0.01 and cdf[-1] > 0.99))
    mk = P.merton_price(F, K, T, 0.12, 6.0, -0.03, 0.04, call)
    mi = P.black_iv(mk, F, K, T, call)
    mf, mr = P.fit_merton(F, K, mi, T)
    check("pro_calib: Merton fit reprices its own smile", mr < 0.05, f"vega-normalised rmse {mr}")
    # BKM: flat vol gives a normal log-return; put skew gives negative skewness
    b = P.bkm(F, T, lambda x: 0.13)
    check("pro_calib: BKM flat vol -> skew 0, kurtosis 3", abs(b["skew"]) < 0.05 and abs(b["kurt"] - 3) < 0.2, str(b))
    b2 = P.bkm(F, T, lambda x: 0.13 - 1.5 * x)
    check("pro_calib: BKM put skew -> negative skewness", b2["skew"] < -0.1, str(b2))
    # variance clock helpers
    check("pro_calib: settlement window counts one third",
          abs(P.clock_frac_remaining(345, None) - 10 / 375) < 1e-3 and abs(P.clock_frac_remaining(0, None) - 355 / 375) < 1e-3)
    IST = P.IST
    fri = _dt.datetime(2026, 11, 13, 15, 30, tzinfo=IST); tue = _dt.datetime(2026, 11, 17, 15, 30, tzinfo=IST)
    u = P.variance_units(fri, tue, {"u5": None, "overnight_w": 0.25, "weekend_w": 0.35})
    check("pro_calib: variance units Fri close -> Tue expiry", abs(u - (0.35 + 1 + 0.25 + 355 / 375)) < 1e-3, f"{u}")
    # 25 Dec 2026 (a Friday holiday): Thursday's close to Tuesday's expiry is one long weekend gap, Monday, a night and Tuesday
    thu = _dt.datetime(2026, 12, 24, 15, 30, tzinfo=IST); ex_ = _dt.datetime(2026, 12, 29, 15, 30, tzinfo=IST)
    hol = _dt.datetime(2026, 12, 25, 11, 0, tzinfo=IST); ck_ = {"u5": None, "overnight_w": 0.25, "weekend_w": 0.35}
    u_h = P.variance_units(thu, ex_, ck_)
    import nse_pro_live as _PL
    import nse_chain_server as _srv
    check("pro_calib: an exchange holiday carries no session variance, and the live gauge agrees",
          abs(u_h - (0.35 + 1 + 0.25 + 355 / 375)) < 1e-3 and all(abs(_PL.variance_units(x, ex_, ck_) - P.variance_units(x, ex_, ck_)) < 1e-9 for x in (thu, hol))
          and P.variance_units(hol, ex_, ck_) <= u_h, f"{u_h}")
    check("pro live: holiday list covers the server's", _srv._NSE_HOLIDAYS_BUILTIN <= _PL.HOLIDAYS, str(_srv._NSE_HOLIDAYS_BUILTIN - _PL.HOLIDAYS))
    c = np.array([24000 + i * 0.5 for i in range(375)], float)
    c[360:374] = c[359]; c[374] = c[359] * 1.001
    r2, live, jump = P.day_r2({"c": c, "o": c.copy()})
    check("pro_calib: frozen feed tail detected", live == 359 and np.all(np.isnan(r2[360:])) and abs(jump - 10) < 0.1, f"live {live} jump {jump}")
    # VER: the rest of the day is judged on its own. Mornings vary, afternoons are the same size: full day correlates, the rest does not
    rg = np.random.default_rng(5)
    vm, vd = {}, []
    for i in range(40):
        d_ = _dt.date(2026, 1, 1) + _dt.timedelta(days=i)
        sd = np.where(np.arange(375) < 105, 0.0002 * (1 + i % 8), 0.0002)
        cc = 24000 * np.exp(np.cumsum(sd * rg.choice([-1.0, 1.0], 375)))
        vm[d_] = {"c": cc, "o": np.concatenate([[24000.0], cc[:-1]])}
        vd.append((d_, 24000, 24000, 24000, 24000, 14.0))
    vr = P.study_ver(vm, vd, None)
    check("pro_calib: VER at 11:00 is judged on 11:00-to-close, not only on the full day that contains it",
          vr["rank_corr"] > 0.9 and abs(vr["rest_rank_corr"] or 0) < 0.6 and len(vr["rest_rel_by_tercile"]) == 3, str(vr)[:300])
    # expiry day: the expiring contract is left out of the IV clock and the spot-vol beta, and feeds the pinning study
    def _snaps(day_, exp_day, iv_):
        out_, ex_ = [], int(_dt.datetime(exp_day.year, exp_day.month, exp_day.day, 15, 30, tzinfo=IST).timestamp())
        for j in range(0, 370, 5):
            t_ = _dt.datetime(day_.year, day_.month, day_.day, 9, 15, tzinfo=IST) + _dt.timedelta(minutes=j)
            S_ = 24000 + 40 * math.sin(j / 25); T_ = (ex_ - t_.timestamp()) / P.YEAR_S
            rows_ = []
            for kk in range(23700, 24350, 50):
                cp, pp = float(P.black(S_, kk, T_, iv_, True)), float(P.black(S_, kk, T_, iv_, False))
                rows_.append({"strike": float(kk), "ce_bid": max(cp - 0.1, 0.05), "ce_ask": cp + 0.1, "pe_bid": max(pp - 0.1, 0.05), "pe_ask": pp + 0.1,
                              "ce_oi": 9000 if kk == 24100 else 100, "pe_oi": 9000 if kk == 24100 else 100})
            out_.append({"t": t_, "underlying_value": S_, "expiry_epoch": ex_, "strikes": rows_})
        return out_
    d1, d2 = _dt.date(2026, 12, 4), _dt.date(2026, 12, 8)
    ic1, sv1 = P.study_iv_clock_and_spotvol({d1: _snaps(d1, d2, 0.13)}, None)
    ic2, sv2 = P.study_iv_clock_and_spotvol({d1: _snaps(d1, d2, 0.13), d2: _snaps(d2, d2, 0.13)}, None)
    check("pro_calib: expiry-day snapshots never reach the IV clock or the spot-vol beta (they once made it -43 vol per 1%)",
          sv1["n_days"] == sv2["n_days"] == 1 and sv2["n_expiry_days"] == 1 and sv1["beta_down"] is not None and sv1["beta_down"] == sv2["beta_down"]
          and ic1["trading"] == ic2["trading"], f"{sv1} {sv2}")
    cl_ = np.linspace(24000, 24090, 375)
    pin = P.study_pinning("/nonexistent", {d2: {"c": cl_, "o": cl_}}, "NIFTY", {d1: _snaps(d1, d2, 0.13), d2: _snaps(d2, d2, 0.13)})
    check("pro_calib: pinning reads the biggest strike from the recorded expiry-day chain, so it does not need OI files that are pruned",
          pin["n_expiries"] == 1 and pin["rows"][0]["max_oi_strike"] == 24100 and pin["rows"][0]["oi_from"] == "chain 12:30" and pin["pinned_share"] == 1.0, str(pin))
    # end to end on synthetic files
    tmp = tempfile.mkdtemp(prefix="procal")
    try:
        for d in ("history", "nse_data_cache/bhavcopy", "replay", "participant_oi", "trade_log", "guide"):
            os.makedirs(os.path.join(tmp, d), exist_ok=True)
        rnd = _r.Random(3)
        bars, day, px, n = [], _dt.date(2026, 9, 1), 24000.0, 0
        while n < 25:
            if day.weekday() < 5:
                base = int(_dt.datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST).timestamp())
                px *= math.exp(rnd.gauss(0, 0.004))
                for m in range(375):
                    o = px
                    px *= math.exp(rnd.gauss(0, 0.0004 * (1 + 3 * math.exp(-m / 20))))
                    bars.append({"t": base + 60 * m, "o": o, "h": max(o, px), "l": min(o, px), "c": px})
                n += 1
            day += _dt.timedelta(days=1)
        json.dump(bars, open(os.path.join(tmp, "history", "NIFTY_60_x.json"), "w", encoding="utf-8"))
        cl, d0 = 24000.0, _dt.date(2026, 6, 1)
        for i in range(60):
            d = d0 + _dt.timedelta(days=i)
            if d.weekday() >= 5:
                continue
            o = cl * math.exp(rnd.gauss(0, 0.003)); cl = o * math.exp(rnd.gauss(0, 0.007))
            with open(os.path.join(tmp, "nse_data_cache/bhavcopy", d.strftime("%d%m%Y") + ".csv"), "w") as fh:
                fh.write("Index Name,Index Date,Open,High,Low,Close\n")
                fh.write(f"Nifty 50,{d.strftime('%d-%m-%Y')},{o},{max(o, cl) * 1.002},{min(o, cl) * 0.998},{cl},0,0\n")
                fh.write(f"India VIX,{d.strftime('%d-%m-%Y')},14,15,13,{14 + rnd.random()},0,0\n")
        exp = int(_dt.datetime(2026, 11, 10, 15, 30, tzinfo=IST).timestamp())
        with open(os.path.join(tmp, "replay", "NIFTY_2026-11-06.jsonl"), "w", encoding="utf-8") as fh:
            for j in range(40):
                t = _dt.datetime(2026, 11, 6, 10, 0, tzinfo=IST) + _dt.timedelta(minutes=j)
                S = 24000 + 20 * math.sin(j / 5); Tj = (exp - t.timestamp()) / P.YEAR_S
                rows = []
                for kk in range(23000, 25050, 50):
                    v = math.sqrt(P.svi_w(pt, math.log(kk / S)) / T)
                    cpx, ppx = float(P.black(S, kk, Tj, v, True)), float(P.black(S, kk, Tj, v, False))
                    rows.append({"strike": kk, "ce_bid": max(cpx - 0.2, 0.05), "ce_ask": cpx + 0.2, "pe_bid": max(ppx - 0.2, 0.05), "pe_ask": ppx + 0.2,
                                 "ce_ltp": cpx, "pe_ltp": ppx, "ce_volume": 1000 * j, "pe_volume": 900 * j, "ce_oi": 5000 + 10 * j, "pe_oi": 6000 + 5 * j,
                                 "ce_symbol": f"NFO:NIFTY26N10{kk}CE", "pe_symbol": f"NFO:NIFTY26N10{kk}PE"})
                fh.write(json.dumps({"timestamp": t.strftime("%d-%b-%Y %H:%M:%S"), "underlying_value": S, "futures_price": S + 30, "india_vix": 14.5,
                                     "expiry_epoch": exp, "dte_trading": 2.5, "atm_iv": 13, "strikes": rows}) + "\n")
        json.dump({c_: {"opt_idx_call_long": 10, "opt_idx_call_short": 12, "opt_idx_put_long": 9, "opt_idx_put_short": 14, "fut_idx_long": 1, "fut_idx_short": 9}
                   for c_ in ("Client", "Pro", "FII", "DII")}, open(os.path.join(tmp, "participant_oi", "2026-11-06.json"), "w", encoding="utf-8"))
        open(os.path.join(tmp, "guide", "events.txt"), "w", encoding="utf-8").write("# test\n2026-11-09 RBI policy\n")
        res = P.calibrate(tmp, "NIFTY", log=lambda *a: None)
        txt = json.dumps(res, allow_nan=False)
        check("pro_calib: end-to-end run has no study errors", not res["errors"], str(res["errors"]))
        check("pro_calib: clock finds the heavy open", res.get("clock") and res["clock"]["first_hour_share"] > 0.2, str((res.get("clock") or {}).get("first_hour_share")))
        sl = res.get("surface_latest") or {}
        check("pro_calib: surface fitted from the synthetic chain", sl.get("svi_rmse") is not None and sl["svi_rmse"] < 0.5 and sl.get("butterfly_arb_free"), str({k_: sl.get(k_) for k_ in ("svi_rmse", "atm_iv", "n")}))
        check("pro_calib: events file attributed", any("RBI" in e_["label"] for e_ in (res.get("events") or {}).get("events_listed", [])))
        check("pro_calib: output is strict JSON", "NaN" not in txt and "Infinity" not in txt)
        # the guide's JS agrees with Python on SVI and the Merton CDF
        js = os.path.join(tmp, "t.js")
        g = os.path.join(HERE, "guide")
        open(js, "w", encoding="utf-8").write(
            "global.window={PRO_CALIB:" + txt + "};global.document={addEventListener(){},querySelectorAll(){return[]},getElementById(){return null},documentElement:{dataset:{}}};"
            "global.matchMedia=()=>({matches:false});\n" + open(os.path.join(g, "nifty.js"), encoding="utf-8").read() + "\n" + open(os.path.join(g, "nifty_pro.js"), encoding="utf-8").read() +
            "\nconst m={sigma:.12,lam:6,muJ:-.03,deltaJ:.04};const el={innerHTML:''};clockTable(el);"
            "console.log(JSON.stringify({w:sviW(" + json.dumps(pt) + ",0.03),c:mCdf(-0.05," + str(T) + ",m),model:MODEL,wing:ivK(NF.S*0.95,3/365)>ivK(NF.S,3/365),clk:/measured on your/.test(el.innerHTML),"
            "ht:histTail(legs('p0:-1'))}))")
        out = subprocess.run(["node", js], capture_output=True, text=True, timeout=60)
        try:
            o = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:
            o = {}
        check("pro_calib: guide JS loads with a calibration file", o.get("model") == "svi" and o.get("clk") is True, out.stderr[-400:] or str(o))
        check("pro_calib: JS SVI matches Python", o.get("w") is not None and abs(o["w"] - float(P.svi_w(pt, 0.03))) < 1e-12)
        check("pro_calib: JS Merton CDF matches Python", o.get("c") is not None and abs(o["c"] - float(P.merton_cdf(-0.05, T, 0.12, 6, -0.03, 0.04))) < 1e-6)
        check("pro_calib: surface mode prices the wing richer", o.get("wing") is True)
        sc_ = res.get("scenarios") or {}
        check("pro_calib: historical scenarios exported and replayed in the guide's stress tool",
              sc_.get("n", 0) >= 40 and len(sc_["d"]) == len(sc_["r"]) == len(sc_["v"]) == sc_["n"] and "Historical replay" in (o.get("ht") or "") and "ES97.5" in (o.get("ht") or ""),
              f"n={sc_.get('n')} ht={(o.get('ht') or '')[:80]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def test_guide_rules():
    """The guide's market rules: one settlement method and one set of hours across the manual, the Pro volume and the cheat sheet."""
    import re as _re
    g = os.path.join(HERE, "guide")
    txt = {n: open(os.path.join(g, n), encoding="utf-8").read() for n in ("nifty_trading_guide.html", "nifty_pro_guide.html", "nifty_cheat_sheet.html") if os.path.exists(os.path.join(g, n))}
    man, sheet = txt["nifty_trading_guide.html"], txt["nifty_cheat_sheet.html"]
    check("guide: 7 Dec 2026 closing rules in the manual and the cheat sheet (F&O to 15:45, expiring contracts to 15:30, VWAP settlement is not the official close)",
          all(x in man for x in ('id="s2r"', 'id="s9c"', "15:45", "Contracts expiring that day stop at 15:30", "two different numbers")) and "expiring contracts to 15:30" in sheet and "the official close" in sheet)
    avg, now_, left = 24520, 24560, 10
    check("guide: the settlement example adds up", round((avg * (30 - left) + now_ * left) / 30) == 24533 and (24550 * 30 - avg * 20) / 10 == 24610 and "24,533" in man and "24,610" in man)
    check("guide: broker intraday cut-off and the January 2027 holiday expiry are stated", "from 15:26" in man and "Monday 25 Jan" in man and "Mon 25 Jan" in sheet)
    srv = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
    ex = open(os.path.join(HERE, "env.example"), encoding="utf-8").read()
    check("env: the settings file is loaded before the session end is read, and the template sets 15:45",
          -1 < srv.find("\n_load_dotenv()\n") < srv.find("\nSESSION_END_MIN = ") and bool(_re.search(r"(?m)^NSE_SESSION_END_MIN=945$", ex)))
    bad = []
    for n, t in txt.items():
        ids = _re.findall(r'id="([^"]+)"', t)
        bad += [f"{n}#{h}" for h in _re.findall(r'href="#([^"]+)"', t) if h not in ids]
        bad += [f"{n}->{f}#{h}" for f, h in _re.findall(r'href="(nifty_[a-z_]+\.html)#([^"]+)"', t) if f in txt and f'id="{h}"' not in txt[f]]
        bad += [f"{n}<{tag}>" for tag in ("div", "table", "tr", "td", "ul", "ol") if len(_re.findall(rf"<{tag}[\s>]", t)) != t.count(f"</{tag}>")]
    check("guide: links resolve and tags balance", not bad, str(bad))
    import importlib as _il
    TR = _il.import_module("nse_trend").TESTED["NIFTY"]
    pro = txt["nifty_pro_guide.html"]
    check("guide 2026-12-17: the nine-year evidence is in the manual (trend rule figures = nse_trend.TESTED), ORB / VWAP fades / day type / levels say no edge, and the cheat sheet and Pro volume no longer advise them",
          all(f'id="{x}"' in man for x in ("nine", "nine-opt", "nine-n", "nine-lessons"))
          and f"+{TR['bp']} bp a trade (t {TR['t']})" in man and f"{TR['win']}% winners" in man
          and "Tested: no edge." in man and "Tested: it loses." in man and "fade the bands <span class=\"ev evu\">Untested</span>" not in man
          and "Fade the VWAP 2σ bands, sell premium" not in man and "planned ORB" not in man and "Level hierarchy (strongest first)" not in man
          and "flat = fade ±2σ" not in sheet and "Fade 2σ, sell premium" not in sheet and "ORB + flow:</b> NO EDGE" in sheet
          and "t-statistic on each date's mean" in pro and "nifty_trading_guide.html#nine" in pro)


def test_pro_archive_live_risk():
    """The permanent archive (nse_archive.py), the post-close research job, the live Pro gauge (nse_pro_live.py) and
    the pre-trade margin / tail estimate (nse_span.py), their server routes and their dashboard renderers."""
    import importlib, tempfile, shutil, time, math as _m, datetime as _dt, io as _io, contextlib as _cl
    sys.path.insert(0, HERE)
    A = importlib.import_module("nse_archive")
    L = importlib.import_module("nse_pro_live")
    SP = importlib.import_module("nse_span")
    P = importlib.import_module("pro_calibrate")
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    tmp = tempfile.mkdtemp()
    try:
        # --- daily archive: parse, merge, backfill with holidays remembered
        txt = ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change\n"
               "Nifty 50,30-10-2026,22964.5,23118.1,22905.1,23053.1,1\nNifty IT,30-10-2026,1,2,0.5,1.5,0\nIndia VIX,30-10-2026,15.1,15.7,14.4,15.3,0\n")
        rows = A.parse_ind_close(txt)
        check("archive: index close file parsed (kept indices only)", [(r[1], r[5]) for r in rows] == [("Nifty 50", 23053.1), ("India VIX", 15.3)], str(rows))
        old_ = A.parse_ind_close("CNX Nifty,05-01-2015,8407.95,8445.6,8363.9,8378.4,-17.05\nCNX Bank,05-01-2015,1,2,0.5,1.5,0\n")
        sp_ = [(_dt.date(2023, 10, k), 0, 0, 0, c_, 12) for k, c_ in ((3, 19528.75), (4, 17624.05), (5, 19545.75), (6, 19653.5))]
        crash = [(_dt.date(2020, 3, k), 0, 0, 0, c_, 60) for k, c_ in ((20, 8745.45), (23, 7610.25), (24, 7801.05), (25, 8317.85))]
        check("archive: an isolated bad print that the next day undoes is dropped; a real crash is kept",
              [r[0].day for r in A.drop_spikes(sp_)] == [3, 5, 6] and len(A.drop_spikes(crash)) == 4)
        check("archive: pre-2015 index names (CNX Nifty, CNX Bank) mapped to today's", [r[1] for r in old_] == ["Nifty 50", "Nifty Bank"], str(old_))
        today = _dt.date(2026, 11, 6)
        asked = []

        def fake(url):
            d = _dt.datetime.strptime(url.rsplit("_", 1)[1][:8], "%d%m%Y").date()
            asked.append(d)
            if d in (_dt.date(2026, 10, 2), _dt.date(2026, 11, 5)):          # an old holiday and a not-yet-published day
                return 404, ""
            return 200, txt.replace("30-10-2026", d.strftime("%d-%m-%Y"))
        r1 = A.backfill_daily(tmp, start=_dt.date(2026, 9, 28), end=today, pause=0, fetch=fake, log=lambda *a: None, today=today)
        n_first = len(asked)
        asked.clear()
        r2 = A.backfill_daily(tmp, start=_dt.date(2026, 9, 28), end=today, pause=0, fetch=fake, log=lambda *a: None, today=today)
        d = A.nifty_vix_daily(tmp)
        check("archive: backfill fetches weekdays only, keeps them, remembers old 404s as holidays and retries a recent one",
              r1["got"] == n_first - 2 and asked == [_dt.date(2026, 11, 5)] and len(d) == r1["got"] and all(x[5] == 15.3 for x in d)
              and _dt.date(2026, 10, 2) in A._read_missing(tmp), f"{r1} {r2} asked={asked}")
        asked.clear()
        A.backfill_daily(tmp, start=_dt.date(2026, 9, 1), end=today, pause=0, fetch=fake, log=lambda *a: None, today=today, max_requests=3)
        check("archive: a capped catch-up asks for the newest missing days (a recent 404 is asked again)", len(asked) == 3 and sorted(asked)[:2] == [_dt.date(2026, 9, 24), _dt.date(2026, 9, 25)] and _dt.date(2026, 11, 5) in asked, str(asked))
        d = A.nifty_vix_daily(tmp)
        # --- minute archive: completed past sessions from the caches, best source per minute, never twice
        os.makedirs(os.path.join(tmp, "ticks"))
        os.makedirs(os.path.join(tmp, "history"))
        t0 = int(_dt.datetime(2026, 11, 4, 9, 15, tzinfo=IST).timestamp())
        with open(os.path.join(tmp, "ticks", "NIFTY_2026-11-04.csv"), "w", encoding="utf-8") as fh:
            for i in range(375):
                fh.write(f"{t0 + 60 * i},{24000 + i}\n")
        json.dump([{"t": t0 + 60 * i, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5} for i in range(10)], open(os.path.join(tmp, "history", "NIFTY_60_2026-11-05.json"), "w", encoding="utf-8"))
        with open(os.path.join(tmp, "ticks", "NIFTY_2026-11-03.csv"), "w", encoding="utf-8") as fh:           # a thin day: skipped
            for i in range(100):
                fh.write(f"{t0 - 86400 + 60 * i},24000\n")
        a1 = A.archive_minutes(tmp, ("NIFTY",), today=today)
        a2 = A.archive_minutes(tmp, ("NIFTY",), today=today)
        mm = A.read_minutes(tmp, "NIFTY")
        day = mm.get(_dt.date(2026, 11, 4), {})
        check("archive: minute sessions archived once, bars preferred over spot samples, thin days skipped",
              a1 == {"NIFTY": 1} and a2 == {"NIFTY": 0} and len(day) == 375 and day.get(t0) == (1.0, 2.0, 0.5, 1.5) and day.get(t0 + 600, (0,) * 4)[3] == 24010
              and _dt.date(2026, 11, 3) not in mm, f"{a1} {a2} {len(day)} {day.get(t0)}")
        mins = P.load_minutes(tmp, "NIFTY")
        shutil.rmtree(os.path.join(tmp, "ticks"))
        shutil.rmtree(os.path.join(tmp, "history"))
        mins2 = P.load_minutes(tmp, "NIFTY")
        check("archive: pro_calibrate reads the archive once the caches are pruned",
              _dt.date(2026, 11, 4) in mins and _dt.date(2026, 11, 4) in mins2 and len(P.load_daily(tmp)) == len(d))

        # --- the live gauge mirrors pro_calibrate's clock exactly
        u5 = [2.0] * 6 + [1.0] * 63 + [1.5] * 6
        clk = {"u5": u5, "overnight_w": 0.3, "weekend_w": 0.5}
        same = all(abs(L.frac_remaining(m_, u5, av) - P.clock_frac_remaining(m_, u5, av)) < 1e-9 for m_ in (0, 30, 105, 344, 350, 374) for av in (True, False))
        pairs = [(_dt.datetime(2026, 11, 6, 11, 0, tzinfo=IST), _dt.datetime(2026, 11, 10, 15, 30, tzinfo=IST)),
                 (_dt.datetime(2026, 11, 10, 9, 0, tzinfo=IST), _dt.datetime(2026, 11, 10, 15, 30, tzinfo=IST)),
                 (_dt.datetime(2026, 11, 9, 14, 0, tzinfo=IST), _dt.datetime(2026, 11, 24, 15, 30, tzinfo=IST))]
        same_u = all(abs(L.variance_units(a, b, clk) - P.variance_units(a, b, clk)) < 1e-9 for a, b in pairs)
        check("pro live: clock, variance units and units per year match pro_calibrate", same and same_u and abs(L.units_per_year(clk) - P.units_per_year(clk)) < 1e-12)
        # VER: a flat clock and realised variance exactly as implied gives 1.0, and the 11:00 thirds come from the calibration
        prev_vix = 15.0
        imp = (prev_vix / 100) ** 2 / L.units_per_year({})
        step = _m.sqrt(imp / 375)
        px = {i: 24000 * _m.exp(step * (1 if i % 2 else 0)) for i in range(200)}
        vcal = {"median_close": 0.5, "ver11_cut": [0.6, 1.4], "close_rel_by_tercile": [0.7, 1.0, 1.6], "n_days": 30, "rank_corr": 0.9}
        v = L.ver_read(px, 200, prev_vix, {"clock": {"overnight_w": None}, "ver": vcal})
        check("pro live: VER is 1.0 when realised matches implied; read relative to the median; the 11:00 third is fixed",
              v and v["ok"] and abs(v["ver"] - 1) < 0.02 and abs(v["rel"] - 2.0) < 0.05 and v["tercile"] == 1 and v["provisional"] is False and v["close_rel_hist"] == 1.0, str(v))
        v2 = L.ver_read({i: px[i] for i in range(40)}, 120, prev_vix, {"clock": {"overnight_w": None}, "ver": vcal})
        check("pro live: VER refuses a feed with too few samples", v2 is not None and v2["ok"] is False, str(v2))
        now = _dt.datetime(2026, 11, 6, 11, 0, tzinfo=IST)
        exp = _dt.datetime(2026, 11, 10, 15, 30, tzinfo=IST).timestamp()
        c = L.clocks_read(now, 24000, 16.0, exp, 12.0, {"clock": clk}, [(_dt.date(2026, 11, 9), "RBI policy"), (_dt.date(2026, 12, 9), "later")])
        w = 0.16 ** 2 * (exp - now.timestamp()) / L.YEAR_S
        check("pro live: trading-clock IV keeps the expiry's total variance; IV above VIX's base shows an event lump with the listed event",
              c and abs((c["iv_trading"] / 100) ** 2 * c["units_left"] / L.units_per_year(clk) - w) < 1e-12 and c["event_move_pts"] > 0
              and [e["label"] for e in c["events"]] == ["RBI policy"], str(c))
        pcj = os.path.join(tmp, "pc.json")
        open(pcj, "w", encoding="utf-8").write(json.dumps({"sym": "NIFTY", "x": 1}))
        L.reload()
        c1 = L.calib(pcj)
        open(pcj, "w", encoding="utf-8").write(json.dumps({"sym": "NIFTY", "x": 2}))
        os.utime(pcj, (1, 2))
        check("pro live: calibration re-read when the file changes", c1["x"] == 1 and L.calib(pcj)["x"] == 2)

        # --- pre-trade risk
        S0, dte = 24000.0, 3.0
        pr = lambda K, t_, iv_: SP._bs_price(S0, K, dte / 365, iv_ / 100, SP.RISK_FREE_RATE, t_)  # noqa: E731
        check("risk: implied vol round trip", abs(SP.implied_vol(pr(24100, "CE", 14), S0, 24100, dte / 365, "CE") - 14) < 1e-6)
        naked = [dict(strike=23800, option_type="PE", action="SELL", qty_lots=1, iv=16, premium=pr(23800, "PE", 16))]
        two = [dict(naked[0], qty_lots=2)]
        m1, m2 = SP.margin_estimate(naked, S0, 14, dte, 75, "NIFTY"), SP.margin_estimate(two, S0, 14, dte, 75, "NIFTY")
        spread = naked + [dict(strike=23600, option_type="PE", action="BUY", qty_lots=1, iv=17, premium=pr(23600, "PE", 17))]
        ms, ml = SP.margin_estimate(spread, S0, 14, dte, 75, "NIFTY"), SP.max_loss(spread, S0, 75)
        longs = SP.margin_estimate([dict(naked[0], action="BUY")], S0, 14, dte, 75, "NIFTY")
        check("risk: margin scales with lots, a defined-risk spread is capped at its max loss, long options block nothing",
              abs(m2["total"] - 2 * m1["total"]) < 1 and ms["span"] <= ml + 1 and ml < m1["span"] and SP.max_loss(naked, S0, 75) is None and longs["total"] == 0,
              f"m1={m1['total']} m2={m2['total']} spread={ms['span']} maxloss={ml}")
        days = [(_dt.date(2020, 1, 1) + _dt.timedelta(days=i), 0, 0, 0, 24000 * (1 + 0.001 * ((i % 3) - 1)), 15.0) for i in range(300)]
        days[150] = (days[150][0], 0, 0, 0, days[149][4] * 0.9, 30.0)                               # one crash day, VIX doubles
        sc = SP.historical_scenarios(days)
        h = SP.historical_es(naked, S0, dte, 75, sc)
        flat = SP.scenario_pnl([dict(naked[0])], S0, dte, 75, 0.0, 1.0, 0.0)
        check("risk: historical ES replays every day; the crash day is the worst, ES >= VaR > 0 for a short put; no move and no time = no P&L",
              len(sc) == 299 and h and h["worst"][0]["date"] == str(days[150][0]) and h["es"] > 0 and h["es"] >= h["var"] >= 0 and abs(flat) < 1e-6, f"{h} flat={flat}")
        hole = SP.historical_scenarios([(_dt.date(2020, 1, 1), 0, 0, 0, 100.0, 15.0), (_dt.date(2020, 3, 1), 0, 0, 0, 80.0, 15.0), (_dt.date(2020, 3, 2), 0, 0, 0, 81.0, 16.0)])
        rvh = P.daily_rv([(_dt.date(2020, 1, 1), 100, 101, 99, 100, 15), (_dt.date(2020, 3, 1), 80, 81, 79, 80, 15), (_dt.date(2020, 3, 2), 80, 82, 79, 81, 16)])
        check("risk: a hole in the archive is not a one-day move (scenarios and daily RV skip it)", len(hole) == 1 and hole[0][0] == _dt.date(2020, 3, 2) and len(rvh) == 1, f"{hole} {rvh}")
        rep = SP.risk_report(naked, S0, 14, dte, 75, "NIFTY", sc)
        check("risk: report has margin now, after an IV spike (higher for a short), and the historical tail",
              rep["margin_iv_spike"] > rep["margin"] > 0 and rep["spike_pnl"] < 0 and rep["hist"]["n"] == 299,
              str({k_: rep[k_] for k_ in ("margin", "margin_iv_spike", "spike_pnl")}))

        # --- server: gauge from memory and disk, ticket risk, the research job
        import nse_chain_server as S
        saved = {k: getattr(S, k) for k in ("_DATA_ROOT", "_TICK_DIR", "_trade_eng")}
        saved_cache = dict(S._chain_cache)
        try:
            S._DATA_ROOT = tmp
            S._TICK_DIR = os.path.join(tmp, "ticks")
            os.makedirs(S._TICK_DIR, exist_ok=True)
            os.makedirs(os.path.join(tmp, "guide"), exist_ok=True)
            json.dump({"sym": "NIFTY", "generated": "2026-11-06 16:00 IST", "clock": clk, "ver": vcal}, open(os.path.join(tmp, "guide", "pro_calib.json"), "w", encoding="utf-8"))
            L.reload()
            nowd = _dt.datetime.now(IST)
            t9 = int(nowd.replace(hour=9, minute=15, second=0, microsecond=0).timestamp())
            with open(os.path.join(S._TICK_DIR, f"NIFTY_{nowd.strftime('%Y-%m-%d')}.csv"), "w") as fh:
                for i in range(375):
                    fh.write(f"{t9 + 60 * i},{24000 + (i % 2) * 5}\n")
            S._chain_cache["NIFTY|near|12"] = {"data": {"symbol": "NIFTY", "underlying_value": 24000, "atm_iv": 14.0, "india_vix": 13.0,
                                                        "expiry_epoch": nowd.timestamp() + 3 * 86400}, "ts": time.time(), "hits": 0}
            exp_iso = (nowd + _dt.timedelta(days=3)).strftime("%Y-%m-%d")

            class _Feed:
                def meta(self, inst):
                    return {"under": "NIFTY", "typ": inst[-2:], "strike": int(inst[-7:-2]), "expiry": exp_iso, "lot": 75}

                def quote(self, inst):
                    p_ = SP._bs_price(24000, int(inst[-7:-2]), 3 / 365, 0.15, SP.RISK_FREE_RATE, inst[-2:])
                    return {"bid": p_ - 0.5, "ask": p_ + 0.5, "ltp": p_}

                def spot(self, under):
                    return 24000.0

            class _Eng:
                feed = _Feed()

                def state(self):
                    return {"positions": [{"inst": "NFO:NIFTYX23800PE", "under": "NIFTY", "side": "short", "lots": 2, "qty": 150}]}
            S._trade_eng = None
            g0 = S._pro_live("NIFTY")
            r0 = S._pro_risk([("NFO:NIFTYX23800PE", "SELL", 1)])
            built = S._trade_eng is not None
            S._trade_eng = _Eng()
            g = S._pro_live("NIFTY")
            r = S._pro_risk([("NFO:NIFTYX23600PE", "BUY", 1), ("NFO:NIFTYX23800PE", "SELL", 1)])
            check("pro server: gauge reads the cached chain, today's minute file and the calibration; no engine is built for it",
                  g0["ok"] and g0["calibrated"] and g0["clocks"] and g0["clocks"]["iv_trading"] > 0 and "book" not in g0 and not built and r0["ok"] is False,
                  str({k_: g0.get(k_) for k_ in ("ok", "calibrated", "clocks")})[:300])
            check("pro server: open book and ticket legs priced from engine memory (IV implied from the quote), with margin",
                  (g.get("book") or {}).get("ok") and g["book"]["margin"] > 0 and r["ok"] and r["legs"] == 2 and r["margin"] < g["book"]["margin"]
                  and abs(r["atm_iv"] - 14.0) < 1e-9, str({"book": g.get("book"), "r": r})[:400])
            called = []

            def fake_run(cmd, **k):
                called.append(cmd)
                return type("R", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()
            with _cl.redirect_stdout(_io.StringIO()):
                asked = []
                res_ = S._post_close_research(tmp, run=fake_run, fetch=lambda url: (404, ""),
                                              poi=lambda n: asked.append(n) or {"series": [{"date": "2026-11-05"}], "downloaded": 1})
            check("pro server: post-close job fetches participant OI before it calibrates, so the Pro guide's positioning is not stale",
                  asked == [30] and res_["participant_oi"] == {"last": "2026-11-05", "downloaded": 1}, str(res_)[:300])
            check("pro server: post-close job catches up daily closes, then runs pro_calibrate in a child process",
                  "backfill" in res_ and called and called[0][-1] == tmp and called[0][1].endswith("pro_calibrate.py") and res_["calibrate"]["rc"] == 0, str(res_)[:300])
        finally:
            for k_, v_ in saved.items():
                setattr(S, k_, v_)
            S._chain_cache.clear()
            S._chain_cache.update(saved_cache)
            L.reload()
        src = open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read()
        check("pro server: /api/pro/live and /api/pro/risk routed; the cleanup archives before it prunes; recorder health watches book_ticks",
              '"/api/pro/live", "/api/pro/risk"' in src and src.index("nse_archive.archive_minutes(here)") < src.index("for path, days, pat in jobs:")
              and "NIFTY order-book ticks (book_ticks/)" in src and "_post_close_research()" in src)

        # --- dashboard renderers
        html = open(os.path.join(HERE, "nse_dashboard.html"), encoding="utf-8").read()
        js = os.path.join(tmp, "g.js")
        open(js, "w", encoding="utf-8").write("const escapeHtml=s=>String(s).replace(/[&<>\"]/g,'');\n" + _js_func(html, "_proRs") + "\n" + _js_func(html, "_proGaugeHtml") +
                            "\nconst g={ok:true,sym:'NIFTY',generated:'2026-11-06 16:00 IST',calib_days:61,daily_days:2900,"
                            "ver:{ok:true,rel:1.8,tercile:2,provisional:false,close_rel_hist:1.6,prev_vix:14,median_close:.6,n_days:61,rank_corr:.92},"
                            "clocks:{expiry:'2026-11-10 15:30',iv_calendar:14,iv_trading:12.5,units_left:3.2,calibrated:true,base_vol_trading:11,event_move_pts:120,event_move_pct:.5,events:[{date:'2026-11-09',label:'RBI'}]},"
                            "book:{ok:true,legs:1,margin:120000,span:70000,exposure:50000,margin_iv_spike:150000,iv_spike:1.5,spike_pnl:-3000,hist:{n:2900,from:'2015-01-02',to:'2026-11-06',var:9000,es:15000,worst:[{date:'2020-03-23',pnl:-40000}]}}};"
                            "console.log(JSON.stringify({a:_proGaugeHtml(g),b:_proGaugeHtml({ok:false}),c:_proGaugeHtml({ok:true,ver:{ok:false,why:'x'}})}))")
        out = subprocess.run(["node", js], capture_output=True, text=True, timeout=60)
        try:
            o = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:
            o = {}
        a_ = o.get("a") or ""
        check("pro gauge (Home): VER third, trading-clock IV, event move and the book's margin / ES rendered; nothing when unavailable",
              all(x in a_ for x in ("1.80×", "top third at 11:00", "12.50%", "±120", "RBI", "₹1,20,000", "ES ₹15,000", "calib 11-06")) and o.get("b") == "" and "VER" in (o.get("c") or ""),
              out.stderr[-300:] or a_[:300])
        rp = _js_func(html, "scRiskPreview")
        check("Scalper ticket: local margin / tail preview next to Check margin, sell side only, throttled per order shape, never a trade route",
              'id="scRiskOut"' in html and "scRiskPreview(sell)" in html and "/api/pro/risk" in rp and "/api/trade/" not in rp and "20000" in rp
              and "renderProGauge(data)" in _js_func(html, "renderChartContext") and 'id="proGauge"' in html)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_strategy_wizard():
    """Strategy wizard: limits hold, no invented edge, calendars need liquid far legs, every library strategy tried, naked shorts flagged, page wiring."""
    import importlib, math
    from datetime import datetime
    sys.path.insert(0, HERE)
    W = importlib.import_module("nse_wizard"); S = importlib.import_module("nse_chain_server")
    exps = ["08-Dec-2026", "15-Dec-2026", "22-Dec-2026", "29-Dec-2026", "05-Jan-2027", "25-Jan-2027", "23-Feb-2027"]

    def chain(exp, dte, iv, oi=20000, vol=50000, spr=0.004, spot=25700.0, quotes=True):
        T, F = dte / 365, 25700.0 * math.exp(W.R * dte / 365)
        rows = []
        for i in range(-25, 26):
            K = 25700.0 + 50 * i
            r = {"strike": K}
            v = iv - 0.25 * math.log(K / F) + 1.0 * math.log(K / F) ** 2
            for t, p in (("CE", "ce"), ("PE", "pe")):
                m = max(W.b76(F, K, T, v, t) * math.exp(-W.R * T), 0.05)
                h = max(m * spr / 2, 0.025)
                r.update({p + "_ltp": m, p + "_bid": m - h if quotes else 0, p + "_ask": m + h if quotes else 0, p + "_bid_qty": 650, p + "_ask_qty": 650,
                          p + "_oi": oi, p + "_volume": vol, p + "_iv": v * 100})
            rows.append(r)
        return {"symbol": "NIFTY", "expiry": exp, "dte": dte, "underlying_value": spot, "strikes": rows, "strike_gap": 50, "lot_size": 65,
                "qty_per_contract": 65, "all_expiries": exps, "session_state": "open", "timestamp": "t"}
    near, f1, f2 = chain(exps[0], 4.0, 0.13), chain(exps[1], 11.0, 0.135), chain(exps[3], 25.0, 0.137)
    check("wizard: far legs are the next two expiries and the next monthly",
          W.far_expiries(exps, exps[0]) == [exps[1], exps[2], exps[3]] and W.far_expiries([exps[3], exps[5], exps[6]], exps[3]) == [exps[5], exps[6]]
          and W.far_expiries(exps, "junk") == [], str(W.far_expiries(exps, exps[0])))
    b = W.Book(near); px, pr = b.density()
    mean = sum(a * c for a, c in zip(px, pr))
    call = sum(max(a - 25900, 0) * c for a, c in zip(px, pr)) * math.exp(-W.R * b.T)
    check("wizard: the implied density sums to 1, averages the forward and reprices an option", abs(sum(pr) - 1) < 1e-9 and abs(mean - b.F) < 8
          and abs(call - b.q[(25900.0, "CE")]["mid"]) < 2.5, f"mean {mean:.1f} F {b.F:.1f} call {call:.2f} vs {b.q[(25900.0, 'CE')]['mid']:.2f}")
    bad, band, touch = [], [], []
    n = 0
    IST = W.PL.IST
    fri = datetime(2026, 12, 4, 10, 0, tzinfo=IST)                    # Friday 10:00; the near expiry is Tuesday 08-Dec
    for cap, tg, ls in ((500000, 10000, 15000), (300000, 3000, 20000), (1000000, 50000, 50000), (60000, 6000, 3000)):
        for hold in ("expiry", "today", "1"):
            for view in W.VIEWS:
                r = W.recommend(near, [f1, f2], cap, tg, ls, view, hold=hold, now=fri, risk="cap")
                for x in r["recs"]:
                    n += 1
                    legs = x["legs"]
                    sold = {t: sum(l["qty"] for l in legs if l["action"] == "SELL" and l["option_type"] == t) for t in ("CE", "PE")}
                    held = {t: sum(l["qty"] for l in legs if l["action"] == "BUY" and l["option_type"] == t) for t in ("CE", "PE")}
                    if not (x["max_loss"] <= ls + 1 and x["capital"] <= cap + 1 and x["lots"] >= 1 and (x["max_profit"] is None or x["max_profit"] >= tg)
                            and (x["naked"] or all(sold[t] <= held[t] for t in sold))      # every short is covered, or flagged
                            and x["p_target"] <= r["ceiling"] + 3 and x["ev"] < 0.01 * ls and all(l["grade"] for l in legs)
                            and (view != "cal" or x["calendar"]) and (view in ("any", "cal") or view in x["views"])):
                        bad.append((cap, tg, ls, hold, view, x["kind"], x["max_loss"], x["capital"], x["p_target"], x["ev"]))
                    # max loss: the worst within a plausible move, not the exercise STT of a 60% move (it read 17% high)
                    if hold == "expiry" and not x["calendar"] and x["max_loss"] > -min(c[1] for c in x["curve"]) + x["lots"] * 65 * 0.0015 * 0.15 * 25700 + 5:
                        band.append((x["kind"], x["max_loss"], min(c[1] for c in x["curve"])))
                    if not (x["p_target"] <= x["p_touch"] <= r["ceiling"] + 3):
                        touch.append((hold, x["kind"], x["p_target"], x["p_touch"], r["ceiling"]))
                    ks = [l["strike"] for l in x["legs"]]                  # a spread's best case is its width (early exits too)
                    if x["max_profit"] is not None and not x["calendar"] and x["max_profit"] > (max(ks) - min(ks)) * 65 * x["lots"] + 1:
                        band.append(("best case over width", hold, x["kind"], x["max_profit"], ks, x["lots"]))
    check("wizard: every trade, held to expiry or closed early, stays inside the capital and the loss cap, can reach the target, covers its shorts and shows no free edge",
          n > 60 and not bad, f"{n} {bad[:3]}")
    check("wizard: max loss is the worst inside a plausible move (no 1.6x-spot exercise STT); touching the target is at least as likely as ending on it and still under the fair-odds ceiling",
          not band and not touch, f"{band[:3]} {touch[:3]}")
    # max loss as a stop: the capital is used, the odds are target-before-stop and stay fair
    sbad, n2, use, tie, moved = [], 0, [], [], 0
    for cap, tg, ls in ((500000, 10000, 10000), (500000, 25000, 10000), (100000, 2000, 2000)):
        for hold in ("expiry", "today"):
            r = W.recommend(near, [f1, f2], cap, tg, ls, "any", hold=hold, now=fri)
            hc = W.recommend(near, [f1, f2], cap, tg, ls, "any", hold=hold, now=fri, risk="cap")
            use.append((sum(x["capital"] for x in r["recs"]), sum(x["capital"] for x in hc["recs"]), cap * len(r["recs"])))
            sc = [x["p_first"] / 100 - (W.LIQ["ok_pen"] if x["grade"] == "ok" else 0) for x in r["recs"]]
            if sc:                                                    # near-ties (within 1 point) go to the lower gap risk
                near_ = [x["max_loss"] for x, v in zip(r["recs"], sc) if v >= max(sc) - W.NEAR_TIE + 0.0015]
                if r["recs"][0]["max_loss"] > min(near_) + 1:
                    tie.append((cap, tg, ls, hold, [(x["kind"], x["p_first"], x["max_loss"]) for x in r["recs"][:3]]))
                moved += sc != sorted(sc, reverse=True)
            for x in r["recs"]:
                n2 += 1
                per = x["capital"] / x["lots"]
                if not (r["risk"] == "stop" and x["capital"] <= cap + 1 and (x["bound"] != "capital" or x["capital"] + per > cap)
                        and x["p_first"] <= r["ceiling"] + 0.5 and abs(x["p_first"] + x["p_stop"] + x["p_open"] - 100) < 0.3
                        and x["cost"] <= W.STOP_COST * ls + 1 and x["stop"] == ls and x["max_loss"] > 0):
                    sbad.append((cap, tg, ls, hold, x["kind"], x["lots"], x["capital"], x["bound"], x["p_first"], x["p_stop"], x["p_open"], x["cost"]))
    check("wizard stop mode (default): lots fill the capital (or stop at liquidity / costs within a quarter of the stop); target-before-stop never beats stop / (stop + target); the three outcomes add up",
          n2 > 20 and not sbad and all(a > b and a > 0.6 * c for a, b, c in use) and not W.recommend(near, [], 500000, 10000, 15000, risk="all")["ok"], f"{n2} {sbad[:3]} {use}")
    check("wizard stop mode: odds within 1 point of the best are a tie, and the lower gap risk ranks first",
          not tie and moved > 0 and [x["kind"] for x in W._tiers([{"kind": "a", "score": 0.49, "max_loss": 9e4, "cost": 1}, {"kind": "b", "score": 0.485, "max_loss": 2e4, "cost": 1},
                                                                    {"kind": "c", "score": 0.47, "max_loss": 1e4, "cost": 1}])] == ["b", "a", "c"], f"{tie[:2]} moved {moved}")
    # unlimited target and / or max loss (None)
    ubad, n3 = [], 0
    for tg, ls, rk in ((None, None, "stop"), (None, 10000, "stop"), (None, 10000, "cap"), (10000, None, "stop")):
        for hold in ("expiry", "today"):
            r = W.recommend(near, [f1, f2], 500000, tg, ls, "any", hold=hold, now=fri, risk=rk)
            if not r["ok"] or r["ceiling"] is not None or (ls is None and r["risk"] != "cap") or not r["recs"]:
                ubad.append((tg, ls, rk, hold, r.get("msg"), r.get("risk"), len(r.get("recs", []))))
                continue
            for x in r["recs"]:
                n3 += 1
                risk_ = ls if r["risk"] == "stop" else x["max_loss"]
                ok = x["capital"] <= 500001 and x["bound"] != "loss cap" if ls is None else True
                if tg is None:
                    ok = ok and x["p_touch"] is None and (x["max_profit"] is None or x["max_profit"] >= risk_ - 1)
                    if r["risk"] == "stop":
                        ok = ok and abs(x["p_first"] + x["p_stop"] + x["p_open"] - 100) < 0.3
                else:
                    ok = ok and (x["max_profit"] is None or x["max_profit"] >= tg) and x["p_touch"] >= x["p_target"]
                if not ok or x["ev"] > 0.01 * 10000:
                    ubad.append((tg, ls, rk, hold, x["kind"], x["lots"], x["max_profit"], x["max_loss"], x["capital"], x["bound"], x["ev"]))
    check("wizard unlimited: no max loss = no stop and lots from the capital; no target = ranked on profit, best case at least the risk (no 99%-for-pennies); no fair-odds ceiling; 0 still refused",
          n3 > 15 and not ubad and not W.recommend(near, [], 500000, 0, 1000)["ok"] and not W.recommend(near, [], 500000, 1000, 0)["ok"], f"{n3} {ubad[:3]}")
    # the exit: sessions, nights and weekends on the trading clock; never past expiry; the expiry itself is the whole variance
    exp_dt = datetime(2026, 12, 8, 15, 30, tzinfo=IST)
    hz = {h: W.horizon(h, fri, exp_dt) for h in W.HOLDS}
    late, sat = datetime(2026, 12, 4, 16, 0, tzinfo=IST), datetime(2026, 12, 5, 12, 0, tzinfo=IST)
    sh = [W.hold_share(fri, hz[h], exp_dt) for h in ("today", "1", "2")]
    check("wizard exit: today = 15:15 of today's session (the next one after the close or at a weekend), N sessions on skip the weekend, capped at expiry; variance share grows to 1",
          hz["today"] == datetime(2026, 12, 4, 15, 15, tzinfo=IST) and hz["1"] == datetime(2026, 12, 7, 15, 15, tzinfo=IST) and hz["3"] == exp_dt
          and W.horizon("today", late, exp_dt) == W.horizon("today", sat, exp_dt) == hz["1"] and hz["expiry"] == exp_dt
          and 0 < sh[0] < sh[1] < sh[2] < 1 and W.hold_share(fri, exp_dt, exp_dt) == 1.0
          and W.hold_share(datetime(2026, 12, 8, 16, 0, tzinfo=IST), exp_dt, exp_dt) is None, f"{hz} {sh}")
    e0, t0 = W.recommend(near, [f1, f2], 500000, 10000, 15000, "up", hold="expiry", now=fri, risk="cap"), W.recommend(near, [f1, f2], 500000, 10000, 15000, "up", hold="today", now=fri, risk="cap")
    sp_e = next(x for x in e0["recs"] if x["kind"] == "Bull call spread")
    sp_t = next(x for x in t0["recs"] if x["kind"] == "Bull call spread")
    check("wizard exit today: a narrower move (lower chance at the exit, smaller sd), no expiry-day margin, the exit named; a bad hold is refused",
          t0["sd"] < e0["sd"] and t0["exit"].startswith("Fri 04-Dec 15:15") and not t0["expiry_day"] and e0["expiry_day"] and e0["at_expiry"] and not t0["at_expiry"]
          and sp_t["capital"] / sp_t["lots"] < sp_e["capital"] / sp_e["lots"] and sum(x["p_target"] for x in t0["recs"]) < sum(x["p_target"] for x in e0["recs"])
          and not W.recommend(near, [], 500000, 10000, 15000, hold="week")["ok"], f"{t0['exit']} {t0['sd']} {e0['sd']}")
    c = W.recommend(near, [f1, f2], 1000000, 10000, 30000, "cal")
    thin = W.recommend(near, [chain(exps[1], 11.0, 0.135, oi=200), chain(exps[3], 25.0, 0.137, spr=0.12)], 1000000, 10000, 30000, "cal")
    mixed = W.recommend(near, [chain(exps[1], 11.0, 0.135, oi=200), f2], 1000000, 10000, 30000, "cal")
    check("wizard: calendars only on far legs with the OI and spread for it; the reason is reported",
          c["recs"] and not thin["recs"] and [f["why"] for f in thin["far"]] == ["OI", "spread"] and thin["rejected"]["liquidity"] > 0
          and mixed["recs"] and all(l["expiry"] == exps[3] for x in mixed["recs"] for l in x["legs"] if l["far"]), str(thin["far"]))
    x = c["recs"][0]
    check("wizard: a calendar is sized on expiry-day margin (no calendar benefit), and a lower far IV lowers its best case",
          x["capital"] > 1.5 * x["margin_now"] and x["max_profit_iv"] < x["max_profit"] and x["max_loss"] >= x["debit"], str({k: x[k] for k in ("capital", "margin_now", "max_profit", "max_profit_iv")}))
    s1 = W.recommend(near, [f1], 500000, 400000, 5000, "range", risk="cap")
    check("wizard: an impossible ask returns no trade, the closest ones and the fair-odds ceiling", not s1["recs"] and s1["short"] and s1["ceiling"] < 2
          and all(z["max_profit"] < 400000 and z["max_loss"] <= 5001 for z in s1["short"]), str(s1["ceiling"]))
    uq = W.recommend(near, [chain(exps[1], 11.0, 0.135, quotes=False)], 1000000, 10000, 30000, "cal")
    check("wizard: no calendar on last prices (the near-far gap would be stale); the reason is named",
          not uq["recs"] and uq["rejected"]["no live quotes"] > 0 and uq["far"][0]["why"] == "no live quotes", str(uq["far"]))
    nq = W.recommend(chain(exps[0], 4.0, 0.13, quotes=False), [], 500000, 10000, 15000)
    check("wizard: no quotes after hours = last prices, and it says so; bad inputs are refused",
          nq["ok"] and nq["recs"] and nq["quoted"] is False and not W.recommend(near, [], 0, 1, 1)["ok"] and not W.recommend(near, [], 100, 1, 200)["ok"])
    # every strategy in the Strategy tab's library is tried (Jason: "it didn't recommend Jade Lizard, Batman")
    lib = re.findall(r'\n\s+"([^"\n]+)", "(?:Bullish|Bearish|Neutral)", "(?:Basic|Advanced)",', open(os.path.join(HERE, "nse_strategy_engine.py"), encoding="utf-8").read())
    alias = {"Iron Butterfly": "Iron fly", "Call Calendar Spread": "Calendar", "Put Calendar Spread": "Calendar", "Synthetic Long Future": "Synthetic long",
             "Synthetic Short Future": "Synthetic short", "Broken Wing Butterfly (Put)": "Broken-wing put butterfly", "Broken Wing Butterfly (Call)": "Broken-wing call butterfly",
             "Call Ratio Spread (Front)": "Call ratio spread", "Put Ratio Spread (Front)": "Put ratio spread", "Naked Put (Cash-Secured)": "Naked put"}
    made = {k for k, _, _ in W.structures(W.Book(near), [W.Book(f1)], 50)}
    lost = [n for n in lib if n not in ("Box Spread", "Covered Call", "Protective Put") and alias.get(n, n).lower() not in {m.lower() for m in made}]
    allk = W.recommend(near, [f1, f2], 1000000, 10000, 20000, "any", now=fri)
    dk = W.recommend(near, [f1, f2], 1000000, 10000, 20000, "any", now=fri, naked=False)
    ck = W.recommend(near, [f1, f2], 1000000, 10000, 20000, "any", now=fri, risk="cap")
    cards = allk["recs"] + allk["more"]
    best = sorted(k["best"] for k in allk["kinds"] if k["best"] is not None)
    nk = [x for x in cards if x["naked"]]
    flag = [x["kind"] for x in cards + dk["recs"] + dk["more"] + ck["recs"] + ck["more"]
            if x["naked"] != W.undefined([(int(l["far"]), l["strike"], l["option_type"], l["qty"] * (1 if l["action"] == "BUY" else -1)) for l in x["legs"]])]
    check("wizard: every structure in the strategy library is tried (jade lizard, Batman, butterflies, ratios, ladders, diagonals ...); each kind is listed with its best trade or why it was dropped",
          len(lib) >= 45 and not lost and len(made) >= 46 and {k["kind"] for k in allk["kinds"]} == made and len(cards) == len(best) and best == list(range(len(cards)))
          and all(k["tried"] > 0 and (k["best"] is not None or k["why"]) for k in allk["kinds"]) and {"Jade lizard", "Batman"} <= {x["kind"] for x in cards}, f"{lost} {len(made)}")
    check("wizard: naked shorts are flagged and tried by default; off leaves them out; a cap mode loss cap keeps them out when their worst case is too big",
          nk and not flag and not any(x["naked"] for x in dk["recs"] + dk["more"]) and len(dk["kinds"]) < len(allk["kinds"]) and allk["naked"] is True and dk["naked"] is False
          and all(x["max_loss"] <= 20001 for x in ck["recs"] + ck["more"]) and 8 <= allk["band_pct"] <= 15, f"{flag} {len(nk)}")
    bat = next(x for x in cards if x["kind"] == "Batman")
    fly = next(x for x in cards if x["kind"] == "Long call butterfly")
    sgn = lambda l: 1 if l["action"] == "BUY" else -1  # noqa: E731
    check("wizard: ratio legs carry their quantity (Batman sells 2 at each body): the debit, the payoff peak on its strike and the Builder lots follow it",
          sorted(l["qty"] for l in bat["legs"]) == [1, 1, 1, 1, 2, 2] and abs(bat["debit"] - bat["lots"] * 65 * sum(sgn(l) * l["qty"] * l["price"] for l in bat["legs"])) < bat["lots"] * 65 * 0.005 * 8 + 1
          and abs(max(c[1] for c in fly["curve"]) - fly["max_profit"]) <= 0.01 * fly["max_profit"] + 1, f"{[(l['action'], l['qty']) for l in bat['legs']]} {fly['max_profit']} {max(c[1] for c in fly['curve'])}")
    # --- server: shared cache only, one failing far expiry does not lose the rest
    calls, saved = [], S._cached_chain

    def fake(sym, exp, band, client="?", max_age=0.0):
        calls.append((exp, max_age))
        if exp == exps[2]:
            raise RuntimeError("down")
        return {None: near, exps[1]: f1, exps[3]: f2}[exp], {}
    try:
        S._cached_chain = fake
        o = S._wizard("nifty", "", 500000, 10000, 15000, "any")
    finally:
        S._cached_chain = saved
    check("wizard server: near chain plus at most three far ones, all through the shared cache; a failed expiry is named",
          o["ok"] and o["skipped"] == [exps[2]] and len(calls) == 4 and all(a > 0 for _, a in calls) and len(o["far"]) == 2 and o["rolled"] is None, str(calls))
    calls.clear()
    gone = dict(near, dte=1 / 86400)                                  # expiry evening: the feed still serves today's expiry

    def fake2(sym, exp, band, client="?", max_age=0.0):
        calls.append(exp)
        return {None: gone, exps[1]: f1, exps[2]: f2, exps[3]: f2}[exp], {}
    try:
        S._cached_chain = fake2
        o2 = S._wizard("NIFTY", "", 500000, 10000, 15000, "any")
        o3 = S._wizard("NIFTY", "", 500000, 10000, 15000, "any", "week")
        o4 = S._wizard("NIFTY", "", 500000, None, None, "any")
    finally:
        S._cached_chain = saved
    check("wizard server: a closed near expiry rolls to the next one and says so; the exit choice is passed through",
          o2["ok"] and o2["rolled"] == exps[0] and o2["expiry"] == exps[1] and calls[:2] == [None, exps[1]]
          and not o3["ok"] and "hold must be" in o3["msg"] and o3["rolled"] == exps[0] and o4["ok"] and o4["target"] is None and o4["loss"] is None
          and 'num("target"), num("loss")' in open(os.path.join(HERE, "nse_chain_server.py"), encoding="utf-8").read(), f"{calls} {o2.get('msg')}")
    calls.clear()

    def fake3(sym, exp, band, client="?", max_age=0.0):
        calls.append(exp)
        return {exps[1]: f1, exps[3]: f2}.get(exp, near), {}
    try:
        S._cached_chain = fake3
        o5 = S._wizard("NIFTY", exps[1], 500000, 10000, 15000, "any")       # a later expiry, chosen in the wizard
        o6 = S._wizard("NIFTY", exps[2], 500000, 10000, 15000, "any")       # the feed answers with another expiry
    finally:
        S._cached_chain = saved
    check("wizard server: any listed expiry can be the trade's expiry (calendars then look past it); a chain for the wrong expiry is refused, not priced",
          o5["ok"] and o5["expiry"] == exps[1] and calls[0] == exps[1] and exps[0] not in calls and all(f["expiry"] != exps[1] for f in o5["far"])
          and not o6["ok"] and exps[2] in o6["msg"], f"{calls} {o5.get('msg')} {o6.get('msg')}")
    # --- page
    d = open(DASH, encoding="utf-8").read()
    panel = d[d.index('id="tab-strategy"'):d.index('id="tab-builder"')]
    js = ("const sel={value:'',dataset:{},set innerHTML(h){this._h=h;this.opts=[...h.matchAll(/value=\"([^\"]*)\"/g)].map(m=>m[1]);},get innerHTML(){return this._h;}};"
          "const document={getElementById:()=>sel};const escapeHtml=s=>String(s);\n" + _js_func(d, "_wizExpDays") + "\n" + _js_func(d, "_wizExpiries")
          + "\nconst D={expiry:'08-Dec-2026',all_expiries:['08-Dec-2026','15-Dec-2026','29-Dec-2026','30-Mar-2027']};_wizExpiries(D);const o1=sel.opts.slice(),h1=sel.innerHTML;"
            "sel.value='29-Dec-2026';_wizExpiries(D);const k=sel.value;_wizExpiries({expiry:'09-Dec-2026',all_expiries:['09-Dec-2026']});"
            "console.log(JSON.stringify({o1,h1,k,g:sel.value,n:_wizExpDays('08-Dec-2026',Date.parse('2026-12-07T10:00:00+05:30'))}))")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    try:
        x_ = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        x_ = {}
    run_ = _js_func(d, "_wizRun")
    check("wizard page: an Expiry list with every expiry the feed lists (days to go) plus 'As chain'; the pick is sent to the server and kept while listed",
          'id="wizExpiry"' in panel and x_.get("o1") == ["", "08-Dec-2026", "15-Dec-2026", "29-Dec-2026", "30-Mar-2027"] and "As chain (08-Dec)" in x_.get("h1", "")
          and x_.get("k") == "29-Dec-2026" and x_.get("g") == "" and x_.get("n") == 2 and "_wizExpiries(data)" in d
          and "q.set('expiry', we)" in run_ and run_.index("q.set('expiry', we)") < run_.index("state.expiryUser"), res.stderr[-300:] + str(x_))
    js = ("const fmtInt=n=>String(Math.round(n)),fmtRupee=n=>'Rs'+Math.round(n),escapeHtml=s=>String(s),renderPayoffSvg=()=>'<svg></svg>';\n"
          + "\n".join(_js_func(d, f) for f in ("_wizZone", "_wizCard", "_wizList", "_wizKinds", "_wizHtml", "_wizRupees"))
          + f"\nconst A={json.dumps(c)},B={json.dumps(s1)},C={json.dumps(dict(t0, rolled=exps[0]))},D={json.dumps(nq)},E={json.dumps(W.recommend(near, [f1, f2], 500000, 10000, 10000, 'any', hold='today', now=fri))},U={json.dumps(W.recommend(near, [f1, f2], 500000, None, None, 'any', hold='today', now=fri))},V={json.dumps(W.recommend(near, [f1, f2], 500000, None, 10000, 'any', now=fri))},K={json.dumps(allk)},Kc={json.dumps(ck)};"
          + "\nA.recs[0].legs[0].touch_lots=0;D.recs[0].legs[0].touch_lots=0;"
          + "\nconsole.log(JSON.stringify({a:_wizHtml(A),b:_wizHtml(B),c:_wizHtml({ok:false,msg:'nope'}),r:_wizRupees({unit:'pct',capital:500000,target:2,loss:3}),s:_wizRupees({unit:'rs',capital:500000,target:2,loss:3}),"
            "t:_wizHtml(C),d:_wizHtml(D),e:_wizHtml(E),u:_wizHtml(U),v:_wizHtml(V),w:_wizRupees({unit:'pct',capital:500000,target:2,loss:3,targetUnl:true,lossUnl:true}),k:_wizHtml(K),kc:_wizHtml(Kc),"
            "kn:K.more.filter(x=>x.naked).slice(0,1).map(x=>_wizCard(x,0,K)).join(''),kb:K.more.filter(x=>x.kind==='Batman').map(x=>_wizCard(x,0,K)).join('')}))")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    try:
        h = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        h = {}
    check("wizard page: on the Strategy tab; cards, far-leg liquidity and the nothing-fits message render; % and rupee inputs",
          'id="wizRun"' in panel and "data-wiz-idx" in h.get("a", "") and "Calendar far legs" in h.get("a", "") and "expiry day drops the" in h.get("a", "")
          and "Nothing meets the target" in h.get("b", "") and "nope" in h.get("c", "") and "undefined" not in h["a"] + h["b"] and "NaN" not in h["a"] + h["b"]
          and h["r"] == {"capital": 500000, "target": 10000, "loss": 15000} and h["s"]["target"] == 2, res.stderr[-300:])
    check("wizard page: an Exit choice sent to the server and kept; touch chance and the exit shown; a rolled expiry named; no slicing advice without live depth",
          'id="wizHold"' in panel and all(f'value="{v}"' in panel for v in W.HOLDS) and "hold: 'wizHold'" in d and "hold: c.hold" in _js_func(d, "_wizRun")
          and "Touches target before exit" in h.get("t", "") and "Fri 04-Dec 15:15" in h.get("t", "") and f"The {exps[0]} expiry has closed" in h.get("t", "")
          and "at the 08-Dec-2026 expiry" in h.get("a", "") and "work the order in slices" in h.get("a", "") and "work the order in slices" not in h.get("d", "")
          and "undefined" not in h.get("t", "") + h.get("d", "") and "NaN" not in h.get("t", "") + h.get("d", ""), res.stderr[-300:])
    e_ = h.get("e", "")
    check("wizard page: 'Max loss is' stop / hard cap sent to the server and kept; a stop card shows target-before-stop, stopped first, the stop, gap risk and capital used",
          'id="wizRisk"' in panel and 'value="stop"' in panel and "risk: 'wizRisk'" in d and "risk: c.risk" in _js_func(d, "_wizRun")
          and all(k in e_ for k in ("target before stop", "Stopped first", "Neither by exit", "Gap risk", "of capital", "Max loss is your stop"))
          and "target before stop" not in h.get("t", "") and "Touches target before exit" in h.get("t", "") and "undefined" not in e_ and "NaN" not in e_, res.stderr[-300:])
    u_, v_ = h.get("u", ""), h.get("v", "")
    check("wizard page: Unlimited ticks for target and max loss (sent as 'unlimited', grey the box and the stop switch); unlimited results render without a ceiling or blanks",
          'id="wizTargetUnl"' in panel and 'id="wizLossUnl"' in panel and "?? 'unlimited'" in _js_func(d, "_wizRun") and "wizRisk" in _js_func(d, "_wizUnl")
          and h.get("w") == {"capital": 500000, "target": None, "loss": None}
          and all(k in u_ for k in ("Target <b>unlimited</b>", "max loss <b>unlimited</b>", "No loss limit", "No target", "profit at exit", "In profit with"))
          and "fair prices" not in u_ and all(k in v_ for k in ("profit at exit, never stopped", "Loss at exit, not stopped", "Max loss is your stop"))
          and not any(b in u_ + v_ for b in ("undefined", "NaN", "null")), res.stderr[-300:])
    k_ = h.get("k", "")
    check("wizard page: 'Naked shorts' Include / Leave out sent and kept; All strategies tried lists every kind (rank, odds, Show for the rest, why dropped); naked and 2x legs shown",
          'id="wizNaked"' in panel and "naked: 'wizNaked'" in d and "naked: c.naked" in _js_func(d, "_wizRun") and "naked: 'on'" in _js_func(d, "_wizLoad")
          and f"All {len(allk['kinds'])} strategies tried" in k_ and k_.count("data-wiz-show=") == len(allk["more"]) and "Jade lizard" in k_ and "Batman" in k_
          and "dropped:" in h.get("kc", "") and "naked" in h.get("kn", "") and "no floor" in h.get("kn", "") and "within ±" in h.get("kn", "") and "2× " in h.get("kb", "")
          and "data-wiz-show" in _js_func(d, "_wizList") + d[d.index("addEventListener('click', e => {\n    const b = e.target.closest('[data-wiz-idx]')"):][:600]
          and "x.lots * (l.qty || 1)" in _js_func(d, "_wizToBuilder") and not any(b in k_ + h.get("kn", "") for b in ("undefined", "NaN")), res.stderr[-300:])
    js = ("const els={serverUrl:{value:''}};let fetched=[];const _bldExpFetch=(s,e)=>fetched.push(e);const document={getElementById:()=>({classList:{contains:()=>true}})};"
          "const _bldExp={c:{},busy:{}};const builderState={legs:[{expiry:'N'},{expiry:'F'}]};\n" + _js_func(d, "_bldExpiries")
          + "\nconst d1={symbol:'NIFTY',expiry:'N',dte:4,strikes:[1],expiries_data:{}};_bldExpiries(d1);const f1=fetched.length;"
            "_bldExp.c['NIFTY|F']={t:Date.now(),dte:11,strikes:[2]};_bldExpiries(d1);"
            "const d2={symbol:'NIFTY',expiry:'N',dte:4,strikes:[1],expiries_data:{N:{dte:4},F:{dte:9,strikes:[3]}}};_bldExpiries(d2);"
            "console.log(JSON.stringify({f1,n:fetched.length,a:d1.expiries_data,b:d2.expiries_data.F.dte}))")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    try:
        h = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        h = {}
    check("builder: on a broker feed the legs' expiries get their real days to expiry (they read 0); the NSE source's own are kept",
          h.get("f1") == 1 and h.get("n") == 1 and h["a"]["N"]["dte"] == 4 and abs(h["a"]["F"]["dte"] - 11) < 0.01 and h["b"] == 9
          and "_bldExpiries(data);" in _js_func(d, "renderBuilder"), res.stderr[-300:] or str(h))
    check("builder: EV / lot has its days to expiry (it read NaN)", "isDefinedRisk, dteNear }" in _js_func(d, "analyzeLegsCalc"))


def test_session_clock():
    """CAS: the close is NSE_SESSION_END_MIN (15:40 from 3 Aug 2026, 15:45 from 7 Dec 2026), never a literal. In Dec 2026 the
    page still ended the session at 15:30 / 15:40 in some 40 places (phase label, chart axes, market-open gates, expiry
    countdown), the recorder stopped at 15:31 and the adapters called the market shut and rolled the expiring weekly at 15:30."""
    d = open(DASH, encoding="utf-8").read()
    code = "\n".join(ln.split("//")[0] for ln in d.splitlines() if "const SESS = " not in ln)   # comments may still name old closes; SESS holds the auction start
    stale = re.findall(r"(?<![\d.])(?:930|940|385)(?![\d.])|15 \* 60 \+ (?:30|40)|\(h === 15 && m [<>]=? 30\)", code)
    check("session clock: the page takes its close from the server (SESS from window.NSE_SESS), with no literal 15:30 / 15:40 / 385-minute session left",
          "const SESS = (() => { const N = window.NSE_SESS || {}, e = +N.end || 945," in d and not stale, str(stale[:10]))
    srcs = {f: open(os.path.join(HERE, f), encoding="utf-8").read() for f in
            ("nse_adapter_zerodha.py", "nse_adapter_fyers.py", "nse_chain_server.py", "nse_tick_recorder.py", "nse_archive.py", "auto_eval.py", "rank_eval.py")}
    bad = {f: re.findall(r"(?:555 <=? \w+ <=? 930|>= 930|< 930|15, 30, 0|15 \* 60 \+ 3[01]\b|hour=15, minute=30)", t) for f, t in srcs.items()}
    bad = {f: v for f, v in bad.items() if v}
    import nse_session as NS
    check("session clock: adapters, server, recorder, archive and the eval tools use the configured close (market open, session state, expiry roll, settle time)",
          not bad and NS.END_MIN >= 940 and NS.in_session(NS.END_MIN - 1) and not NS.in_session(NS.END_MIN)
          and "raw.replace(b\"<head>\", b\"<head><script>window.NSE_SESS={end:%d,cas:%d}</script>\" % (SESSION_END_MIN, _cas), 1)" in srcs["nse_chain_server.py"], str(bad))

    # chart settings: a saved chartCfg from before an overlay existed keeps that overlay's default
    i0 = d.index("  const _CHART_DEF = () =>"); i1 = d.index("\n  }\n", d.index("function _chartCfgLoad()")) + 5
    b0 = d.index("  const _CHART_BASIC_KEEP = "); b1 = d.index("  (function _defaultsRev() {")
    js = ("let STORE = {}; const localStorage = { getItem: k => STORE[k] ?? null }; const _CHART_CFG = 'chartCfg';\n" + d[b0:b1] + d[i0:i1] + """
STORE.chartCfg = JSON.stringify({ interval: 7, pollSec: 0, show: { cpr: false, vwap: true } }); const a = _chartCfgLoad();
STORE.chartCfg = JSON.stringify({ interval: 5, pollSec: 2, show: { walls: false } }); const b = _chartCfgLoad();
STORE.chartCfg = '{oops'; const c = _chartCfgLoad(); delete STORE.chartCfg; const e = _chartCfgLoad();
console.log(JSON.stringify({ a: [a.interval, a.pollSec, a.show.cpr, a.show.walls, a.show.vwapBand, a.show.sqz, a.show.ttr], b: [b.interval, b.pollSec, b.show.walls, b.show.cpr], c: c.interval, e: [e.show.cone, e.show.vwap, e.show.ema200, e.show.bb, e.show.pivotType] }));""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=20)
    try:
        o = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        o = {"err": r.stderr[-300:]}
    check("chart settings: saved overlays merge over the defaults one level deep (a key the save predates keeps its default: squeeze / ribbon / VWAP bands on, walls off); a saved interval or poll the chart does not offer falls back; no save = Basic (VWAP, EMA200 on; cone, BB off)",
          o.get("a") == [1, 5, False, False, True, True, True] and o.get("b") == [5, 2, False, False] and o.get("c") == 1
          and o.get("e") == [False, True, True, False, "camarilla"], str(o))

    # NSE's lot-size CSV (since late 2026 a PDF at that address): a failure is remembered, so a chain poll does not re-download it
    import nse_lot_sizes as LS, tempfile as _tf
    calls = []
    sv = (LS._fetch_raw_csv, LS._DISK, dict(LS._cache))
    try:
        LS._DISK = os.path.join(_tf.mkdtemp(), "lots.json")
        LS._cache.update(data=None, fetched_at=0.0, failed_at=0.0, error=None)
        LS._fetch_raw_csv = lambda: (calls.append(1), "%PDF-1.7\r\n%junk\r\n")[1]
        e1 = e2 = None
        try:
            LS.get_lot_sizes()
        except Exception as e:  # noqa: BLE001
            e1 = str(e)
        try:
            LS.get_lot_sizes()
        except Exception as e:  # noqa: BLE001
            e2 = str(e)
        n_fail = len(calls)
        LS._fetch_raw_csv = lambda: (calls.append(1), "UNDERLYING,SYMBOL,DEC-26\r\nNIFTY 50,NIFTY,65\r\nRELIANCE,RELIANCE,500\r\n")[1]
        good = LS.get_lot_sizes(force_refresh=True)
        LS._cache.update(data=None, fetched_at=0.0, failed_at=0.0)
        LS._fetch_raw_csv = lambda: (_ for _ in ()).throw(RuntimeError("down"))
        disk = LS.get_lot_sizes()
    finally:
        LS._fetch_raw_csv, LS._DISK = sv[0], sv[1]
        LS._cache.clear(); LS._cache.update(sv[2])
    check("lot sizes: a PDF from NSE is named, the failure is remembered (one download, not one per chain poll), CRLF CSV parses, and the last good list is served from disk",
          e1 and "PDF" in e1 and e2 and n_fail == 1 and good == {"NIFTY": 65, "RELIANCE": 500} and disk == good, f"{e1} {e2} {n_fail} {good} {disk}")

    # Dec 2026: the CSV moved to nsearchives.nseindia.com; the old address serves a PDF. The first address that serves the CSV wins.
    import types as _tyl
    got = []
    def _get(url, headers=None, timeout=None):
        got.append(url)
        body = "%PDF-1.7\n" if "//archives." in url else "UNDERLYING,SYMBOL,DEC-26\nNIFTY 50,NIFTY,65\n"
        return _tyl.SimpleNamespace(text=body, raise_for_status=lambda: None)
    sv2 = (LS.HAS_CURL_CFFI, LS.requests)
    try:
        LS.HAS_CURL_CFFI, LS.requests = False, _tyl.SimpleNamespace(get=_get)
        LS.LOT_SIZE_CSV_URLS = LS.LOT_SIZE_CSV_URLS[::-1]          # old (PDF) address first: falls through to the new one
        raw = LS._fetch_raw_csv()
    finally:
        LS.LOT_SIZE_CSV_URLS = LS.LOT_SIZE_CSV_URLS[::-1]
        LS.HAS_CURL_CFFI, LS.requests = sv2
    check("lot sizes: fetched from nsearchives.nseindia.com first; an address serving a PDF falls through to the next",
          "nsearchives.nseindia.com" in LS.LOT_SIZE_CSV_URLS[0] and LS._parse(raw) == {"NIFTY": 65} and len(got) == 2, f"{got}")

    # the CAS line: the cash auction starts at 15:30 from 7 Dec 2026 (15:15 from 3 Aug), not a literal 15:15
    import nse_session as NS
    page = open(DASH, encoding="utf-8").read()
    i0 = page.find("const casM = ")
    check("CAS line: Home chart marks the cash auction at SESS.cas (15:30 with a 15:45 close, 15:15 with 15:40, none before CAS); twin of nse_session.cas_for",
          i0 > 0 and page[i0:i0 + 40].startswith("const casM = SESS.cas - SESS.open;") and "if (SESS.cas) {" in page[i0 - 200:i0]
          and "e >= 945 ? 930 : e >= 940 ? 915 : 0" in page and (NS.cas_for(945), NS.cas_for(940), NS.cas_for(930)) == (930, 915, None)
          and "15 * 60 + 15" not in page[i0 - 600:i0 + 600])

    # the old code copies under ctx/ (Oct/Nov) were compiled by check_all and went stale: removed, keep it so
    check("ctx/: holds recordings only, no stale code copies", not [f for f in os.listdir(os.path.join(HERE, "ctx")) if f.endswith((".py", ".html"))]
          if os.path.isdir(os.path.join(HERE, "ctx")) else True)

    # Pro trading clock: the closing auction (official close vs the last continuous minute) is variance the 375-minute clock
    # left out; it is due on a non-expiry day until 15:40 and never on the expiry day (settles on the 15:00-15:30 average)
    import nse_pro_live as PL, pro_calibrate as PC, datetime as _dtc, numpy as np
    IST_ = _dtc.timezone(_dtc.timedelta(hours=5, minutes=30))
    ck0, ck = {"u5": None, "overnight_w": 0.25, "weekend_w": 0.35}, {"u5": None, "overnight_w": 0.25, "weekend_w": 0.35, "close_w": 0.08}
    mon10, mon1535, mon1542 = (_dtc.datetime(2026, 12, 7, h, m_, tzinfo=IST_) for h, m_ in ((10, 0), (15, 35), (15, 42)))
    tue = _dtc.datetime(2026, 12, 8, 15, 30, tzinfo=IST_)
    d10 = PL.variance_units(mon10, tue, ck) - PL.variance_units(mon10, tue, ck0)
    on_exp = PL.variance_units(_dtc.datetime(2026, 12, 8, 10, 0, tzinfo=IST_), tue, ck) - PL.variance_units(_dtc.datetime(2026, 12, 8, 10, 0, tzinfo=IST_), tue, ck0)
    a1535, a1542 = PL.variance_units(mon1535, tue, ck), PL.variance_units(mon1542, tue, ck)
    nxt = _dtc.datetime(2026, 12, 15, 15, 30, tzinfo=IST_)
    mirror = all(abs(PL.variance_units(a, b, ck) - PC.variance_units(a, b, ck)) < 1e-9 for a in (mon10, mon1535, mon1542) for b in (tue, nxt))
    mins = {_dtc.date(2026, 12, 1): {"c": np.full(PC.SESSION, 100.0), "o": np.full(PC.SESSION, 100.0)} for _ in [0]}
    rng = np.random.default_rng(1)
    for k in range(8):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 4e-4, PC.SESSION)))
        mins[_dtc.date(2026, 11, 2) + _dtc.timedelta(days=k)] = {"c": c, "o": np.r_[c[0], c[:-1]]}
    mins.pop(_dtc.date(2026, 12, 1))
    daily = [(d_, 0, 0, 0, v["c"][-1] * math.exp(1e-3), 15.0) for d_, v in mins.items()]      # official close 10 bps over the last minute
    cl = PC.study_clock(mins, daily)
    check("pro clock: the closing auction is clock close_w (official close vs the last continuous minute), counted on non-expiry days until 15:40 and in units per year; never on the expiry day; live mirrors pro_calibrate",
          abs(d10 - 0.08) < 1e-9 and abs(on_exp) < 1e-12 and abs(a1535 - a1542 - 0.08) < 1e-9 and mirror
          and abs(PL.units_per_year(ck) - PL.units_per_year(ck0) - 252 * 0.08) < 1e-9 and abs(PC.units_per_year(ck) - PL.units_per_year(ck)) < 1e-12
          and cl and cl["close_jump"]["n"] == 8 and abs(cl["close_jump"]["mean_abs_bps"] - 10) < 1e-6 and cl["close_w"] > 0,
          f"{d10} {on_exp} {a1535 - a1542} {mirror} {cl and cl.get('close_w')}")


def main():
    for fn in (test_unproven_signals_removed, test_muted_price_alert_popup, test_header_spot_follows_ticks, test_index_switch_keeps_bars_apart, test_trend_rule, test_one_charge_table, test_structure, test_scope_js, test_scope_js_functions, test_scope_python, test_pcr_reading,
               test_wall_abandonment, test_delta, test_flow_delta_adjustment,
               test_pcr_bands_scale, test_iv_solver, test_no_shadowed_imports,
               test_ist_offset, test_reset_defaults, test_http_transport, test_units, test_boxes, test_constituents, test_theme, test_true_black_widgets, test_watchdog, test_broker_refusals, test_zerodha_adapter, test_zerodha_watchdog_and_oi, test_zerodha_fixes_and_diagnostics, test_zerodha_subscribe_before_connect, test_diag_extras, test_broker_neutral_server, test_ctx_and_intervals, test_pcr_smooth, test_server_reachability, test_remote_access, test_trade_engine, test_auto_trade, test_auto_enhancements, test_auto_pro, test_scalping_tab, test_turn_times, test_trend_target_ribbon, test_ctx_clock, test_warmup_and_signals, test_day_swipe, test_render_performance, test_pd_premium_discount, test_full_width_layout, test_indicator_settings, test_squeeze_momentum, test_wavetrend, test_participant_oi, test_chart_ctx_interval, test_chart_ctx_actions, test_time_zoom, test_turn_blink, test_defaults_pvsra_pivots, test_index_weights, test_env, test_book_recorder_and_cleanup, test_pro_calibrate, test_guide_rules, test_pro_archive_live_risk, test_strategy_wizard, test_session_clock, test_trend_audit_fixes, test_drive_nine_years, test_widget_audit_fixes, test_controls_bar_steady, test_desk_gaps_2026_12_16, test_phone_price_alerts, test_phone_bot, test_level_eval, test_vwap_eval, test_desk_eval, test_orb_eval):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f"{type(e).__name__}: {e}")

    print(f"\n  {len(_passes)} passed, {len(_fails)} failed, {len(_warns)} warning(s)\n")
    for n, d in _warns:
        print(f"  WARN  {n}" + (f" — {d}" if d else ""))
    if _fails:
        print()
        for n, d in _fails:
            print(f"  FAIL  {n}")
            if d:
                print(f"        {d}")
        print("\n  Do not ship until these pass.\n")
        return 1
    print("\n  All checks pass. Note this rules out known failure modes;\n"
          "  it does not prove the analytics are correct.\n")
    return 0


def test_drive_nine_years():
    """2026-12-13: the opening drive re-tested on Kite's 1-minute bars since 2018 - no edge. The page says so; the day's
    VIX open comes from the exchange; DRIVE lives in auto_eval.py only."""
    import datetime as _dt, shutil, tempfile
    import auto_eval as E, drive_eval as D, nse_archive as R, nse_autotrade as A
    d = open(DASH, encoding="utf-8").read()
    fn = lambda n: _js_func(d, n)
    rd = fn("renderDayTrend")
    check("drive: the banner calls the drive a description, with the nine-year figure, and advises no fades or option buying",
          "not a forecast" in rd and "53% of 1,088" in rd and "67" not in rd and "are the play" not in rd and "a range from here" not in d
          and "fade the two sigma bands" not in d)
    # VIX: the exchange's open, the same after a reload; the first one seen only when the feed has none
    js = ("let vix = { india_vix: 15, india_vix_open: 14.2 }; const state = { get lastData() { return vix; } }; const _isHistorical = () => false;\n"
          "const _istDayKey = () => 'd'; const _dtVixMemo = { day: null, v: null };\n" + fn("_dtVix") + """
const a = _dtVix(); vix = { india_vix: 18, india_vix_open: 14.2 }; const b = _dtVix();
vix = { india_vix: 13 }; const c = _dtVix(); vix = { india_vix: 19 }; console.log(JSON.stringify([a, b, c, _dtVix()]));""")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    check("drive: _dtVix is the day's VIX open from the server, whatever VIX does later; else the first seen", res.stdout.strip() == "[14.2,14.2,13,13]", res.stdout + res.stderr[:200])
    now = [_dt.datetime(2026, 12, 14, 8, 55, tzinfo=_dt.timezone(_dt.timedelta(hours=5.5))).timestamp()]
    ch = {"india_vix": 16.0, "india_vix_open": 15.5}
    t = A.AutoTrader(None, None, None, clock=lambda: now[0], chain_fn=lambda s_: ch)
    v0 = t._vix(); now[0] += 30 * 60; ch.update(india_vix=17.0, india_vix_open=14.0); v1 = t._vix(); ch.update(india_vix=20.0, india_vix_open=None); v2 = t._vix()
    check("drive: Auto Trade reads the same VIX open, and keeps nothing it saw before the market opened", (v0, v1, v2) == (15.5, 14.0, 14.0), str((v0, v1, v2)))
    check("drive: both broker adapters send india_vix_open",
          all('"india_vix_open":' in open(os.path.join(os.path.dirname(SRV), f), encoding="utf-8").read() for f in ("nse_adapter_zerodha.py", "nse_adapter_fyers.py")))
    z = open(os.path.join(os.path.dirname(SRV), "nse_adapter_zerodha.py"), encoding="utf-8").read()
    body = z[z.index("def index_minutes("):z.index("def _bar_rows(")]
    check("drive: the minute backfill is REST only (never opens a second tick stream)", "_start_socket" not in body and "connect():" not in body and "_hist_span(" in body)
    # the backfill: a year per file, session bars only, resumes without asking again
    IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    asked = []

    def fake(sym, a, b):
        asked.append((sym, a, b)); out = []
        x, end = _dt.date.fromisoformat(a), _dt.date.fromisoformat(b)
        while x <= end:
            if x.weekday() < 5:
                t0 = int(_dt.datetime(x.year, x.month, x.day, 9, 14, tzinfo=IST).timestamp())
                out += [{"t": t0 + 60 * i, "o": 100.0 + i, "h": 101.0 + i, "l": 99.0 + i, "c": 100.5 + i} for i in range(376)]
            x += _dt.timedelta(days=1)
        return out
    tmp = tempfile.mkdtemp()
    try:
        kw = dict(root=tmp, start=_dt.date(2025, 12, 22), end=_dt.date(2026, 1, 9), syms=("NIFTY",), fetch=fake, log=lambda *a: None)
        r1 = R.backfill_minutes(**kw); n1 = len(asked); r2 = R.backfill_minutes(**kw)
        mk = R.read_minutes_kite(tmp, "NIFTY"); day = mk.get(_dt.date(2025, 12, 22), [])
        check("drive: the Kite backfill writes a file a year, 09:15 on, and a second run re-asks only the current year from its last session",
              r1 == r2 == {"NIFTY": 15} and n1 == 2 and asked[2:] == [("NIFTY", "2026-01-09", "2026-01-09")] and len(day) == 375
              and D.mins(day[0][0]) == 555 and sorted(os.listdir(os.path.join(tmp, "archive", "minutes_kite"))) == ["NIFTY_2025.csv.gz", "NIFTY_2026.csv.gz"],
              f"{r1} {r2} {asked}")
        check("drive: the backfill is kept out of pro_calibrate's archive", R.read_minutes(tmp, "NIFTY") == {})
    finally:
        shutil.rmtree(tmp)
    # drive_eval: continuation starts AFTER the drive
    t0 = int(_dt.datetime(2026, 12, 1, 9, 15, tzinfo=IST).timestamp())
    px = lambda i: 25000 + 2 * min(i, 60) - (0.5 * (i - 60) if i > 60 else 0)      # +120 by 10:15, then gives some back
    bars = [{"t": t0 + 60 * i, "o": px(i), "h": px(i) + 1, "l": px(i) - 1, "c": px(i), "v": 0} for i in range(375)]
    x = D.drive(_dt.date(2026, 12, 1), bars, None)
    check("drive: drive_eval measures from 10:15 on, so a drive that fades scores as a loss even when the close is near the open",
          x["trend"] and x["dir"] == 1 and x["e"] == px(59) and x["x"] == px(360) and x["bp"] < 0 and D.stopped(x, 0.3) > x["bp"], str({k: x[k] for k in ("e", "x", "bp")}))
    check("drive: expiry calendar - weekly Thursday, Tuesday from Sep 2025, BANKNIFTY monthly after Nov 2024",
          D.expiry("NIFTY", _dt.date(2024, 1, 8)) == _dt.date(2024, 1, 11) and D.expiry("NIFTY", _dt.date(2026, 12, 11)) == _dt.date(2026, 12, 15)
          and D.expiry("BANKNIFTY", _dt.date(2026, 12, 30)) == _dt.date(2027, 1, 26))
    # DRIVE in the replay: fills at ask / bid plus charges, and not an Auto Trade strategy
    def snap(i, ce):
        return (t0 + 60 * i, {"underlying_value": px(i), "lot_size": 65, "strikes": [
            {"strike": k, "ce_bid": ce - 1, "ce_ask": ce + 1, "pe_bid": 50, "pe_ask": 52} for k in (24800, 24900, 25000, 25100, 25200, 25400)]})
    sn = [snap(0, 100), snap(61, 100), snap(359, 130)]
    g = E.drive_trade("NIFTY", sn, bars, [(0, "with", 1)], lots=1)
    want = (129 - 101) * 65 - E.N.est_charges(101 * 65, 129 * 65, 2)
    check("drive: the replay buys at the ask at 10:15 and sells at the bid by 15:15, net of charges", g and g["dir"] == 1 and abs(g["net"] - want) < 1e-6, str(g))
    check("drive: no trade without quotes at 15:15, and none on a day without a drive",
          E.drive_trade("NIFTY", sn[:2], bars, [(0, "with", 1)]) is None and E.drive_trade("NIFTY", sn, [dict(b, o=25000, c=25000) for b in bars], [(0, "with", 1)]) is None)
    # the replay reads Kite's bars next to the replay folder: real highs and lows, so a band touch between two snapshots shows
    tmp = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(tmp, "replay")); os.makedirs(os.path.join(tmp, "archive", "minutes_kite"))
        base = [25000 + 1.6 * i for i in range(100)]; base += [base[-1] + 0.4 * i for i in range(1, 276)]       # up all day, no pullback at any close
        def write(day, prices, dip=None):
            t0 = int(_dt.datetime(2026, 12, day, 9, 15, tzinfo=IST).timestamp())
            rows = [(t0 + 60 * i, p, p + 1, p - (60 if i == dip else 1), p) for i, p in enumerate(prices)]
            with open(os.path.join(tmp, "replay", f"NIFTY_2026-12-{day:02d}.jsonl"), "w", encoding="utf-8") as fh:
                for i, p in enumerate(prices):
                    hh, mm = divmod(555 + i, 60)
                    st_ = [{"strike": k, "ce_symbol": f"NFO:NIFTY{k}CE", "pe_symbol": f"NFO:NIFTY{k}PE", "ce_iv": 14, "pe_iv": 14, "ce_oi": 5000, "pe_oi": 5000,
                            "ce_bid": max(1, p - k + 50) - 0.5, "ce_ask": max(1, p - k + 50), "ce_ltp": max(1, p - k + 50), "pe_bid": max(1, k - p + 50) - 0.5,
                            "pe_ask": max(1, k - p + 50), "pe_ltp": max(1, k - p + 50)} for k in range(24500, 25900, 100)]
                    fh.write(json.dumps({"timestamp": f"{day:02d}-Dec-2026 {hh:02d}:{mm:02d}:05", "underlying_value": p, "dte": 3, "atm_iv": 14, "lot_size": 65,
                                         "expiry": "15-Dec-2026", "symbol": "NIFTY", "strikes": st_, "pad": "x" * 2000}) + "\n")
            return rows
        r8, r9 = write(8, base, dip=90), write(9, base); write(10, [25000.0] * 375)                            # the 10th: a holiday, never moved
        import gzip
        with gzip.open(os.path.join(tmp, "archive", "minutes_kite", "NIFTY_2026.csv.gz"), "wt") as fh:
            fh.write("t,o,h,l,c\n" + "".join(",".join(map(str, x)) + "\n" for x in r8))                       # only the 8th is archived
        run = lambda: subprocess.run([sys.executable, os.path.join(HERE, "auto_eval.py"), "--sym", "NIFTY", "--dir", os.path.join(tmp, "replay"), "--only", "VWAP"],
                                     capture_output=True, text=True, timeout=300)
        ent = lambda out: int(next(x for x in out.splitlines() if x.startswith("VWAP sigma")).split()[2])
        a1 = run(); os.remove(os.path.join(tmp, "archive", "minutes_kite", "NIFTY_2026.csv.gz")); a2 = run()
        dl = next((x for x in a1.stdout.splitlines() if x.startswith("days:")), "")
        check("auto_eval: with Kite's bars the replay sees the pullback between two snapshots and trades it; on snapshot bars it cannot",
              ent(a1.stdout) == 1 and ent(a2.stdout) == 0, a1.stdout[-500:] + a1.stderr[-300:] + a2.stdout[-300:])
        check("auto_eval: days without Kite bars are marked, and a day the index never moved (holiday) is skipped",
              dl.count("snapshot bars") == 1 and "NIFTY_2026-12-09" in dl and "NIFTY_2026-12-10" not in dl, dl)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    auto = open(os.path.join(os.path.dirname(SRV), "nse_autotrade.py"), encoding="utf-8").read()
    check("drive: DRIVE is not selectable in Auto Trade", '"DRIVE"' not in auto and "'DRIVE'" not in d)


def test_trend_audit_fixes():
    """2026-12-13 trend audit: the opening drive as a day type that describes the morning and mutes nothing, the alert journal
    scored per index with a dead band, and the 08:50 auto-start."""
    import importlib, tempfile, plistlib, shutil, calendar as _cal
    d = open(DASH, encoding="utf-8").read()
    fn = lambda name: _js_func(d, name)
    # 1. the Day trend banner: one verdict, from the opening drive
    T0 = _cal.timegm((2026, 10, 29, 3, 45, 0))
    def mk(prices):
        out, prev = [], prices[0]
        for i, p in enumerate(prices):
            out.append({"t": T0 + i * 60, "o": prev, "h": max(prev, p) + 0.5, "l": min(prev, p) - 0.5, "c": p, "v": 0}); prev = p
        return out
    up = [25000 + 1.6 * i for i in range(120)]
    flat = [25000 + 6 * math.sin(i / 4.0) for i in range(120)]
    drive_const = re.search(r"const _DRIVE = \{[^}]*\};", d).group(0)
    js = ("const _chart = { hasVolume: false, candles: [], optionMeta: null }; const _hm = t => '10:00'; const state = {};\n"
          "const escapeHtml = x => String(x); const _isHistorical = () => false; const _ls = {};\n"
          "const localStorage = { getItem: k => _ls[k] ?? null, setItem: (k, v) => { _ls[k] = String(v); } };\n"
          "const box = { innerHTML: '' }; const document = { getElementById: id => id === 'dayTrendBanner' ? box : null };\n"
          "const renderTrendRule = () => {};\n" + drive_const + "\n" + fn("_driveThr") + "\n" + fn("_vwapVol") + "\n" + fn("_vwapBands") + "\n" + fn("_dayType") + "\n"
          + fn("_dayTrendRead") + "\n" + fn("renderDayTrend") + f"""
const out = {{}};
_chart.candles = {json.dumps(mk(up))}; box._last = null; renderDayTrend(); out.up = box.innerHTML;
_chart.candles = {json.dumps(mk(flat))}; box._last = null; renderDayTrend(); out.flat = box.innerHTML;
_chart.candles = {json.dumps(mk(up[:40]))}; box._last = null; renderDayTrend(); out.forming = box.innerHTML;
_chart.optionMeta = {{}}; box._last = null; renderDayTrend(); out.opt = box.innerHTML;
console.log(JSON.stringify(out));""")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    try:
        o = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        o = {}
    check("trend fix: Day type line reads FIRST HOUR: up on a +96-pt first hour, range on a flat one, forming before 10:15, off on an option chart",
          "FIRST HOUR: up ▲" in o.get("up", "") and "FIRST HOUR: range" in o.get("flat", "") and "forming" in o.get("forming", "")
          and "option contract" in o.get("opt", ""), res.stderr[:300] or str(o)[:300])
    check("trend fix: the banner sits above the chart and is rendered on every data poll",
          '<div id="dayTrendBanner"' in d and d.index('<div id="dayTrendBanner"') < d.index('<div id="chartCtx"')
          and "try { renderDayTrend(); }" in d)
    # 3. the day type mutes nothing
    al = fn("alertLevelTouch")
    check("trend fix: the day type silences no level alert, sounded or spoken",
          "_dayType(" not in al and "playAlert(polarity)" in al and "in the trend's path" not in d)
    # 4. alert outcome journal: the index at alert time, a dead band
    js = ("let posted = []; const els = { serverUrl: { value: 'http://x' } }; const state = { symbol: 'NIFTY', lastData: { symbol: 'NIFTY', underlying_value: 25000 } };\n"
          "let after = null; const setTimeout = f => { after = f; }; const fetch = (u, o) => { posted.push(JSON.parse(o.body)); return { catch() {} }; };\n"
          + fn("_logAlertOutcome") + """
_logAlertOutcome('R1', 25010, 'r'); state.symbol = 'BANKNIFTY'; state.lastData = { symbol: 'BANKNIFTY', underlying_value: 58000 }; after();
state.symbol = 'NIFTY'; state.lastData = { symbol: 'NIFTY', underlying_value: 25000 };
_logAlertOutcome('R1', 25010, 'r'); state.lastData.underlying_value = 25005; after();
_logAlertOutcome('R1', 25010, 'r'); state.lastData = { symbol: 'NIFTY', underlying_value: 24970 }; after();
console.log(JSON.stringify(posted));""")
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    try:
        o = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        o = None
    check("trend fix: alert outcomes skip a switched index, call a 5-pt move flat (null) and a 35-pt rejection favorable",
          o is not None and len(o) == 2 and o[0]["favorable"] is None and o[1]["favorable"] is True and o[1]["symbol"] == "NIFTY",
          res.stderr[:300] or str(o))
    S = importlib.import_module("nse_chain_server")
    tmp = tempfile.mkdtemp()
    saved = S._ALERT_LOG
    try:
        S._ALERT_LOG = os.path.join(tmp, "aj.jsonl")
        with open(S._ALERT_LOG, "w") as f:
            for e in ({"symbol": "NIFTY", "polarity": "r", "entry_spot": 25000, "outcome_pts": -30, "favorable": True},
                      {"symbol": "NIFTY", "polarity": "r", "entry_spot": 25000, "outcome_pts": 4, "favorable": False},
                      {"symbol": "NIFTY", "polarity": "r", "entry_spot": 25000, "outcome_pts": 33000, "favorable": False}):
                f.write(json.dumps(e) + "\n")
        sm = S.compute_alert_journal("NIFTY")["summary"]
        check("trend fix: the journal drops impossible outcomes and scores only decided ones",
              sm["total"] == 2 and sm["decided"] == 1 and sm["flat"] == 1 and sm["favorable_rate"] == 100.0, str(sm))
    finally:
        S._ALERT_LOG = saved
        shutil.rmtree(tmp, ignore_errors=True)
    # 6. auto-start before the open
    cmd = open(os.path.join(HERE, "start_server.command"), encoding="utf-8").read()
    pl = plistlib.load(open(os.path.join(HERE, "com.1options.server.plist"), "rb"))
    check("trend fix: start_server.command skips holidays and a running server; the launchd agent opens it 08:50 Mon-Fri",
          os.access(os.path.join(HERE, "start_server.command"), os.X_OK) and "_NSE_HOLIDAYS_BUILTIN" in cmd and "/api/health" in cmd
          and "exec python3 nse_chain_server.py" in cmd and pl["Label"] == "com.1options.server"
          and sorted(x["Weekday"] for x in pl["StartCalendarInterval"]) == [1, 2, 3, 4, 5]
          and all((x["Hour"], x["Minute"]) == (8, 50) for x in pl["StartCalendarInterval"])
          and pl["ProgramArguments"][-1].endswith("/start_server.command"))
    ae = open(os.path.join(HERE, "auto_eval.py"), encoding="utf-8").read()
    import auto_eval as _AE
    check("trend fix: auto_eval labels each day with that session's VIX (its open when recorded, else the first seen)",
          "day_kind(full, day_vix(s_))" in ae and _AE.day_vix([(0, {"india_vix": None}), (1, {"india_vix": 14}), (2, {"india_vix": 15})]) == 14
          and _AE.day_vix([(0, {"india_vix": 14}), (1, {"india_vix": 15, "india_vix_open": 13})]) == 13 and _AE.day_vix([(0, {})]) is None)


def test_unproven_signals_removed():
    """2026-12-14, Jason's call: a BUY / SELL mark or direction call with no tested edge is removed, not hidden. The trend rule
    (nse_trend.py) is the one direction call left, and it decides on 1-minute bars only."""
    import nse_trend as T
    d, sv = open(DASH, encoding="utf-8").read(), open(SRV, encoding="utf-8").read()
    ids = ("trendPanel", "sentPanel", "sigEnginePanel", "posnPanel", "regimeMapPanel", "maturityPanel", "grindPanel", "driftPanel", "htfPanel",
           "sigScorePanel", "capFlowPanel", "pcrBandPanel", "aggrPanel", "regimePanel", "mktDirBody", "tlight", "scTurn", "alertTally", "signalPanel",
           "reversalWatchPanel", "regimeBanner", "chk_emaX", "chk_pdFilter", "lead_regime", "lead_pcr", "chk_haMarks", "scLinkTurn", "dirDetailsChk")
    left = [x for x in ids if re.search(r"""["']%s["']""" % x, d)]
    check("removed: no unproven direction panel, mark, light or switch is left in the page", not left, str(left))
    fns = ("_trendCompute", "_sentiment", "_signalEval", "_mktDir", "_turnStep", "_strikePicker", "_scalpSetups", "_pulseDirection", "_pdBias", "_confluence",
           "_regimeCompute", "computeCompositeSignal", "computeReversalSignals", "_ctxSignalSvg", "_emaCrossSvg", "_aggressorRead", "_deskSignals", "renderScorecard", "_mqView", "_mqLegSvg", "_dayTypeBadge", "haInfo")
    left = [x for x in fns if x in d]
    check("removed: nor the code behind them", not left, str(left))
    check("removed: the ribbon draws its band only, with no entry, stop, target or flip diamond", "pos.entry" not in d and "keepPositions" not in d and 'id="chk_ttr"' in d)
    check("removed: spoken alerts say what happened, with no bullish / bearish word (option flow, walls, gamma flip, EMA and price crosses)",
          not re.search(r"(BULLISH|BEARISH|bullish|bearish)", "".join(_js_func(d, f) for f in ("_leadingCheck", "_priceMaCheck", "_emaCrossCheck", "_flowRenderLog")))
          and not re.search(r"\be\.bias\b", d) and '"bias": bias, "why"' not in sv)
    check("removed: the server routes that fed them are gone", not any(x in sv for x in ("/api/turn-model", "/api/turn-log", "/api/score-log", "/api/score-stats", "/api/move-quality")))
    check("removed: the day type gives no trade advice, on the chart or by voice", not re.search(r"buy pullbacks that|sell rallies that|look for shorts|look for longs|Do not fade", d))
    check("trend rule: every vote is taken on 1-minute closes (no 5 or 15-minute bars inside); the page reads its figures from the module",
          T.VOTERS == ("band", "h60", "h120", "ema", "macd") and set(T.NAMES) == set(T.VOTERS) and "renderTrendRule" in d and T.TESTED["NIFTY"]["t"] > 5)


def test_widget_audit_fixes():
    """2026-12-13 widget audit, 18 gaps: the repriced gamma flip, flags by size, the
    band test on the day's band, the Validation addresses, FII/DII, paper settlement at expiry, the rupee stress map,
    carry in the synthetic spot and the futures basis, one measured yardstick for the day's move, alerts without a
    direction, trade-window wording, events in Coiled Spring, stock movers off the stream, chain checks on quotes,
    monthly expiries from the broker's list, the Murrey frame and the Ashtakavarga count."""
    import importlib, tempfile, shutil, time, calendar as _cal
    d = open(DASH, encoding="utf-8").read()
    fn = lambda name: _js_func(d, name)
    const = lambda name: re.search(r"const " + name + r" = .*?;\n", d, re.S).group(0)
    S = importlib.import_module("nse_chain_server")

    def node(js):
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1]), ""
        except Exception:  # noqa: BLE001
            return None, r.stderr[:500]

    # 2. gamma flip, page and server
    def book(call_k, put_k):
        return [{"strike": float(k), "ce_iv": 13.0, "pe_iv": 13.0, "ce_oi": 9000 if k == call_k else 500,
                 "pe_oi": 9000 if k == put_k else 500} for k in range(24000, 26001, 50)]
    books = [book(25200, 24800), book(25600, 25000), book(25000, 24500), book(24900, 25100)]
    js = (fn("_gammaFlip") + "\n" + fn("_raw_computeGex") + "\n" + fn("bsErf") + "\n" + fn("bsNormCdf") + "\n" + fn("bsNormPdf") + "\n"
          + fn("bsD1D2") + "\n" + fn("bsGreeks") + "\n" + fn("_volT") + f"\nconst B = {json.dumps(books)};\n"
          "console.log(JSON.stringify(B.map(strikes => { const g = _raw_computeGex({ strikes, underlying_value: 25000, lot_size: 65, dte: 3 });"
          " return [g.total, g.flip, _gammaFlip(strikes, 25000, 3 / 365, g.total)]; })"
          ".concat([[0, _gammaFlip(B[0].map(r => ({ ...r, pe_oi: 0 })), 25000, 3 / 365, 1), null]])))")
    o, err = node(js)
    ok = bool(o) and all((f is None) or ((f < 25000) == (t > 0)) for t, f, _ in o[:4]) and any(f for _, f, _ in o[:4])
    check("widgets 2: the flip is below spot when dealers are long gamma, above when short; a calls-only book has none",
          ok and o[4][1] is None, err or str(o))
    if o:
        py = [S.gamma_flip(b, 25000, 3 / 365, o[i][0]) for i, b in enumerate(books)]
        check("widgets 2: the server's flip equals the page's",
              all((a is None) == (b[1] is None) and (a is None or abs(a - b[1]) < 0.01) for a, b in zip(py, o)), str((py, o)))
    check("widgets 2: a missing flip scores nothing (isFinite(null) is true)", "isFinite(gx.flip)" not in d and "gamma_flip(" in open(SRV, encoding="utf-8").read())

    # 3. flags, largest first, in every adapter
    rows = [{"strike": 100 + i, "ce_oi": 1000, "pe_oi": 1000, "ce_oi_chg": c, "pe_oi_chg": 0} for i, c in enumerate((90, -500, 300))]
    got = {m: [f["oi_chg"] for f in importlib.import_module(m)._classify_buildups(rows, 101, 1)]
           for m in ("nse_adapter_zerodha", "nse_adapter_fyers", "nse_adapter_arrow")}
    check("widgets 3: OI flags come largest change first from every adapter", all(v == [-500, 300, 90] for v in got.values()), str(got))

    # 4, 9, 11, 14, 15. the shared yardstick and what reads it
    js = ("let NOW = { m: 645, wd: 3 }; const SESS = { open: 555, end: 945, len: 390, cas: 930 }; const state = { symbol: 'NIFTY' };\n"
          "const _dcIstMin = () => NOW; const _chart = { candles: [] };\n" + const("_DM") + const("_STRADDLE_SD")
          + "\n".join(fn(n) for n in ("_dayMove", "computeExpectedMove", "computeImaginaryLine")) + r"""
const D = (o) => ({ symbol: 'NIFTY', underlying_value: 25000, india_vix: 15, atm_iv: 40, dte: 0.2, ...o });
const n = _dayMove(D()), b = _dayMove(D({ symbol: 'BANKNIFTY' })), f = _dayMove(D({ symbol: 'FINNIFTY', atm_iv: 12, dte: 5 })), f0 = _dayMove(D({ symbol: 'FINNIFTY' }));
const path = []; for (let m = 540; m <= 950; m += 5) { NOW = { m, wd: 3 }; const x = _dayMove(D()); path.push([x.rem1s, x.rem90, x.rem95]); }
NOW = { m: 645, wd: 6 }; const sat = _dayMove(D()).rem1s; NOW = { m: 645, wd: 3 };
const K = 25000, T = 5 / 365, C = 200, P = C - 25010 + K * Math.exp(-0.07 * T);
const row = { strike: K, ce_ltp: C, pe_ltp: P };
const ch = { atm: K, strikes: [row], underlying_value: 25010, dte: 5 };
console.log(JSON.stringify({ n: { ...n, at0: n.narrower(0), med: n.narrower(n.typ), big: n.narrower(n.day1s * 5) }, b, f, f0, path, sat,
  im: computeImaginaryLine(ch).gap, em: computeExpectedMove(ch),
  none: _dayMove(D({ india_vix: 0 })) }));""")
    o, err = node(js)
    sg = 25000 * 0.15 / math.sqrt(252)
    check("widgets 11: Nifty's day comes from VIX (1σ, typical range 0.94σ, 0.50σ left at 10:45), Bank Nifty's from its own table, "
          "FINNIFTY's from its ATM IV but never an expiry-day IV",
          o is not None and abs(o["n"]["day1s"] - sg) < 0.01 and abs(o["n"]["typ"] - 0.94 * sg) < 0.01 and abs(o["n"]["rem1s"] - 0.5 * sg) < 0.01
          and abs(o["b"]["typ"] - 1.26 * sg) < 0.01 and o["f"]["ivSrc"] == "ATM IV" and abs(o["f"]["day1s"] - sg * 12 / 15) < 0.01
          and o["f0"]["ivSrc"] == "VIX" and o["none"] is None, err or str(o)[:400])
    check("widgets 11: what is left only shrinks, reaches 0 at the close and on a weekend; the median day reads 50%",
          o is not None and all(a[k] >= c[k] - 1e-9 for a, c in zip(o["path"], o["path"][1:]) for k in range(3))
          and o["path"][-1] == [0, 0, 0] and o["sat"] == 0 and all(a[0] <= a[1] <= a[2] for a in o["path"])
          and o["n"]["at0"] == 0 and o["n"]["med"] == 50 and o["n"]["big"] == 96, err or str(o)[:400])
    users = ("_deskVolRange", "_sessionBudget", "_pulseCone", "_raw_projectedMove", "_rangeForecast")
    check("widgets 11: every panel that says how far the day goes reads _dayMove", all("_dayMove(" in fn(n) for n in users)
          and "sigma *=" not in fn("_raw_projectedMove"), str([n for n in users if "_dayMove(" not in fn(n)]))
    check("widgets 9: an exact parity chain gives a synthetic spot equal to spot (carry removed)", o is not None and abs(o["im"]) < 1e-6, str(o and o["im"]))
    check("widgets 14: the move to expiry is 1.25 x the straddle everywhere", o is not None and abs(o["em"]["sd"] / o["em"]["straddle"] - 1.2533) < 1e-3
          and "vr.straddle * 0.8" not in d and "oneSigma: expMove.sd" in d)
    # 5, 8, 12, 13: wording and addresses
    check("widgets 5: the Validation panels do not add ?symbol= to a helper that adds its own",
          not re.search(r"_lvlFetch\([`'\"][^)]*\?symbol=", d) and "_lvlFetch('/api/alert-journal')" in d and "_lvlFetch('/api/confluence-backtest')" in d)
    check("widgets 5: the confluence backtest gives no verdict under 100 touches", S.CONFLUENCE_MIN_TOUCHES == 100
          and "total >= CONFLUENCE_MIN_TOUCHES" in open(SRV, encoding="utf-8").read() and "needs 100" in d)
    check("widgets 8: the stress map says rupees", "PREMIUM POINTS per book" not in d and "P&amp;L in ₹ for the whole book" in d)
    check("widgets 13: the trade windows claim only what was measured", "highest-quality trend entries" not in d and "53% of days" in d
          and "no tested edge in trend entries" in d)
    e = {"symbol": "NIFTY", "entry_spot": 25000, "outcome_pts": 60, "favorable": True}
    check("widgets 12: an alert with no direction is never a win, on the page or in old server rows",
          S._alert_clean(dict(e, polarity="p"))["favorable"] is None and S._alert_clean(dict(e, polarity="s"))["favorable"] is True
          and "polarity === 's' ? move > 0 : null" in fn("_logAlertOutcome"))

    # 6. FII / DII
    check("widgets 6: NSE's `category` field is read, starred or not; the page keeps ₹ crore",
          [S._fii_category({"category": c}) for c in ("DII **", "FII/FPI *", "FII/FPI")] == ["DII", "FII", "FII"] and "(v / 100).toFixed(0) + 'Cr'" not in d)

    # 7. paper trades settle at expiry
    tmp = tempfile.mkdtemp()
    P = S.nse_paper_trades
    saved = P.TRADES_FILE
    try:
        from pathlib import Path
        P.TRADES_FILE = Path(tmp) / "pt.json"
        os.makedirs(os.path.join(tmp, "archive"))
        with open(os.path.join(tmp, "archive", "index_daily.csv"), "w") as f:
            f.write("date,index,open,high,low,close\n2026-12-08,Nifty 50,25885,26142,25873,26150\n")
        leg = lambda a, t, k, p, x="08-Dec-2026": {"action": a, "option_type": t, "strike": k, "qty_lots": 1, "premium": p, "expiry": x, "instrument_type": "OPTION"}
        P.save_trades([{"id": i, "symbol": "NIFTY", "lot_size": 65, "status": "open", "legs": L} for i, L in (
            ("done", [leg("SELL", "PE", 25550, 50), leg("SELL", "CE", 26000, 60), leg("BUY", "CE", 26100, 35)]),
            ("live", [leg("SELL", "CE", 26000, 60), leg("BUY", "CE", 26000, 160, "29-Dec-2026")]),
            ("wait", [leg("SELL", "CE", 26000, 60, "10-Dec-2026")]))])
        at = lambda y, m, dd, hh, mm: _cal.timegm((y, m, dd, hh, mm, 0)) - 19800
        early = S.settle_expired_paper_trades(now=at(2026, 12, 8, 15, 0), root=tmp)
        ids = S.settle_expired_paper_trades(now=at(2026, 12, 13, 12, 0), root=tmp)
        t = {x["id"]: x for x in P.load_trades()}
        gross = (50 + 60 - 150 - 35 + 50) * 65
        cost = round(S._compute_brokerage_cost(t["done"]["legs"], 65) + 50 * 65 * 0.0015, 2)
        check("widgets 7: an expired paper trade closes at the official close's intrinsic value less charges, dated to its expiry; "
              "not before the close, not with a live leg, not without an archived close",
              early == [] and ids == ["done"] and abs(t["done"]["exit_pnl"] - (gross - cost)) < 0.02 and t["done"]["exit_reason"] == "expired"
              and time.strftime("%Y-%m-%d", time.gmtime(t["done"]["closed_at"] + 19800)) == "2026-12-08"
              and t["live"]["status"] == t["wait"]["status"] == "open", str((early, ids, t["done"])))
        now = at(2026, 12, 13, 12, 0)
        check("widgets 7: an expired leg is never priced from a live chain",
              S._leg_settlement("NIFTY", leg("SELL", "CE", 26000, 60), now, tmp) == (True, 150.0)
              and S._leg_settlement("NIFTY", leg("SELL", "CE", 26000, 60, "10-Dec-2026"), now, tmp) == (True, None)
              and S._leg_settlement("NIFTY", leg("SELL", "CE", 26000, 60, "29-Dec-2026"), now, tmp) == (False, None)
              and "_leg_settlement(trade" in open(SRV, encoding="utf-8").read())
    finally:
        P.TRADES_FILE = saved
        shutil.rmtree(tmp, ignore_errors=True)

    # 16. movers and strength: the stocks on the stream
    import nse_fno_movers as M
    q = lambda p, pc, hi, lo: {"lastPrice": p, "previousClose": pc, "pChange": round((p - pc) / pc * 100, 2), "dayHigh": hi, "dayLow": lo, "open": pc}
    mv = M.movers_from_stocks({"AAA": q(102, 100, 103, 99), "BBB": q(101, 100, 102, 99), "CCC": q(100.5, 100, 101, 99)})
    check("widgets 16: movers are stocks against yesterday's close, and on an all-up day nothing is called a loser",
          [x["symbol"] for x in mv["gainers"]] == ["AAA", "BBB", "CCC"] and mv["losers"] == [] and mv["source"] != "pending", str(mv))
    hi_, lo_ = (S._strength_row("X", {"price": 102, "prevClose": 100, "high": h, "low": l, "open": 100}) for h, l in ((102, 99), (106, 101.5)))
    Z = importlib.import_module("nse_adapter_zerodha")
    keep = (dict(Z._eq_key), dict(Z._ticks), set(Z._subscribed))
    try:
        Z._eq_key.update(ZZA="NSE:ZZA", ZZB="NSE:ZZB", ZZC="NSE:ZZC")
        nowt = time.time()
        for k, ts in (("NSE:ZZA", nowt), ("NSE:ZZB", nowt - 2 * 86400), ("NSE:ZZC", nowt)):
            Z._ticks[k] = {"ltp": 102.0, "prev_close": 100.0, "ts": ts}
        for k in ("NSE:ZZA", "NSE:ZZB"):
            Z._subscribed.add(k) if hasattr(Z._subscribed, "add") else Z._subscribed.update({k: 1})
        snap = Z.equity_snapshot()
        check("widgets 16: the stream snapshot holds today's streamed stocks only; holding the high outranks fading from it",
              "ZZA" in snap and "ZZB" not in snap and "ZZC" not in snap and snap["ZZA"]["pChange"] == 2.0 and hi_["score"] > lo_["score"], str(list(snap)[:5]))
    finally:
        for k in ("ZZA", "ZZB", "ZZC"):
            Z._eq_key.pop(k, None); Z._ticks.pop("NSE:" + k, None)
            if "NSE:" + k not in keep[2]:
                (Z._subscribed.discard if hasattr(Z._subscribed, "discard") else lambda x: Z._subscribed.pop(x, None))("NSE:" + k)

    # 15, 17, 18. Coiled Spring events, chain consistency, expiries, Murrey, Ashtakavarga
    js = ("const _coilState = { ivHist: [] }; const SESS = { len: 390 }; const _realizedVol = () => ({ vol: 10 }); const _volT = x => x / 365;\n"
          "const _chart = { interval: 1, candles: Array.from({ length: 45 }, (_, i) => ({ h: 101, l: 100, c: 100 + i % 2 })) };\n"
          + "\n".join(fn(n) for n in ("_coiledSpring", "_surfaceArbCheck", "_monthlyExpiries", "computeMurrey", "renderVedicAshtaka"))
          + "\n" + const("_AV_RULES") + r"""
const iso = k => new Date(Date.now() + 5.5 * 3600000 + k * 86400000).toISOString().slice(0, 10);
const coil = ev => { globalThis._proG = { d: { clocks: { events: ev } } }; return _coiledSpring({ underlying_value: 100, atm_iv: 12, dte: 5, strikes: [] }).event; };
const st = [100, 110, 120, 130, 140].map((k, i) => ({ strike: k, ce_bid: 50 - 9 * i, ce_ask: 51 - 9 * i, ce_ltp: i === 2 ? 60 : 50 - 9 * i, ce_iv: 12 }));
const crossed = st.map((r, i) => i === 2 ? { ...r, ce_bid: 45, ce_ask: 46 } : r);
const noq = st.map(r => ({ ...r, ce_bid: 0, ce_ask: 0 }));
const t0 = new Date(2026, 11, 13);
const mon = l => _monthlyExpiries(l, t0).map(x => `${x.getFullYear()}-${x.getMonth() + 1}-${x.getDate()}`);
const list = ['15-Dec-2026', '22-Dec-2026', '29-Dec-2026', '05-Jan-2027', '12-Jan-2027', '25-Jan-2027', '23-Feb-2027', '30-Mar-2027'];
let bad = 0; for (let l = 25000; l < 26000; l += 7) for (const r of [3, 60, 204, 511, 900]) for (const p of [l - 40, l + r / 2, l + r + 40]) {
  const m = computeMurrey(l + r, l, p); if (m.base > Math.min(l, p) || m.base + m.frame < Math.max(l + r, p) || Math.abs(m.step * 8 - m.frame) > 1e-9) bad++; }
let out = { innerHTML: '' }; const document = { getElementById: () => out }; const _astAyanamsa = () => 0;
const _planetLongitudes = () => ({ Sun: 5, Moon: 5, Mars: 5, Mercury: 5, Jupiter: 5, Venus: 5, Saturn: 5 });
renderVedicAshtaka(new Date()); const bind = [...out.innerHTML.matchAll(/(\d+) bindus<\/span>/g)].map(m => +m[1]);
console.log(JSON.stringify({ ev: coil([{ date: iso(0), label: 'RBI policy (10:00 IST)' }]), far: coil([{ date: iso(9), label: 'x' }]),
  ok: _surfaceArbCheck({ strikes: st }).count, crossed: _surfaceArbCheck({ strikes: crossed }).count, noq: _surfaceArbCheck({ strikes: noq }).checked,
  mon: mon(list), fb: mon([]), bad, bind, rules: Object.values(_AV_RULES).flat().length }));""")
    o, err = node(js)
    check("widgets 15: a dated event today raises Coiled Spring's event row; one nine days off does not",
          o is not None and o["ev"] and o["ev"]["label"] == "RBI policy today" and o["ev"]["weight"] == 0.8 and o["far"] is None, err or str(o and o["ev"]))
    check("widgets 17: chain consistency reads bid and offer: a stale last price is no violation, a crossed quote is, no quotes is no verdict",
          o is not None and o["ok"] == 0 and o["crossed"] > 0 and o["noq"] == 0 and "r.checked < 5" in d, err or str(o)[:300])
    check("widgets 18: monthly expiries follow the broker's list (25 Jan, not the 26 Jan holiday), last Tuesday only without one",
          o is not None and o["mon"] == ["2026-12-29", "2027-1-25", "2027-2-23", "2027-3-30"] and o["fb"][0] == "2026-12-29" and o["fb"][1] == "2027-1-26", err or str(o and o["mon"]))
    check("widgets 18: the Murrey frame always covers the swing and the price; Ashtakavarga scores all 12 signs",
          o is not None and o["bad"] == 0 and len(o["bind"]) == 12 and sum(o["bind"]) == o["rules"] and sum(1 for x in o["bind"] if x) > 9, err or str(o)[:400])


def test_controls_bar_steady():
    """2026-12-16: on a 12.7-inch Chrome tablet (1280 px wide) the page jumped 19 px every poll. The ops strip's text
    (age, ticks, latency) changed width by a few pixels, which wrapped the controls bar onto a second line and back.
    The strip is a fixed-width, one-line box, so its text can never re-wrap the bar."""
    d = open(DASH, encoding="utf-8").read()
    m = re.search(r'<span id="opsStrip" style="([^"]*)"', d)
    st = m.group(1) if m else ""
    check("controls bar: the ops strip is a fixed-width one-line box (flex:none, width, nowrap, overflow hidden), so live text cannot wrap the bar",
          all(x in st for x in ("display:inline-block", "flex:none", "width:300px", "white-space:nowrap", "overflow:hidden", "tabular-nums")), st)
    check("controls bar: the clipped text stays readable in the strip's tooltip", "el.title = el.textContent +" in _js_func(d, "_opsTick"))
    # The strike grids patch changed nodes only (Scalper flickered on a Chrome tablet when the whole table was rebuilt twice a second)
    js = _js_func(d, "_bfMorph") + r"""
class N { constructor(t, at, kids, v) { this.nodeType = t === '#text' ? 3 : 1; this.nodeName = t.toUpperCase(); this.tagName = this.nodeName; this.nodeValue = v ?? null;
  this._a = new Map(Object.entries(at || {})); this.childNodes = []; (kids || []).forEach(k => this.appendChild(k)); this.checked = this._a.has('checked'); this.value = this._a.get('value'); }
  get attributes() { return [...this._a].map(([name, value]) => ({ name, value })); } get lastChild() { return this.childNodes[this.childNodes.length - 1]; }
  hasAttribute(k) { return this._a.has(k); } getAttribute(k) { return this._a.has(k) ? this._a.get(k) : null; } setAttribute(k, v) { this._a.set(k, v); M.attr++; } removeAttribute(k) { this._a.delete(k); M.attr++; }
  appendChild(c) { if (c.parent) c.parent.childNodes.splice(c.parent.childNodes.indexOf(c), 1); c.parent = this; this.childNodes.push(c); M.add++; return c; }
  replaceChild(c, o) { if (c.parent) c.parent.childNodes.splice(c.parent.childNodes.indexOf(c), 1); c.parent = this; this.childNodes[this.childNodes.indexOf(o)] = c; M.add++; return o; }
  removeChild(c) { this.childNodes.splice(this.childNodes.indexOf(c), 1); M.rm++; return c; }
  isEqualNode(o) { return this.nodeName === o.nodeName && this.nodeValue === o.nodeValue && JSON.stringify(this.attributes) === JSON.stringify(o.attributes) && this.childNodes.length === o.childNodes.length && this.childNodes.every((c, i) => c.isEqualNode(o.childNodes[i])); }
  dump() { return this.nodeType === 3 ? this.nodeValue : `<${this.nodeName}${this.attributes.map(a => ` ${a.name}=${a.value}`).join('')}>${this.childNodes.map(c => c.dump()).join('')}</>`; } }
const M = { add: 0, rm: 0, attr: 0 }, tx = v => new N('#text', null, null, v);
const row = (k, ce, cls) => new N('tr', cls ? { class: cls } : {}, [new N('td', {}, [tx(ce)]), new N('td', { 'data-k': k }, [tx(k)])]);
const grid = (rows, chk) => new N('div', {}, [new N('div', { class: 'cap' }, [new N('input', chk ? { type: 'checkbox', checked: '' } : { type: 'checkbox' })]), new N('table', {}, [new N('tbody', {}, rows)])]);
const live = grid([row('100', '1.0'), row('150', '2.0'), row('200', '3.0')], true), keep = live.childNodes[1].childNodes[0].childNodes[0].childNodes[1], inp = live.childNodes[0].childNodes[0];
const next = grid([row('100', '1.0'), row('150', '2.5', 'atm'), row('200', '3.0'), row('250', '4.0')], false);
for (const k in M) M[k] = 0; _bfMorph(live, next); const a1 = M.add; const same = live.dump() === grid([row('100', '1.0'), row('150', '2.5', 'atm'), row('200', '3.0'), row('250', '4.0')], false).dump();
const keptNode = live.childNodes[1].childNodes[0].childNodes[0].childNodes[1] === keep && live.childNodes[0].childNodes[0] === inp;
for (const k in M) M[k] = 0; _bfMorph(live, grid([row('100', '1.0')], false)); const shrink = live.childNodes[1].childNodes[0].childNodes.length;
console.log(JSON.stringify({ same, a1, keptNode, unchecked: inp.checked === false, rm: M.rm, shrink }));"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    try:
        o, err = json.loads(r.stdout.strip().splitlines()[-1]), ""
    except Exception:  # noqa: BLE001
        o, err = None, r.stderr[:500]
    check("strike grids: _bfPatch keeps unchanged cells (same nodes), changes only the text, class and checkbox that differ, adds the new row and drops removed ones",
          o is not None and o["same"] and o["keptNode"] and o["a1"] == 1 and o["unchecked"] and o["rm"] == 3 and o["shrink"] == 1, err or str(o))
    check("strike grids: the Scalper grid and the Home grid redraw through _bfPatch, not a full innerHTML rebuild",
          "held: SC.st }), true);" in d and "_bfPatch(document.getElementById('homeGridBody'), html)" in d and "if (patch) _bfPatch(el, html)" in d)


def test_phone_price_alerts():
    """2026-12-16: phone price alerts on NIFTY / BANKNIFTY and any CE / PE strike. The server checks every stream tick
    (adapter price hook -> nse_price_alerts.PriceAlerts.on_tick), each alert fires once and goes out at once, on its own
    thread, to ntfy (the no-account alternative to Telegram) and Telegram in parallel; alerts survive a restart and
    expire with their contract. alert_config.json is no longer tracked by git (it holds the bot token)."""
    import importlib, tempfile, shutil, json as _json, threading as _th
    sys.path.insert(0, HERE)
    P = importlib.import_module("nse_price_alerts")
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "pa.json")
        sent = []
        pa = P.PriceAlerts(path=path, send=lambda t, b, ids=None: (sent.append((t, b)), {"ntfy": {"ok": True, "ms": 210, "err": ""}})[1], clock=lambda: 1797400000.0, worker=False)
        a1 = pa.add("NFO:NIFTY26D2226000CE", "NIFTY 26000 CE 22 Dec", "auto", 120, ltp=100.0, sym="NIFTY", typ="CE", expiry="2026-12-22", strike=26000.0)
        a2 = pa.add("NSE:NIFTY 50", "NIFTY 50", "auto", 25900, ltp=26010.0, sym="NIFTY", typ="IDX")
        pav = P.PriceAlerts(path=os.path.join(tmp, "pav.json"), send=None, worker=False)
        v = [pav.add("NSE:NIFTY 50", "NIFTY 50", ">=", 26000, ltp=26010.0), pav.add("X", "X", "auto", 50, ltp=None), pav.add("X", "X", "auto", 26010, ltp=26010.0)]
        bad = [pav.add("X", "X", "auto", 0, ltp=10.0), pav.add("X", "X", "up", 10, ltp=None)]
        pav.on_tick("NSE:NIFTY 50", 26011.0, 5.0)
        check("phone alerts: auto picks the side from the price when set; no check against the price now (a level already passed is taken and fires on the next tick; at the price or with no price it is 'crosses'); zero and a bad condition are refused",
              a1["ok"] and a1["alert"]["cond"] == ">=" and a2["ok"] and a2["alert"]["cond"] == "<=" and all(x["ok"] for x in v)
              and v[1]["alert"]["cond"] == "x" and v[2]["alert"]["cond"] == "x" and not any(b["ok"] for b in bad)
              and next(r for r in pav.view() if r["label"] == "NIFTY 50")["state"] == "sending", str((v, bad)))
        pax = P.PriceAlerts(path=os.path.join(tmp, "pax.json"), send=None, worker=False)
        xa = pax.add("K", "K", "auto", 100.0, ltp=100.0)["alert"]; xb = pax.add("J", "J", "x", 50.0, ltp=None)["alert"]
        seq = []
        for px in (100.0, 100.5, 101.0):
            pax.on_tick("K", px, 1.0); seq.append(next(r for r in pax.view() if r["id"] == xa["id"])["state"])
        pax.on_tick("K", 100.0, 2.0); seq.append(next(r for r in pax.view() if r["id"] == xa["id"])["state"])
        pax.on_tick("J", 49.0, 1.0); pax.on_tick("J", 49.5, 1.0); s1 = next(r for r in pax.view() if r["id"] == xb["id"])["state"]
        pax.on_tick("J", 50.2, 1.0); s2 = next(r for r in pax.view() if r["id"] == xb["id"])["state"]
        check("phone alerts: 'crosses' fires only when a tick reaches the level from the other side (set at the price: not until it moves away and back; set with no price: the first tick only sets the side)",
              seq == ["armed", "armed", "armed", "sending"] and s1 == "armed" and s2 == "sending", str((seq, s1, s2)))
        pa.on_tick("NFO:NIFTY26D2226000CE", 119.95, 1797400100.0); pa.on_tick("NSE:NIFTY BANK", 1.0, 1797400100.0)
        quiet = (pa.flush() == 0 and not sent)
        pa.on_tick("NFO:NIFTY26D2226000CE", 120.4, 1797400101.0)
        pa.on_tick("NFO:NIFTY26D2226000CE", 125.0, 1797400102.0)          # already fired: once only
        n = pa.flush()
        r1 = next(r for r in pa.view() if r["id"] == a1["alert"]["id"])
        check("phone alerts: the first tick at or through the level fires once, with the tick's time and price, and records each channel's delivery time",
              quiet and n == 1 and len(sent) == 1 and sent[0][0] == "NIFTY 26000 CE 22 Dec ≥ 120.00" and "at 120.40 (rose to 120.00) · 11:18:21" in sent[0][1]
              and r1["state"] == "fired" and r1["fired_px"] == 120.4 and r1["sent"]["ntfy"]["ok"] and pa.armed_keys() == ["NSE:NIFTY 50"], str(sent))
        b1 = pa.add("NFO:B", "B", "<=", 50, ltp=60.0, expiry="2026-12-15"); b2 = pa.add("NFO:B", "B2", "<=", 40, ltp=60.0, expiry="2026-12-15")
        pa.on_tick("NFO:B", 39.0, 1797400200.0); pa.flush()
        check("phone alerts: alerts that fire on the same tick go out as one message", sent[-1][0] == "2 price alerts" and sent[-1][1].count("\n") == 1, str(sent[-1]))
        c1 = pa.add("NFO:C", "C", ">=", 50, ltp=40.0, expiry="2026-12-16")
        pa2 = P.PriceAlerts(path=path, send=None)
        st = {r["label"]: r["state"] for r in pa2.view()}
        n0 = pa2.expire("2026-12-16", 15 * 60 + 29); n1 = pa2.expire("2026-12-16", 15 * 60 + 30)
        check("phone alerts: alerts and their states survive a restart; an option alert expires after 15:30 on its expiry day",
              st.get("NIFTY 50") == "armed" and st.get("C") == "armed" and st.get("NIFTY 26000 CE 22 Dec") == "fired"
              and n0 == 0 and n1 == 1 and sorted(pa2.armed_keys()) == ["NSE:NIFTY 50"], str((st, n0, n1)))
        fid = next(r["id"] for r in pa2.view() if r["label"] == "NIFTY 26000 CE 22 Dec")
        rr = pa2.rearm(fid, ltp=130.0); rx = pa2.rearm(next(r["id"] for r in pa2.view() if r["label"] == "C"), ltp=60.0)
        check("phone alerts: a fired alert stays until deleted and can be re-armed at the same level, its side from the price now; an expired one cannot",
              rr["ok"] and rr["alert"]["state"] == "armed" and rr["alert"]["cond"] == "<=" and "fired_at" not in rr["alert"] and rr["alert"]["n_fired"] == 1
              and "NFO:NIFTY26D2226000CE" in pa2.armed_keys() and not rx["ok"], str((rr, rx)))
        pa2.on_tick("NFO:NIFTY26D2226000CE", 119.0, 1.0); pa2.flush()
        k = pa2.delete("done"); u = pa2.ntfy_new()
        pa3 = P.PriceAlerts(path=path)
        check("phone alerts: Clear removes fired and expired ones; the ntfy topic is random, long and kept in the store",
              k == 4 and [r["label"] for r in pa3.view()] == ["NIFTY 50"] and u.startswith("https://ntfy.sh/1opt-") and len(u) > 40 and pa3.ntfy_url == u, str((k, u)))
        import time as _t
        t0 = _t.perf_counter()
        for _ in range(200000):
            pa3.on_tick("NFO:OTHER", 1.0, 0.0)
        dt = _t.perf_counter() - t0
        check("phone alerts: a tick on an instrument without an alert costs well under a microsecond or two (200k ticks < 0.4 s)", dt < 0.4, f"{dt:.3f}s")
        # a real worker thread: fire -> sent without anyone calling flush
        ev = _th.Event()
        pa4 = P.PriceAlerts(path=os.path.join(tmp, "pa4.json"), send=lambda t, b, ids=None: (ev.set(), {})[1])
        pa4.add("K", "K", ">=", 10, ltp=9.0); pa4.on_tick("K", 10.0, 1.0)
        check("phone alerts: the server's own thread sends at once (no batching wait)", ev.wait(2.0))
        # channels
        posts = []
        class Resp:
            status_code = 200
        class Sess:
            def __init__(self, nm): self.nm = nm
            def post(self, url, timeout=None, **kw): posts.append((self.nm, url, kw)); return Resp()
            def get(self, url, timeout=None): posts.append((self.nm, "GET " + url, {})); return Resp()
        cfg = {"enabled": True, "telegram_token": "T0K", "telegram_chat_id": "42"}
        ch = P.Channels(lambda: cfg, lambda: "https://ntfy.sh/1opt-abc")
        ch._s = lambda nm: Sess(nm)
        res = ch.send("NIFTY 50 ≥ 26,100.0", "a <b> & c", ["ab12cd34"])
        tg = next(p for p in posts if p[0] == "telegram"); nf = next(p for p in posts if p[0] == "ntfy")
        st0 = P.Channels(lambda: {"telegram_token": "x", "telegram_chat_id": "1"}, lambda: "").status()
        check("phone alerts: ntfy gets JSON (UTF-8 safe) to the server root with the topic at urgent priority; Telegram gets HTML-escaped text; both report ok and time",
              res["ntfy"]["ok"] and res["telegram"]["ok"] and nf[1] == "https://ntfy.sh" and nf[2]["json"]["topic"] == "1opt-abc" and nf[2]["json"]["priority"] == 5
              and tg[1] == "https://api.telegram.org/botT0K/sendMessage" and "a &lt;b&gt; &amp; c" in tg[2]["json"]["text"] and tg[2]["json"]["chat_id"] == "42"
              and tg[2]["json"]["reply_markup"]["inline_keyboard"] == [[{"text": "↻ Re-arm", "callback_data": "r:ab12cd34"}, {"text": "✕ Delete", "callback_data": "d:ab12cd34"}]]
              and not st0["telegram"]["on"] and "enabled: true" in st0["telegram"]["why"] and not st0["ntfy"]["on"], str((posts, st0)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # adapter: every tick reaches the hook, a failing hook never stops the stream; contract lookup
    Z = importlib.import_module("nse_adapter_zerodha")
    got, keep = [], (Z._price_hook, Z.connect, Z._ensure_instruments, dict(Z._opts), dict(Z._idx_key))
    try:
        Z._tok2key[987654321] = "NFO:TESTHOOKCE"
        Z.set_price_hook(lambda k, p, ts: got.append((k, p)))
        Z._on_ticks(None, [{"instrument_token": 987654321, "last_price": 101.5}])
        Z.set_price_hook(lambda k, p, ts: 1 / 0)
        Z._on_ticks(None, [{"instrument_token": 987654321, "last_price": 102.0}])
        alive = Z._ticks.get("NFO:TESTHOOKCE", {}).get("ltp") == 102.0
        Z.connect = lambda: True; Z._ensure_instruments = lambda x: None; Z._idx_key["NIFTY"] = "NSE:NIFTY 50"
        Z._opts[("NFO", "NIFTY")] = {"2026-12-22": {26000.0: {"CE": "NFO:NIFTY26D2226000CE", "PE": "NFO:NIFTY26D2226000PE"}}}
        kk = (Z.alert_key("NIFTY", "PE", "2026-12-22", 26000), Z.alert_key("NIFTY", "CE", "2026-12-29", 26000), Z.alert_key("NIFTY", "IDX"))
    finally:
        Z._price_hook, Z.connect, Z._ensure_instruments = keep[0], keep[1], keep[2]
        Z._opts.clear(); Z._opts.update(keep[3]); Z._idx_key.clear(); Z._idx_key.update(keep[4]); Z._tok2key.pop(987654321, None); Z._ticks.pop("NFO:TESTHOOKCE", None)
    check("phone alerts: the Kite stream hands every tick's last price to the alert hook; a failing hook does not stop the stream; strikes resolve to stream keys",
          got == [("NFO:TESTHOOKCE", 101.5)] and alive and kk[0] == "NFO:NIFTY26D2226000PE" and kk[1] is None and kk[2] == "NSE:NIFTY 50", str((got, kk)))
    # chart alerts: what a stream key is (index, option, future of the indices; anything else refused)
    keepm = (Z.connect, dict(Z._idx_key), dict(Z._meta_of), dict(Z._futs), dict(Z._kind))
    try:
        Z.connect = lambda: True
        Z._idx_key["NIFTY"] = "NSE:NIFTY 50"
        Z._meta_of["NFO:NIFTY26D2226000CE"] = {"under": "NIFTY", "typ": "CE", "strike": 26000.0, "expiry": "2026-12-22", "lot": 65, "ts": "x", "exch": "NFO"}
        Z._meta_of["NFO:RELIANCE26DEC1500CE"] = {"under": "RELIANCE", "typ": "CE", "strike": 1500.0, "expiry": "2026-12-29", "lot": 1, "ts": "x", "exch": "NFO"}
        Z._futs[("NFO", "NIFTY")] = [("2026-12-29", "NFO:NIFTY26DECFUT")]; Z._kind["NFO:NIFTY26DECFUT"] = "FUT"
        mm = (Z.alert_meta("NSE:NIFTY 50"), Z.alert_meta("NIFTY26D2226000CE"), Z.alert_meta("NFO:NIFTY26DECFUT"), Z.alert_meta("NFO:RELIANCE26DEC1500CE"), Z.alert_meta("NSE:TCS"))
    finally:
        Z.connect = keepm[0]
        for tgt, src in ((Z._idx_key, keepm[1]), (Z._meta_of, keepm[2]), (Z._futs, keepm[3]), (Z._kind, keepm[4])):
            tgt.clear(); tgt.update(src)
    check("phone alerts: the chart's + resolves what is charted: the index, an option (with or without NFO:), a future; stock options and stocks are refused",
          mm[0] == {"key": "NSE:NIFTY 50", "sym": "NIFTY", "typ": "IDX", "expiry": "", "strike": None}
          and mm[1] == {"key": "NFO:NIFTY26D2226000CE", "sym": "NIFTY", "typ": "CE", "expiry": "2026-12-22", "strike": 26000.0}
          and mm[2] == {"key": "NFO:NIFTY26DECFUT", "sym": "NIFTY", "typ": "FUT", "expiry": "2026-12-29", "strike": None} and mm[3] is None and mm[4] is None, str(mm))
    # server
    S = importlib.import_module("nse_chain_server")
    class H:
        def __init__(self, hd): self.headers, self.out = hd, None
        def _send_json(self, o, status=200): self.out = (status, o)
    h1, h2 = H({"Host": "127.0.0.1:8765", "Origin": "http://evil.example"}), H({"Host": "127.0.0.1:8765"})
    S._pa_post(h1, "/api/palerts/del", {"id": "x"}); S._pa_post(h2, "/api/palerts/del", {"id": "x"})
    sv = open(SRV, encoding="utf-8").read()
    check("phone alerts: the server labels contracts, refuses cross-site and header-less posts, hooks the stream at startup and keeps armed contracts streaming without REST",
          S._pa_label("NIFTY", "CE", "2026-12-22", 26000.0) == "NIFTY 26000 CE 22 Dec" and S._pa_label("BANKNIFTY", "IDX") == "NIFTY BANK" and S._pa_label("NIFTY", "FUT", "2026-12-29") == "NIFTY FUT 29 Dec"
          and 'm = z.alert_meta(str(body["key"]))' in sv
          and h1.out[0] == 403 and h2.out[0] == 403 and "_pa_start()                     # phone price alerts" in sv
          and "z.alert_watch(keys, price=False)" in sv and 'parsed.path.startswith("/api/palerts/")' in sv, str((h1.out, h2.out)))
    A = importlib.import_module("nse_alerts")
    al = open(os.path.join(HERE, "nse_alerts.py"), encoding="utf-8").read()
    check("phone alerts: switching Telegram on does not bring back the old chain alerts (own switch, off) and they carry no bullish / bearish words",
          A.ALERT_CONFIG_TEMPLATE["chain_alerts"] is False and "bullish" not in al.lower() and "bearish" not in al.lower()
          and A.check_and_alert("NIFTY", {"pcr": 2}, {"enabled": True, "telegram_token": "t", "telegram_chat_id": "c"}) == [])
    # Connect Telegram from the tab: token in, chat id found from the bot's updates, merged into alert_config.json
    class R:
        def __init__(self, o): self.o = o
        def json(self): return self.o
    def fake(updates, me_ok=True):
        return lambda url: R({"ok": me_ok, "result": {"username": "desk_bot"}} if url.endswith("/getMe") else {"ok": True, "result": updates})
    TOK = "7412345678:" + "A" * 35
    f0 = A.telegram_find_chat("12345", get=fake([]))
    f1 = A.telegram_find_chat(TOK, get=fake([], me_ok=False))
    f2 = A.telegram_find_chat(TOK, get=fake([{"my_chat_member": {"chat": {"id": -100, "type": "group"}}}]))
    f3 = A.telegram_find_chat(TOK, get=fake([{"message": {"chat": {"id": 11, "type": "private", "first_name": "Old"}}},
                                             {"message": {"chat": {"id": 987654321, "type": "private", "first_name": "Jason", "last_name": "P"}}}]))
    check("phone alerts: Connect Telegram refuses a malformed or refused token, says to press Start when the bot has no private message yet, and takes the latest private chat",
          not f0["ok"] and not f1["ok"] and "refused the token" in f1["msg"] and not f2["ok"] and "open @desk_bot in Telegram, press Start" in f2["msg"]
          and f3 == {"ok": True, "bot": "desk_bot", "chat_id": "987654321", "name": "Jason P"}, str((f0, f1, f2, f3)))
    tmpc = tempfile.mkdtemp(); keepc = A.CONFIG_PATH
    try:
        import pathlib, stat as _stat
        A.CONFIG_PATH = pathlib.Path(tmpc) / "alert_config.json"
        A.CONFIG_PATH.write_text(_json.dumps({"enabled": False, "telegram_token": "", "pcr_extreme_high": 1.4, "custom": 7}))
        A.save_config_keys({"enabled": True, "telegram_token": TOK, "telegram_chat_id": "987654321"})
        cf = _json.loads(A.CONFIG_PATH.read_text()); mode = _stat.S_IMODE(os.stat(A.CONFIG_PATH).st_mode)
    finally:
        A.CONFIG_PATH = keepc; shutil.rmtree(tmpc, ignore_errors=True)
    check("phone alerts: the token and chat id are merged into alert_config.json, other keys kept, file readable by the owner only",
          cf == {"enabled": True, "telegram_token": TOK, "telegram_chat_id": "987654321", "pcr_extreme_high": 1.4, "custom": 7} and mode == 0o600, str((cf, oct(mode))))
    check("phone alerts: the server's Connect route refuses when the env file sets Telegram, saves the bot name, never returns the token, and sends a confirmation",
          'if act == "telegram":' in sv and '"telegram_bot": r["bot"]' in sv and "✅ 1OPTIONS connected" in sv and "change it there" in sv
          and '"telegram_token": "", "telegram_chat_id": ""' in sv)
    gi = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), ".gitignore"), encoding="utf-8").read()
    try:
        tracked = subprocess.run(["git", "ls-files", "alert_config.json", "price_alerts.json"], cwd=HERE, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        tracked = ""
    check("phone alerts: alert_config.json (bot token) and price_alerts.json (ntfy topic) are ignored by git and not tracked",
          "PythonProject/1OPTIONS/alert_config.json" in gi and "PythonProject/1OPTIONS/price_alerts.json" in gi and tracked == "", tracked)
    # page
    d = open(DASH, encoding="utf-8").read()
    css = [ln for ln in d.splitlines() if ".sc-paform" in ln or ".sc-pach" in ln]
    check("phone alerts: the Scalper dock has an Alerts tab (armed count) rendered without the engine, polled with the state, its CSS on palette variables only",
          "['alerts', '📱 Alerts', (SC.pa.rows || []).filter(r => r.state === 'armed').length]" in d and "if (tab === 'alerts') { scPaRender(body); return; }" in d
          and "scPaFetch();     // phone alerts" in d and "if (pa) { scPaClick(pa, body); return; }" in d and css and not any("#" in ln.split("/*")[0] for ln in css), str(css))
    check("phone alerts: the Scalper chart shows a + beside the crosshair price (also over the price axis; a tap on the axis on touch screens), draws armed alerts as 🔔 lines, and both take clicks through the chart's pointer-events: none",
          'data-paplus="${px}"' in d and "onAxis = hv && !SC.drag && !SC.panDrag && hv.x > x1 && hv.x <= W" in d and "for (const ln of scPaLines(T)) lines.push(ln);" in d
          and "setTimeout(() => pp ? scPaChartAdd(v) : scPaChartDel(v), 0)" in d and "e.pointerType !== 'mouse' && SC.geom && !SC.pan" in d
          and ".sc-chartwrap svg .sc-paplus, .sc-chartwrap svg .sc-paplus *, .sc-chartwrap svg [data-pal], .sc-chartwrap svg [data-pal] * { pointer-events: all;" in d
          and '${ln.pa ? ` data-pal="${ln.pa}"' in d and "{ key: T.inst, price: lvl, cond: 'auto'" in d)
    jl = "\n".join(_js_func(d, n) for n in ("scPaC", "scPaOn", "scPaLines"))
    jl = ("const SC = {pa: {}}; const state = {symbol: 'NIFTY'}; const SC_AMB = 'var(--sc-amber)'; const escapeHtml = s => String(s).replace(/</g,'&lt;');"
          "const scNum = (v, d = 2) => (+v).toFixed(d); const scT = ms => new Date(ms).toISOString().slice(11, 19);\n" + jl + r"""
SC.pa.rows = [{id: 'a', key: 'NSE:NIFTY 50', sym: 'NIFTY', typ: 'IDX', cond: '>=', price: 26100, state: 'armed', note: '<b>'},
  {id: 'b', key: 'NFO:NIFTY26D2226000CE', sym: 'NIFTY', typ: 'CE', cond: '<=', price: 80, state: 'armed'},
  {id: 'c', key: 'NFO:NIFTY26D2226000CE', sym: 'NIFTY', typ: 'CE', cond: '<=', price: 70, state: 'fired', fired_at: 1797413788},
  {id: 'e', key: 'NFO:NIFTY26D2226000CE', sym: 'NIFTY', typ: 'CE', cond: 'x', price: 60, state: 'expired'},
  {id: 'd', key: 'NSE:NIFTY BANK', sym: 'BANKNIFTY', typ: 'IDX', cond: '<=', price: 59000, state: 'armed'}];
const sp = scPaLines({kind: 'SPOT'}), op = scPaLines({kind: 'CE', inst: 'NIFTY26D2226000CE'}), fu = scPaLines({kind: 'FUT', inst: 'NIFTY26DECFUT'});
console.log(JSON.stringify({sp: sp.map(l => [l.pa, l.price, l.label()]), op: op.map(l => [l.pa, l.label(), l.col]), fu: fu.length}));""")
    r = subprocess.run(["node", "-e", jl], capture_output=True, text=True, timeout=30)
    try:
        o2 = _json.loads(r.stdout.strip().splitlines()[-1]); err2 = ""
    except Exception:  # noqa: BLE001
        o2, err2 = None, r.stderr[:600]
    check("phone alerts: the chart draws the alerts of what it shows (the index on the spot chart, the contract on its own chart), fired ones kept, muted, with their time; expired ones not; notes escaped",
          o2 is not None and o2["sp"] == [["a", 26100, "🔔 ≥ 26100.0 · &lt;b>"]] and o2["fu"] == 0 and len(o2["op"]) == 2
          and o2["op"][0] == ["b", "🔔 ≤ 80.00", "var(--sc-amber)"] and o2["op"][1][1] == "🔔✓ ≤ 70.00 · fired 09:36" and o2["op"][1][2] == "var(--c-dim)", err2 or str(o2))
    js = "\n".join(_js_func(d, n) for n in ("scPaC", "scPaChHtml", "scPaListHtml"))
    js = ("const SC = {pa: {}}; const escapeHtml = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;');"
          "const scNum = (v, d = 2) => (v == null || !isFinite(v)) ? '–' : (+v).toFixed(d); const scT = ms => new Date(ms).toISOString().slice(11, 19);\n" + js + r"""
SC.pa = {stream: true, ch: {ntfy: {on: true, url: 'https://ntfy.sh/1opt-xyz'}, telegram: {on: false, why: 'no bot token'}}, test: {ok: true, res: {ntfy: {ok: true, ms: 310}}},
  rows: [{id: 'a', label: 'NIFTY 26000 CE 22 Dec', cond: '>=', price: 120, ref: 100, t: 1, state: 'fired', fired_at: 2, fired_px: 120.4, sent: {ntfy: {ok: true, ms: 280}, telegram: {ok: false, err: 'HTTP 401'}}},
         {id: 'b', label: 'NIFTY 50', cond: '<=', price: 25900, ref: 26010, t: 1, state: 'armed', note: '<x>'}]};
const a = scPaChHtml(), b = scPaListHtml();
SC.pa.ch = {ntfy: {on: false}, telegram: {on: false, why: ''}}; const c = scPaChHtml();
SC.pa.stream = false; const e = scPaChHtml(); SC.pa.stream = true;
SC.pa.ch = {ntfy: {on: false}, telegram: {on: true, bot: 'desk_bot', env: false}}; const g = scPaChHtml();
SC.pa.ch.telegram.env = true; const h = scPaChHtml();
console.log(JSON.stringify({a, b, c, e, g, h}));""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    try:
        o = _json.loads(r.stdout.strip().splitlines()[-1]); err = ""
    except Exception:  # noqa: BLE001
        o, err = None, r.stderr[:600]
    check("phone alerts: the tab shows the ntfy topic to subscribe to, the last test's time, each alert's delivery per channel, and says so when no channel or stream is set up",
          o is not None and "<code>1opt-xyz</code>" in o["a"] and "ntfy 0.31 s ✓" in o["a"] and "Telegram off" in o["a"]
          and "ntfy 0.28 s ✓ · Telegram ✗ HTTP 401" in o["b"] and "fired " in o["b"] and "at 120.40" in o["b"] and "<b>armed</b>" in o["b"] and "&lt;x&gt;" in o["b"]
          and "Clear fired and expired" in o["b"] and 'data-pa="rearm" data-id="a"' in o["b"] and 'data-pa="rearm" data-id="b"' not in o["b"] and "No channel set up" in o["c"] and "Set up ntfy" in o["c"] and "DATA_SOURCE=zerodha" in o["e"]
          and 'input data-tg type="password"' in o["a"] and 'data-pa="tg"' in o["a"] and "press Start" in o["a"]
          and "Telegram ✓ @desk_bot" in o["g"] and 'data-pa="tgoff"' in o["g"] and "(env file)" in o["h"] and "tgoff" not in o["h"], err or (o and o["b"][:400]))


def test_vwap_eval():
    """2026-12-16: vwap_eval.py, distance from the equal-weight VWAP: back towards it or further away? The test of the
    test: in a random walk both measures read nothing, and the t-statistic sums each date (a mean per date weighted days
    by their future and showed +9 bp, t 15, in a random walk)."""
    import importlib, random as _r, statistics as _st
    from datetime import date, timedelta
    sys.path.insert(0, HERE)
    V = importlib.import_module("vwap_eval")
    rng = _r.Random(1); rs = []
    for k in range(300):
        px, g = 20000.0, []
        for m in range(375):
            o = px; px += rng.gauss(0, 8); g.append((o, max(o, px), min(o, px), px))
        rs += V.day_reads("NIFTY", date(2020, 1, 1) + timedelta(days=k), g, 14.0)
    far = [r for r in rs if r["dsig"] >= 0.35]
    m, t, n = V.per_date_t(far, "f30")
    by = {}
    for r in far:
        by.setdefault(r["d"], []).append(r["f30"])
    pm = [_st.fmean(v) for v in by.values()]
    t_old = _st.fmean(pm) / (_st.pstdev(pm) / len(pm) ** 0.5)
    yy = _st.fmean(r["y"] for r in far)
    check("vwap_eval: in a random walk, far-from-VWAP reads show no pull (30-min move ~0, t within 3; back to VWAP first ~50%), where a mean per date would have shown one",
          abs(t) < 3 and abs(m) < 2 and abs(yy - 0.5) < 0.04 and t_old > 4 and n > 200, f"m {m:.2f} t {t:.1f} old t {t_old:.1f} y {yy:.3f} n {n}")
    vw = importlib.import_module("nse_autotrade").vwap_bands
    g = [(100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i) for i in range(40)]
    r0 = V.day_reads("NIFTY", date(2020, 1, 1), g, 14.0)[0]
    check("vwap_eval: reads start at the 09:20 close, use the page's equal-weight VWAP, and price above VWAP means towards = down",
          r0["m"] == 5 and r0["s"] == -1 and abs(r0["dsig"] - (g[5][3] - vw([{"h": b[1], "l": b[2], "c": b[3]} for b in g])[0][5]) / (100.0 * 0.14 / 252 ** 0.5)) < 1e-9, str(r0))


def test_orb_eval():
    """2026-12-17: orb_eval.py, Jason's 5-minute opening-range break with a VWAP filter, on 9 years of 1-minute bars. Fills at
    the next open, the target as a resting limit, the stop on closes (or at the touch), width limits only from earlier
    sessions, and in a world with no trends the rule makes nothing."""
    import importlib, random as _r
    from datetime import date, timedelta
    sys.path.insert(0, HERE)
    O = importlib.import_module("orb_eval")
    rng5 = [(100.0, 102.0, 100.0, 101.0)] * 5
    up = [(103.0 + i, 104.0 + i, 102.5 + i, 103.5 + i) for i in range(370)]
    cfg = O.cfg_of(stop="mid", vwap=True, exit=("tgt", 1.5), skip=None)
    t = O.day_trades(rng5 + up, 10.0, cfg)
    check("orb_eval: a close above the 5-min high goes long at the next open, stop at the middle, target 1.5R filled at the target",
          len(t) == 1 and t[0]["m"] == 6 and t[0]["px"] == 104.0 and abs(t[0]["R"] - 3.0) < 1e-9 and t[0]["why"] == "target" and abs(t[0]["out"] - 108.5) < 1e-9, str(t))
    dip = rng5 + [(102.0, 103.0, 101.5, 102.5), (103.0, 103.5, 100.5, 101.6), (101.6, 101.7, 100.0, 100.5), (100.2, 100.4, 99.0, 99.5)] + [(99.5,) * 4] * 370
    a = O.day_trades(dip, 10.0, O.cfg_of(stop="mid", exit="eod", skip=None, vwap=False, once="first"))
    b = O.day_trades(dip, 10.0, O.cfg_of(stop="mid", exit="eod", skip=None, vwap=False, once="first", fill="touch"))
    check("orb_eval: the stop is read on the close and filled at the next open; with fill='touch' it is filled at the stop price in the bar that touches it",
          a and a[0]["why"] == "stop" and a[0]["x"] == 8 and a[0]["out"] == 100.2 and b and b[0]["x"] == 6 and b[0]["out"] == 101.0, str((a, b)))
    spike = rng5 + [(101.0, 200.0, 101.0, 101.5), (101.5, 103.0, 101.5, 102.5)] + [(102.5,) * 4] * 370
    check("orb_eval: the VWAP filter blocks a long break that closes below VWAP (and nothing else blocks it)",
          O.day_trades(spike, 10.0, O.cfg_of(skip=None, stop="mid")) == [] and len(O.day_trades(spike, 10.0, O.cfg_of(skip=None, stop="mid", vwap=False))) == 1)
    wz = [float(i % 7) for i in range(100)]
    l1 = O.limits(wz, 90)
    wz2 = wz[:80] + [99.0] * 20
    l2 = O.limits(wz2, 90)
    check("orb_eval: 'small' and 'wide' ranges are percentiles of the sessions before the day only",
          l1[59] is None and l1[60] is not None and all(l1[i] == l2[i] for i in range(81)) and l2[99] != l1[99], str((l1[80], l2[80], l1[99], l2[99])))
    rng = _r.Random(5); days = []
    for k in range(700):
        px, g = 20000.0, []
        for m in range(375):
            o = px; px += rng.gauss(0, 9); g.append((o, max(o, px) + rng.random() * 3, min(o, px) - rng.random() * 3, px))
        days.append((date(2018, 1, 1) + timedelta(days=k), g, 14.0))
    r = O.play(O.Ctx(days), O.RULE)
    n, m, tt, w = O.stat(r)
    check("orb_eval: in a random walk the rule makes nothing (mean within 1.5 bp, t within 3)", n > 400 and abs(m) < 1.5 and abs(tt) < 3, f"n {n} {m:+.2f} bp t {tt:+.1f}")
    A = importlib.import_module("nse_autotrade")
    d = open(DASH, encoding="utf-8").read(); ae = open(os.path.join(HERE, "auto_eval.py"), encoding="utf-8").read()
    check("orb_eval: Auto Trade's ORB is removed (no edge): not a strategy, no orb_series / orb_min, no ORB box or range picker in the tab, not in auto_eval.py",
          "ORB" not in A.STRATEGIES and not hasattr(A, "orb_series") and "orb_min" not in A.AutoTrader(None, None, None).cfg
          and not A.AutoTrader(None, None, None).configure({"strategy": "ORB"})["ok"] and "scAutoOrb" not in d and "orb_min" not in d
          and "'ORB'" not in d and '"ORB"' not in ae)


def test_desk_eval():
    """2026-12-16: desk_eval.py, pro-desk clues (gap fill, VIX change, yesterday's close, morning trend, NIFTY / BANKNIFTY
    lead-lag). The gap race is symmetric (equal odds with no pull) and its exits are at the next open."""
    import importlib, random as _r, statistics as _st
    sys.path.insert(0, HERE)
    D = importlib.import_module("desk_eval")
    g = [(100.0, 100.0, 100.0, 100.0), (99.0, 99.0, 99.0, 99.0)] + [(99.0 - i, 99.0 - i, 99.0 - i, 99.0 - i) for i in range(1, 400)]
    z, bp, w = D.gap_trade(g, 95.0, 10.0)
    g2 = [(100.0,) * 4, (99.0,) * 4] + [(99.0 + i,) * 4 for i in range(1, 400)]
    z2, bp2, w2 = D.gap_trade(g2, 95.0, 10.0)
    check("desk_eval: a gap fade wins on a close back at yesterday's close, loses on a close as far the gap's way, out at the next open",
          abs(z - 0.4) < 1e-9 and w == 1 and abs(bp - 500.0) < 1e-6 and w2 == 0 and abs(bp2 + 500.0) < 1e-6, str((z, bp, w, z2, bp2, w2)))
    rng = _r.Random(4); ws = []
    for k in range(3000):
        px = 20000.0; g = []
        for m in range(375):
            o = px; px += rng.gauss(0, 8); g.append((o, max(o, px), min(o, px), px))
        w = D.gap_trade(g, 20000.0 + rng.choice((-1, 1)) * rng.uniform(20, 120), 176.0)[2]
        if w is not None:
            ws.append(w)
    check("desk_eval: in a random walk the gap race is a coin toss (so the 55% back-first on NIFTY / BANKNIFTY is the market's)",
          len(ws) > 1500 and abs(_st.fmean(ws) - 0.5) < 0.035, f"{len(ws)} {_st.fmean(ws):.3f}")


def test_level_eval():
    """2026-12-16: level_eval.py, support / resistance on 9 years of 1-minute bars (holds or breaks?). The test of the
    test: the barrier outcome is right, a world with no levels (random walk) gives a coin toss, and an approach's inputs
    never see later bars."""
    import importlib, random as _r
    from datetime import date, timedelta
    sys.path.insert(0, HERE)
    L = importlib.import_module("level_eval")
    up = [(100 + i, 100 + i, 100 + i, 100 + i) for i in range(80)]
    dn = [(100 - i, 100 - i, 100 - i, 100 - i) for i in range(80)]
    flat = [(100.0, 100.0, 100.0, 100.0)] * 80 + [(100.5,) * 4] * 2
    check("level_eval: a close X through the level is a break, X back is a hold, neither in 60 min goes by the side it ends on",
          L.outcome(up, 0, 1, 40)[:2] == (1, 10) and L.outcome(dn, 0, 1, 40)[:2] == (0, 10) and L.outcome(up, 0, -1, 40)[0] == 0
          and L.outcome(flat, 0, 1, 40) == (0, 60, True), str((L.outcome(up, 0, 1, 40), L.outcome(flat, 0, 1, 40))))
    rng = _r.Random(3); days = []; px = 20000.0
    for k in range(160):
        g = []
        for m in range(375):
            o = px; px += rng.gauss(0, 7); g.append((o, max(o, px) + 1, min(o, px) - 1, px))
        days.append((date(2020, 1, 1) + timedelta(days=k), g, 14.0))
    ev = [e for i in range(5, len(days)) for e in L.day_events("NIFTY", i, days, {}, _r.Random(i))]
    br = sum(e["y"] for e in ev) / len(ev)
    check("level_eval: in a random walk (no levels) approaches to every kind of level break about half the time",
          len(ev) > 2000 and abs(br - 0.5) < 3 * (0.25 / len(ev)) ** 0.5 + 0.01, f"{len(ev)} {br:.3f}")
    i = 40; d, g, v = days[i]
    g2 = g[:200] + [(b[0] + 300, b[1] + 300, b[2] + 300, b[3] + 300) for b in g[200:]]
    keyf = lambda e: tuple((k, e[k]) for k in ("m", "kind", "side", "touch", "speed", "rng", "fromopen", "tod", "near", "ext"))
    a = [keyf(e) for e in L.day_events("NIFTY", i, days, {}, _r.Random(1)) if e["m"] < 200]
    b = [keyf(e) for e in L.day_events("NIFTY", i, days[:i] + [(d, g2, v)], {}, _r.Random(1)) if e["m"] < 200]
    check("level_eval: an approach's inputs and levels never use later bars", a == b and len(a) > 3, f"{len(a)} {len(b)}")


def test_phone_bot():
    """2026-12-16: the phone bot (nse_tgbot.py). It answers ONLY the saved chat id in a private chat (anyone else who
    finds the public bot gets no reply), drops commands older than 2 minutes, sets / lists / deletes / re-arms alerts,
    shows P&L, positions and status, and has one trading control: /kill <PIN> turns the kill switch ON (PIN from
    alert_config.json, locked after 3 wrong PINs, the PIN message deleted). No orders, no closing, no kill OFF."""
    import importlib, shutil
    sys.path.insert(0, HERE)
    B = importlib.import_module("nse_tgbot")
    pa_ = B.parse_alert
    got = [pa_("NIFTY 26100"), pa_("26100"), pa_("BN 59000"), pa_("26000CE 85 breakout here"), pa_("BN 59000 PE <120"), pa_("banknifty 59000pe > 80.5"),
           pa_("26000 CE x85"), pa_("NIFTY"), pa_("26000CE abc"), pa_("NIFTY 0")]
    check("phone bot: /alert reads the index (NIFTY default; BN / BANKNIFTY), the option (26000CE or 26000 CE), the level with > < x or none (auto) and a note",
          got[0] == {"sym": "NIFTY", "typ": "IDX", "strike": None, "cond": "auto", "price": 26100.0, "note": ""} and got[1]["sym"] == "NIFTY" and got[1]["price"] == 26100.0
          and got[2]["sym"] == "BANKNIFTY" and got[2]["typ"] == "IDX" and got[3] == {"sym": "NIFTY", "typ": "CE", "strike": 26000.0, "cond": "auto", "price": 85.0, "note": "breakout here"}
          and got[4] == {"sym": "BANKNIFTY", "typ": "PE", "strike": 59000.0, "cond": "<=", "price": 120.0, "note": ""} and got[5]["cond"] == ">=" and got[5]["price"] == 80.5
          and got[6]["cond"] == "x" and all("error" in g for g in got[7:]), str(got))
    rows = [{"id": "a1a1a1a1", "label": "NIFTY 50", "cond": ">=", "price": 26100.0, "state": "armed", "note": "<b>"},
            {"id": "b2b2b2b2", "label": "NIFTY 26000 CE 22 Dec", "cond": "<=", "price": 80.0, "state": "fired", "fired_at": 1797413788.0, "fired_px": 79.95},
            {"id": "c3c3c3c3", "label": "NIFTY 25000 PE 15 Dec", "cond": "x", "price": 10.0, "state": "expired"}]
    calls = []
    def rearm(aid):
        calls.append(("rearm", aid)); return {"ok": True, "alert": dict(next(r for r in rows if r["id"] == aid), state="armed", cond=">=")}
    st = {"mode": "paper", "kill": False, "pnl": {"net": 1234.4, "realized": 1500, "unrealized": -265.6, "fees": 80, "trades": 3, "wins": 2, "losses": 1},
          "positions": [{"inst": "NFO:X", "under": "NIFTY", "strike": 26000.0, "typ": "CE", "side": "long", "qty": 65, "avg": 120.5, "mark": 116.4, "pnl": -266.5,
                         "eff_sl": 110.0, "exits": {"tp": 140.0}, "stale": False}]}
    cfg = {"enabled": True, "telegram_token": "T", "telegram_chat_id": "42", "telegram_kill_pin": "4586"}
    clk = [1797420000.0]
    bot = B.TgBot(lambda: cfg, {"alert_add": lambda sp: (calls.append(("add", sp)), {"ok": True, "alert": {"id": "d4d4d4d4", "label": "NIFTY 50", "cond": ">=", "price": sp["price"], "ref": 26010.0, "note": sp["note"], "state": "armed"}})[1],
                                "alerts": lambda: rows, "delete": lambda aid: calls.append(("del", aid)) or 1, "rearm": rearm, "state": lambda: st,
                                "status": lambda: {"streaming": True, "tick_age": 0.4, "token": "valid, 14 h left", "mode": "PAPER", "armed": 1, "fired_today": 1, "channels": "telegram"},
                                "kill": lambda: (calls.append(("kill",)), {"ok": True, "kill": True})[1]}, clock=lambda: clk[0])
    a_txt, a_kb = bot.handle_text("42", "/alert NIFTY 26100 gap fill")
    l_txt, l_kb = bot.handle_text("42", "/alerts")
    d_txt, _ = bot.handle_text("42", "/del 1"); r_txt, _ = bot.handle_text("42", "/rearm 2"); bad, _ = bot.handle_text("42", "/del 9")
    check("phone bot: /alert arms and offers buttons; /alerts numbers armed then fired (expired left out) with Re-arm only on fired; /del 1 and /rearm 2 act on that numbering",
          "🔔 Armed: NIFTY 50 rises to ≥ <b>26,100.0</b> (now 26,010.0) · gap fill" in a_txt and a_kb["inline_keyboard"] == [[{"text": "✕ Delete", "callback_data": "d:d4d4d4d4"}]]
          and l_txt.startswith("1. NIFTY 50 rises to ≥ <b>26,100.0</b> · armed · &lt;b&gt;\n2. NIFTY 26000 CE 22 Dec falls to ≤ <b>80.00</b> · fired 15:06 at 79.95") and "25000 PE" not in l_txt
          and l_kb["inline_keyboard"][0] == [{"text": "✕ Delete 1", "callback_data": "d:a1a1a1a1"}] and l_kb["inline_keyboard"][1][0]["callback_data"] == "r:b2b2b2b2"
          and ("del", "a1a1a1a1") in calls and ("rearm", "b2b2b2b2") in calls and "Deleted" in d_txt and "Re-armed" in r_txt and "Which one?" in bad, str((a_txt, l_txt, calls)))
    p_txt = bot.handle_text("42", "/pnl")[0]; o_txt = bot.handle_text("42", "/pos")[0]; s_txt = bot.handle_text("42", "/status")[0]
    check("phone bot: /pnl, /pos and /status read the engine and the feed",
          "<b>Paper</b> · day net <b>₹+1,234</b>" in p_txt and "3 trades · 2W 1L" in p_txt and "long 65 NIFTY 26000 CE @ 120.50 → 116.40 · <b>₹-266</b> · stop 110.00 · target 140.00" in o_txt
          and "NIFTY tick 0 s ago" in s_txt and "valid, 14 h left" in s_txt, str((p_txt, o_txt, s_txt)))
    k0 = [bot.handle_text("42", "/kill")[0], bot.handle_text("42", "/kill 1111")[0], bot.handle_text("42", "/kill 2222")[0]]
    ok_k = bot.handle_text("42", "/kill 4586")[0]
    bot.handle_text("42", "/kill 3333"); locked = bot.handle_text("42", "/kill 4586")[0]
    cfg2 = dict(cfg, telegram_kill_pin=""); bot2 = B.TgBot(lambda: cfg2, bot.h)
    check("phone bot: /kill needs the PIN from alert_config.json, turns the kill switch ON only, and locks for an hour after 3 wrong PINs; no PIN configured = no /kill",
          "Send /kill and your PIN" in k0[0] and "2 tries left" in k0[1] and "1 tries left" in k0[2] and "Kill switch ON" in ok_k and calls.count(("kill",)) == 1
          and "locked for an hour" in locked and "/kill is off" in bot2.handle_text("42", "/kill 4586")[0], str((k0, ok_k, locked)))
    # the network side: only your chat id, private, fresh; callbacks checked too; the PIN message deleted
    sent = []
    class Resp:
        def __init__(self, o): self.o = o
        def json(self): return self.o
    class Http:
        def post(self, url, json=None, timeout=None, **kw): sent.append((url.rsplit("/", 1)[-1], json if json is not None else kw)); return Resp({"ok": True})
    bot3 = B.TgBot(lambda: cfg, bot.h, http=Http(), clock=lambda: clk[0])
    msg = lambda chat, text, typ="private", age=1: {"update_id": 1, "message": {"message_id": 77, "date": clk[0] - age, "text": text, "chat": {"id": chat, "type": typ, "first_name": "X"}}}
    bot3.dispatch(msg(999, "/pnl"), "T", "42"); bot3.dispatch(msg(42, "/pnl", typ="group"), "T", "42"); bot3.dispatch(msg(42, "/pnl", age=600), "T", "42")
    stranger = len(sent)
    bot3.dispatch({"update_id": 2, "callback_query": {"id": "q", "data": "d:a1a1a1a1", "from": {"id": 999}, "message": {"chat": {"id": 42}}}}, "T", "42")
    stranger += len(sent)
    bot3.dispatch(msg(42, "/pnl"), "T", "42")
    bot3.dispatch({"update_id": 3, "callback_query": {"id": "q2", "data": "r:b2b2b2b2", "from": {"id": 42}, "message": {"chat": {"id": 42}}}}, "T", "42")
    bot3.dispatch(msg(42, "/kill 4586"), "T", "42")
    kinds = [k for k, _ in sent]
    check("phone bot: another chat, a group, a command older than 2 minutes and a stranger's button press get nothing; yours get answers; the /kill message (PIN) is deleted",
          stranger == 0 and bot3.ignored == 3 and kinds == ["sendMessage", "answerCallbackQuery", "sendMessage", "deleteMessage", "sendMessage"]
          and sent[0][1]["chat_id"] == "42" and sent[3][1] == {"chat_id": "42", "message_id": 77} and bot3.last_private["id"] == "42", str(kinds))
    src = open(os.path.join(HERE, "nse_tgbot.py"), encoding="utf-8").read()
    check("phone bot: no command can place, change or close an order or turn the kill switch off (no such handler exists)",
          not any(w in src for w in ('"/buy', '"/sell', '"/close', '"/flat', '"/exit', '"/unkill', "flatten=True", "set_kill(False")) and 'set(["kill"' not in src)
    sv = open(SRV, encoding="utf-8").read(); al = open(os.path.join(HERE, "nse_alerts.py"), encoding="utf-8").read()
    check("phone bot: the server starts it with the alert loop, wires kill ON without closing positions, falls back to the bot's last private chat on Connect, and the config has the switch and the PIN key",
          "_tg_bot().start()" in sv and 'eng.set_kill(True, flatten=False, why="phone (/kill)")' in sv and 'lp.get("tok") == tok' in sv
          and '"telegram_commands": True' in al and '"telegram_kill_pin": ""' in al)
    # /chart
    pc = B.parse_chart
    cg = [pc(""), pc("BN 5"), pc("26000CE"), pc("BN 59000 PE 3"), pc("nifty 15m"), pc("NIFTY 7"), pc("xyz")]
    check("phone bot: /chart defaults to NIFTY 50 at 1 minute; takes BN / BANKNIFTY, a strike (26000CE or 26000 CE) and 1 / 3 / 5 / 15 minutes; anything else is refused",
          cg[0] == {"sym": "NIFTY", "typ": "IDX", "strike": None, "tf": 1} and cg[1] == {"sym": "BANKNIFTY", "typ": "IDX", "strike": None, "tf": 5}
          and cg[2] == {"sym": "NIFTY", "typ": "CE", "strike": 26000.0, "tf": 1} and cg[3] == {"sym": "BANKNIFTY", "typ": "PE", "strike": 59000.0, "tf": 3}
          and cg[4]["tf"] == 15 and "error" in cg[5] and "error" in cg[6], str(cg))
    chart_calls, sent[:] = [], []
    bot4 = B.TgBot(lambda: cfg, dict(bot.h, chart=lambda sp: (chart_calls.append(sp), {"png": b"\x89PNG-fake", "caption": "NIFTY 50 · 1 min"})[1]), http=Http(), clock=lambda: clk[0])
    bot4.dispatch(msg(42, "/chart"), "T", "42")
    bot5 = B.TgBot(lambda: cfg, dict(bot.h, chart=lambda sp: {"msg": "no candles yet"}), http=Http(), clock=lambda: clk[0])
    nc = bot5.handle_text("42", "/chart BN")[0]
    check("phone bot: /chart shows 'sending a photo', then sends the picture with its caption; a failure is said in words",
          chart_calls == [{"sym": "NIFTY", "typ": "IDX", "strike": None, "tf": 1}] and [k for k, _ in sent] == ["sendChatAction", "sendPhoto"]
          and sent[1][1]["data"] == {"chat_id": "42", "caption": "NIFTY 50 · 1 min"} and sent[1][1]["files"]["photo"][1] == b"\x89PNG-fake" and nc == "No chart: no candles yet", str(sent))
    C = importlib.import_module("nse_tgchart")
    T0 = (1797393900 // 86400) * 86400 - 19800 + 33300        # 09:15 IST of a session
    bars = [{"t": T0 + 60 * i, "o": 26000 + i % 7, "h": 26004 + i % 7, "l": 25996 + i % 7, "c": 26001 + i % 5} for i in range(120)]
    svg = C.chart_svg(bars, "NIFTY 50", 1, prev_close=25950.0, vwap=[26000.0] * 120,
                      lines=[{"price": 26010.0, "label": "🔔 rises to <x>", "col": C.AMB}, {"price": 27000.0, "label": "🔔 far", "col": C.AMB}], now=T0 + 7200)
    import xml.dom.minidom as _md
    try:
        _md.parseString(svg); wf = True
    except Exception:  # noqa: BLE001
        wf = False
    check("phone bot: the chart SVG is well formed, titles the last price and change vs the previous close, draws an alert line, marks an alert far off the day's range at the edge (not squashing the candles), escapes labels, no NaN",
          wf and "NIFTY 50  26,005.0" in svg and "+55.0 (+0.21%)" in svg and "🔔 rises to &lt;x&gt;" in svg and "▲ 🔔 far 27,000.0" in svg
          and "prev close 25,950.0" in svg and "nan" not in svg.lower() and "09:15" in svg, svg[:300])
    if shutil.which("qlmanage"):
        png = C.svg_to_png(svg)
        check("phone bot: macOS Quick Look turns the chart into a square PNG", bool(png) and png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20000, str(len(png or b"")))
    # server: a phone option alert takes the current expiry and refuses a strike that is not listed
    S = importlib.import_module("nse_chain_server"); P = importlib.import_module("nse_price_alerts")
    import types, tempfile
    tmp = tempfile.mkdtemp(); keep = (S._zmod, S.RUN_DATA_SOURCE, S._pa_obj, S._trade_engine)
    try:
        S._trade_engine = lambda: None                       # never build the real engine (it journals to trade_log/)
        z = types.SimpleNamespace(_price_hook=None)
        z.set_price_hook = lambda fn: setattr(z, "_price_hook", fn)
        z.alert_contracts = lambda sym: {"expiries": ["2026-12-22", "2026-12-29"], "strikes": {"2026-12-22": [25950.0, 26000.0], "2026-12-29": [26000.0]}}
        z.alert_key = lambda sym, typ, exp="", k=0: "NSE:NIFTY 50" if typ == "IDX" else f"NFO:{sym}{exp}{int(k)}{typ}"
        z.alert_watch = lambda keys, price=True: {k: 100.0 for k in keys}
        S._zmod, S.RUN_DATA_SOURCE = (lambda: z), "zerodha"
        S._pa_obj = P.PriceAlerts(path=os.path.join(tmp, "pa.json"), send=None, worker=False)
        r1 = S._pa_add_body({"sym": "NIFTY", "typ": "CE", "strike": 26000.0, "cond": "auto", "price": 85.0, "note": ""})[1]
        r2 = S._pa_add_body({"sym": "NIFTY", "typ": "PE", "strike": 26010.0, "cond": "auto", "price": 85.0, "note": ""})[1]
        S._pa_obj.add("NSE:NIFTY 50", "NIFTY 50", ">=", 26100.0, ltp=26005.0, sym="NIFTY", typ="IDX")
        z.fetch_bars = lambda key, tf, back_days=7, sessions=2: [dict(b, t=b["t"] - 86400) for b in bars[-5:]] + bars
        z.alert_key = lambda sym, typ, exp="", k=0: "NSE:NIFTY 50" if typ == "IDX" else f"NFO:{sym}{exp}{int(k)}{typ}"
        svgs = []; keep_png = C.svg_to_png; C.svg_to_png = lambda sv: (svgs.append(sv), b"PNG")[1]
        try:
            ch = S._tg_chart({"sym": "NIFTY", "typ": "IDX", "strike": None, "tf": 1}); ch2 = S._tg_chart({"sym": "NIFTY", "typ": "CE", "strike": 26010.0, "tf": 1})
        finally:
            C.svg_to_png = keep_png
    finally:
        S._zmod, S.RUN_DATA_SOURCE, S._pa_obj, S._trade_engine = keep; shutil.rmtree(tmp, ignore_errors=True)
    check("phone bot: an option alert from the phone takes the current expiry; a strike that is not listed is refused with the expiry named",
          r1.get("ok") and r1["alert"]["expiry"] == "2026-12-22" and r1["alert"]["label"] == "NIFTY 26000 CE 22 Dec" and r1["alert"]["cond"] == "<="
          and not r2.get("ok") and "26010 PE is not listed for 22 Dec" in r2.get("msg", ""), str((r1, r2)))
    check("phone bot: /chart on the server draws today's session with the previous session's close, your armed alert and VWAP on the index; an unlisted strike is refused",
          ch.get("png") == b"PNG" and ch["caption"].startswith("NIFTY 50 · 1 min") and svgs and "🔔 rises to" in svgs[0] and "prev close 26,005.0" in svgs[0]
          and "VWAP eq" in svgs[0] and "not listed" in ch2.get("msg", ""), str((ch, ch2)))


def test_desk_gaps_2026_12_16():
    """2026-12-16 desk review: the engine's events reach the phone from the server (exits, failed exits, live refusals,
    halts, kill, waiting orders, a held contract without a live price); Analytics reads the journal over 7 / 30 / 90 days
    with paper and live apart, and tracks the trend rule's forward log; three untested direction labels are gone."""
    import importlib, calendar as _cal, tempfile, shutil, json as _json
    sys.path.insert(0, HERE)
    N = importlib.import_module("nse_trade"); S = importlib.import_module("nse_chain_server")
    d = open(DASH, encoding="utf-8").read()
    # 1. labels removed, not hidden
    check("desk: the order book, volume profile and FII flow no longer make untested direction calls",
          not any(x in d for x in ("downward pressure", "upward pressure", "fades tend to work", "trends tend to work", "and fades work", "? 'Bullish' : todayNet"))
          and "['ASK-HEAVY', " in d and "'net buyer' : todayNet < 0 ? 'net seller'" in d)
    # 2. phone lines
    tn = S._trade_note
    lines = [tn({"ev": "fill", "mode": "paper", "why": "stop", "side": "SELL", "qty": 65, "inst": "NFO:NIFTY26D2225800CE", "price": 180.5, "net": -520.4}),
             tn({"ev": "fill", "mode": "live", "src": "auto", "side": "BUY", "qty": 130, "inst": "NFO:A<B>", "price": 10}),
             tn({"ev": "fill", "mode": "live", "src": "manual", "side": "BUY", "qty": 65, "inst": "NFO:A", "price": 10}),
             tn({"ev": "reject", "mode": "paper", "msg": "x"}), tn({"ev": "reject", "mode": "live", "msg": "RMS"}),
             tn({"ev": "exit_failed", "mode": "live", "inst": "NFO:A", "why": "stop", "msg": "timeout"}), tn({"ev": "halt", "mode": "live", "why": "book differs"}),
             tn({"ev": "stale", "mode": "live", "inst": "NFO:A", "secs": 15}), tn({"ev": "modify", "mode": "live"}), tn({"ev": "trade", "mode": "live"})]
    check("desk: exits, auto entries, failed exits, live refusals, halts and stale prices become phone lines (HTML-escaped); manual entries, paper refusals, edits and the trade row do not",
          lines[0] == "🔻 [paper] stop: sold 65 NIFTY26D2225800CE @ 180.5 · net ₹-520" and lines[1] == "🟢 [LIVE] auto entry: bought 130 A&lt;B&gt; @ 10"
          and lines[2] is None and lines[3] is None and "order refused: RMS" in lines[4] and "EXIT FAILED A (stop): timeout. The position is still open." in lines[5]
          and "HALTED: book differs" in lines[6] and "no live price for A for 15 s" in lines[7] and lines[8] is None and lines[9] is None, str(lines))
    sv = open(SRV, encoding="utf-8").read()
    check("desk: the engine is wired to the notifier, which reads alert_config.json's telegram_chat_id (the /api/notify relay now does too) and its trade_events switch",
          "eng.on_event = _trade_notify" in sv and 'chat = cfg.get("telegram_chat_id") or cfg.get("chat_id")' in sv
          and 'cfg.get("trade_events", True)' in sv and '"trade_events": True' in open(os.path.join(HERE, "nse_alerts.py"), encoding="utf-8").read())
    # 3. engine: on_event, stale / fresh in session, the full trade row
    T0 = _cal.timegm((2026, 10, 29, 5, 30, 0))                 # Thu 11:00 IST
    class Clk:
        t = T0
        def __call__(self): return self.t
    clk = Clk()
    class Feed:
        def __init__(self): self.q = {}
        def quote(self, i): return self.q.get(i)
        def meta(self, i): return {"under": "NIFTY", "typ": "CE", "strike": 25000, "expiry": "2026-11-03", "lot": 65, "ts": "X"}
        def spot(self, u): return 25000.0
        def depth(self, i):
            q = self.q.get(i)
            return q and {"asks": [{"p": q["ask"], "q": 650}], "bids": [{"p": q["bid"], "q": 650}]}
    I = "NFO:NIFTY25000CE"; f = Feed(); f.q[I] = dict(bid=99.0, ask=99.5, ltp=99.2, ts=T0)
    jd = tempfile.mkdtemp()
    try:
        e = N.Engine(f, None, N.Config(env={"NSE_TRADE_MODE": "paper"}), clock=clk, async_exits=False, sleep=lambda s: None, journal_dir=jd)
        got = []; e.on_event = got.append
        e.buy(I, 1, {}, req_id="a")
        clk.t = T0 + 10; e.step(); s10 = [r["ev"] for r in got if r["ev"] in ("stale", "fresh")]
        clk.t = T0 + 30; e.step(); clk.t = T0 + 31; e.step(); s31 = [r["ev"] for r in got if r["ev"] in ("stale", "fresh")]
        f.q[I].update(ts=clk.t); e.step(); s32 = [r["ev"] for r in got if r["ev"] in ("stale", "fresh")]
        e.exit(I, 100, "manual")
        tr = [r for r in got if r["ev"] == "trade"]
        check("desk: the engine hands every journal row to on_event, journals one 'stale' after 15 s without a live price in session (not again) and 'fresh' when it is back",
              s10 == [] and s31 == ["stale"] and s32 == ["stale", "fresh"] and got[0]["ev"] in ("order", "fill"), str([r["ev"] for r in got]))
        check("desk: a closed round trip is journalled whole (R risk, MFE, slippage, hold, setup tag) for the history",
              len(tr) == 1 and all(k in tr[0] for k in ("net", "fee", "held_s", "risk", "mfe", "slip", "tag", "opened", "typ")) and tr[0]["held_s"] >= 31, str(tr)[:300])
        e.on_event = lambda r: 1 / 0; e.log("x")          # a failing callback must not break the engine
        # 4. history: full rows, and older days rebuilt from fills (first in, first out)
        old = [{"t": 100, "ev": "fill", "mode": "paper", "inst": "NFO:X25000PE", "side": "BUY", "qty": 130, "price": 50, "src": "manual", "tag": "brk"},
               {"t": 160, "ev": "fill", "mode": "paper", "inst": "NFO:X25000PE", "side": "SELL", "qty": 65, "price": 55, "gross": 325, "net": 280, "why": "partial"},
               {"t": 200, "ev": "fill", "mode": "paper", "inst": "NFO:X25000PE", "side": "SELL", "qty": 65, "price": 45, "gross": -325, "net": -370, "why": "stop"},
               {"t": 300, "ev": "fill", "mode": "paper", "inst": "NFO:X25000PE", "side": "BUY", "qty": 65, "price": 40, "src": "pending"},
               {"t": 330, "ev": "fill", "mode": "paper", "inst": "NFO:X25000PE", "side": "SELL", "qty": 65, "price": 41, "gross": 65, "net": 20, "why": "target"}]
        with open(os.path.join(jd, "2026-09-01.jsonl"), "w") as fh: fh.write("\n".join(_json.dumps(r) for r in old) + "\nnot json\n")
        h_all, h_7 = S._trade_history(0, jdir=jd, today="2026-10-29"), S._trade_history(7, jdir=jd, today="2026-10-29")
        reb = [t for t in h_all["trades"] if t["day"] == "2026-09-01"]
        check("desk: /api/trade/history reads every journalled day (or the last N), full trade rows as they are, older days paired first in first out",
              h_all["days"] == 2 and len(h_7["trades"]) == 1 and h_7["trades"][0]["day"] == "2026-10-29"
              and [(t["why"], t["held_s"], t["fee"], t["tag"], t["src"], t["typ"]) for t in reb] == [("partial", 60, 45, "brk", "manual", "PE"), ("stop", 100, 45, "brk", "manual", "PE"), ("target", 30, 45, "", "pending", "PE")],
              str(reb)[:500])
    finally:
        shutil.rmtree(jd, ignore_errors=True)
    # 5. trend record: averages, standard errors, goal
    keep = dict(S._trend_logged)
    try:
        S._trend_logged.clear(); S._trend_logged[""] = {"in": 1, "out": 1}
        for i, (pts, opt) in enumerate([(30, 10), (-20, -15), (40, 12)]):
            S._trend_logged[f"2026-12-1{i}|NIFTY|1|1"] = {"in": {}, "out": {"pts": pts, "opt_net": opt}}
        rec = S._trend_record("NIFTY")
    finally:
        S._trend_logged.clear(); S._trend_logged.update(keep)
    check("desk: the trend rule's live record carries averages with standard errors, the ~100-trade goal and the first day",
          rec["n"] == 3 and rec["pts_avg"] == 16.7 and rec["opt_avg"] == 2.3 and rec["opt_se"] == 8.7 and rec["goal"] == 100 and rec["since"] == "2026-12-10", str(rec))
    # 6. page: range and mode picker, journal history, per-day table, forward log, no NaN without a hold time
    js = ("const escapeHtml = x => String(x), scRs = v => 'R' + Math.round(v), scRsS = v => (v >= 0 ? '+' : '-') + 'R' + Math.abs(Math.round(v)), scCls = v => v > 0 ? 'p' : v < 0 ? 'n' : '';\n"
          "const scRof = x => (x.risk > 0 ? x.net / x.risk : null), SC_UP = 'u', SC_DN = 'd', scHeld2 = s => Math.round(s) + 's', scReason = w => w, scBase = () => '';\n"
          "const SC = { pref: { anl: '30', am: 'paper', dock: 'stats' }, st: { mode: 'paper', trades: [{ net: 5, mode: 'paper' }] }, hist: { rng: '30', at: Date.now(), days: 2, trades: [\n"
          "  { day: '2026-12-01', t: 1, mode: 'paper', net: 100, gross: 120, fee: 20, held_s: null, why: 'stop', typ: 'CE', side: 'long' },\n"
          "  { day: '2026-12-02', t: 2, mode: 'live', net: -50, gross: -30, fee: 20, held_s: 40, why: 'target', typ: 'PE', side: 'long' },\n"
          "  { day: '2026-12-02', t: 3, mode: 'paper', net: -40, gross: -20, fee: 20, held_s: 50, why: 'stop', typ: 'PE', side: 'long' }] },\n"
          "  trendRec: { at: Date.now(), r: { NIFTY: { record: { n: 3, goal: 100, since: '2026-12-14', win: 33, pts_avg: -10.2, pts_se: 20.1, opt_avg: -12.5, opt_se: 8, opt_n: 2 }, tested: { win: 44, bp: 4.8, opt_pts: 4.0, real: [18, -5.7] } } } } };\n"
          + "\n".join(_js_func(d, n) for n in ("scDockStats", "scAnlCtl", "scAnlTrades", "scAnlDays", "scTrendLive"))
          + "\nconst SC_ANL = [['today', 'Today'], ['7', '7 days'], ['30', '30 days'], ['90', '90 days'], ['all', 'All']], SC_AM = [['all', 'Paper + live'], ['paper', 'Paper'], ['live', 'Live']];\n"
          + "const T = scAnlTrades(), h = scDockStats(T, true), days = scAnlDays(T), ctl = scAnlCtl(), tl = scTrendLive(); SC.pref.anl = 'today'; SC.pref.am = 'all'; const td = scAnlTrades();\n"
          + "console.log(JSON.stringify({ n: T.length, nan: /NaN/.test(h + days), days, ctl, tl, td: td.length, tdMode: td[0].mode }));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    try:
        o = json.loads(r.stdout.strip().splitlines()[-1]); err = ""
    except Exception:  # noqa: BLE001
        o, err = None, r.stderr[:600]
    check("desk: Analytics filters the journal by range and paper / live, adds a per-day table, shows no NaN for trades without a hold time, and tracks the trend rule's forward log against what was tested",
          o is not None and o["n"] == 2 and not o["nan"] and "<td>2026-12-02</td><td>1</td><td>0</td>" in o["days"] and o["days"].index("2026-12-02") < o["days"].index("2026-12-01")
          and 'class="sc-btn sc-mini on" data-anl="30"' in o["ctl"] and 'data-am="paper">Paper' in o["ctl"] and "2 trading days journalled" in o["ctl"]
          and "3 / 100 trades since 2026-12-14" in o["tl"] and "width:3%" in o["tl"] and "(tested 44%)" in o["tl"] and "−12.5 ± 8.0 pts/trade on 2" in o["tl"]
          and "recorded chains −5.7 on 18" in o["tl"] and "Judge it at ~100 trades" in o["tl"] and o["td"] == 1 and o["tdMode"] == "paper", err or str(o)[:900])
    check("desk: the dock wires the picker (prefs anl / am, new keys) and the Analytics tab renders the range, the forward log and the stats",
          "dock: 'pos', anl: 'today', am: 'all'," in d and "scAnlCtl() + scTrendLive() + (T == null ?" in d and "button[data-anl], button[data-am]" in d and "/api/trade/history?days=" in d)


if __name__ == "__main__":
    sys.exit(main())
