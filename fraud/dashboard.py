"""Generate an offline, aggregate-only experiment dashboard."""
import json
from html import escape
from pathlib import Path

def load(name):
    return json.loads(Path(f"results/{name}.json").read_text())

def generate():
    t=load("tuned"); m=t["test"]; a=load("analysis"); r=load("replay"); s=load("shap")
    def rows(values):
        return "".join("<tr><th>"+escape(str(k))+"</th><td>"+escape(str(v))+"</td></tr>" for k,v in values)
    bars="".join(f'<div class="bar"><span>{escape(k)}</span><meter min="0" max="1" value="{v["average_precision"]}"></meter><strong>{v["average_precision"]:.3f}</strong></div>' for k,v in a["ablation"].items())
    ci=rows((k,f"{v[0]:.3f} – {v[1]:.3f}") for k,v in a["bootstrap"]["intervals"].items())
    replay=rows((w["end"],w["alerts"]) for w in r["windows"])
    shap=rows((k,f"{v:.3f}") for k,v in sorted(s["mean_abs_shap"].items(),key=lambda x:-x[1])[:8])
    drift=rows((f'{w["start_fraction"]:.0%}–{w["end_fraction"]:.0%}',", ".join(w["flagged"]) or "None") for w in load("drift")["windows"])
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fraud detection | Experiment dashboard</title>
<style>body{{font:16px system-ui;background:#101827;color:#e5edf8;max-width:1100px;margin:auto;padding:32px}}h1{{font-size:42px}}h2{{color:#89e0d0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}}section{{background:#1b283c;border:1px solid #38455a;padding:20px;border-radius:12px}}.kpi{{font-size:34px;font-weight:700}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #38455a}}.bar{{display:flex;gap:8px;align-items:center;margin:12px 0}}.bar span{{min-width:110px}}meter{{flex:1;min-width:40px}}small{{color:#aabbd0}}</style>
<header><small>ML PORTFOLIO / OFFLINE BENCHMARK</small><h1>Transaction risk scoring</h1><p>{escape(t["selected"])} · chronological test · {t["splits"][-1]["size"]:,} transactions, {t["splits"][-1]["positives"]} fraud labels</p></header>
<div class="grid"><section>Average precision<div class="kpi">{m["average_precision"]:.3f}</div></section><section>Recall<div class="kpi">{m["recall"]:.1%}</div></section><section>False alerts<div class="kpi">{m["confusion"][0][1]}</div></section><section>Illustrative cost<div class="kpi">{m["cost"]:.0f}</div></section></div>
<h2>Model evidence</h2><div class="grid"><section><h3>Feature ablation / AP</h3>{bars}</section><section><h3>95% time-block bootstrap</h3><table>{ci}</table></section><section><h3>SHAP / mean absolute raw logit</h3><table>{shap}</table></section><section><h3>PSI alerts ≥ 0.25</h3><table>{drift}</table></section></div>
<h2>Chronological replay</h2><section><p>{r["count"]} transactions · {r["positive_labels"]} fraud labels · local scoring p95 {r["p95_ms"]:.2f} ms (not HTTP latency or a throughput guarantee)</p><table><tr><th>Window end</th><th>Alerts</th></tr>{replay}</table></section>
<p><small>Exploratory research demo. Public anonymized two-day dataset; reused test period; costs are illustrative. No raw transaction records or production decisions.</small></p></html>"""
    Path("docs").mkdir(exist_ok=True)
    Path("docs/dashboard.html").write_text(page,encoding="utf-8")

if __name__=="__main__": generate()
