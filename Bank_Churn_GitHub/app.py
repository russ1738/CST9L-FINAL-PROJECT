"""Local-only educational demo. No customer records are stored."""
import argparse, html, math, joblib, pandas as pd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from pathlib import Path
FIELDS=[('CreditScore','Credit score',350,850,650,True),('Age','Age',18,92,40,True),('Tenure','Tenure (years)',0,10,5,True),('Balance','Balance',0,1e9,50000,False),('NumOfProducts','Number of products',1,4,2,True),('EstimatedSalary','Estimated salary',0,1e9,60000,False)]
CHOICES=[('Geography','Geography',[('France','France'),('Germany','Germany'),('Spain','Spain')]),('Gender','Gender',[('Female','Female'),('Male','Male')]),('HasCrCard','Has credit card',[('1','Yes'),('0','No')]),('IsActiveMember','Active member',[('1','Yes'),('0','No')])]
DEFAULT='Logistic Regression | SMOTE'
def predict(bundle, values):
    row={}
    for key,_,lo,hi,_,integer in FIELDS:
        val=float(values[key])
        if not math.isfinite(val) or not lo<=val<=hi or (integer and val!=int(val)): raise ValueError(f'Invalid {key}')
        row[key]=int(val) if integer else val
    for key,_,choices in CHOICES:
        v=values[key]
        if v not in dict(choices): raise ValueError(f'Invalid {key}')
        row[key]=int(v) if key in ('HasCrCard','IsActiveMember') else v
    selected=values['model']
    if selected not in bundle['models']: raise ValueError('Invalid model')
    x=bundle['preprocessor'].transform(pd.DataFrame([row]))
    scores={k:float(m.predict_proba(x)[0,1]) for k,m in bundle['models'].items()}
    return selected,scores

def page(bundle,values=None,result=None,error=None):
    values=values or {}; esc=lambda v:html.escape(str(v),quote=True)
    def select(key,label,choices,default):
        options=''.join(f'<option value="{esc(v)}"'+(' selected' if values.get(key,default)==v else '')+f'>{esc(t)}</option>' for v,t in choices)
        return f'<label>{label}<select name="{key}">{options}</select></label>'
    fields=[]
    for key,label,lo,hi,default,integer in FIELDS:
        fields.append(f'<label>{label}<input required type="number" name="{key}" min="{lo}" max="{hi}" step="{"1" if integer else "any"}" value="{esc(values.get(key,default))}"></label>')
    for key,label,choices in CHOICES: fields.append(select(key,label,choices,choices[0][0]))
    msg=''
    if result:
        chosen,scores=result; s=scores[chosen]; cls='Churn flagged' if s>=.5 else 'Retention predicted'
        rows=''.join(f'<tr><td>{esc(k)}</td><td>{v:.3f}</td><td>{"Churn" if v>=.5 else "Retained"}</td></tr>' for k,v in scores.items())
        msg=f'<section class="result"><small>{esc(chosen)}</small><h2>{cls} · {s:.3f} / 1.000</h2><p>Model score, threshold 0.50. Not a validated real-world probability.</p><table><thead><tr><th>Model</th><th>Score</th><th>Prediction</th></tr></thead><tbody>{rows}</tbody></table></section>'
    if error: msg=f'<section class="result">{esc(error)}</section>'
    model_select=select('model','Primary model',[(k,k) for k in bundle['models']],DEFAULT)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Original SMOTE churn prototype</title><style>body{{font:16px system-ui;background:#eef3f8;color:#142b42;margin:0}}main{{max-width:900px;margin:24px auto;padding:20px}}header,form,.result{{background:white;padding:24px;border-radius:14px;margin-bottom:18px}}small{{color:#116c67;font-weight:bold}}h1{{font-size:28px;margin:8px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:15px}}label{{display:flex;flex-direction:column;gap:6px;font-weight:600}}input,select,button{{font:inherit;padding:10px;border:1px solid #a4b6c7;border-radius:8px;background:white;min-width:0}}button{{background:#116c67;color:white;border:0;margin-top:20px;cursor:pointer}}.result{{border-left:6px solid #116c67}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #ddd}}footer{{font-size:14px;color:#526575}}</style></head><body><main><header><small>ORIGINAL PDF METHODOLOGY · EDUCATIONAL DEMO</small><h1>Enhancing Bank Customer Churn Prediction Using Logistic Regression and SMOTE-Based Class Balancing</h1><p>Standard Logistic Regression, Decision Tree and Random Forest, with and without training-only SMOTE.</p></header>{msg}<form method="post">{model_select}<br><div class="grid">{''.join(fields)}</div><button>Predict churn</button></form><footer>Use fictional profiles only. No records are stored. Not for real banking decisions; calibration and subgroup fairness have not been validated.</footer></main></body></html>'''.encode()

def serve(bundle,port):
    class Handler(BaseHTTPRequestHandler):
        def send(self,body,status=200):
            self.send_response(status); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self): self.send(page(bundle))
        def do_POST(self):
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=10000: raise ValueError('Invalid request size')
                values={k:v[0] for k,v in parse_qs(self.rfile.read(size).decode()).items()}; self.send(page(bundle,values,predict(bundle,values)))
            except (ValueError,KeyError,TypeError) as e: self.send(page(bundle,error=f'Check input: {e}'),400)
    print(f'Open http://127.0.0.1:{port}',flush=True); ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default=str(Path(__file__).resolve().parent/'churn_results'/'model.joblib')); p.add_argument('--port',type=int,default=8000); a=p.parse_args(); serve(joblib.load(a.model),a.port)
