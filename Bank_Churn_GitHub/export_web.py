"""Build the standalone browser demo from the trusted original model bundle."""
from pathlib import Path
import json
import joblib
from app import page, FIELDS

def tree(model):
    t = model.tree_
    # Preorder traversal puts the left child immediately after its parent.
    nodes = []
    for i, f in enumerate(t.feature):
        if f < 0:
            nodes.extend([-1, float(t.value[i, 0, 1]), 0])
        else:
            assert t.children_left[i] == i + 1
            nodes.extend([int(f), float(t.threshold[i]), int(t.children_right[i])])
    return nodes

def export(model):
    if hasattr(model, 'coef_'):
        return dict(weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]))
    return dict(trees=[tree(m) for m in getattr(model, 'estimators_', [model])])

root = Path(__file__).resolve().parent
bundle = joblib.load(root/'churn_results/model.joblib')
prep = bundle['preprocessor']
scale = prep.named_transformers_['numeric'].steps[-1][1]
countries = prep.named_transformers_['geography'].steps[-1][1].categories_[0].tolist()
features = [k for k,*_ in FIELDS]
assert [s.split('__')[1] for s in prep.get_feature_names_out()] == features + [
    'HasCrCard','IsActiveMember','Gender'] + ['Geography_'+c for c in countries]
data = dict(features=features, countries=countries, mean=scale.mean_.tolist(),
            scale=scale.scale_.tolist(), models={k:export(m) for k,m in bundle['models'].items()})
html = page(bundle).decode().replace('ORIGINAL PDF METHODOLOGY','BANK CUSTOMER CHURN')
html = html.replace('<form method="post">','''<section class="result" hidden aria-live="polite" tabindex="-1"></section>
<form method="post" onsubmit="return false">''').replace('</style>', '''
.result{overflow:auto} input,select{color:#142b42} button:hover{background:#09544d}
@media(max-width:560px){main{margin:0;padding:10px}header,form,.result{padding:15px}th,td{font-size:14px;padding:5px}}
</style>''')
script = 'const data='+json.dumps(data,separators=(',',':'))+';\n'+(root/'predict.js').read_text()
(root/'index.html').write_text(html.replace('</body>', '<script>'+script+'</script></body>'),encoding='utf-8')
