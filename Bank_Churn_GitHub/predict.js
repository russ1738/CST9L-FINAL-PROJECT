// Input order follows the fitted Python ColumnTransformer.
function predict(values) {
  const x = data.features.map((key,i) => (Number(values[key])-data.mean[i])/data.scale[i]);
  x.push(+values.HasCrCard, +values.IsActiveMember, Number(values.Gender === 'Male'));
  for (const country of data.countries) x.push(Number(values.Geography === country));
  const scores = {};
  for (const [name, model] of Object.entries(data.models)) {
    if (model.weights) {
      const z = model.weights.reduce((sum,w,i) => sum+w*x[i], model.bias);
      scores[name] = 1/(1+Math.exp(-z));
    } else {
      let total = 0;
      for (const nodes of model.trees) {
        let p = 0;
        // sklearn uses float32 features for tree traversal.
        while (nodes[p] >= 0)
          p = Math.fround(x[nodes[p]]) <= nodes[p+1] ? p+3 : 3*nodes[p+2];
        total += nodes[p+1];
      }
      scores[name] = total/model.trees.length;
    }
  }
  return scores;
}
const form = document.querySelector('form');
form.addEventListener('submit', event => {
  event.preventDefault();
  const values = Object.fromEntries(new FormData(form));
  const scores = predict(values);
  const s = scores[values.model];
  const box = document.querySelector('.result');
  box.innerHTML = '<small></small><h2></h2><p>Scores of 0.50 or higher flag churn. Scores are rounded for display and are not calibrated probabilities.</p><table><thead><tr><th>Model</th><th>Score</th><th>Prediction</th></tr></thead><tbody></tbody></table>';
  box.querySelector('small').textContent = values.model;
  box.querySelector('h2').textContent = (s>=0.5?'Churn flagged':'Retention predicted')+' · '+s.toFixed(3)+' / 1.000';
  for (const [name,v] of Object.entries(scores)) {
    const row = box.querySelector('tbody').insertRow();
    for (const text of [name,v.toFixed(3),v>=0.5?'Churn':'Retained']) row.insertCell().textContent=text;
    if (name===values.model) row.style.fontWeight='bold';
  }
  box.hidden=false;
  box.focus();
  box.scrollIntoView({block:'start'});
});
