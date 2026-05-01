document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.querySelector('.predict-btn');
  btn.textContent = '⏳ Predicting…';
  btn.disabled = true;

  const payload = {
    age: parseInt(document.getElementById('age').value),
    gender: document.getElementById('gender').value,
    senior_citizen: parseInt(document.getElementById('senior_citizen').value),
    tenure: parseInt(document.getElementById('tenure').value),
    contract: document.getElementById('contract').value,
    payment_method: document.getElementById('payment_method').value,
    paperless_billing: document.getElementById('paperless_billing').value,
    phone_service: 'Yes',
    multiple_lines: 'No',
    internet_service: document.getElementById('internet_service').value,
    online_security: document.getElementById('online_security').value,
    online_backup: 'No',
    device_protection: 'No',
    tech_support: document.getElementById('tech_support').value,
    streaming_tv: 'No',
    streaming_movies: 'No',
    monthly_charges: parseFloat(document.getElementById('monthly_charges').value),
    total_charges: parseFloat(document.getElementById('total_charges').value),
  };

  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await resp.json();

    const box = document.getElementById('result-box');
    const label = document.getElementById('result-label');
    const details = document.getElementById('result-details');
    const bar = document.getElementById('prob-bar');

    box.style.display = 'block';
    box.className = data.churn === 1 ? 'result-churn' : 'result-nochurn';

    label.textContent = data.churn === 1
      ? `⚠️ This Customer WILL Churn (${data.probability}%)`
      : `✅ This Customer Will STAY (${data.probability}% churn risk)`;
    label.style.color = data.churn === 1 ? '#ef4444' : '#10b981';

    details.innerHTML = `
      <p style="color:#9ca3af;margin:.5rem 0;">Risk Tier: <strong style="color:white;">${data.risk_tier}</strong></p>
      ${data.top_features.length ? `
        <p style="color:#9ca3af;font-size:.85rem;margin-top:.8rem;">Top Drivers:</p>
        <ul style="list-style:none;margin-top:.4rem;">
          ${data.top_features.map(([f,v]) =>
            `<li style="font-size:.82rem;color:#d1d5db;padding:.15rem 0;">• ${f} <span style="color:#7c3aed;">(${(v*100).toFixed(2)}%)</span></li>`
          ).join('')}
        </ul>
      ` : ''}
    `;

    const prob = data.probability;
    bar.style.width = prob + '%';
    bar.style.background = prob > 70 ? 'linear-gradient(90deg,#ef4444,#fb7185)'
                         : prob > 40 ? 'linear-gradient(90deg,#f59e0b,#fbbf24)'
                                     : 'linear-gradient(90deg,#10b981,#34d399)';
  } catch(err) {
    alert('Error: ' + err.message);
  } finally {
    btn.textContent = '⚡ Predict Churn Now';
    btn.disabled = false;
  }
});
