with open("api/main.py", "r") as f:
    api_code = f.read()

rul_endpoint = '''
@app.get("/dashboard/rul/{unit_id}")
def get_unit_rul(unit_id: int = 1):
    df = pd.read_csv("data/processed/test_FD001_processed.csv")
    unit_data = df[df["unit_id"] == unit_id][fd001_features].values
    window = unit_data[-30:].astype(np.float32)
    with torch.no_grad():
        rul_pred = float(rul_lstm(torch.tensor(window).unsqueeze(0)).item())
    return {"unit_id": unit_id, "estimated_rul_cycles": round(max(0.0, rul_pred), 1)}
'''

if "/dashboard/rul/" not in api_code:
    with open("api/main.py", "w") as f:
        f.write(api_code + rul_endpoint)

with open("frontend/index.html", "r") as f:
    html = f.read()

old_call = "refreshDashboard();"
new_call = """fetch(`${API}/dashboard/rul/1`).then(r => r.json()).then(d => updateRUL(d.estimated_rul_cycles)).catch(()=>{});
        refreshDashboard();"""

if "/dashboard/rul/1" not in html:
    html = html.replace("setInterval(refreshDashboard, 2000);", f"setInterval(() => {{ {new_call} }}, 2000);")
    with open("frontend/index.html", "w") as f:
        f.write(html)

print("Patched RUL endpoint and dashboard polling.")
