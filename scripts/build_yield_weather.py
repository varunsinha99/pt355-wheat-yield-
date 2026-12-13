import time
import requests
import pandas as pd

DISTRICTS = {
    "Ludhiana": (30.90, 75.85), "Amritsar": (31.63, 74.87),
    "Patiala": (30.34, 76.38),  "Sangrur": (30.25, 75.84),
    "Bathinda": (30.21, 74.95), "Karnal": (29.69, 76.99),
    "Hisar": (29.15, 75.72),    "Sirsa": (29.53, 75.03),
    "Kurukshetra": (29.97, 76.88), "Rohtak": (28.90, 76.57),
    "Meerut": (28.98, 77.71),   "Bulandshahr": (28.41, 77.85),
    "Aligarh": (27.89, 78.08),  "Agra": (27.18, 78.01),
    "Bareilly": (28.37, 79.43),
}

SEASONS = {
    "2018-19": ("20181115", "20190415"),
    "2019-20": ("20191115", "20200415"),
    "2020-21": ("20201115", "20210415"),
}

def fetch_nasa_weather(lat, lon, start, end):
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=PRECTOTCORR,T2M,ALLSKY_SFC_SW_DWN"
        f"&community=AG&longitude={lon}&latitude={lat}"
        f"&start={start}&end={end}&format=JSON"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    p = r.json()["properties"]["parameter"]
    rain = [v for v in p["PRECTOTCORR"].values() if v > -900]
    temp = [v for v in p["T2M"].values() if v > -900]
    solar = [v for v in p["ALLSKY_SFC_SW_DWN"].values() if v > -900]
    return {
        "rain_mm": round(sum(rain), 2),
        "temp_mean_c": round(sum(temp) / len(temp), 2),
        "solar_rad_mj": round(sum(solar) / len(solar), 2),
    }

df = pd.read_csv("data/private/kaggle_crop.csv")
df.columns = [c.strip() for c in df.columns]
for col in ["District", "Crop", "Year", "Season"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

wheat = df[
    (df["Crop"].str.lower() == "wheat") &
    (df["Year"].isin(SEASONS.keys()))
].copy()

dist_map = {k.lower(): k for k in DISTRICTS}
wheat["field_id"] = wheat["District"].str.lower().map(dist_map)
wheat = wheat.dropna(subset=["field_id", "Yield"])

wheat = (
    wheat.groupby(["field_id", "Year"], as_index=False)["Yield"]
    .mean()
    .rename(columns={"Year": "season", "Yield": "yield"})
)

rows = []
for _, row in wheat.iterrows():
    fid, season = row["field_id"], row["season"]
    lat, lon = DISTRICTS[fid]
    start, end = SEASONS[season]
    print(f"Fetching NASA POWER weather for {fid} ({season})...")
    w = fetch_nasa_weather(lat, lon, start, end)
    rows.append({
        "field_id": fid,
        "season": season,
        "yield": round(float(row["yield"]), 4),
        **w,
    })
    time.sleep(0.3)

out = pd.DataFrame(rows)
out.to_csv("data/private/yield_weather.csv", index=False)
print(f"\nSaved {len(out)} real rows to data/private/yield_weather.csv")