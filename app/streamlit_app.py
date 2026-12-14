"""Streamlit demo: forecast a crop's yield from pre-harvest inputs.

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_yield.predict import InputError, forecast, load_model  # noqa: E402

MODEL_PATH = ROOT / "models" / "forecast_xgb.joblib"
LABELS = {"Crop": "Crop", "State": "State", "Season": "Season", "Area": "Area planted",
          "Annual_Rainfall": "Rainfall", "Crop_Year": "Year"}

st.set_page_config(page_title="Crop Yield Forecast — India", page_icon="🌾", layout="centered")
st.title("Crop yield forecast for Indian states")
st.caption("XGBoost trained on 1997–2020 state-level data, using only information known before harvest.")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m crop_yield.train --data data/yield_prediction.csv` first.")
    st.stop()

bundle = get_model()
cats = bundle["categories"]
lo, hi = bundle["year_range"]
rain_median = bundle["rainfall_by_state"]["median"]

c1, c2 = st.columns(2)
crop = c1.selectbox("Crop", cats["Crop"], index=cats["Crop"].index("Rice") if "Rice" in cats["Crop"] else 0)
state = c2.selectbox("State", cats["State"], index=cats["State"].index("Punjab") if "Punjab" in cats["State"] else 0)
season = c1.selectbox("Season", cats["Season"], index=cats["Season"].index("Kharif") if "Kharif" in cats["Season"] else 0)
year = c2.number_input("Crop year", min_value=lo, max_value=hi + 5, value=hi - 1, step=1)
area = c1.number_input("Area planted (hectares)", min_value=1.0, value=10_000.0, step=500.0)
rain = c2.number_input("Annual rainfall (mm)", min_value=0.0, value=float(rain_median[state]), step=50.0,
                       help=f"Pre-filled with {state}'s historical median.", key=f"rain_{state}")

if st.button("Forecast yield", type="primary"):
    try:
        r = forecast(bundle, Crop=crop, State=state, Season=season, Crop_Year=int(year),
                     Area=area, Annual_Rainfall=rain)
    except InputError as e:
        st.error(str(e))
    else:
        st.metric("Forecast yield", f"{r.value:,.2f}",
                  help="Same units as the dataset's Yield column (production per hectare).")
        st.write(f"**{int(r.coverage * 100)}% range:** {r.low:,.2f} – {r.high:,.2f}  "
                 f"(on 2015–2020 test data, the true yield fell inside this range about 80% of the time)")
        for w in r.warnings:
            st.warning(w)
        st.subheader("What drove this forecast")
        drivers = pd.DataFrame(
            [{"Input": LABELS.get(k, k), "Effect": f"{v:+.1f}%"} for k, v in r.drivers.items() if abs(v) >= 0.05]
        )
        st.dataframe(drivers, hide_index=True, use_container_width=True)
        st.caption("Each input's push on the forecast relative to the model's average, "
                   "from XGBoost's tree contributions. Effects multiply rather than add.")

with st.expander("About this model"):
    st.markdown(
        "- **Inputs:** crop, season, state, year, area planted and annual rainfall. "
        "Production isn't used — it's only known after harvest.\n"
        "- **Fertilizer and pesticide aren't inputs** because in this dataset they're "
        "calculated as area × a national rate, not measured.\n"
        "- **Accuracy:** about 15% median error on 2015–2020, which the model never saw in training. "
        "A crop's usual yield alone is off by about 35%.\n"
        "- **Limits:** data is state-level, and rainfall is the only weather input. "
        "Treat forecasts as planning estimates."
    )
