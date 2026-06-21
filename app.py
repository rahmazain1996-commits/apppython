import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ----------- Page Setup -----------
st.set_page_config(
    page_title="Predictive module ",
    layout="centered"
)

# ----------- Minimal Styling -----------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 6px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------- Load Models -----------
model = joblib.load('xgb_multioutput_model2.pkl')
model_ts = joblib.load('Ts_model.pkl')
model2 = joblib.load('replacement_model2.pkl')

# ----------- Title & Description -----------
st.title("Predictive Module for Optimal Replacement Selection")

# ----------- Input Section -----------
# st.subheader("Input Parameters")

# col1, col2 = st.columns(2)
# with col1:
#     ly = st.number_input("ly (m)")
#     alpha = st.number_input("Alpha (Aspect Ratio)")
#     LL = st.number_input("LL (kN/m²)")

# with col2:
#     Fcu = st.number_input("Fcu (kg/cm²)")
#     Fy = st.number_input("Fy (MPa)")
#     weight = st.number_input("Replacement Weight (kg/kg)")
st.subheader("Input Parameters")

# أول صف فيه 3 أعمدة
col1, col2, col3 = st.columns(3)
with col1:
    ly = st.number_input("ly (m)")
with col2:
    alpha = st.number_input("Alpha (Aspect Ratio)")
with col3:
    lx = st.number_input("lx (m)")

# الصف التاني زي ما هو (2 أعمدة)
col4, col5 = st.columns(2)
with col4:
    LL = st.number_input("LL (kN/m²)")
with col5:
    Fcu = st.number_input("Fcu (kg/cm²)")

# الصف التالت زي ما هو (2 أعمدة)
col6, col7 = st.columns(2)
with col6:
    Fy = st.number_input("Fy (MPa)")
with col7:
    weight = st.number_input("Replacement Weight (kg/kg)")


# ----------- Predict Ts -----------
if st.button("Dimensioning of Slab Thickness"):
    ts = model_ts.predict([[ly, alpha, LL, Fcu, Fy, weight]])[0]
    st.session_state.ts = ts

    if ts > 0:
        ts_by_ly = ly / ts
        ts_by_ly = ts_by_ly * 1000
        st.session_state.ts_by_ly = ts_by_ly
    else:
        st.warning("'ts' must be greater than 0.")

# ----------- Always show Ts and Ts/ly -----------
if 'ts' in st.session_state:
    with st.expander(" ", expanded=True):
        ts_value = st.session_state.ts
        ts_rounded = round(ts_value / 5) * 5
        st.success(f"ts = {ts_rounded:.0f} mm")
        st.info(f"ly / ts = {st.session_state.ts_by_ly:.2f}")

# ----------- Predict Outputs -----------

import math

st.subheader("Attained Enhancement in Concrete Properties ")

# 🔹 Define units for each output (خليها فوق بحيث تبقى global)
output_units = {
    'steel content': "kg/m³",
    'fcu_enhancement_28days': "%",
    'formwork_removal_time': "days",
    'initial_deflection_short_term': "mm",
    'long_term_deflection': "mm",
    'live_load_deflection_immediate': "mm"
}

if st.button("Predict Final Outputs"):
    if 'ts_by_ly' in st.session_state:
        input_data = np.array([[st.session_state.ts_by_ly, alpha, LL, Fcu, Fy, weight]])
        prediction = model.predict(input_data)

        output_labels = list(output_units.keys())  # نستخدم نفس الـ dict عشان مايحصلش mismatch

        # Save results to session state
        st.session_state.final_prediction = dict(zip(output_labels, prediction[0]))
        st.session_state.dimensions = (ly, ly * alpha)

    else:
        st.warning("Please predict ts first.")


# ----------- Show Prediction Results if exist -----------
if 'final_prediction' in st.session_state:
    st.markdown("### 📈 Predicted Values:")

    # 🔹 Normalize dictionary of units (lowercase keys)
    normalized_units = {k.lower().strip(): v for k, v in output_units.items()}

    df_pred = pd.DataFrame(
        [
            {
                "Property": label.replace("_", " ").title(),
                "Value": (
                    f"{math.ceil(value)} {normalized_units.get(label.lower().strip(), '')}"
                    if "formwork" in label.lower()
                    else f"{value:.2f} {normalized_units.get(label.lower().strip(), '')}"
                )
            }
            for label, value in st.session_state.final_prediction.items()
        ],
        index=range(1, len(st.session_state.final_prediction) + 1)
    )

    df_pred.index.name = "No."
    st.table(df_pred)


import pandas as pd

# ----------- Selection of Replacement Types -----------
if st.button("Selection of Replacement Types"):
    list_of_tests = []
    type_names = {0: "SF", 1: "NO REPLACEMENT", 2: "MK", 3: "FA"}

    data = []

    for c in range(4):
        if c == 1:   # نتخطى NO REPLACEMENT
            continue
        fcu_val = model2.predict([[Fcu, weight, c]])[0]
        data.append({
            "Replacement Type": type_names[c],
            "Fcu28 (%)": f"{fcu_val:.2f} %",
        })
        list_of_tests.append(fcu_val)

    # إنشاء DataFrame وعرضه كجدول مع ترقيم يبدأ من 1
    df_results = pd.DataFrame(data, index=range(1, len(data)+1))
    df_results.index.name = "No."   # اسم عمود الترقيم

    st.markdown("### Optimal Pozzolanic Materials :")
    st.table(df_results)


    max_index = np.argmax(list_of_tests)
    best_type = [t for i, t in type_names.items() if i != 1][max_index]  # نستبعد NO REPLACEMENT
    best_value = list_of_tests[max_index]

    st.success(f"✅ Best enhancement is **{best_value:.2f}%** using **{best_type}**.")
# ----------- Reset Button -----------
# if st.button("Reset"):
#     st.session_state.clear()
#     st.experimental_rerun()
