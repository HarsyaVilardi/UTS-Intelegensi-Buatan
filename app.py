"""Aplikasi Streamlit Kasus 6: prediksi negara asal mobil."""
import joblib
import pandas as pd
import streamlit as st

import fitur  # diperlukan agar pipeline tersimpan dapat dimuat

MODEL_PATH = "models/cars_origin_pipeline.joblib"

st.set_page_config(page_title="Prediksi Asal Mobil", page_icon="🚗", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

pipe, classes, rng = bundle["pipeline"], bundle["classes"], bundle["ranges"]

st.title("🚗 Prediksi Negara Asal Mobil")
st.caption(f"Model: {bundle['model_name']} · Kelas: {', '.join(classes)}")

tab_pred, tab_metrik = st.tabs(["Prediksi", "Metrik Evaluasi"])

with tab_pred:
    st.subheader("Masukkan spesifikasi mobil")
    c1, c2, c3 = st.columns(3)
    with c1:
        cyl = st.selectbox("Cylinders", [3, 4, 5, 6, 8], index=1)
        disp = st.number_input("Displacement", 50.0, 600.0, rng["Displacement"][2])
        weight = st.number_input("Weight_in_lbs", 1000, 6000, int(rng["Weight_in_lbs"][2]))
    with c2:
        hp_known = st.checkbox("Horsepower diketahui", value=True)
        hp = st.number_input("Horsepower", 30.0, 400.0, rng["Horsepower"][2],
                             disabled=not hp_known)
        mpg_known = st.checkbox("Miles_per_Gallon diketahui", value=True)
        mpg = st.number_input("Miles_per_Gallon", 5.0, 60.0, rng["Miles_per_Gallon"][2],
                              disabled=not mpg_known)
    with c3:
        acc = st.number_input("Acceleration", 5.0, 30.0, rng["Acceleration"][2])
        year = st.slider("Tahun model", 1970, 1982, rng["Model_Year"][2])

    if st.button("Prediksi", type="primary"):
        raw = pd.DataFrame([{
            "Miles_per_Gallon": mpg if mpg_known else float("nan"),
            "Cylinders": cyl, "Displacement": disp,
            "Horsepower": hp if hp_known else float("nan"),
            "Weight_in_lbs": weight, "Acceleration": acc,
            "Year": f"{year}-01-01",
        }])[bundle["raw_columns"]]
        proba = pipe.predict_proba(raw)[0]
        pred = classes[int(proba.argmax())]
        st.success(f"Prediksi negara asal: **{pred}** ({proba.max():.1%})")
        st.bar_chart(pd.Series(proba, index=classes, name="Probabilitas"))
        st.dataframe(pd.DataFrame({"Kelas": classes, "Probabilitas": proba.round(4)}),
                     hide_index=True)
        if proba.max() < 0.6:
            st.warning("Keyakinan model rendah; spesifikasi ini ambigu antar negara.")

with tab_metrik:
    m = bundle["metrics"]
    st.subheader("Hasil pada data test (dievaluasi satu kali)")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{m['accuracy']:.3f}")
    b.metric("F1 macro (metrik utama)", f"{m['f1_macro']:.3f}")
    c.metric("F1 weighted", f"{m['f1_weighted']:.3f}")
    st.write("**Confusion matrix** (baris = aktual, kolom = prediksi)")
    st.dataframe(pd.DataFrame(m["confusion_matrix"], index=classes, columns=classes))
    st.write("**Precision / Recall / F1 per kelas**")
    rep = pd.DataFrame(m["report"]).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
    st.dataframe(rep.round(3))
    st.write("**Perbandingan model (5-fold CV pada data train)**")
    st.dataframe(pd.DataFrame(bundle["cv_results"]).T.round(3))
    ab = bundle["brand_ablation"]
    st.info(f"Ablasi merek (CV F1 macro): tanpa merek {ab['tanpa_merek_f1']:.3f} vs "
            f"dengan merek {ab['dengan_merek_f1']:.3f}. Merek tidak dipakai di model "
            "final karena hampir sama dengan label (lihat laporan).")
