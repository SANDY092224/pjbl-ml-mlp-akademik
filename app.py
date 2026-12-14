import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Status Akademik Mahasiswa", page_icon="🎓", layout="wide")
st.markdown("""<style>
.block-container{max-width:980px;animation:naik .7s ease both}
h1{text-align:center;letter-spacing:-.03em}
[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.25);border-radius:20px;padding:1rem;transition:transform .35s}
[data-testid="stMetric"]:hover{transform:translateY(-5px)}
.stButton button{width:100%;border-radius:980px;transition:transform .25s}
.stButton button:hover{transform:scale(1.02)}
@keyframes naik{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def muat_model():
    return joblib.load("artifacts/model_mlp_terbaik.joblib")

@st.cache_data
def muat_uji():
    df = pd.read_csv("data/data.csv", sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    X, y = df.drop(columns="Target"), df["Target"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return X_te.reset_index(drop=True), y_te.reset_index(drop=True)

model = muat_model()
X_te, y_te = muat_uji()

st.title("🎓 Klasifikasi Status Akademik Mahasiswa")
t1, t2, t3 = st.tabs(["Prediksi", "Evaluasi", "Tentang"])

with t1:
    i = st.number_input(f"Pilih data uji (1 sampai {len(X_te)})", 1, len(X_te), 1) - 1
    x = X_te.iloc[[i]].copy()
    st.caption("Ubah nilai di bawah untuk mencoba skenario lain. Fitur lain mengikuti data yang dipilih.")
    a, b = st.columns(2)
    for kol, sem in [(a, "1st"), (b, "2nd")]:
        s = "1" if sem == "1st" else "2"
        for nama, label, maks in [("enrolled", "MK diambil", 30), ("approved", "MK lulus", 30), ("grade", "Nilai rata-rata (0-20)", 20)]:
            c = f"Curricular units {sem} sem ({nama})"
            awal = x[c].iloc[0]
            v = kol.number_input(f"{label} semester {s}", 0.0, float(maks), float(awal), key=f"{c}-{i}")
            x[c] = v
    for kol, c, label in [(a, "Tuition fees up to date", "Uang kuliah lunas"),
                          (b, "Scholarship holder", "Penerima beasiswa"),
                          (a, "Debtor", "Punya tunggakan")]:
        x[c] = int(kol.toggle(label, bool(x[c].iloc[0]), key=f"{c}-{i}"))
    if st.button("Prediksi", type="primary"):
        p = model.predict_proba(x)[0]
        hasil = model.classes_[p.argmax()]
        st.subheader(f"Prediksi: {hasil}")
        for kol, kelas, nilai in zip(st.columns(3), model.classes_, p):
            kol.metric(kelas, f"{nilai:.1%}")
        if x.equals(X_te.iloc[[i]].astype(x.dtypes)):
            st.info(f"Status sebenarnya: {y_te.iloc[i]}")
        else:
            st.info("Data sudah diubah, jadi tidak dibandingkan dengan status sebenarnya.")

with t2:
    st.subheader("Hasil pada data uji")
    st.dataframe(pd.read_csv("artifacts/hasil_evaluasi_uji.csv"), hide_index=True)
    for f, judul in [("07_confusion_matrix", "Confusion matrix"), ("08_roc", "Kurva ROC"),
                     ("11_permutation_importance", "Fitur penting"), ("10_kurva_belajar", "Kurva belajar")]:
        st.subheader(judul)
        st.image(f"figures/{f}.png")

with t3:
    st.markdown("""
**Metode:** Multilayer Perceptron (64 neuron, tanh), pembanding Logistic Regression.

**Dataset:** Predict Students' Dropout and Academic Success, UCI ID 697, 4.424 data.

**Catatan:** hasil prediksi bersifat eksperimen, bukan dasar keputusan akademik.
""")
