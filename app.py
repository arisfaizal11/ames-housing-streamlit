from base64 import b64encode
import re

import matplotlib

matplotlib.use('Agg')  # Render grafik tanpa jendela desktop.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.ticker import FuncFormatter

from train_model import CSV_PATH, TARGET, apply_pca, evaluate_models, predict_prices, preprocess_data, train_models


FEATURES = {
    "GrLivArea": "Luas hunian di atas permukaan tanah (ft²)",
    "LotArea": "Luas tanah (ft²)",
    "OverallQual": "Skor kualitas bahan dan pengerjaan rumah (1–10)",
    "YearBuilt": "Tahun pertama rumah dibangun",
    "GarageCars": "Kapasitas garasi dalam jumlah mobil",
    "TotalBsmtSF": "Luas total ruang bawah tanah (ft²)",
}
TEAL = "#0F766E"
BLUE = "#103B43"
HEAT = sns.blend_palette(["#526986", "#F1F5F9", TEAL], as_cmap=True)


@st.cache_data
def load_data(path, modified_time):
    # Waktu perubahan berkas menjadi bagian dari kunci cache.
    return pd.read_csv(path)


def number(value):
    return f"{value:,.0f}".replace(",", ".")


def decimal(value):
    return f"{value:.2f}".replace(".", ",")


def cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        with column.container(border=True):
            st.metric(label, value)


def render_art(markup):
    """Kirim SVG lokal sebagai gambar agar tetap tampil setelah sanitasi HTML."""
    def image_tag(match):
        encoded = b64encode(match.group().encode()).decode()
        return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'

    st.html(re.sub(r"<svg\b.*?</svg>", image_tag, markup, flags=re.DOTALL))


def home(df):
    render_art("""
    <section class="hero">
      <div><small>AMES, IOWA &nbsp; / &nbsp; ANALISIS PROPERTI</small>
      <h1>Ames Housing</h1><p>Prediksi Harga Rumah Berbasis Machine Learning</p></div>
      <svg viewBox="0 0 400 216" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
        <circle cx="260" cy="101" r="94" fill="#ffffff" opacity=".08"/>
        <path d="M10 185H390M38 193H255M295 193H365" stroke="#8ab8b6"/>
        <g fill="#82b4ae"><path d="M52 180V85L22 160H80L52 85M353 180V60L323 158H382L353 60"/>
        <path d="M84 180V44L46 152H122L84 44" opacity=".55"/></g>
        <path fill="#b5d6d2" d="M83 185V92L165 32L249 92V185Z"/>
        <path fill="#7fa5a7" d="M249 92H330V185H249Z"/>
        <path fill="#224a53" stroke="#c4e3de" stroke-width="3" d="M69 97L165 23H251L346 97H249L165 34L84 97Z"/>
        <path fill="#f0f6f5" d="M83 185V99L165 38L242 99V185Z"/>
        <path fill="#153b46" d="M108 112H158V153H108Z M178 110H216V185H178Z M144 73H185V99H144Z M256 115H319V185H256Z"/>
        <path stroke="#99c0c1" stroke-width="3" d="M133 112V153M108 132H158M164 73V99M256 131H319M256 146H319M256 161H319"/>
        <path fill="#f0cf95" d="M111 115H131V130H111Z M167 76H182V96H167Z M184 116H210V138H184Z"/>
        <path fill="#699b91" d="M58 185Q67 135 92 161Q117 141 140 185Z M310 185Q335 135 351 169Q370 156 378 185Z"/>
      </svg>
    </section>""")
    _, predictions, _ = modelling_results(df)
    scores = evaluate_models(predictions)
    best = scores["RMSE (USD)"].idxmin()
    stats = [
        ("Total Dataset", number(len(df)), "M3 4H21V20H3Z M3 9H21 M3 14H21 M10 9V20"),
        ("Fitur Model", len(FEATURES), "M3 6H21 M3 12H21 M3 18H21 M8 4V8 M16 10V14 M10 16V20"),
        ("Model Regresi", len(scores), "M3 3V21H22 M6 16L11 10L15 13L21 5"),
        ("R² Terbaik", f"{scores['R²'].max():.4f}".replace(".", ","), "M4 20V13H7V20Z M11 20V8H14V20Z M18 20V3H21V20Z"),
    ]
    tiles = "".join(f'<article><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#103B43" stroke-width="1.8" aria-hidden="true"><path d="{icon}"/></svg>'
                    f'<span>{label}</span><strong>{value}</strong></article>'
                    for label, value, icon in stats)
    render_art(f'<div class="summary">{tiles}</div>')
    about, recommendation = st.columns([1.2, 1])
    with about.container(border=True):
        st.subheader("Tentang proyek")
        st.write(f"Pelajari hubungan karakteristik rumah dan harga jual di Ames, Iowa. "
                 f"Dataset memiliki {df.shape[1]} kolom dengan rata-rata harga jual "
                 f"USD {number(df[TARGET].mean())}. Bandingkan model dan coba estimasi "
                 "harga berdasarkan enam karakteristik rumah.")
    with recommendation.container(border=True):
        st.caption("MODEL REKOMENDASI")
        st.subheader(best)
        st.write(f"RMSE terendah **{usd(scores.loc[best, 'RMSE (USD)'])}** "
                 f"pada {len(predictions)} rumah uji.")
        st.button("Coba prediksi", on_click=select_page, args=("Prediksi Harga",),
                  icon=":material/arrow_forward:")
    with st.container(border=True):
        st.subheader("Alur pengerjaan")
        st.markdown("""
1. **Dataset** — Periksa isi dan kelengkapan data.
2. **EDA** — Pelajari distribusi harga dan hubungan antarfitur.
3. **Preprocessing** — Siapkan data untuk pemodelan.
4. **Reduksi PCA** — Ringkas informasi fitur ke dalam komponen utama.
5. **Modelling** — Bandingkan regresi linear, Ridge, dan Ridge dengan PCA.
6. **Evaluasi** — Ukur kinerja dengan MAE, RMSE, dan R².
7. **Prediksi** — Estimasi harga berdasarkan karakteristik rumah.
""")
    st.subheader("Tim Pengembang")
    campus, lecturer = st.columns([1.2, 1])
    with campus.container(border=True):
        st.markdown("**Universitas Pamulang**")
        st.write("Program Studi Teknik Informatika")
        st.caption("Mata Kuliah Machine Learning · Kelompok 3 · Kelas 05TPLE009")
    with lecturer.container(border=True):
        st.caption("Dosen Pengampu")
        st.markdown("**FARIZI ILHAM S. Kom., M. Kom.**")
    st.markdown("**Anggota Kelompok**")
    members = [
        ("Juan Fauzi", "241011400694"),
        ("Neneng Daniyati", "241011400695"),
        ("Aris Faizal", "241011401957"),
    ]
    for column, (name, nim) in zip(st.columns(len(members)), members):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(f"NIM {nim}")


def feature_table():
    variables = {**FEATURES, TARGET: "Harga jual rumah (USD)"}
    st.dataframe(pd.DataFrame([
        {"Kolom": key, "Peran": "Target" if key == TARGET else "Fitur",
         "Keterangan": meaning} for key, meaning in variables.items()
    ]), hide_index=True, use_container_width=True)


def dataset(df):
    st.title("Tentang Dataset")
    st.write("Sumber data berasal dari **OpenML** (house_prices versi 1). "
             "Aplikasi membaca salinan lokal di `data/ames_housing.csv`.")
    missing = df.isna().sum()
    cards([("Baris × kolom", f"{number(len(df))} × {df.shape[1]}"),
           ("Sel kosong", number(missing.sum())),
           ("Baris duplikat", number(df.duplicated().sum()))])
    st.caption("Duplikat dihitung dari seluruh kolom, termasuk Id.")
    st.subheader("Pratinjau data")
    st.dataframe(df.head(10), hide_index=True, use_container_width=True)
    st.subheader("Fitur dan target")
    feature_table()

    st.subheader("Tipe data dan nilai kosong")
    info = pd.DataFrame({"Tipe data": df.dtypes.astype(str), "Terisi": df.count(),
                         "Kosong": missing, "Kosong (%)": (100 * missing / len(df)).round(2)})
    st.dataframe(info.sort_values("Kosong", ascending=False), use_container_width=True)
    st.caption("Nilai kosong dapat menandakan fasilitas yang tidak tersedia. "
               "Belum ada nilai yang diisi atau dihapus.")
    st.subheader("Statistik deskriptif")
    stats = df.describe().T.rename(columns={"count": "Jumlah", "mean": "Rata-rata",
        "std": "Simpangan baku", "min": "Minimum", "50%": "Median", "max": "Maksimum"})
    st.dataframe(stats.round(2), use_container_width=True)
    with st.expander("Statistik kolom kategorikal"):
        st.dataframe(df.describe(include="object").T.rename(columns={
            "count": "Jumlah", "unique": "Kategori unik", "top": "Modus",
            "freq": "Frekuensi modus"}), use_container_width=True)


def show_plot(fig, explanation, price_axis=None):
    try:
        if price_axis is not None:
            price_axis.set_major_formatter(FuncFormatter(lambda value, pos: number(value)))
        for axis in fig.axes:
            axis.spines[["right", "top"]].set_visible(False)
            axis.tick_params(colors="#475569")
            if not axis.collections and axis.get_ylabel():
                axis.set_axisbelow(True)
                axis.grid(axis="y", color="#E2E8F0", linewidth=0.6)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    finally:
        plt.close(fig)
    st.write(explanation)


def preprocessing(df):
    st.title("Preprocessing")
    st.write("Siapkan fitur untuk regresi dan PCA tanpa menggunakan data testing saat fitting.")
    st.subheader("1. Pemilihan fitur")
    st.write("Enam fitur numerik mewakili luas bangunan dan tanah, kualitas, "
             "tahun pembangunan, kapasitas garasi, dan luas ruang bawah tanah. "
             "Harga jual dalam USD menjadi target prediksi.")
    feature_table()

    st.subheader("2. Pembagian data")
    if df[TARGET].isna().any():
        st.dataframe(df[[*FEATURES, TARGET]].isna().sum().to_frame("Nilai kosong"))
        st.error("Ada harga jual yang kosong. Periksa target sebelum melanjutkan.")
        return
    result = preprocess_data(df)
    train = result["X_train_imputed"]
    test = result["X_test_imputed"]
    scaled = result["X_train_scaled"]
    sizes = [len(train), len(test)]
    cards([("Training", number(len(train))), ("Testing", number(len(test)))])
    fig, ax = plt.subplots(figsize=(7, 2.2))
    bars = ax.barh(["Training", "Testing"], sizes, color=[TEAL, BLUE])
    ax.bar_label(bars, labels=[f"{n / len(df):.0%}" for n in sizes],
                 label_type="center", color="white")
    ax.set_xlabel("Jumlah rumah")
    show_plot(fig, "Data dibagi dengan random_state=42 sebelum menghitung median, "
              "rata-rata, dan simpangan baku. Data testing disisihkan untuk evaluasi.")

    st.subheader("3. Pemeriksaan dan imputasi nilai kosong")
    before = df[[*FEATURES, TARGET]].isna().sum()
    after = train.isna().sum() + test.isna().sum()
    after[TARGET] = before[TARGET]
    st.dataframe(pd.DataFrame({"Sebelum": before, "Sesudah": after}, index=before.index),
                 use_container_width=True)
    st.write("Tabel mencakup data training dan testing. SimpleImputer menggunakan "
             "median setiap fitur dari data training untuk kedua kelompok. "
             "SalePrice tetap dalam USD dan tidak diimputasi.")
    if before.sum() == 0:
        st.caption("Semua kolom terpilih sudah lengkap. Tidak ada nilai yang perlu diisi.")

    st.subheader("4. Standardisasi fitur")
    st.write("StandardScaler mengurangi setiap nilai dengan rata-rata training lalu "
             "membaginya dengan simpangan baku training. Parameter yang sama "
             "digunakan untuk data testing.")
    stats = pd.DataFrame({
        "Rerata awal": train.mean(),
        "Rerata akhir": scaled.mean(),
        "SD awal": train.std(ddof=0),
        "SD akhir": scaled.std(ddof=0),
    })
    st.dataframe(stats.round(4), use_container_width=True)
    st.caption("Statistik data training setelah imputasi, sebelum dan sesudah "
               "standardisasi. SD adalah simpangan baku populasi (ddof=0).")

    st.subheader("Pratinjau hasil preprocessing")
    st.write("**Linear Regression** menggunakan fitur setelah imputasi tanpa scaling.")
    st.dataframe(train.head().join(result["y_train"]), use_container_width=True)
    st.write("**Ridge Regression dan PCA** akan menggunakan fitur terstandardisasi.")
    st.dataframe(scaled.head().round(4).join(result["y_train"]), use_container_width=True)
    st.caption("Kedua tabel menampilkan lima rumah yang sama dari data training.")


def explore(df):
    st.title("Eksplorasi Data (EDA)")
    st.write("Eksplorasi ini menggunakan data asli.")
    price = df[TARGET]
    label = "Harga jual (USD)"

    st.subheader("Distribusi harga jual")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(price, bins=30, color=TEAL, ax=ax)
    ax.set(xlabel=label, ylabel="Jumlah rumah")
    ax.tick_params(axis="x", rotation=30)
    direction = "kanan" if price.skew() > 0 else "kiri"
    show_plot(fig, f"Distribusi condong ke {direction} dengan koefisien kemencengan "
              f"{decimal(price.skew())}. Median harga USD {number(price.median())} "
              f"dan rata-ratanya USD {number(price.mean())}.", ax.xaxis)

    st.subheader("Pencilan harga jual")
    q1, q3 = price.quantile([0.25, 0.75])
    margin = 1.5 * (q3 - q1)
    low, high = q1 - margin, q3 + margin
    fig, ax = plt.subplots(figsize=(7, 2.6))
    sns.boxplot(x=price, color=TEAL, width=0.45, ax=ax)
    ax.set_xlabel(label)
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig, f"Dengan aturan 1,5 × IQR, ada {(price > high).sum()} harga di atas "
              f"USD {number(high)} dan {(price < low).sum()} di bawah USD {number(low)}. "
              "Semua pencilan tetap disertakan.", ax.xaxis)

    st.subheader("Luas hunian dan harga jual")
    corr = df[[*FEATURES, TARGET]].corr()
    r = corr.loc["GrLivArea", TARGET]
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=df, x="GrLivArea", y=TARGET, alpha=0.5, s=24, color=BLUE, ax=ax)
    ax.set(xlabel="Luas hunian di atas tanah (ft²)", ylabel=label)
    trend = "lebih tinggi" if r > 0 else "lebih rendah"
    show_plot(fig, f"Rumah yang lebih luas cenderung memiliki harga {trend} "
              f"(korelasi Pearson {decimal(r)}). Harga tetap bervariasi pada luas yang serupa.",
              ax.yaxis)

    st.subheader("Kualitas rumah dan harga jual")
    medians = df.groupby("OverallQual")[TARGET].median()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="OverallQual", y=TARGET, color=TEAL, fliersize=3, ax=ax)
    ax.set(xlabel="Skor kualitas rumah", ylabel=label)
    show_plot(fig, f"Median harga pada skor {medians.index.min()} adalah USD "
              f"{number(medians.iloc[0])}, sedangkan pada skor {medians.index.max()} "
              f"mencapai USD {number(medians.iloc[-1])}.", ax.yaxis)

    st.subheader("Korelasi fitur dan harga jual")
    strongest = corr[TARGET].drop(TARGET).abs().idxmax()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=HEAT, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.7}, ax=ax)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    show_plot(fig, f"Di antara enam fitur, **{strongest}** memiliki korelasi linear "
              f"terkuat dengan harga jual (r = {decimal(corr.loc[strongest, TARGET])}). "
              "Korelasi tidak membuktikan hubungan sebab akibat.")

    st.subheader("Kolom dengan nilai kosong terbanyak")
    missing = df.isna().sum()
    top = missing[missing > 0].nlargest(10)
    if top.empty:
        st.info("Tidak ditemukan nilai kosong.")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=top.values, y=top.index, color=BLUE, ax=ax)
    ax.set(xlabel="Jumlah nilai kosong", ylabel="")
    show_plot(fig, f"**{top.index[0]}** memiliki nilai kosong terbanyak, yaitu "
              f"{number(top.iloc[0])} dari {number(len(df))} baris "
              f"({decimal(top.iloc[0] / len(df) * 100)}%). "
              "Periksa arti kolom sebelum menentukan cara menangani nilai kosong.")


def pca_page(df):
    st.title("Reduksi PCA")
    st.write("Principal Component Analysis (PCA) menggabungkan fitur menjadi komponen "
             "utama yang saling tegak lurus. Tujuannya adalah mengurangi jumlah dimensi "
             "sambil mempertahankan sebanyak mungkin variasi fitur.")
    st.caption("Imputasi median, standardisasi, dan PCA menggunakan parameter dari "
               "data training. SalePrice tidak masuk dalam perhitungan PCA.")

    result = apply_pca(preprocess_data(df))
    pca = result["pca"]
    train = result["X_train_pca"]
    test = result["X_test_pca"]
    ratio = pd.Series(pca.explained_variance_ratio_ * 100, index=train.columns)
    cumulative = ratio.cumsum()
    reduction = 100 * (1 - pca.n_components_ / pca.n_features_in_)
    cards([("Fitur awal", pca.n_features_in_), ("Komponen utama", pca.n_components_)])
    cards([("Reduksi dimensi", f"{decimal(reduction)}%"),
           ("Total explained variance", f"{decimal(ratio.sum())}%")])

    st.subheader("Varians yang dijelaskan setiap komponen")
    table = pd.DataFrame({"Komponen": train.columns, "Explained variance (%)": ratio,
                          "Kumulatif (%)": cumulative})
    st.dataframe(table.round(4), hide_index=True, use_container_width=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(ratio.index, ratio, color=TEAL)
    ax.bar_label(bars, labels=[f"{decimal(v)}%" for v in ratio], padding=3)
    ax.margins(y=0.15)
    ax.set_ylabel("Varians yang dijelaskan (%)")
    show_plot(fig, f"{ratio.idxmax()} menjelaskan variasi terbesar "
              f"({decimal(ratio.max())}%), sedangkan {ratio.idxmin()} "
              f"menambahkan {decimal(ratio.min())}%.")

    st.subheader("Varians kumulatif")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cumulative.index, cumulative, marker="o", color=BLUE, linewidth=2)
    ax.set(ylabel="Varians kumulatif (%)", ylim=(0, 100))
    ax.grid(axis="y", alpha=0.25)
    show_plot(fig, f"Dua komponen pertama menjelaskan {decimal(cumulative.iloc[1])}% "
              f"variasi fitur training. Dengan {len(ratio)} komponen, "
              f"{decimal(100 - ratio.sum())}% variasi tidak terwakili. "
              "Persentase ini tidak mengukur akurasi prediksi harga.")

    st.subheader("Koefisien komponen utama")
    weights = pd.DataFrame(pca.components_, index=train.columns, columns=pca.feature_names_in_)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(weights, annot=True, fmt=".2f", cmap=HEAT, center=0, ax=ax)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    strongest = weights.loc["PC1"].abs().idxmax()
    show_plot(fig, f"Pada PC1, **{strongest}** memiliki bobot absolut terbesar "
              f"({decimal(weights.loc['PC1', strongest])}). Tanda positif dan negatif "
              "menunjukkan arah kontribusi fitur terhadap skor komponen.")

    st.subheader("Pratinjau hasil PCA")
    st.caption(f"Training berukuran {train.shape} dan testing berukuran {test.shape}. "
               "Tabel menampilkan lima baris pertama data training.")
    st.dataframe(train.head().round(4), hide_index=True, use_container_width=True)


@st.cache_data(show_spinner="Melatih tiga model regresi...")
def modelling_results(df):
    prepared = preprocess_data(df)
    fitted = train_models(prepared)
    actual = prepared["y_test"]
    predictions = predict_prices(fitted, df.loc[actual.index])
    predictions.insert(0, "Harga aktual", actual)
    return fitted, predictions, len(prepared["y_train"])


def modelling_page(df):
    st.title("Modelling")
    st.write("Model regresi mempelajari hubungan antara karakteristik rumah dan harga "
             "jual dari data training. Tujuannya adalah memperkirakan harga rumah "
             "yang belum pernah dilihat model.")
    fitted, predictions, count = modelling_results(df)
    cards([("Rumah untuk training", number(count)), ("Rumah untuk testing", number(len(predictions)))])
    descriptions = {
        "Linear Regression": (
            "Imputasi median",
            "Model mencari garis hubungan linear yang meminimalkan jumlah kuadrat "
            "selisih antara harga aktual dan prediksi pada data training.",
            "satu satuan asli fitur, misalnya satu kaki persegi untuk GrLivArea"),
        "Ridge Regression": (
            "Imputasi median \u2192 StandardScaler",
            "Ridge memberi penalti pada koefisien yang besar. Alpha mengatur "
            "kekuatan penalti. Standardisasi menyamakan skala fitur sebelum pelatihan.",
            "satu simpangan baku fitur pada data training"),
        "Ridge Regression + PCA": (
            "Imputasi median \u2192 StandardScaler \u2192 PCA",
            "PCA menggabungkan fitur menjadi komponen utama. Ridge kemudian "
            "mempelajari harga dari skor komponen dengan penalti yang sama.",
            "satu unit skor komponen utama"),
    }
    st.subheader("Konfigurasi dan status pelatihan")
    models = fitted["models"]
    config = []
    for name, model in models.items():
        config.append({
            "Model": name, "Jumlah input": model.n_features_in_,
            "Alpha": str(model.get_params().get("alpha", "-")),
            "Status": "Berhasil" if hasattr(model, "coef_") else "Belum dilatih",
        })
    st.dataframe(pd.DataFrame(config), hide_index=True, use_container_width=True)
    st.info("Koefisien ketiga model tidak dapat dibandingkan langsung. Linear Regression "
            "menggunakan satuan asli, Ridge menggunakan fitur terstandardisasi, "
            "dan Ridge dengan PCA menggunakan skor komponen.")
    st.caption("Intercept adalah prediksi dalam USD ketika seluruh input model bernilai nol "
               "pada skala masing-masing.")

    for name, model in models.items():
        steps, explanation, unit = descriptions[name]
        st.subheader(name)
        st.write(explanation)
        st.caption(f"Data training \u2192 {steps} \u2192 {name.split(' +')[0]} (target SalePrice dalam USD)")
        st.metric("Intercept (USD)", f"{model.intercept_:,.2f}")
        coefficients = pd.DataFrame({"Input": model.feature_names_in_,
                                     "Koefisien (USD)": model.coef_})
        st.dataframe(coefficients.round(4), hide_index=True, use_container_width=True)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.barplot(data=coefficients, y="Input", x="Koefisien (USD)",
                    color=TEAL, errorbar=None, ax=ax)
        ax.axvline(0, color=BLUE, linewidth=1)
        ax.set_ylabel("")
        show_plot(fig, f"Setiap batang menunjukkan perubahan prediksi harga untuk kenaikan "
                  f"{unit}, dengan input lain tetap. Nilai positif menaikkan prediksi "
                  "dan nilai negatif menurunkannya.", ax.xaxis)

    st.subheader("Pratinjau prediksi data testing")
    st.write("Setiap baris menampilkan rumah yang sama untuk ketiga model. "
             "Semua harga dalam USD.")
    preview = predictions.head().copy()
    preview.insert(0, "Id", df.loc[preview.index, "Id"])
    st.dataframe(preview.round(2), hide_index=True, use_container_width=True)


def usd(value):
    return "USD " + f"{value:,.2f}".translate(str.maketrans(",.", ".,"))


def diagnostic_plots(actual, predicted):
    residual = actual - predicted
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(x=actual, y=predicted, color=TEAL, alpha=0.65, ax=ax)
    ax.plot([low, high], [low, high], "--", color=BLUE, label="Prediksi ideal")
    ax.legend()
    ax.set(xlabel="Harga aktual (USD)", ylabel="Prediksi (USD)")
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig, f"Di bawah diagonal, prediksi terlalu rendah ({(residual > 0).sum()} rumah). "
              f"Di atas diagonal, prediksi terlalu tinggi ({(residual < 0).sum()} rumah).")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(x=predicted, y=residual, color=BLUE, alpha=0.65, ax=ax)
    ax.axhline(0, color=TEAL, linestyle="--")
    ax.set(xlabel="Prediksi (USD)", ylabel="Residual (USD)")
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig, f"Titik terjauh dari garis nol memiliki kesalahan absolut "
              f"{usd(residual.abs().max())}.", ax.yaxis)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(x=residual, bins=30, color=TEAL, ax=ax)
    ax.axvline(0, color=BLUE, linestyle="--")
    ax.set(xlabel="Residual (USD)", ylabel="Jumlah rumah")
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig, f"Median residual {usd(residual.median())}. Separuh tengah residual "
              f"berada antara {usd(residual.quantile(.25))} dan {usd(residual.quantile(.75))}.",
              ax.xaxis)


def evaluation_page(df):
    st.title("Evaluasi Model")
    fitted, predictions, _ = modelling_results(df)
    actual = predictions["Harga aktual"]
    scores = evaluate_models(predictions)
    st.write(f"Evaluasi mengukur kedekatan prediksi dengan harga jual aktual pada "
             f"{len(actual)} rumah testing yang sama. Rumah ini tidak digunakan saat pelatihan.")
    with st.expander("Rumus dan interpretasi metrik", expanded=True):
        st.write("Untuk n rumah, y adalah harga aktual, ŷ adalah prediksi, dan "
                 "ȳ adalah rata-rata harga aktual data testing.")
        st.latex(r"MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|")
        st.write("Mean Absolute Error adalah rata-rata besar kesalahan dalam USD. "
                 "Semakin rendah, semakin kecil selisih absolut rata-rata.")
        st.latex(r"RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}")
        st.write("Root Mean Squared Error juga dalam USD. Penguadratan memberi bobot "
                 "lebih tinggi pada kesalahan besar, sehingga RMSE terendah menjadi acuan utama.")
        st.latex(r"R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}")
        st.write("R² mengukur seberapa baik model menjelaskan variasi harga. "
                 "Nilai 1 berarti prediksi sempurna, 0 setara dengan menebak rata-rata "
                 "harga testing berdasarkan galat kuadrat, dan nilai negatif lebih buruk.")

    st.subheader("Perbandingan performa")
    st.dataframe(scores.round({"MAE (USD)": 2, "RMSE (USD)": 2, "R²": 6}).reset_index(),
                 hide_index=True, use_container_width=True)
    mae, rmse, r2 = scores.columns
    winners = {mae: scores[mae].idxmin(), rmse: scores[rmse].idxmin(), r2: scores[r2].idxmax()}
    for col, (metric, winner) in zip(st.columns(3), winners.items()):
        value = scores.loc[winner, metric]
        with col.container(border=True):
            direction = "tertinggi" if metric == r2 else "terendah"
            st.metric(f"{metric} {direction}", f"{value:.6f}" if metric == r2 else usd(value))
            st.write(winner)

    for metric, winner in winners.items():
        values = scores[metric]
        fig, ax = plt.subplots(figsize=(7, 3))
        bars = ax.barh(values.index, values, color=[
            TEAL if name == winner else BLUE for name in values.index])
        ax.invert_yaxis()
        labels = [f"{v:.6f}" if metric == r2 else decimal(v) for v in values]
        ax.bar_label(bars, labels=labels, padding=4)
        ax.set_xlabel(metric)
        ax.set_xlim(0, 1 if metric == r2 else values.max() * 1.32)
        gap = values.max() - values.min()
        spread = f"{gap:.6f}" if metric == r2 else usd(gap)
        show_plot(fig, f"{winner} unggul pada {metric}. Selisih nilai tertinggi "
                  f"dan terendah adalah {spread}.")

    st.subheader("Analisis residual")
    st.write("Residual = harga aktual dikurangi harga prediksi (USD). "
             "Residual positif berarti harga diprediksi terlalu rendah, negatif berarti "
             "terlalu tinggi, dan nol berarti prediksi tepat.")
    for tab, name in zip(st.tabs(list(scores.index)), scores.index):
        with tab:
            diagnostic_plots(actual, predictions[name])

    st.subheader("Sepuluh kesalahan absolut terbesar")
    selected = st.selectbox("Model untuk tabel kesalahan", list(scores.index),
                            index=scores.index.get_loc(winners[rmse]))
    residual = actual - predictions[selected]
    errors = pd.DataFrame({
        "Id": df.loc[actual.index, "Id"], "Aktual (USD)": actual,
        "Prediksi (USD)": predictions[selected], "Residual (USD)": residual,
        "Kesalahan absolut (USD)": residual.abs(),
    })
    st.dataframe(errors.nlargest(10, "Kesalahan absolut (USD)").round(2),
                 hide_index=True, use_container_width=True)

    st.subheader("Kesimpulan")
    st.success(f"Pilihan berdasarkan RMSE adalah {winners[rmse]} "
               f"({usd(scores[rmse].min())}). R² tertinggi diperoleh "
               f"{winners[r2]} ({scores[r2].max():.6f}).")
    if winners[mae] != winners[rmse]:
        worst = predictions.drop(columns="Harga aktual").sub(actual, axis=0).abs().max()
        st.write(f"**{winners[mae]}** memiliki MAE terendah ({usd(scores[mae].min())}). "
                 f"Namun, kesalahan terbesarnya mencapai {usd(worst[winners[mae]])}, "
                 f"sedangkan pada {winners[rmse]} sebesar {usd(worst[winners[rmse]])}. "
                 "MAE memberi bobot linear pada selisih absolut. RMSE lebih peka terhadap "
                 "kesalahan besar, sehingga urutan model bisa berbeda.")

    linear, ridge, reduced = scores.index
    pca = fitted["pca"]
    def metric_change(model, baseline, metric):
        difference = scores.loc[model, metric] - scores.loc[baseline, metric]
        if difference == 0:
            return "tetap"
        direction = "naik" if difference > 0 else "turun"
        return f"{direction} {usd(abs(difference))}"

    st.write("**Linear Regression** mempertahankan koefisien dalam satuan asli sehingga "
             "mudah ditafsirkan. Dibanding Ridge, "
             f"RMSE {metric_change(linear, ridge, rmse)} dan MAE {metric_change(linear, ridge, mae)}.")
    st.write(f"**Ridge Regression** dengan alpha {fitted['models'][ridge].alpha} "
             "membatasi besarnya koefisien pada fitur terstandardisasi. "
             f"Dibanding regresi linear, MAE {metric_change(ridge, linear, mae)} "
             f"dan RMSE {metric_change(ridge, linear, rmse)}.")
    st.write(f"**Ridge Regression + PCA** merangkum {pca.n_features_in_} fitur menjadi "
             f"{pca.n_components_} komponen. Dibanding Ridge tanpa PCA, RMSE "
             f"{metric_change(reduced, ridge, rmse)} dan MAE {metric_change(reduced, ridge, mae)}. "
             "Koefisien komponen lebih sulit dikaitkan dengan satu fitur rumah.")
    st.info("Hasil ini berlaku untuk data testing yang digunakan. Performa pada rumah "
            "baru dapat berbeda dan perlu diuji kembali pada data independen.")


def reset_house(defaults):
    for feature, value in defaults.items():
        st.session_state[f"house_{feature}"] = value


def prediction_page(df):
    st.title("Prediksi Harga")
    st.write("Masukkan karakteristik rumah untuk membandingkan estimasi harga jual "
             "dari tiga model Ames Housing.")
    labels = {
        "GrLivArea": "Luas area hunian (sq ft)",
        "LotArea": "Luas tanah (sq ft)",
        "OverallQual": "Kualitas rumah (1-10)",
        "YearBuilt": "Tahun pembangunan",
        "GarageCars": "Kapasitas garasi (mobil)",
        "TotalBsmtSF": "Luas basement (sq ft)",
    }
    defaults = {key: round(df[key].median()) for key in labels}
    inputs = {}
    with st.form("house_form"):
        st.subheader("Karakteristik rumah")
        st.caption("Nilai awal mengikuti median dataset yang dibulatkan. "
                   "Masukkan 0 jika rumah tidak memiliki garasi atau basement.")
        columns = st.columns(2)
        for i, (feature, label) in enumerate(labels.items()):
            key = f"house_{feature}"
            if key not in st.session_state:
                st.session_state[key] = defaults[feature]
            minimum = 0 if feature in ("GarageCars", "TotalBsmtSF") else 1
            maximum = {"OverallQual": 10, "YearBuilt": pd.Timestamp.now().year}.get(feature)
            inputs[feature] = columns[i % 2].number_input(
                label, min_value=minimum, max_value=maximum, step=1, key=key,
                help=f"{feature} dalam dataset berkisar dari {df[feature].min()} "
                     f"hingga {df[feature].max()}.")
        left, right = st.columns(2)
        submitted = left.form_submit_button("Prediksi Harga", type="primary", use_container_width=True)
        right.form_submit_button("Reset", on_click=reset_house, args=(defaults,),
                                 use_container_width=True)

    if not submitted:
        return

    outside = [label for key, label in labels.items()
               if not df[key].min() <= inputs[key] <= df[key].max()]
    if outside:
        st.warning("Nilai di luar rentang dataset dapat membuat estimasi kurang andal. "
                   "Periksa " + ", ".join(outside) + ".")

    fitted, testing, _ = modelling_results(df)
    prices = predict_prices(fitted, pd.DataFrame([inputs])).iloc[0]
    rmse = evaluate_models(testing)["RMSE (USD)"]
    recommended = rmse.idxmin()

    st.subheader("Hasil prediksi")
    st.caption("Hasil mengikuti input terakhir yang dikirim. Setelah mengubah nilai, "
               "tekan Prediksi Harga lagi.")
    with st.container(border=True, key="recommended"):
        st.caption("MODEL REKOMENDASI")
        st.metric(recommended, usd(prices[recommended]))
        st.write(f"Model ini memiliki RMSE terendah, yaitu {usd(rmse.min())} pada "
                 f"{len(testing)} rumah testing. RMSE memberi bobot lebih besar "
                 "pada kesalahan prediksi yang besar.")
    cards([(name, usd(price)) for name, price in prices.items() if name != recommended])
    if (prices <= 0).any():
        st.warning("Prediksi nol atau negatif tidak layak digunakan sebagai harga jual. "
                   "Periksa kombinasi karakteristik rumah.")

    st.subheader("Perbandingan estimasi")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(prices.index, prices.values,
            color=[TEAL if name == recommended else BLUE for name in prices.index])
    ax.invert_yaxis()
    ax.axvline(0, color=BLUE, linewidth=0.8)
    ax.set_xlabel("Estimasi harga jual (USD)")
    ax.tick_params(axis="x", rotation=30)
    show_plot(fig, f"Batang hijau menunjukkan model rekomendasi. Selisih estimasi "
              f"tertinggi dan terendah adalah {usd(prices.max() - prices.min())}. "
              "Perbedaan muncul karena Ridge membatasi besarnya koefisien dan "
              "PCA merangkum fitur menjadi komponen utama.", ax.xaxis)
    st.info("Hasil ini merupakan estimasi berdasarkan data historis Ames. "
            "Harga jual sebenarnya dapat berbeda karena lokasi, kondisi pasar, "
            "dan karakteristik lain yang tidak masuk dalam enam input.")


def select_page(name):
    st.session_state.active_page = name


st.set_page_config(page_title="Ames Housing", page_icon="🏠", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1100px; padding-top:4.5rem; padding-bottom:4rem}
h1,h2,h3 {color:#103B43; letter-spacing:-.03em; overflow-wrap:anywhere}
.stMain h1 {font-size:clamp(1.8rem,4vw,2.45rem)}
.stMain h3 {font-size:1.22rem}
[data-testid="stCaptionContainer"] p,.summary span {color:#64748B}
[data-testid="stVerticalBlockBorderWrapper"],.stVerticalBlock:has(> .stElementContainer:first-child [data-testid="stMetric"]):not(.stMainBlockContainer),[data-testid="stForm"],
[data-testid="stExpander"],.summary article,.stImage {
 background:white; border:1px solid #E2E8F0; border-radius:16px;
 box-shadow:0 3px 10px #103b4306; min-width:0}
[data-testid="stForm"] {padding:clamp(1rem,3vw,2rem)}
.st-key-recommended {border-left:4px solid #0F766E; padding:1rem; background:white}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *,
[data-testid="stMetricLabel"] * {white-space:normal!important; overflow-wrap:anywhere; text-overflow:clip!important}
[data-testid="stMetricValue"] {font-size:clamp(1.18rem,2.1vw,1.85rem);font-weight:650;color:#103B43}
.stImage {margin:auto;max-width:790px;overflow:hidden}
.stImage img {max-width:100%; height:auto}
.stButton button,.stFormSubmitButton button {border-radius:10px;min-height:44px;font-weight:600}
[data-testid="stSidebar"] {border-right:1px solid #E2E8F0}
[data-testid="stSidebar"] .stVerticalBlock {gap:.35rem}
[data-testid="stSidebar"] .stButton button {justify-content:flex-start;padding:.6rem .85rem;border:0}
[data-testid="stSidebar"] button[kind="secondary"] {background:transparent;color:#334155}
[data-testid="stSidebar"] button[kind="secondary"]:hover {background:#F1F5F9}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
 margin:1.1rem 0 .2rem .7rem; font-size:.72rem; text-transform:uppercase;letter-spacing:.08em;font-weight:650}
.brand {display:flex;gap:10px;align-items:center;color:#103B43;font-size:1.2rem;font-weight:750;padding:.6rem}
.brand img {width:36px;background:#103B43;border-radius:10px;padding:7px}
.hero {position:relative;background:linear-gradient(115deg,#103B43 25%,#16565B 70%,#246960);
 color:white;border-radius:20px;overflow:hidden;padding:clamp(24px,4vw,48px);display:flex;
 align-items:center;min-height:230px}
.hero div {width:60%;z-index:1}
.hero small {font-size:.7rem;font-weight:600;letter-spacing:.12em;color:#c1dfdc}
.hero h1 {color:white;font-size:clamp(2rem,4.4vw,3.45rem);line-height:1.1;padding:.7rem 0}
.hero p {margin:0;color:#e0efee;font-size:1.03rem}
.hero img {position:absolute;right:2%;width:41%;max-height:97%;bottom:0}
.summary {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.summary article {padding:18px;display:grid;gap:4px}
.summary img {width:34px;padding:7px;background:#F1F5F9;border-radius:9px;margin-bottom:6px}
.summary span {font-size:.86rem}
.summary strong {font-size:clamp(1.35rem,2.4vw,1.9rem);color:#103B43}
@media(max-width:1000px){.summary {grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:760px){
 .stMainBlockContainer {padding:4rem 1rem 2rem}
 .hero {padding:22px 20px 125px}
 .hero div {width:100%}
 .hero img {width:240px;max-width:88%}
 .summary {gap:10px}.summary article {padding:12px}
 .stMain [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
 .stMain [data-testid="stColumn"] {width:100%;flex:1 1 100%;min-width:0}
 [data-baseweb="tab-list"] {flex-wrap:wrap;gap:5px}
 [data-baseweb="tab"] {height:auto;padding:8px}
}
</style>
""")

navigation = {
    "Pengantar": [
        ("Beranda", "home", home),
        ("Tentang Dataset", "database", dataset),
        ("Eksplorasi Data (EDA)", "query_stats", explore),
    ],
    "Pengolahan dan Model": [
        ("Preprocessing", "tune", preprocessing),
        ("Reduksi PCA", "layers", pca_page),
        ("Modelling", "model_training", modelling_page),
        ("Evaluasi Model", "analytics", evaluation_page),
    ],
    "Penerapan": [("Prediksi Harga", "real_estate_agent", prediction_page)],
}
page = st.session_state.get("active_page", "Beranda")
views = {}
with st.sidebar:
    render_art("""<div class="brand"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="white"
        stroke-width="2"><path d="M2 11L12 3L22 11M5 9V21H10V14H14V21H19V9"/></svg>
        Ames Housing</div>""")
    for group, entries in navigation.items():
        st.caption(group)
        for name, icon, view in entries:
            views[name] = view
            st.button(name, icon=f":material/{icon}:", key=f"nav_{icon}",
                      type="primary" if page == name else "secondary",
                      on_click=select_page, args=(name,), use_container_width=True)

if not CSV_PATH.is_file():
    st.error("Berkas data/ames_housing.csv tidak ditemukan di folder proyek.")
else:
    data = load_data(CSV_PATH, CSV_PATH.stat().st_mtime_ns)
    if data.shape != (1460, 81) or not set([*FEATURES, TARGET]).issubset(data.columns):
        st.error("Ukuran atau kolom dataset tidak sesuai dengan Ames Housing.")
    else:
        views[page](data)

