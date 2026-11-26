import streamlit as st
import pandas as pd
import numpy as np
import random
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="TenderShield AI — Antitrust Lab", layout="wide")

st.title("🛡️ TenderShield AI")
st.caption("Antitrust Lab | Davlat xaridlarida kartel kelishuvlari va narx manipulyatsiyasini aniqlash tizimi")

@st.cache_data
def load_and_analyze():
    random.seed(42)
    np.random.seed(42)

    tashkilotlar = [
        "Farg'ona viloyati hokimligi",
        "Marg'ilon shahar obodonlashtirish boshqarmasi",
        "Sog'liqni saqlash boshqarmasi",
        "Maktabgacha va maktab ta'limi boshqarmasi",
        "Suv ta'minoti korxonasi"
    ]

    kompaniyalar = [
        ("Turon Qurilish Servis", "301245678", "192.168.10.12", "Alimov S.R."),
        ("Vodiy Stroy Invest", "301245689", "192.168.10.12", "Alimov S.R."),
        ("Farg'ona Mega Savdo", "302987412", "10.0.5.21", "Karimov D.T."),
        ("Baraka Trade Group", "303456123", "172.16.8.44", "Toshmatov U.B."),
        ("Sharq Ta'minot Plyus", "304112233", "192.168.1.55", "Rasulova N.K."),
        ("Zamonaviy Texno Servis", "305889911", "10.20.30.40", "Ergashev M.A.")
    ]

    rows = []
    for lot_num in range(1, 51):
        lot_id = f"LOT-{1000 + lot_num}"
        tashkilot = random.choice(tashkilotlar)
        boshlangich_narx = random.choice([150_000_000, 250_000_000, 400_000_000, 600_000_000, 850_000_000])

        if lot_num % 5 == 0:
            ishtirokchilar = [kompaniyalar[0], kompaniyalar[1], random.choice(kompaniyalar[2:])]
            taklif_foizlari = [0.994, 0.997, 0.960]
            vaqt_farqi = [12, 18, 420]
        else:
            ishtirokchilar = random.sample(kompaniyalar[2:], 3)
            taklif_foizlari = sorted([round(random.uniform(0.78, 0.95), 3) for _ in range(3)], reverse=True)
            vaqt_farqi = sorted([random.randint(60, 3600) for _ in range(3)])

        for idx, (nom, stir, ip, tasischi) in enumerate(ishtirokchilar):
            rows.append({
                "lot_id": lot_id,
                "tashkilot": tashkilot,
                "boshlangich_narx": boshlangich_narx,
                "kompaniya_nomi": nom,
                "stir": stir,
                "taklif_narx": int(boshlangich_narx * taklif_foizlari[idx]),
                "narx_ulushi": taklif_foizlari[idx],
                "ariza_soniya_farqi": vaqt_farqi[idx],
                "ip_manzil": ip,
                "tasischi": tasischi
            })

    df = pd.DataFrame(rows)

    lot_tahlil = []
    for lot_id, guruh in df.groupby("lot_id"):
        narxlar = sorted(guruh["narx_ulushi"].tolist(), reverse=True)
        narx_farqi = round((narxlar[0] - narxlar[1]) * 100, 2)
        maks_narx = round(narxlar[0] * 100, 2)
        bir_xil_ip = int(guruh["ip_manzil"].nunique() < len(guruh))
        bir_xil_tasischi = int(guruh["tasischi"].nunique() < len(guruh))
        vaqtlar = sorted(guruh["ariza_soniya_farqi"].tolist())
        min_vaqt = vaqtlar[1] - vaqtlar[0]

        lot_tahlil.append({
            "lot_id": lot_id,
            "tashkilot": guruh["tashkilot"].iloc[0],
            "boshlangich_narx": int(guruh["boshlangich_narx"].iloc[0]),
            "maks_narx_foiz": maks_narx,
            "narx_farqi_foiz": narx_farqi,
            "min_vaqt_farqi_sek": min_vaqt,
            "bir_xil_ip": bir_xil_ip,
            "bir_xil_tasischi": bir_xil_tasischi,
            "kompaniyalar": ", ".join(guruh["kompaniya_nomi"].tolist())
        })

    tahlil_df = pd.DataFrame(lot_tahlil)
    xususiyatlar = ["maks_narx_foiz", "narx_farqi_foiz", "min_vaqt_farqi_sek", "bir_xil_ip", "bir_xil_tasischi"]
    model = IsolationForest(contamination=0.2, random_state=42)
    tahlil_df["ml_anomaliya"] = model.fit_predict(tahlil_df[xususiyatlar])

    def hisobla_ball(r):
        ball = 0
        if r["bir_xil_ip"] == 1: ball += 35
        if r["bir_xil_tasischi"] == 1: ball += 35
        if r["narx_farqi_foiz"] <= 0.5: ball += 15
        if r["min_vaqt_farqi_sek"] <= 30: ball += 10
        if r["ml_anomaliya"] == -1: ball += 5
        return min(ball, 100)

    tahlil_df["xavf_balli"] = tahlil_df.apply(hisobla_ball, axis=1)
    tahlil_df["holat"] = tahlil_df["xavf_balli"].apply(
        lambda x: "🔴 Yuqori xavf" if x >= 70 else ("🟡 O'rtacha" if x >= 35 else "🟢 Xavfsiz")
    )
    return df, tahlil_df

df, tahlil_df = load_and_analyze()
yuqori_xavf = tahlil_df[tahlil_df["xavf_balli"] >= 70]

col1, col2, col3 = st.columns(3)
col1.metric("Tekshirilgan lotlar", len(tahlil_df))
col2.metric("Kartel xavfi aniqlangan", len(yuqori_xavf))
col3.metric("Maksimal xavf balli", f"{tahlil_df['xavf_balli'].max()}/100")

st.subheader("1. Lotlar tahlili jadvali")
st.dataframe(tahlil_df.sort_values("xavf_balli", ascending=False), use_container_width=True)

st.subheader("2. Shubhali lot bo'yicha batafsil xulosa")
tanlangan_lot = st.selectbox("Lotni tanlang:", tahlil_df.sort_values("xavf_balli", ascending=False)["lot_id"].tolist())
lot_malumot = tahlil_df[tahlil_df["lot_id"] == tanlangan_lot].iloc[0]

st.write(f"**Buyurtmachi:** {lot_malumot['tashkilot']}")
st.write(f"**Xavf balli:** {lot_malumot['xavf_balli']}/100 ({lot_malumot['holat']})")
st.write(f"**Ishtirokchilar:** {lot_malumot['kompaniyalar']}")
st.write(
    f"AI xulosasi: Ushbu lotda ishtirokchilar taklif narxlari orasidagi farq "
    f"**{lot_malumot['narx_farqi_foiz']}%**ni, minimal ariza vaqt farqi esa "
    f"**{lot_malumot['min_vaqt_farqi_sek']} soniya**ni tashkil etadi. "
    f"{'Bir xil IP-manzil va/yoki ta’sischi aniqlandi.' if lot_malumot['xavf_balli'] >= 70 else 'Jiddiy kartel belgilari kuzatilmadi.'}"
)

st.subheader("3. Kompaniyalar bog'liqligi tarmog'i")
G = nx.Graph()
for _, r in df.iterrows():
    G.add_node(r["kompaniya_nomi"])

for _, guruh in df.groupby("lot_id"):
    ish = guruh.to_dict("records")
    for i in range(len(ish)):
        for j in range(i + 1, len(ish)):
            sabab = []
            if ish[i]["ip_manzil"] == ish[j]["ip_manzil"]:
                sabab.append("IP")
            if ish[i]["tasischi"] == ish[j]["tasischi"]:
                sabab.append("Ta'sischi")
            if sabab:
                G.add_edge(ish[i]["kompaniya_nomi"], ish[j]["kompaniya_nomi"], label="+".join(sabab))

fig, ax = plt.subplots(figsize=(11, 6))
pos = nx.spring_layout(G, k=1.4, seed=42)
boglangan = {u for u, v in G.edges()} | {v for u, v in G.edges()}
ranglar = ["#e63946" if n in boglangan else "#457b9d" for n in G.nodes()]
nx.draw(G, pos, ax=ax, with_labels=True, node_color=ranglar, node_size=2800, font_size=8, font_color="white", font_weight="bold")
nx.draw_networkx_edge_labels(G, pos, ax=ax, edge_labels=nx.get_edge_attributes(G, "label"), font_size=8)
st.pyplot(fig)
