"""
BotLens – Streamlit demo

Notebook'ta (notebooks/BotLens_End_to_End.ipynb) eğitilip models/ klasörüne
kaydedilen en iyi model ile tek bir Twitter hesabı için bot / insan tahmini yapar.

Çalıştırma (proje klasöründen):
    streamlit run app/streamlit_app.py

Gereksinim: notebook en az bir kez çalıştırılmış ve models/feature_pipeline ile
models/best_model_<model> klasörleri oluşmuş olmalıdır.

Özellik hesaplamaları notebook'taki preprocess() ve engineer_features()
fonksiyonlarının tek hesap için birebir karşılığıdır.
"""

import math
import os
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics"
CHART_PATH = PROJECT_ROOT / "results" / "charts"

# Notebook ile aynı sabitler
REFERENCE_DATE = date(2022, 3, 15)
MIN_VALID_DATE = date(2006, 3, 21)
TRAIN_MEDIAN_AGE = 3235  # notebook çıktısı: train verisinde geçerli tarihlerin tam medyanı

PROFILE_FEATURES = [
    "log_followers_count", "log_following_count",
    "log_listed_count", "log_tweet_count",
    "log_follower_following_ratio", "log_following_follower_ratio",
    "log_total_connections", "log_tweets_per_day",
    "log_followers_per_day", "log_following_per_day",
    "account_age_days", "has_invalid_account_date",
    "username_length", "username_digit_count",
    "username_digit_ratio", "username_underscore_count",
    "has_description", "has_location", "has_url", "has_pinned_tweet",
    "is_verified", "is_protected",
    "description_length", "name_length", "description_word_count",
    "has_default_profile_image",
    "description_hashtag_count", "description_mention_count",
    "description_url_count", "description_cashtag_count", "has_entities",
]

# Uydurma örnek profiller (gerçek kullanıcı değildir)
PRESETS = {
    "Boş": dict(
        username="", name="", description="", location="", url="",
        created=date(2015, 1, 1), followers=0, following=0, tweets=0, listed=0,
        verified=False, protected=False, pinned=False, default_image=False,
    ),
    "Örnek: bot benzeri": dict(
        username="crypto_signals_84721", name="Crypto Signals",
        description="Free signals daily! Follow back 100% #Bitcoin #crypto https://t.co/xyz",
        location="", url="",
        created=date(2021, 11, 2), followers=12, following=2400, tweets=18000, listed=0,
        verified=False, protected=False, pinned=False, default_image=True,
    ),
    "Örnek: insan benzeri": dict(
        username="ayse_research", name="Ayşe Yılmaz",
        description="PhD student in biology. Coffee, hiking and science. Views are my own.",
        location="İstanbul", url="https://example.com",
        created=date(2012, 6, 18), followers=850, following=420, tweets=5200, listed=14,
        verified=False, protected=False, pinned=True, default_image=False,
    ),
}


# ---------------------------------------------------------------------------
# Spark ve model yükleme
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Spark başlatılıyor ve model yükleniyor...")
def load_resources():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # Windows: Spark model dosyalarını okurken winutils.exe ve hadoop.dll ister.
    if os.name == "nt" and "HADOOP_HOME" not in os.environ:
        if Path(r"C:\hadoop\bin\winutils.exe").exists():
            os.environ["HADOOP_HOME"] = r"C:\hadoop"
    if os.name == "nt" and "HADOOP_HOME" in os.environ:
        os.environ["PATH"] = os.path.join(os.environ["HADOOP_HOME"], "bin") + ";" + os.environ.get("PATH", "")

    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    from pyspark.ml.classification import (
        GBTClassificationModel, RandomForestClassificationModel, LogisticRegressionModel,
    )

    locale = "-Duser.language=en -Duser.country=US"
    hadoop_bin = Path(os.environ.get("HADOOP_HOME", "")) / "bin"
    if os.name == "nt" and (hadoop_bin / "hadoop.dll").exists():
        # Windows'ta Hadoop, model dosyalarını okurken hadoop.dll'i çağırır.
        # Spark, Java seçeneklerindeki ters eğik çizgileri sildiği için düz eğik çizgi kullanılır.
        locale += f" -Djava.library.path={hadoop_bin.as_posix()}"
    spark = (
        SparkSession.builder
        .appName("BotLens-Streamlit")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.extraJavaOptions", locale)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    summary = pd.read_csv(METRICS_PATH / "best_model_summary.csv", index_col=0)["value"]
    model_name = str(summary["best_model"]).split(" ")[0]
    threshold = float(summary["decision_threshold"])
    features_col = str(summary["features"])

    model_class = {
        "gbt": GBTClassificationModel,
        "random_forest": RandomForestClassificationModel,
        "logistic_regression": LogisticRegressionModel,
    }[model_name]

    feature_model = PipelineModel.load(str(MODEL_PATH / "feature_pipeline"))
    model = model_class.load(str(MODEL_PATH / f"best_model_{model_name}"))
    return spark, feature_model, model, model_name, threshold, features_col


# ---------------------------------------------------------------------------
# Özellik hesaplama (notebook ile aynı formüller)
# ---------------------------------------------------------------------------
def clean_text_column(column):
    """Notebook'taki clean_text() fonksiyonunun aynısı."""
    from pyspark.sql import functions as F

    text = F.lower(F.col(column))
    text = F.regexp_replace(text, r"https?://\S+|www\.\S+", " urltoken ")
    text = F.regexp_replace(text, r"@\w+", " mentiontoken ")
    text = F.regexp_replace(text, r"#", " ")
    text = F.regexp_replace(text, r"\d+", " numtoken ")
    return F.trim(F.regexp_replace(text, r"\s+", " "))


def java_length(text):
    """Spark'ın length() fonksiyonu gibi karakter sayısı (UTF-16 birimleri değil, kod noktaları)."""
    return len(text)


def compute_profile_features(inp):
    username = inp["username"].strip()
    name = inp["name"].strip()
    description = inp["description"].strip()
    location = inp["location"].strip()
    url = inp["url"].strip()

    followers, following = inp["followers"], inp["following"]
    tweets, listed = inp["tweets"], inp["listed"]

    created = inp["created"]
    raw_age = (REFERENCE_DATE - created).days
    invalid_date = created < MIN_VALID_DATE or raw_age < 0
    account_age = TRAIN_MEDIAN_AGE if invalid_date else raw_age
    age = max(account_age, 1)

    ratios = {
        "follower_following_ratio": followers / (following + 1),
        "following_follower_ratio": following / (followers + 1),
        "total_connections": followers + following,
        "tweets_per_day": tweets / age,
        "followers_per_day": followers / age,
        "following_per_day": following / age,
    }

    digits = len(re.sub(r"[^0-9]", "", username))
    hashtags = len(re.findall(r"#\w+", description))
    mentions = len(re.findall(r"@\w+", description))
    urls = len(re.findall(r"https?://\S+", description))
    cashtags = len(re.findall(r"\$[A-Za-z]+", description))

    features = {
        "log_followers_count": math.log1p(followers),
        "log_following_count": math.log1p(following),
        "log_listed_count": math.log1p(listed),
        "log_tweet_count": math.log1p(tweets),
        **{f"log_{k}": math.log1p(v) for k, v in ratios.items()},
        "account_age_days": account_age,
        "has_invalid_account_date": int(invalid_date),
        "username_length": java_length(username),
        "username_digit_count": digits,
        "username_digit_ratio": digits / max(java_length(username), 1),
        "username_underscore_count": username.count("_"),
        "has_description": int(description != ""),
        "has_location": int(location != ""),
        "has_url": int(url != ""),
        "has_pinned_tweet": int(inp["pinned"]),
        "is_verified": int(inp["verified"]),
        "is_protected": int(inp["protected"]),
        "description_length": java_length(description),
        "name_length": java_length(name),
        "description_word_count": 0 if description == "" else len(re.split(r"\s+", description)),
        "has_default_profile_image": int(inp["default_image"]),
        "description_hashtag_count": hashtags,
        "description_mention_count": mentions,
        "description_url_count": urls,
        "description_cashtag_count": cashtags,
        # Twitter API'de "entities" alanı, açıklamada etiket/mention/link veya
        # profilde URL varsa dolu gelir.
        "has_entities": int(hashtags + mentions + urls + cashtags > 0 or url != ""),
    }
    return features, description


def predict(inp):
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    spark, feature_model, model, _, threshold, features_col = load_resources()
    features, description = compute_profile_features(inp)

    row = {"id": "app", "split": "app", "label_index": 0.0, "description": description}
    row.update({k: float(v) for k, v in features.items()})
    df = spark.createDataFrame([row]).withColumn("description_clean", clean_text_column("description"))

    scored = model.transform(feature_model.transform(df).select(features_col))
    p_bot = scored.select(vector_to_array("probability")[1].alias("p")).first()["p"]
    return float(p_bot), threshold, features


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
st.set_page_config(page_title="BotLens", page_icon="🔍", layout="wide")
st.title("🔍 BotLens – Twitter Bot Tespiti")
st.caption(
    "YZM 413 Büyük Veri · TwiBot-22 (1.000.000 hesap) üzerinde PySpark MLlib ile "
    "eğitilen modelle tek bir hesap için bot / insan tahmini."
)

models_ready = (MODEL_PATH / "feature_pipeline").exists() and any(MODEL_PATH.glob("best_model_*"))

tab_predict, tab_results = st.tabs(["Tahmin", "Model sonuçları"])

with tab_predict:
    if not models_ready:
        st.error(
            "Kayıtlı model bulunamadı (`models/feature_pipeline`, `models/best_model_*`). "
            "Önce notebook'u çalıştırın. Windows'ta model kaydı `winutils.exe` / "
            "`HADOOP_HOME` gerektirebilir."
        )
        st.stop()

    preset_name = st.radio("Hazır örnek", list(PRESETS), horizontal=True)
    p = PRESETS[preset_name]
    k = preset_name  # örnek değişince alanlar yeni değerlerle yenilenir

    with st.form("account"):
        left, right = st.columns(2)
        with left:
            st.subheader("Profil")
            username = st.text_input("Kullanıcı adı (@ olmadan)", p["username"], key=f"u{k}")
            name = st.text_input("Görünen ad", p["name"], key=f"n{k}")
            description = st.text_area("Profil açıklaması (bio)", p["description"], key=f"d{k}")
            location = st.text_input("Konum", p["location"], key=f"l{k}")
            url = st.text_input("Profil linki", p["url"], key=f"w{k}")
        with right:
            st.subheader("Hesap bilgileri")
            created = st.date_input(
                "Hesap oluşturma tarihi", p["created"],
                min_value=date(1970, 1, 1), max_value=REFERENCE_DATE, key=f"c{k}",
            )
            c1, c2 = st.columns(2)
            followers = c1.number_input("Takipçi", 0, 10**9, p["followers"], key=f"f{k}")
            following = c2.number_input("Takip edilen", 0, 10**9, p["following"], key=f"g{k}")
            tweets = c1.number_input("Tweet sayısı", 0, 10**9, p["tweets"], key=f"t{k}")
            listed = c2.number_input("Listelenme sayısı", 0, 10**8, p["listed"], key=f"s{k}")
            verified = st.checkbox("Onaylı hesap (mavi tik)", p["verified"], key=f"v{k}")
            protected = st.checkbox("Korumalı hesap", p["protected"], key=f"p{k}")
            pinned = st.checkbox("Sabitlenmiş tweet var", p["pinned"], key=f"pt{k}")
            default_image = st.checkbox("Varsayılan profil fotoğrafı", p["default_image"], key=f"di{k}")
        submitted = st.form_submit_button("Tahmin et", type="primary")

    if submitted:
        inp = dict(
            username=username, name=name, description=description, location=location,
            url=url, created=created, followers=int(followers), following=int(following),
            tweets=int(tweets), listed=int(listed), verified=verified, protected=protected,
            pinned=pinned, default_image=default_image,
        )
        with st.spinner("Tahmin hesaplanıyor..."):
            p_bot, threshold, features = predict(inp)

        _, _, _, model_name, _, _ = load_resources()
        is_bot = p_bot >= threshold
        m1, m2, m3 = st.columns(3)
        m1.metric("Sonuç", "🤖 BOT" if is_bot else "👤 İNSAN")
        m2.metric("Bot olasılığı", f"{p_bot:.1%}")
        m3.metric("Karar eşiği", f"{threshold:.3f}")
        st.progress(min(max(p_bot, 0.0), 1.0))
        st.caption(
            f"Model: **{model_name}**. Hesap, bot olasılığı eşiğin ({threshold:.3f}) "
            "üstündeyse bot sayılır. Eşik, validation verisinde macro F1'i en yüksek "
            "yapan değer olarak seçilmiştir."
        )
        with st.expander("Modele giren profil özellikleri"):
            st.dataframe(
                pd.Series(features, name="değer").to_frame(), use_container_width=True
            )

    st.info(
        "Sınırlılık: model yalnızca profil bilgilerini ve profil açıklamasını kullanır; "
        "tweet içerikleri ve takip ilişkileri kullanılmamıştır. Test verisinde botların "
        "yaklaşık %53'ünü yakalar (bot recall 0,534, macro F1 0,697)."
    )

with tab_results:
    st.subheader("Test sonuçları (100.000 hesap)")
    comparison = METRICS_PATH / "model_comparison_test.csv"
    if comparison.exists():
        st.dataframe(pd.read_csv(comparison, index_col=0).round(4), use_container_width=True)

    per_class = METRICS_PATH / "test_per_class_metrics.csv"
    if per_class.exists():
        st.markdown("**Sınıf bazında, macro ve weighted metrikler**")
        st.dataframe(pd.read_csv(per_class).round(4), use_container_width=True)

    charts = [
        ("Confusion matrix", "test_confusion_matrices.png"),
        ("Sınıf bazında metrikler", "test_metrics_per_class.png"),
        ("ROC ve PR eğrileri", "test_roc_pr_curves.png"),
        ("Özellik önemi", "feature_importance_and_terms.png"),
        ("Çekirdek sayısı deneyi", "benchmark_cores.png"),
        ("Partition sayısı deneyi", "benchmark_partitions.png"),
    ]
    for title, file in charts:
        path = CHART_PATH / file
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), use_container_width=True)
