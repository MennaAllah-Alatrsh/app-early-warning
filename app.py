"""
نظام الإنذار المبكر لتطبيقات الموبايل وتحليل المنافسين الديناميكي
Live search -> competitor selection -> scraping -> ML benchmarking -> AI executive report
"""
import os
import re
import time

import numpy as np
import pandas as pd
import streamlit as st
from google_play_scraper import Sort, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Early Warning | Competitor Intelligence",
                   page_icon="🚨", layout="wide")

FEATURES = ["review_len", "word_count", "exclamations", "thumbs_up",
            "crash_words", "hour"]
FEATURE_LABELS = {
    "review_len": "طول التعليق", "word_count": "عدد الكلمات",
    "exclamations": "علامات التعجب", "thumbs_up": "عدد الإعجابات",
    "crash_words": "كلمات الأعطال الحرجة", "hour": "ساعة النشر",
}
CRASH_WORDS = [
    "crash", "crashes", "crashed", "bug", "freeze", "freezes", "frozen", "stuck",
    "error", "fail", "failed", "not working", "doesn't work", "won't open",
    "slow", "lag", "login", "scam", "refund", "charged", "worst", "useless",
    "يعلق", "تعليق", "مشكلة", "مشاكل", "خطأ", "عطل", "بطيء", "لا يعمل", "لا يفتح",
    "ما يشتغل", "مايشتغل", "يهنج", "هنج", "توقف", "يوقف", "سيء", "سيئ", "احتيال",
    "نصب", "استرداد", "خصم",
]


# ----------------------------------------------------------------- helpers
def get_gemini_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def clean_text(text):
    text = "" if text is None else str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_crash_words(text):
    t = text.lower()
    return sum(t.count(w) for w in CRASH_WORDS)


def text_features(text):
    text = clean_text(text)
    return {
        "review_len": len(text),
        "word_count": len(text.split()),
        "exclamations": text.count("!") + text.count("！"),
        "crash_words": count_crash_words(text),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def search_apps(query, lang, country):
    return search(query, lang=lang, country=country, n_hits=12)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_reviews(app_id, count, lang, country):
    result, _ = reviews(app_id, lang=lang, country=country,
                        sort=Sort.NEWEST, count=count)
    return result


def build_dataset(selected, count, lang, country):
    """selected: list of (display_name, app_id). Returns (df, warnings)."""
    frames, warns = [], []
    progress = st.progress(0.0, text="جارٍ سحب المراجعات...")
    for i, (name, app_id) in enumerate(selected):
        try:
            raw = fetch_reviews(app_id, count, lang, country)
        except Exception as e:  # network / blocked / app removed
            warns.append(f"تعذّر سحب مراجعات «{name}»: {e}")
            raw = []
        if not raw:
            warns.append(f"«{name}» لا يحتوي على مراجعات متاحة بهذه اللغة/الدولة، تم تخطيه.")
        else:
            d = pd.DataFrame(raw)
            d["app_name"] = name
            frames.append(d)
        progress.progress((i + 1) / len(selected), text=f"تم: {name}")
    progress.empty()
    if not frames:
        return pd.DataFrame(), warns

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"content": "review", "thumbsUpCount": "thumbs_up"})
    df["review"] = df["review"].apply(clean_text)
    df = df[df["review"].str.len() > 0].drop_duplicates(subset=["app_name", "review"])
    df["at"] = pd.to_datetime(df["at"], errors="coerce")
    df["hour"] = df["at"].dt.hour.fillna(12).astype(int)
    df["thumbs_up"] = pd.to_numeric(df["thumbs_up"], errors="coerce").fillna(0)
    feats = df["review"].apply(text_features).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    df["is_critical"] = (df["score"] <= 2).astype(int)
    keep = ["app_name", "review", "score", "thumbs_up", "at", "is_critical"] + \
           [f for f in FEATURES if f not in ("thumbs_up",)]
    return df[keep].reset_index(drop=True), warns


def train_models(df):
    X, y = df[FEATURES], df["is_critical"]
    strat = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat)
    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42),
    }
    rows, matrices = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred, zero_division=0),
        })
        matrices[name] = confusion_matrix(y_te, pred, labels=[0, 1])
    res = pd.DataFrame(rows).set_index("Model")
    best = res.sort_values(["Recall", "Accuracy"], ascending=False).index[0]

    bm = models[best]
    if best == "RandomForestClassifier":
        imp = bm.feature_importances_
    else:
        imp = np.abs(bm.named_steps["logisticregression"].coef_[0])
        imp = imp / imp.sum() if imp.sum() else imp
    importance = pd.Series(imp, index=[FEATURE_LABELS[f] for f in FEATURES]) \
        .sort_values(ascending=False)
    return {"models": models, "results": res, "matrices": matrices,
            "best": best, "importance": importance, "n_test": len(y_te)}


def app_summary(df):
    g = df.groupby("app_name").agg(
        reviews=("review", "count"),
        avg_score=("score", "mean"),
        critical_pct=("is_critical", "mean"),
        avg_crash_words=("crash_words", "mean"),
    )
    g["critical_pct"] = g["critical_pct"] * 100
    return g.round(2)


def risk_advice(p):
    if p >= 0.70:
        return ("🔴 خطر مرتفع", "error",
                "صعّدي التعليق فورًا لفريق الدعم الفني، وراجعي آخر إصدار، وردّي على المستخدم خلال 24 ساعة.")
    if p >= 0.40:
        return ("🟠 خطر متوسط", "warning",
                "ضعي التعليق في قائمة المتابعة، وابحثي عن تعليقات مشابهة قبل أن تتحول لنمط.")
    return ("🟢 خطر منخفض", "success",
            "لا حاجة لتصعيد؛ يكفي رد قياسي وشكر المستخدم.")


def generate_report(summary, main_app, comp_apps, df, best, results, importance, key):
    from google import genai
    client = genai.Client(api_key=key)
    samples = []
    for app in df["app_name"].unique():
        s = df[(df.app_name == app) & (df.is_critical == 1)].sort_values(
            "thumbs_up", ascending=False).head(6)["review"].str.slice(0, 220).tolist()
        samples.append(f"### {app}\n" + "\n".join(f"- {t}" for t in s))
    prompt = f"""أنت محلل ذكاء تنافسي لتطبيقات الموبايل. اكتب تقريرًا تنفيذيًا مقارنًا بالعربية لمدير المنتج.
التطبيق الأساسي: {main_app}
المنافسون: {", ".join(comp_apps)}

ملخص الأداء:
{summary.to_markdown()}

أفضل نموذج (حسب Recall): {best}
أهم المتغيرات المؤثرة: {", ".join(importance.head(3).index)}

عيّنات من أبرز الشكاوى الحرجة (≤2 نجمة) لكل تطبيق:
{chr(10).join(samples)}

المطلوب بالترتيب:
1) خلاصة تنفيذية (3 أسطر).
2) نقاط الضعف التقنية لكل منافس.
3) أين يتفوق تطبيقنا وأين يتأخر.
4) أولويات التطوير لتطبيقنا (5 بنود مرتبة مع التبرير).
5) تنبيهات الخطر العاجلة.
اعتمد فقط على البيانات أعلاه ولا تخترع أرقامًا."""
    # 2.5 Flash first (as required by the brief); fall back if the key can't access it.
    candidates = ["gemini-2.5-flash", "gemini-3.8-flash"]
    try:
        if "GEMINI_MODEL" in st.secrets:
            candidates.insert(0, st.secrets["GEMINI_MODEL"])
    except Exception:
        pass
    last_err = None
    for model in candidates:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=prompt)
                return resp.text
            except Exception as e:
                last_err = e
                msg = str(e)
                if "404" in msg or "NOT_FOUND" in msg:
                    break  # model unavailable for this key -> next model
                if any(c in msg for c in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                    time.sleep(3 * (attempt + 1))  # temporary overload -> retry
                    continue
                raise
    raise last_err


# ------------------------------------------------------------------- UI
st.title("🚨 نظام الإنذار المبكر وتحليل المنافسين الديناميكي")
st.caption("ابحث ← اختر المنافسين ← اسحب المراجعات ← درّب النماذج ← احصل على التقرير")

with st.sidebar:
    st.header("⚙️ الإعدادات")
    lang = st.selectbox("لغة المراجعات", ["en", "ar"], index=0)
    country = st.selectbox("الدولة", ["us", "eg", "sa", "ae", "ps", "jo", "gb"], index=0)
    st.info("مفتاح Gemini يُقرأ من Secrets ولا يظهر في الكود."
            if get_gemini_key() else
            "لم يُضبط GEMINI_API_KEY؛ سيعمل كل شيء عدا التقرير الذكي.")

# ---- Step 1: search & select
st.header("1️⃣ البحث واختيار المنافسين")
c1, c2 = st.columns([3, 1])
query = c1.text_input("اسم التطبيق", placeholder="Talabat / Careem / ...")
if c2.button("🔍 بحث", use_container_width=True) and query.strip():
    try:
        st.session_state["hits"] = [h for h in search_apps(query.strip(), lang, country) if h.get("appId")]
        if not st.session_state["hits"]:
            st.warning("لا توجد نتائج مطابقة، جرّبي اسمًا آخر.")
    except Exception as e:
        st.error(f"فشل البحث: {e}")

hits = st.session_state.get("hits", [])
if hits:
    options = {f"{h['title']} — {h.get('developer', '')} ({h['appId']})": (h["title"], h["appId"])
               for h in hits}
    labels = list(options)
    main_label = st.selectbox("التطبيق الأساسي (تطبيق الشركة)", labels)
    comp_labels = st.multiselect("المنافسون (من 2 إلى 4)",
                                 [l for l in labels if l != main_label], max_selections=4)
    n_reviews = st.slider("عدد المراجعات لكل تطبيق", 100, 2000, 400, step=100)

    if st.button("🚀 سحب البيانات وتدريب النماذج", type="primary"):
        if not 2 <= len(comp_labels) <= 4:
            st.error("اختاري من 2 إلى 4 تطبيقات منافسة.")
        else:
            selected = [options[main_label]] + [options[l] for l in comp_labels]
            with st.spinner("جارٍ المعالجة..."):
                df, warns = build_dataset(selected, n_reviews, lang, country)
            st.session_state["warns"] = warns
            if df.empty or df["app_name"].nunique() < 2:
                st.error("لم تتوفر بيانات كافية (نحتاج تطبيقين على الأقل بمراجعات).")
            elif df["is_critical"].nunique() < 2 or len(df) < 40:
                st.error("البيانات لا تحتوي على فئتين (حرج/غير حرج) أو قليلة جدًا للتدريب. "
                         "زيدي عدد المراجعات أو غيّري التطبيقات.")
            else:
                st.session_state.update({
                    "df": df, "main_app": options[main_label][0],
                    "comp_apps": [options[l][0] for l in comp_labels],
                    "ml": train_models(df), "report": None,
                })

for _w in st.session_state.get("warns", []):
    st.warning(_w)

# ---- Results
if "df" in st.session_state:
    df, ml = st.session_state["df"], st.session_state["ml"]
    main_app, comp_apps = st.session_state["main_app"], st.session_state["comp_apps"]

    st.header("2️⃣ البيانات المنظّفة")
    st.write(f"إجمالي المراجعات: **{len(df)}** | نسبة الشكاوى الحرجة: **{df.is_critical.mean():.1%}**")
    st.dataframe(df.drop(columns=["at"]).head(50), use_container_width=True)

    st.header("3️⃣ مقارنة النماذج")
    show = ml["results"].copy()
    st.dataframe(show.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8cf"),
                 use_container_width=True)
    st.success(f"النموذج المعتمد تلقائيًا (الأعلى Recall): **{ml['best']}** — "
               "نفضّل Recall لأن تفويت شكوى حرجة أخطر من إنذار زائد.")
    cm_cols = st.columns(2)
    for col, (name, cm) in zip(cm_cols, ml["matrices"].items()):
        col.markdown(f"**{name}**")
        col.dataframe(pd.DataFrame(cm, index=["فعلي: عادي", "فعلي: حرج"],
                                   columns=["متوقع: عادي", "متوقع: حرج"]))
    st.markdown("**أكثر المتغيرات تأثيرًا (النموذج المعتمد)**")
    st.bar_chart(ml["importance"])

    st.header("4️⃣ لوحة المقارنة التنافسية")
    summary = app_summary(df)
    cols = st.columns(len(summary))
    for col, (app, row) in zip(cols, summary.iterrows()):
        tag = "⭐ " if app == main_app else ""
        col.metric(f"{tag}{app[:22]}", f"{row.avg_score:.2f} ★",
                   f"{row.critical_pct:.1f}% حرجة", delta_color="inverse")
    g1, g2 = st.columns(2)
    g1.markdown("**متوسط التقييم**")
    g1.bar_chart(summary["avg_score"])
    g2.markdown("**نسبة الشكاوى الحرجة %**")
    g2.bar_chart(summary["critical_pct"])

    st.subheader("🧪 اختبار تعليق جديد")
    with st.form("triage"):
        txt = st.text_area("نص التعليق")
        f1, f2 = st.columns(2)
        likes = f1.number_input("عدد الإعجابات", min_value=0, value=0)
        hr = f2.slider("ساعة النشر", 0, 23, 12)
        go = st.form_submit_button("احسبي الخطورة")
    if go:
        if not txt.strip():
            st.warning("اكتبي تعليقًا أولًا.")
        else:
            row = text_features(txt)
            row.update({"thumbs_up": likes, "hour": hr})
            X_new = pd.DataFrame([row])[FEATURES]
            p = float(ml["models"][ml["best"]].predict_proba(X_new)[0][1])
            title, kind, advice = risk_advice(p)
            getattr(st, kind)(f"{title} — احتمال الشكوى الحرجة: {p:.1%}")
            st.write("**التوصية الإدارية:**", advice)

    st.header("5️⃣ التقرير التنفيذي الذكي")
    key = get_gemini_key()
    if st.button("🤖 توليد التقرير بـ Gemini Flash"):
        if not key:
            st.error("أضيفي GEMINI_API_KEY في Secrets.")
        else:
            try:
                with st.spinner("جارٍ كتابة التقرير..."):
                    st.session_state["report"] = generate_report(
                        summary, main_app, comp_apps, df, ml["best"],
                        ml["results"], ml["importance"], key)
            except Exception as e:
                st.error(f"فشل توليد التقرير: {e}")
    if st.session_state.get("report"):
        st.markdown(st.session_state["report"])
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ تحميل التقرير TXT", st.session_state["report"],
                           file_name="executive_report.txt")
        d2.download_button("⬇️ تحميل البيانات CSV",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="clean_reviews.csv", mime="text/csv")
    else:
        st.download_button("⬇️ تحميل البيانات CSV",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="clean_reviews.csv", mime="text/csv")