# 🚨 Mobile App Early-Warning & Dynamic Competitor Intelligence

منصة سحابية تتيح لمدير المنتج البحث عن أي تطبيق على Google Play، اختيار منافسين، سحب المراجعات الحية،
تدريب نماذج لاكتشاف الشكاوى الحرجة، ومقارنة الأداء مع تقرير تنفيذي مولَّد بـ Gemini 2.5 Flash.

**التطبيق الحي:** `ضعي رابط Streamlit Cloud هنا`

## المزايا
1. بحث ديناميكي (`google-play-scraper.search`) + اختيار تطبيق أساسي و2–4 منافسين وعدد المراجعات.
2. سحب آلي، تنظيف النص، وهندسة ميزات: طول التعليق، عدد الكلمات، علامات التعجب، الإعجابات، كلمات الأعطال، ساعة النشر.
   المتغير الهدف `is_critical = 1` عندما التقييم ≤ 2.
3. تدريب `LogisticRegression` و`RandomForestClassifier` (`random_state=42`) ومقارنة Accuracy / Precision / Recall + Confusion Matrix،
   واعتماد النموذج الأعلى **Recall** تلقائيًا (تفويت شكوى حرجة أكثر كلفة من إنذار زائد).
4. لوحة مقارنة (`st.metric` + رسوم) ونموذج `st.form` لاختبار تعليق جديد عبر `predict_proba` مع توصية إدارية.
5. تقرير تنفيذي بـ Gemini 2.5 Flash + تحميل TXT / CSV.
6. نشر على Streamlit Community Cloud مع المفتاح في Secrets.

## التشغيل محليًا
```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # ثم ضعي مفتاحك
streamlit run app.py
```

## النشر على Streamlit Cloud
1. ارفعي المجلد إلى GitHub (الملف `secrets.toml` مستثنى عبر `.gitignore`).
2. من share.streamlit.io اختاري المستودع والملف `app.py`.
3. من Settings > Secrets أضيفي: `GEMINI_API_KEY = "..."`.

## ملاحظات تصميمية
- التطبيقات بلا مراجعات أو فشل السحب يتم تخطيها مع تنبيه، ويُرفض التدريب إن قلّت البيانات أو غابت إحدى الفئتين.
- التقسيم 80/20 مع `stratify` عند الإمكان، والموازنة بـ `class_weight="balanced"` لمعالجة اختلال الفئات.
- الميزات رقمية فقط حسب التكليف؛ يمكن تطويرها لاحقًا بـ TF-IDF.

## هيكلة المستودع
```
app.py · requirements.txt · README.md · .gitignore · .streamlit/secrets.toml.example
```
