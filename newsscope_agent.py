"""
NewsScope PK - agent + local web server.

Pipeline (LangGraph StateGraph):  search -> filter -> extract -> compare
  0. plan_topic()   Gemini turns the user's topic into search words and a scope sentence.
  1. search_node    Tavily, one query per Pakistani outlet (28 domains), 3-day window.
  2. filter_node    Plain Python: topic-word match, date window, list/tag pages, reading cap.
  3. extract_node   Gemini (batches) writes an Urdu headline + summary; Python validators
                    reject garbled text, wrong numbers, repeated lines, off-topic items.
  4. compare_node   Gemini groups the same event across outlets, a second Gemini call
                    removes wrong matches, and the conclusion is built in Python.
Then run_agent() exports one JSON, and a small Flask server (bottom of this file) serves
newsscope_ui.html and the /api/* endpoints.

Needs `llm` and `client` (Gemini + Tavily) from the setup cell, and UI_HTML (the HTML text).
Comments and LLM prompts are in Urdu on purpose: the output language is Urdu.
Every dropped article is kept in DROPPED with a reason and shown in the UI ("Filtered out").
"""
import re, time, json
from datetime import date, datetime, timedelta, timezone, time as dtime
from typing import TypedDict, List, Literal
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from IPython.display import HTML, display
from langchain_google_genai import ChatGoogleGenerativeAI

# موضوع اب ویب صفحے (UI) میں لکھا جاتا ہے؛ یہاں کچھ بدلنے کی ضرورت نہیں۔

# ---------- ترتیبات ----------
DAYS_WINDOW = 3          # آج سمیت کتنے دن
RESULTS_PER_SEARCH = 20  # ایک تلاش میں زیادہ سے زیادہ خبریں (Tavily کی حد 20)
EXTRA_QUERIES = 1        # موضوع کے علاوہ کتنے کلیدی الفاظ سے بھی تلاش
MIN_SCORE_KEEP = 0.5     # کلیدی لفظ نہ ملے مگر Tavily کا اسکور اتنا ہو تو بھی خبر رکھیں
BATCH_SIZE = 8           # Gemini کی ایک کال میں کتنی خبریں (چھوٹا گروپ = صاف اردو)
RETRY_SIZE = 3           # خراب جواب آئے تو ان خبروں کو اتنے کے گروپ میں دوبارہ بھیجنا
MAX_WORKERS = 5          # بیک وقت کتنی تلاشیں
KEEP_UNDATED = False     # False = جس خبر کی تاریخ معلوم نہ ہو وہ نہیں دکھانی (درستی پہلے)
SHOW_PARTIAL = False     # False = صرف وہ خبریں جن کا اصل موضوع علاقہ ہو؛ True = جزوی ذکر والی (موسم، ملک گیر مہم) بھی
DUP_RATIO = 0.5          # ایک ہی ذریعے کے دو صفحات کے الفاظ اتنے ملتے ہوں تو دوسرا ہٹا دیں (دہرائی ہوئی خبر)
MAX_READ = 40            # ایک رن میں Gemini زیادہ سے زیادہ اتنی خبریں پڑھے (نئی پہلے)؛ باقی 'Filtered out' میں وجہ کے ساتھ دکھیں
USE_CACHE = True         # دوبارہ چلانے پر پرانے نتائج استعمال ہوں (Tavily/Gemini کی کالز بچتی ہیں)

PKT = timezone(timedelta(hours=5))
URDU_MONTHS = ["جنوری", "فروری", "مارچ", "اپریل", "مئی", "جون",
               "جولائی", "اگست", "ستمبر", "اکتوبر", "نومبر", "دسمبر"]
MONTHS = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
          "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
          "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
          "nov": 11, "november": 11, "dec": 12, "december": 12}
CACHE_VER = "v10"         # ورژن بدلنے سے پرانا (خراب) کیشے خود بخود نظرانداز ہو جاتا ہے

PK_DOMAINS = [
    # ٹی وی چینلز
    "geo.tv", "arynews.tv", "samaa.tv", "dunyanews.tv", "aaj.tv",
    "92newshd.tv", "humnews.pk", "expressnews.tv", "24newshd.tv", "bolnews.com",
    # اخبارات
    "dawn.com", "tribune.com.pk", "thenews.com.pk", "brecorder.com",
    "nation.com.pk", "pakistantoday.com.pk", "jang.com.pk", "express.pk",
    "dailytimes.com.pk", "pakobserver.net", "urdupoint.com",
    "dunya.com.pk", "nawaiwaqt.com.pk", "dailypakistan.com.pk", "dailyausaf.com",
    # سرکاری خبر رساں ادارے
    "app.com.pk", "radio.gov.pk", "ptv.com.pk",
]

# فہرست/ٹیگ/ٹرینڈ صفحات خبر نہیں ہوتے
NON_ARTICLE_SEGMENTS = {"tag", "tags", "trends", "trend", "topic", "topics", "category",
                        "categories", "author", "authors", "search", "bullets", "e-paper", "epaper"}

# کیشے: سیل دوبارہ چلانے پر بھی یاد رہتے ہیں
try:
    SEARCH_CACHE
except NameError:
    SEARCH_CACHE = {}
try:
    EXTRACT_CACHE
except NameError:
    EXTRACT_CACHE = {}
try:
    DEAD_STREAK
except NameError:
    DEAD_STREAK = {}        # ذریعہ -> کتنے رنز لگاتار دونوں تلاشوں پر Tavily سے کچھ نہیں ملا
try:
    CREDITS_USED
except NameError:
    CREDITS_USED = 0        # اس سیشن میں Tavily کی اصل کالز (کیشے والی نہیں)
REGION_WORDS = set()
DROPPED = []   # ہٹائی گئی خبریں اور وجہ (JSON میں جاتی ہیں تاکہ جانچ ہو سکے کہ کوئی درست خبر ضائع تو نہیں ہوئی)
def note_drop(a, reason):
    DROPPED.append({"source": a.get("source") or a.get("dom"), "title": a["title"], "url": a["url"], "reason": reason})
try:
    SUSPECT_TIMES
except NameError:
    SUSPECT_TIMES = {"01:00", "16:00"}   # وہ وقت جو Tavily بہت سی خبروں پر ایک جیسا دیتا ہے (اصل وقت نہیں)

# ---------- State ----------
class NewsState(TypedDict):
    topic: str
    queries: List[str]
    keywords: List[str]
    scope: str
    start_date: str
    end_date: str
    articles: List[dict]
    stats: dict
    domain_found: dict
    comparison: dict

# ---------- مددگار فنکشن ----------
def urdu_date(d):
    return f"{d.day} {URDU_MONTHS[d.month - 1]} {d.year}"

# اردو/عربی/انگریزی اور عام علامات کے سوا کسی اور رسم الخط کے حروف (جیسے بنگالی) ہٹا دیتا ہے
_FOREIGN = re.compile(r"[ऀ-෿฀-໿က-႟぀-ヿ㐀-鿿가-힯]")
_AR2UR = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی", "ه": "ہ"})
def clean(text):
    # دوسرے رسم الخط ہٹاتا ہے اور عربی/پشتو کے ك ي ى ه کو اردو کے ک ی ی ہ میں بدلتا ہے (جیسے "نجيب" ← "نجیب")
    return _FOREIGN.sub("", text or "").translate(_AR2UR).strip()

# عربی کے وہ حروف جو اردو میں نہیں لکھے جاتے؛ ٹوٹے پھوٹے جواب میں یہ بکثرت آتے ہیں
_ARABIC_ONLY = re.compile(r"[كيهة]")
_LATIN = re.compile(r"[A-Za-z]")
_URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")
def mixed_script(text):
    # ایک ہی لفظ میں اردو اور انگریزی حروف ملے ہوں (جیسے "شیschedule") تو لفظ ٹوٹا ہوا ہے
    for tok in (text or "").split():
        tok = re.sub(r"[^\w]", "", tok)
        if _LATIN.search(tok) and _URDU_SCRIPT.search(tok):
            return True
    return False

def garbled(text, src="", strict=True):
    # True اگر متن ٹوٹا پھوٹا لگے۔ src = اصل خبر کا متن (اس میں عربی حروف ہوں تو وہ جائز ہیں)
    text = text or ""
    if len(_ARABIC_ONLY.findall(text)) >= 2 and not _ARABIC_ONLY.search(src or ""):
        return True
    if mixed_script(text):
        return True
    if not strict:
        return False
    words = text.split()
    if any(words[i] == words[i + 1] == words[i + 2] for i in range(len(words) - 2)):
        return True
    return any(c >= 6 for w, c in Counter(w for w in words if len(w) > 2).items())

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUM_WORDS = ["گیارہ", "بارہ", "تیرہ", "چودہ", "پندرہ", "سولہ", "سترہ", "اٹھارہ", "انیس", "بیس", "اکیس",
              "تیس", "اکتیس", "چالیس", "پچاس", "ساٹھ", "ستر", "اسی", "نوے", "سو", "ہزار", "لاکھ", "کروڑ", "ارب"]
def bad_numbers(text, src):
    # جواب میں کوئی بڑا عدد یا عددی لفظ ایسا ہو جو اصل خبر میں نہیں تھا تو True (جیسے 31 کی جگہ "اکیس")
    text, src = (text or "").translate(_DIGITS), (src or "").translate(_DIGITS)
    src_nums = set(re.findall(r"\d+", src))
    if any(int(n) > 10 and n not in src_nums for n in re.findall(r"\d+", text)):
        return True
    toks = set(re.sub(r"[^\w]", "", t) for t in text.split())
    src_toks = set(re.sub(r"[^\w]", "", t) for t in src.split())
    return any(w in toks and w not in src_toks for w in _NUM_WORDS)

_OUTLETS = ["اے آر وائی", "جیو", "ڈان", "سما", "دنیا نیوز", "ایکسپریس", "بی بی سی", "رائٹرز",
            "اے پی پی", "پی ٹی وی", "بول", "ہم نیوز", "اے پی", "اے ایف پی"]
def bad_attribution(text, src):
    # خلاصے میں کسی چینل/ادارے کا حوالہ ہو جو اصل خبر میں نہیں تھا تو True
    t, c = re.sub(r"\s+", "", text or ""), re.sub(r"\s+", "", src or "")
    return any(re.sub(r"\s+", "", n) in t and re.sub(r"\s+", "", n) not in c for n in _OUTLETS)

def ask(model, prompt):
    # Gemini کی کال؛ ناکامی پر رک کر دو بار دوبارہ کوشش
    for attempt in range(3):
        try:
            return model.invoke(prompt)
        except Exception as e:
            print("Gemini کی غلطی:", str(e)[:120])
            if attempt < 2:
                wait = 20 * (attempt + 1)
                print(f"{wait} سیکنڈ رک کر دوبارہ کوشش")
                time.sleep(wait)
    return None

def parse_date(s):
    # تاریخ کو پاکستانی وقت میں بدل کر واپس کرتا ہے
    if not s:
        return None
    try:
        d = parsedate_to_datetime(s)
    except Exception:
        try:
            d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            return None
    if d.tzinfo is not None:
        d = d.astimezone(PKT).replace(tzinfo=None)
    return d

def _safe_date(y, m, d):
    try:
        return date(y, m, d)
    except ValueError:
        return None

def date_from_url(url):
    # لنک میں لکھی تاریخ، کہیں بھی: 2026-12-07، 07-12-2026، 07-dec-2026، 1st-dec-2026، 19-november-2026
    p = urlparse(url).path.lower()
    m = re.search(r"(?<!\d)(20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)", p)
    if m:
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            return d
    m = re.search(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?-([a-z]{3,9})-(20\d{2})(?!\d)", p)
    if m and m.group(2) in MONTHS:
        d = _safe_date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
        if d:
            return d
    m = re.search(r"(?<!\d)(\d{1,2})-(\d{1,2})-(20\d{2})(?!\d)", p)
    if m:
        d = _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if d:
            return d
    return None

def resolve_date(published, url):
    # تاریخ کی حیثیت: published (Tavily سے) / from_url (لنک سے) / unknown
    dt, ud = parse_date(published), date_from_url(url)
    if dt and ud and abs((dt.date() - ud).days) > 1:
        return datetime.combine(ud, dtime(0, 0)), "from_url"
    if dt:
        return dt, "published"
    if ud:
        return datetime.combine(ud, dtime(0, 0)), "from_url"
    return None, "unknown"

def is_non_article(url, title):
    u = urlparse(url)
    segs = [s for s in u.path.lower().split("/") if s]
    if not segs:
        return True                                   # ہوم پیج
    if any(s in NON_ARTICLE_SEGMENTS for s in segs):
        return True
    if "page=" in u.query.lower():
        return True
    last = segs[-1]
    if not re.search(r"\d", u.path) and last.count("-") <= 3:
        return True                                   # سیکشن صفحہ (جیسے /ajk یا /azad-jammu-kashmir)
    if re.match(r"^\s*(mon|tues|wednes|thurs|fri|satur|sun)day,?\s+\d{1,2}\s+\w+\s+20\d{2}", title or "", re.I):
        return True                                   # عنوان کی جگہ صرف تاریخ/وقت لکھا ہو (بلیٹن صفحہ)
    if (title or "").strip().lower() in {"radio pakistan", "ptv news", "associated press of pakistan"}:
        return True                                   # عنوان کی جگہ صرف ادارے کا نام (بلیٹن/ہوم قسم کا صفحہ)
    if re.match(r"^\s*(tag|tags|trends?|topic|category|author)\s*[:\-–|]", title or "", re.I):
        return True
    return False

def sort_key(a):
    # نئی سے پرانی؛ ایک دن کے اندر قابلِ بھروسا وقت والی خبریں اوپر؛ بغیر تاریخ سب سے آخر میں
    dt = a["dt"]
    if dt is None:
        return (0, datetime.min)
    t = dt if a.get("time_ok") else datetime.combine(dt.date(), dtime.min)
    return (1, t)

def tavily_search(domain, query, start, end):
    global CREDITS_USED
    key = (domain, query, str(start), str(end))
    if USE_CACHE and key in SEARCH_CACHE:
        return SEARCH_CACHE[key]
    res = None
    for attempt in range(2):
        try:
            # حد کے کناروں کے لیے ایک دن آگے پیچھے مانگتے ہیں؛ اصل چھانٹی Python کرتا ہے
            CREDITS_USED += 1
            res = client.search(
                query=query, topic="news",
                start_date=str(start - timedelta(days=1)),
                end_date=str(end + timedelta(days=1)),
                max_results=RESULTS_PER_SEARCH, include_domains=[domain],
            )
            break
        except Exception:
            time.sleep(2)
    if res is None:   # آخری سہارا: "پچھلے n دن" والا طریقہ
        CREDITS_USED += 1
        res = client.search(
            query=query, topic="news", days=DAYS_WINDOW + 2,
            max_results=RESULTS_PER_SEARCH, include_domains=[domain],
        )
    SEARCH_CACHE[key] = res
    return res

# ---------- نوڈ 1: تلاش (Tavily) ----------
def search_node(state: NewsState):
    s = date.fromisoformat(state["start_date"])
    e = date.fromisoformat(state["end_date"])
    # جس ذریعے سے لگاتار 2 رنز میں دونوں تلاشوں پر کچھ نہیں ملا اس پر اب صرف پہلی تلاش (کریڈٹ بچت)
    tasks = [(d, q) for d in PK_DOMAINS for q in state["queries"]
             if q == state["queries"][0] or DEAD_STREAK.get((state["topic"], d), 0) < 2]
    credits_before = CREDITS_USED
    DROPPED.clear()

    def work(t):
        try:
            return t, tavily_search(t[0], t[1], s, e), None
        except Exception as ex:
            return t, None, str(ex)[:100]

    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        results = list(pool.map(work, tasks))

    raw, seen = [], set()
    domain_raw = {d: 0 for d in PK_DOMAINS}
    failed = out_of_window = lists_dropped = 0
    domain_found = {d: 0 for d in PK_DOMAINS}
    for (dom, _q), res, err in results:
        if err:
            failed += 1
            continue
        domain_raw[dom] += len(res["results"])
        for a in res["results"]:
            key = a["url"].split("?")[0].rstrip("/")
            if key in seen:
                continue
            seen.add(key)
            if is_non_article(a["url"], a["title"]):
                lists_dropped += 1
                note_drop({**a, "source": dom}, "فہرست/ٹیگ/بلیٹن صفحہ، خبر نہیں")
                continue
            dt, status = resolve_date(a.get("published_date"), a["url"])
            raw.append({
                "source": dom,   # فہرست والا نام (english.aaj.tv بھی aaj.tv میں شمار ہوگا)
                "dom": dom,
                "title": a["title"],
                "url": a["url"],
                "content": a["content"] or "",
                "date": a.get("published_date"),
                "dt": dt,
                "date_status": status,
                "time_ok": status == "published" and " 00:00:00" not in str(a.get("published_date")),
                "repeated": False,
                "date_approx": False,
                "score": a.get("score") or 0,
            })

    # جو وقت کئی خبروں پر ایک جیسا ہو (مثلاً 16:00 یا 01:00) وہ اصل وقت نہیں ہوتا؛ اسے چھپا دیں
    common = Counter(a["dt"].strftime("%H:%M") for a in raw if a["time_ok"])
    SUSPECT_TIMES.update(t for t, c in common.items() if c >= 3)   # آئندہ رنز میں بھی یاد رہے
    for a in raw:
        if a["time_ok"] and (common[a["dt"].strftime("%H:%M")] >= 3 or a["dt"].strftime("%H:%M") in SUSPECT_TIMES):
            a["time_ok"] = False
            a["repeated"] = True
    # ایسی خبروں کا دن بھی ایک دن آگے پیچھے ہو سکتا ہے: لنک میں تاریخ ہو تو وہی مانیں، ورنہ "تقریبی" لکھیں
    for a in raw:
        if a["repeated"]:
            ud = date_from_url(a["url"])
            if ud:
                a["dt"], a["date_status"] = datetime.combine(ud, dtime(0, 0)), "from_url"
            else:
                a["date_approx"] = True

    articles = []
    for a in raw:
        dt = a["dt"]
        if dt is not None and not (s <= dt.date() <= e):
            out_of_window += 1
            note_drop(a, f"مدت سے باہر ({dt.date()})")
            continue
        if dt is None and not KEEP_UNDATED:
            note_drop(a, "تاریخ معلوم نہیں")
            continue
        domain_found[a["dom"]] += 1
        articles.append(a)

    if not failed:   # ناکام تلاش کو "خالی" نہ گنیں
        for d in PK_DOMAINS:
            k = (state["topic"], d)
            DEAD_STREAK[k] = DEAD_STREAK.get(k, 0) + 1 if domain_raw[d] == 0 else 0
    skipped = len(PK_DOMAINS) * len(state["queries"]) - len(tasks)
    print(f"Tavily کریڈٹ (اندازاً، ہر تلاش = 1): اس رن میں {CREDITS_USED - credits_before} | اس سیشن میں کل {CREDITS_USED} "
          f"| خالی ذرائع پر بچائی گئی تلاشیں: {skipped}  (اصل گنتی Tavily ڈیش بورڈ پر دیکھیں)")
    print(f"تلاشیں: {len(tasks)} | ناکام: {failed} | خبریں حد کے اندر: {len(articles)} "
          f"| فہرست/ٹیگ صفحات ہٹائے: {lists_dropped} | حد سے باہر: {out_of_window}")
    stats = {"searches": len(tasks), "failed_searches": failed, "found": len(articles),
             "list_pages_dropped": lists_dropped, "out_of_window": out_of_window}
    return {"articles": articles, "stats": stats, "domain_found": domain_found}

# ---------- نوڈ 2: مفت چھانٹی (Python، کوئی LLM کال نہیں) ----------
def norm_ar(t):
    # عربی/پشتو لکھائی کے حروف کو اردو کے حروف میں بدلتا ہے تاکہ "كشمير" بھی "کشمیر" سے ملے
    return (t or "").translate(_AR2UR).lower()

def filter_node(state: NewsState):
    kws = [norm_ar(k.strip()) for k in state["keywords"] if k.strip()]

    def match(a):
        text = norm_ar(a["title"] + " " + a["content"])
        return any(k in text for k in kws) or a["score"] >= MIN_SCORE_KEEP

    kept = [a for a in state["articles"] if match(a)] if kws else list(state["articles"])
    for a in state["articles"]:
        if a not in kept:
            note_drop(a, "عنوان/متن میں کلیدی لفظ نہیں اور اسکور کم")
    kept.sort(key=sort_key, reverse=True)
    if len(kept) > MAX_READ:
        for a in kept[MAX_READ:]:
            note_drop(a, f"ایک رن میں پڑھنے کی حد ({MAX_READ}) سے زیادہ")
        kept = kept[:MAX_READ]
    print(f"کلیدی الفاظ/اسکور کے بعد: {len(kept)} خبریں Gemini کو جا رہی ہیں")
    return {"articles": kept, "stats": {**state["stats"], "screened": len(kept)}}

# ---------- نوڈ 3: Extract (Gemini، گروپوں میں) ----------
class Item(BaseModel):
    id: int
    headline_matches_text: bool
    relevance: Literal["main", "partial", "none"]
    headline_ur: str
    summary: str
    emphasis: str

class Batch(BaseModel):
    items: List[Item]

# خبر نکالنے اور موازنے کے لیے Gemini کو "medium" سوچ کا درجہ دیتے ہیں (minimal پر جواب ٹوٹے آ رہے تھے)
try:
    llm_x = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", thinking_level="medium")
except Exception as e:
    print("thinking_level نہیں لگ سکا، عام llm چلے گا:", str(e)[:80])
    llm_x = llm
extractor = llm_x.with_structured_output(Batch)
NO_SUMMARY = "(خلاصہ دستیاب نہیں؛ سرخی اور لنک دیکھیں)"

_SUFFIX = re.compile(r"\s*[-–|]\s*(?:پاکستان\s*[-–|]\s*)?(?:ہم نیوز|ایکسپریس اردو|اردو پوائنٹ|اُردو پوائنٹ|ڈان نیوز|جیو نیوز|سما نیوز|دنیا نیوز|اے آر وائی نیوز)\s*$")
def strip_suffix(t):
    # سرخی کے آخر سے چینل کا نام ہٹاتا ہے (جیسے "... - ہم نیوز")
    return _SUFFIX.sub("", t or "").strip()

_STOP = {"کیا", "کیے", "گیا", "گئی", "گئے", "جائے", "جائیں", "ہوگا", "ہوں", "ہیں", "لیے", "والے", "والی", "بعد",
         "بتایا", "کرنے", "کرتے", "کریں", "طرف", "مطابق", "ساتھ", "علاوہ", "متعلق", "کرتا", "کرتی", "ہوئی", "ہوئے"}
def _words(t):
    toks = {re.sub(r"[^\w]", "", w) for w in (t or "").split()}
    return {w for w in toks if len(w) >= 4 and w not in _STOP and w not in REGION_WORDS}

def trim_sidebar(summary, title, headline):
    # دوسرے اور بعد کے جملے میں سرخی/پہلے جملے سے کوئی مشترک لفظ (علاقے کے نام کے سوا) نہ ہو تو وہ سائیڈ پٹی کا بھٹکا ہوا جملہ ہے
    sents = [x for x in re.split(r"(?<=[۔.؟?!])\s+", (summary or "").strip()) if x]
    if len(sents) < 2:
        return summary
    ref = _words(title + " " + headline + " " + sents[0])
    keep = [sents[0]] + [x for x in sents[1:] if _words(x) & ref]
    return " ".join(keep)

def near_dup(a, b):
    # ایک ہی ذریعے کے دو صفحات جن کی سرخی+خلاصہ تقریباً ایک ہی ہو
    if a["source"] != b["source"]:
        return False
    A, B = _words(a["headline_ur"] + " " + a["summary"]), _words(b["headline_ur"] + " " + b["summary"])
    return bool(A and B) and len(A & B) / min(len(A), len(B)) >= DUP_RATIO

def _finish(a, it):
    mismatch = bool(it) and not it.get("headline_matches_text", True)   # متن اور سرخی میل نہیں کھاتے
    return {**a, "mismatch": mismatch,
            "headline_ur": re.sub(r"[\s.…]+$", "", strip_suffix(clean(it["headline_ur"]))) if it else "",
            "summary": trim_sidebar(clean(it["summary"]), a["title"], it["headline_ur"]) if it and not mismatch and it["summary"].strip() not in ("", "-") else NO_SUMMARY,
            "emphasis": clean(it["emphasis"]) if it and not mismatch else "-",
            "relevance": it["relevance"] if it else "unchecked"}

def latin_heavy(text):
    # انگریزی حروف اردو حروف سے زیادہ ہوں تو True (اردو ترجمہ مانگا گیا تھا)
    return len(_LATIN.findall(text or "")) > len(_URDU_SCRIPT.findall(text or ""))

def _item_ok(d, src, strict=True):
    if strict and latin_heavy(d["headline_ur"]):
        return False
    if any(bad_numbers(d[k], src) for k in ("headline_ur", "summary", "emphasis")):
        return False
    if strict and any(bad_attribution(d[k], src) for k in ("summary", "emphasis")):
        return False
    return not any(garbled(d[k], src, strict) for k in ("headline_ur", "summary", "emphasis"))

def _extract_chunk(chunk, scope_text, strict=True):
    # گروپ کی خبریں Gemini کو بھیجتا ہے؛ صرف صاف جوابات {نمبر: جواب} کی شکل میں لوٹاتا ہے
    text = "\n\n".join(
        f"[{i}] ذریعہ: {a['source']}\nسرخی: {a['title']}\nمتن: {a['content'][:700]}"
        for i, a in enumerate(chunk)
    )
    prompt = f"""آپ پاکستانی خبروں کے ایڈیٹر ہیں۔ مطلوبہ دائرہ:
{scope_text}

نیچے کئی خبریں ہیں، ہر ایک کا نمبر ہے:

{text}

ہر خبر کے لیے یہ واپس کریں (تمام خبروں کا جواب ضروری ہے، کوئی نمبر نہ چھوٹے):
- id: وہی نمبر۔
- headline_matches_text: True تب جب دیا گیا متن اسی سرخی کی خبر کے بارے میں ہو۔ اگر متن کسی اور خبر کا لگے (صفحے کی سائیڈ پٹی، فہرست یا غیر متعلقہ حصہ) تو False۔ اگر سرخی کا موضوع اور متن کا موضوع الگ ہوں تو لازماً False۔
- relevance:
"main": خبر کا اصل موضوع اوپر کے دائرے کے اندر ہو۔
"partial": دائرے کا ذکر ہو مگر خبر کا اصل موضوع ملک گیر یا کوئی اور ہو (مثلاً ملک بھر کی مہم جس میں دائرے کے اضلاع بھی شامل ہوں)۔
"none": خبر کا دائرے سے تعلق نہ ہو، یا دوسرے ملک یا علاقے کی ہو۔
  اگر headline_matches_text False ہو تو relevance صرف سرخی دیکھ کر طے کریں۔
- headline_ur: سرخی کا سادہ اردو ترجمہ۔ سرخی کے نام ضرور رکھیں۔
- summary: اردو میں دو جملوں کا خلاصہ، صرف دیے گئے متن سے۔ متن یا سرخی میں جو نام ہو وہ لکھیں، "رہنما" یا "وزیر" جیسے مبہم لفظ نہیں۔ اپنی طرف سے کوئی بات نہ جوڑیں۔ متن میں اگر دوسری خبروں کے ٹکڑے ہوں (سائیڈ پٹی، متعلقہ خبریں، دیگر سرخیاں) تو انہیں خلاصے میں شامل نہ کریں؛ خلاصہ صرف سرخی والی خبر کا ہو۔ headline_matches_text False ہو یا relevance "none" ہو تو "-" لکھیں۔
- emphasis: اس ذریعے نے کس پہلو پر زور دیا، اردو میں ایک جملہ۔ relevance "none" ہو تو "-" لکھیں۔
تمام اعداد ہندسوں میں لکھیں (31، نہ کہ لفظوں میں) اور وہی لکھیں جو متن میں ہوں۔ جس ادارے یا چینل کا ذکر متن میں نہ ہو اس کا حوالہ نہ دیں۔
صاف، درست اردو (ک، ی، ہ) استعمال کریں؛ عربی کے ك ي ه نہ لکھیں اور کوئی لفظ دہرائیں نہیں۔"""

    res = ask(extractor, prompt)
    out = {}
    if res is None:
        return out
    why = Counter()
    for it in res.items:
        d = it.model_dump()
        if not (0 <= d["id"] < len(chunk)):
            why["غلط نمبر"] += 1
        elif not _item_ok(d, chunk[d["id"]]["title"] + " " + chunk[d["id"]]["content"], strict):
            why["ٹوٹا ہوا متن"] += 1
        else:
            out[d["id"]] = d
    why["جواب میں شامل ہی نہیں"] = len(chunk) - len(out) - sum(why.values())
    why = {k: v for k, v in why.items() if v > 0}
    if why:
        print("   رد ہونے کی وجہ:", why)
    return out

def extract_node(state: NewsState):
    arts, kept = state["articles"], []
    cache = EXTRACT_CACHE if USE_CACHE else {}
    ck = lambda a: (a["url"], state["scope"], CACHE_VER)

    def run(items, size, strict=True):
        for b in range(0, len(items), size):
            chunk = items[b:b + size]
            got = _extract_chunk(chunk, state["scope"], strict)
            for i, a in enumerate(chunk):
                if i in got:
                    cache[ck(a)] = got[i]
            time.sleep(1)

    def cached_ok(a):
        d = cache.get(ck(a))
        return bool(d) and _item_ok(d, a["title"] + " " + a["content"], strict=False)
    for a in arts:                                  # پرانا خراب جواب کیشے میں ہو تو نکال دیں
        if ck(a) in cache and not cached_ok(a):
            del cache[ck(a)]
    todo = [a for a in arts if ck(a) not in cache]
    run(todo, BATCH_SIZE)
    again = [a for a in todo if ck(a) not in cache]       # جو ادھورے یا ٹوٹے رہے
    if again:
        print(f"{len(again)} خبروں کا جواب ٹھیک نہیں آیا، چھوٹے گروپوں میں دوبارہ بھیج رہا ہوں")
        run(again, RETRY_SIZE)
        last = [a for a in again if ck(a) not in cache]
        if last:
            print(f"{len(last)} خبریں اب بھی باقی ہیں، ایک ایک کر کے بھیج رہا ہوں")
            run(last, 1, strict=False)   # آخری موقع: دہرانے کی سختی ہٹا دی جاتی ہے

    REGION_WORDS.clear()
    REGION_WORDS.update(w for k in state["keywords"] for w in re.sub(r"[^\w\s]", "", k).split())
    kws_flat = [re.sub(r"\s+", "", k.lower()) for k in state["keywords"] if k.strip()]
    def title_has_kw(a):
        t = re.sub(r"\s+", "", (a["title"] + a.get("headline_ur", "") + a["url"]).lower())
        return any(k in t for k in kws_flat)

    dropped = unchecked = 0
    for a in arts:
        rec = _finish(a, cache.get(ck(a)))
        rec["title_mismatch"] = False
        if rec["relevance"] == "main" and kws_flat and not title_has_kw(rec):
            rec["title_mismatch"] = True
            body = re.sub(r"\s+", "", (rec["summary"] + rec["emphasis"]).lower())
            if not any(k in body for k in kws_flat):
                rec["relevance"] = "partial"  # سرخی اور خلاصہ دونوں میں علاقے کا ذکر نہیں: اصل موضوع علاقہ نہیں
        if rec.get("mismatch") and kws_flat and not title_has_kw(rec):
            dropped += 1                      # صفحے کا متن سرخی سے میل نہیں کھاتا اور سرخی میں علاقہ نہیں: رد
            note_drop(rec, "صفحے کا متن سرخی سے میل نہیں کھاتا")
            continue
        if rec["relevance"] == "main" and re.search(r"مقبوضہ|occupied|iiojk|\biok\b|بھارتی زیر",
                                                    (rec["title"] + " " + rec["headline_ur"]).lower()):
            rec["relevance"] = "partial"      # مقبوضہ/بھارتی کشمیر کی خبر دائرے سے باہر ہے؛ صرف جزوی ذکر مانی جائے
        if rec["relevance"] == "none" or (rec["relevance"] == "partial" and not SHOW_PARTIAL):
            dropped += 1
            note_drop(rec, "Gemini: موضوع سے تعلق نہیں" if rec["relevance"] == "none" else "صرف جزوی ذکر / اصل موضوع علاقہ نہیں")
            continue
        if rec["relevance"] == "unchecked":
            unchecked += 1
        kept.append(rec)
    final = []
    dups = 0
    for r in kept:   # دہرائی ہوئی (تقریباً یکساں) خبر: جس کا خلاصہ لمبا ہو وہ رہے
        j = next((i for i, o in enumerate(final) if near_dup(o, r)), None)
        if j is None:
            final.append(r)
        else:
            dups += 1
            if len(r["summary"]) > len(final[j]["summary"]):
                final[j] = r
    kept = final
    if dups:
        print(f"ایک ہی ذریعے کی دہرائی ہوئی خبریں ہٹائیں: {dups}")
    print(f"Gemini نے غیر متعلقہ رد کیں: {dropped} | بغیر جانچ کے رہیں: {unchecked} | باقی: {len(kept)}")
    return {"articles": kept, "stats": {**state["stats"], "irrelevant_dropped": dropped,
                                         "unchecked": unchecked, "shown": len(kept)}}

# ---------- نوڈ 4: موازنہ (Gemini کی ایک کال) ----------
class StoryCmp(BaseModel):
    story: str
    article_ids: List[int]
    wording: str
    common: str
    difference: str

class Comparison(BaseModel):
    stories: List[StoryCmp]

class GroupCheck(BaseModel):
    story_index: int
    wrong_ids: List[int]

class Verification(BaseModel):
    groups: List[GroupCheck]

comparer = llm_x.with_structured_output(Comparison)
verifier = llm_x.with_structured_output(Verification)

_OUTLET_NAMES = ["نوائے وقت", "نوے وقت", "ڈنیا", "دنیا نیوز", "ڈان نیوز", "جیو نیوز", "اے آر وائی", "ایکسپریس",
                 "اردو پوائنٹ", "ہم نیوز", "ڈیلی پاکستان", "اے پی پی", "ڈیلی اوصاف", "سما نیوز"]
def names_outlet(t):
    # Gemini ادارے کے نام بگاڑ دیتا ہے (دنیا ← "ڈنیا")؛ اس لیے ایسا جملہ رکھنا ہی نہیں
    t = re.sub(r"\s+", "", t or "")
    return any(re.sub(r"\s+", "", n) in t for n in _OUTLET_NAMES)

def compare_node(state: NewsState):
    usable = [a for a in state["articles"] if a["relevance"] == "main" and a["summary"] != NO_SUMMARY]
    if len({a["source"] for a in usable}) < 2:
        return {"comparison": {}}

    material = "\n\n".join(
        f"[{i}] ذریعہ: {a['source']}\nسرخی: {a['title']}\nخلاصہ: {a['summary']}"
        for i, a in enumerate(usable)
    )
    prompt = f"""آپ پاکستانی میڈیا کے تجزیہ کار ہیں۔
موضوع: {state['topic']}
مدت: {state['start_date']} سے {state['end_date']}

نیچے مختلف ذرائع کی خبریں ہیں، ہر ایک کا نمبر ہے:

{material}

کام: ان خبروں کو واقعات کے حساب سے گروپ کریں۔
- ایک گروپ (story) میں صرف وہ خبریں رکھیں جو بالکل ایک ہی واقعے کی ہوں (ایک ہی کام، ایک ہی شخصیت یا ادارہ، ایک ہی موقع)۔ ایک موضوع سے ملتے جلتے مگر الگ واقعات کو ایک گروپ میں نہ ملائیں۔ مثلاً ایک خبر کسی احتجاج کے خاتمے کی ہو اور دوسری الیکشن کی تیاری کی، تو یہ الگ واقعات ہیں چاہے ایک خبر میں دوسرے کا ذکر ہو؛ گروپ میں سب خبریں وہی واقعہ بیان کریں جو story کے عنوان میں ہے۔
- گروپ میں کم از کم دو مختلف ذرائع کی خبریں ہوں۔ جس خبر کا جوڑ نہ ملے اسے چھوڑ دیں۔ ایک خبر صرف ایک گروپ میں آئے۔ زیادہ سے زیادہ 5 گروپ۔
- کوئی گروپ نہ بنے تو stories خالی فہرست رکھیں۔
ہر گروپ کے لیے (صرف اردو، صاف الفاظ میں):
    story: واقعے کا مختصر عنوان۔
    article_ids: اس گروپ کی خبروں کے نمبر۔
    wording: سرخیوں کے الفاظ کا واضح فرق؛ نہ ہو تو خالی چھوڑیں۔
    common: ان خبروں میں جو بات سب میں مشترک ہو، ایک جملہ۔
    difference: ان خبروں کے بیان میں جو فرق اوپر کے متن میں صاف لکھا ہو، ایک جملہ؛ نہ ہو تو خالی چھوڑیں۔ اندازہ نہ لگائیں۔
- بریکٹ میں اضافی نوٹ نہ لکھیں۔
- common اور difference میں کسی چینل یا اخبار کا نام نہ لکھیں؛ "ایک خبر" اور "دوسری خبر" جیسے الفاظ استعمال کریں۔"""
    res = ask(comparer, prompt)
    if res is None:
        return {"comparison": {"failed": True}}

    used, groups = set(), []
    for s_ in res.stories:
        ids = [i for i in dict.fromkeys(s_.article_ids) if 0 <= i < len(usable) and i not in used]
        if len({usable[i]["source"] for i in ids}) < 2:
            continue
        used.update(ids)
        groups.append({"story": clean(s_.story), "ids": ids,
                       "wording": "",   # Gemini یہاں ادارے کے نام بگاڑ دیتا تھا (نوائے وقت ← "نوے وقت")، اس لیے نہیں رکھتے
                       "common": "" if names_outlet(s_.common) else clean(s_.common),
                       "difference": "" if names_outlet(s_.difference) else clean(s_.difference)})

    # دوسری جانچ: ہر گروپ میں صرف وہ خبریں رہیں جن کی سرخی کا اصل واقعہ گروپ کے عنوان والا ہو
    if groups:
        listing = "\n\n".join(
            f"گروپ {gi}: {g['story']}\n" + "\n".join(f"  [{i}] سرخی: {usable[i]['title']}" for i in g["ids"])
            for gi, g in enumerate(groups))
        vprompt = f"""نیچے خبروں کے گروپ ہیں۔ ہر گروپ کے عنوان میں ایک واقعہ لکھا ہے۔
{listing}

ہر گروپ کے لیے وہ خبریں بتائیں (wrong_ids) جن کی **سرخی** کا اصل واقعہ گروپ کے عنوان والے واقعے سے مختلف ہو۔
صرف سرخی دیکھیں۔ اگر سرخی کسی اور واقعے کی خبر ہے تو وہ غلط ہے، چاہے وہ پس منظر میں اس واقعے کا ذکر کرے۔
سب ٹھیک ہوں تو wrong_ids خالی فہرست رکھیں۔ story_index وہی گروپ نمبر ہو۔"""
        vres = ask(verifier, vprompt)
        if vres is not None:
            for gc in vres.groups:
                if 0 <= gc.story_index < len(groups):
                    g = groups[gc.story_index]
                    bad = set(gc.wrong_ids) & set(g["ids"])
                    if bad:
                        g["ids"] = [i for i in g["ids"] if i not in bad]
                        g["common"] = g["difference"] = g["wording"] = ""   # پرانا متن بڑے گروپ کا تھا، اب نہیں رکھتے
                        print(f"   موازنہ: گروپ «{g['story']}» سے {len(bad)} غیر متعلق خبر نکال دی گئی")

    stories = []
    for g in groups:
        if len({usable[i]["source"] for i in g["ids"]}) < 2:
            continue
        # ہر ذریعے کا انداز وہی ہے جو اس خبر سے پہلے نکالا جا چکا (نیا متن نہیں گھڑا جاتا)
        srcs = [{"source": usable[i]["source"], "framing": usable[i]["emphasis"]} for i in g["ids"]]
        stories.append({"story": g["story"], "sources": srcs, "wording": g["wording"],
                        "common": g["common"], "difference": g["difference"]})
    ok = lambda x: bool(clean(x)) and not garbled(x)
    stories = [x for x in stories if ok(x["story"])]
    if not stories:   # کوئی مشترک خبر نہیں: مشترکہ نکات اور فرق بھی بے معنی ہوں گے
        return {"comparison": {"stories": [], "common": [], "differences": [],
                               "conclusion": "اس مدت میں کسی ایک واقعے کو دو یا زیادہ ذرائع نے رپورٹ نہیں کیا، اس لیے موازنہ ممکن نہیں۔"}}
    common = [f"{x['story']}: {x['common']}" for x in stories if x["common"] and ok(x["common"])]
    diffs = [f"{x['story']}: {x['difference']}" for x in stories if x["difference"] and ok(x["difference"])]
    return {"comparison": {
        "stories": stories, "common": common, "differences": diffs,
        "conclusion": f"اس مدت میں {'ایک واقعے' if len(stories) == 1 else str(len(stories)) + ' واقعات'} کو ایک سے زیادہ ذرائع نے رپورٹ کیا: "
                      + "؛ ".join(x["story"] for x in stories)
                      + "۔ ہر واقعے کے نیچے دیکھیں کہ کس ذریعے نے کس پہلو پر زور دیا۔",
    }}

# ---------- گراف ----------
graph = StateGraph(NewsState)
graph.add_node("search", search_node)
graph.add_node("filter", filter_node)
graph.add_node("extract", extract_node)
graph.add_node("compare", compare_node)
graph.add_edge(START, "search")
graph.add_edge("search", "filter")
graph.add_edge("filter", "extract")
graph.add_edge("extract", "compare")
graph.add_edge("compare", END)
app = graph.compile()

# ---------- رپورٹ بنانے والے فنکشن ----------
def article_view(a):
    return {
        "source": a["source"], "title": a["title"], "headline_ur": a["headline_ur"],
        "url": a["url"], "summary": a["summary"], "emphasis": a["emphasis"],
        "relevance": a["relevance"],
        "datetime": a["dt"].isoformat(timespec="minutes") if a["dt"] else None,
        "date_status": a["date_status"], "time_shown": bool(a.get("time_ok")),
        "date_approx": bool(a.get("date_approx")),
        "title_mismatch": bool(a.get("title_mismatch")),
    }

def format_timeline(arts):
    arts = sorted(arts, key=sort_key, reverse=True)
    dated = [a for a in arts if a["dt"]]
    undated = [a for a in arts if not a["dt"]]
    if not arts:
        return "منتخب تاریخوں میں کوئی متعلقہ خبر نہیں ملی۔"
    lines, current = [], None

    def card(a):
        t = f" {a['dt'].strftime('%H:%M')}" if a["dt"] and a.get("time_ok") else ""
        tags = []
        if a["relevance"] == "partial":
            tags.append("جزوی ذکر")
        if a["date_status"] == "from_url":
            tags.append("تاریخ لنک سے")
        if a.get("date_approx"):
            tags.append("تاریخ تقریبی")
        if a.get("title_mismatch"):
            tags.append("سرخی میں علاقے کا ذکر نہیں")
        tag = f"  [{' | '.join(tags)}]" if tags else ""
        head = a["headline_ur"] or a["title"]
        return f"📰 {a['source']}{t}{tag}\n   {head}\n   {a['summary']}\n   🔗 {a['url']}\n"

    for a in dated:
        label = urdu_date(a["dt"].date())
        if label != current:
            current = label
            lines.append(f"\n━━━━━━ {label} ━━━━━━")
        lines.append(card(a))
    if undated:
        lines.append("\n━━━━━━ ⚠️ تاریخ کی تصدیق نہیں ہو سکی ━━━━━━")
        lines.append("(یہ خبریں ہو سکتا ہے منتخب مدت سے پرانی ہوں؛ لنک کھول کر تاریخ دیکھ لیں)\n")
        lines.extend(card(a) for a in undated)
    return "\n".join(lines)

def format_comparison(c, counts):
    if not c:
        return "موازنے کے لیے کم از کم دو ذرائع کی مکمل خبریں چاہییں۔"
    if c.get("failed"):
        return "موازنہ تیار نہ ہو سکا۔ دوبارہ چلائیں (باقی سب نتائج کیشے میں محفوظ ہیں، کالز نہیں لگیں گی)۔"
    out = ["۱۔ ایک ہی خبر، مختلف ذرائع کا انداز"]
    if not c["stories"]:
        out.append("   کوئی ایسی خبر نہیں ملی جسے دو یا زیادہ ذرائع نے رپورٹ کیا ہو۔")
    for s in c["stories"]:
        out.append(f"\n▪ {s['story']}")
        for x in s["sources"]:
            tag = " (نمونہ کم)" if counts.get(x["source"], 0) == 1 else ""
            out.append(f"   • {x['source']}{tag}: {x['framing']}")
        if s["wording"]:
            out.append(f"   ✎ الفاظ کا فرق: {s['wording']}")
    out.append("\n۲۔ مشترکہ نکات")
    out.extend(f"   • {x}" for x in c["common"])
    out.append("\n۳۔ اہم فرق")
    out.extend(f"   • {x}" for x in c["differences"]) if c["differences"] else out.append("   • خلاصوں میں کوئی واضح فرق درج نہیں۔")
    out.append(f"\n۴۔ مجموعی نتیجہ\n   {c['conclusion']}")
    return "\n".join(out)

def show_note(note):
    # نستعلیق فونٹ میں نوٹ (Google Fonts سے، انٹرنیٹ چاہیے)
    html = f"""
<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap" rel="stylesheet">
<div dir="rtl" style="font-family:'Noto Nastaliq Urdu',serif; font-size:20px;
     line-height:2.4; padding:14px; border:1px solid #888; border-radius:10px;">{note}</div>"""
    try:
        display(HTML(html))
    except Exception:
        print(note)

# ---------- موضوع سے تلاش کے الفاظ اور دائرہ بنانا (ایک چھوٹی Gemini کال) ----------
class Plan(BaseModel):
    keywords: List[str]
    scope: str

planner = llm_x.with_structured_output(Plan)
_GENERIC = {"pakistan", "news", "پاکستان", "خبر", "خبریں", "latest", "today", "آج", "government", "حکومت"}

def plan_topic(topic):
    prompt = f"""آپ پاکستانی خبروں کے ایڈیٹر ہیں۔ صارف نے موضوع دیا ہے: «{topic}»

1) keywords: 6 سے 10 تلاش کے الفاظ جو پاکستانی خبروں کی سرخیوں میں اس موضوع کے لیے آتے ہیں۔
   - سب سے پہلے موضوع کا بہترین اردو نام، پھر انگریزی نام، پھر متعلقہ شہر/علاقے/ادارے/اہم شخصیات کے نام (اردو اور انگریزی دونوں)۔
   - ایسے عام الفاظ نہ دیں جو ہر خبر میں آ جائیں (جیسے پاکستان، خبر، حکومت، news)۔
2) scope: ایک یا دو سادہ اردو جملے کہ کون سی خبر اس موضوع میں آتی ہے اور کون سی نہیں (جہاں ملتے جلتے نام کا دھوکا ہو سکتا ہے وہاں صاف لکھیں)۔"""
    got = ask(planner, prompt)
    kws = []
    if got:
        for k in got.keywords:
            k = k.strip()
            if len(k) >= 3 and k.lower() not in _GENERIC and k.lower() not in [x.lower() for x in kws]:
                kws.append(k)
    kws = kws[:10]
    if not kws:
        kws = [w for w in topic.split() if len(w) > 2 and w.lower() not in _GENERIC] or [topic]
    return kws, ((got.scope.strip() if got and got.scope else ""))

# ---------- ایجنٹ چلانے والا فنکشن (اب نتیجہ لوٹاتا ہے، پرنٹ نہیں کرتا) ----------
def run_agent(topic, progress=None):
    topic = re.sub(r"\s+", " ", topic).strip()[:120]
    say = progress or (lambda i: None)
    end = datetime.now(PKT).date()
    start = end - timedelta(days=DAYS_WINDOW - 1)

    say(0)   # موضوع سمجھنا
    kw_list, scope = plan_topic(topic)
    if not any(k.lower() == topic.lower() for k in kw_list):
        kw_list = [topic] + kw_list
    queries = [topic] + [k for k in kw_list if k.lower() != topic.lower()][:EXTRA_QUERIES]
    scope_text = "صرف پاکستان کے اندر کی خبریں اور پاکستانی نقطۂ نظر۔ " + (
        scope or f"خبر موضوع «{topic}» سے براہِ راست متعلق ہو۔")

    final, n = None, 0
    for st in app.stream({
        "topic": topic, "queries": queries, "keywords": kw_list, "scope": scope_text,
        "start_date": str(start), "end_date": str(end),
    }, stream_mode="values"):
        final, n = st, n + 1
        say(min(n, 4))     # 1 تلاش، 2 چھانٹی، 3 پڑھنا، 4 موازنہ
    out = final

    arts = out["articles"]
    counts = Counter(a["source"] for a in arts)
    note = (f"نوٹ: یہ خبریں {urdu_date(start)} سے {urdu_date(end)} تک کی ہیں۔ "
            f"کل {len(arts)} خبریں، {len(counts)} ذرائع سے، نئی سے پرانی ترتیب میں۔")
    export = {
        "version": 3,
        "topic": topic, "keywords": kw_list, "scope": scope_text,
        "window": {"start": str(start), "end": str(end), "days": DAYS_WINDOW, "timezone": "Asia/Karachi"},
        "generated_at": datetime.now(PKT).isoformat(timespec="minutes"),
        "stats": {**out["stats"], "domains_searched": len(PK_DOMAINS)},
        "outlets": [{"domain": d, "found": n_,
                     "shown": sum(c for s, c in counts.items() if s == d or s.endswith("." + d))}
                    for d, n_ in out["domain_found"].items()],
        "articles": [article_view(a) for a in sorted(arts, key=sort_key, reverse=True)],
        "comparison": out["comparison"],
        "dropped": list(DROPPED),
        "note": note,
    }
    with open("news_results.json", "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=1)
    return export

# ======================= ویب سرور (UI یہیں سے کھلتا ہے) =======================
import threading, uuid, logging
from flask import Flask, request, jsonify, Response
from werkzeug.serving import make_server

try:
    UI_HTML
except NameError:
    raise SystemExit("UI_HTML is missing: load newsscope_ui.html into UI_HTML first (see the notebook).")

PORT = 8765
STEPS = ["Understanding the topic", "Searching 28 outlets", "Filtering by topic and date",
         "Reading stories with AI", "Comparing outlets"]
PAGE = ("<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>[hidden]{display:none!important}body{margin:0}img{max-width:100%}</style>") + UI_HTML

try:
    RUNS
except NameError:
    RUNS = []                  # اس سیشن کے مکمل رنز (صفحہ ریفریش کرنے پر واپس آ جاتے ہیں)
JOBS = {}
_RUN_LOCK = threading.Lock()   # ایک وقت میں ایک ہی تلاش (عالمی متغیرات کی حفاظت)

web = Flask("pk_news")
logging.getLogger("werkzeug").setLevel(logging.ERROR)

@web.get("/")
def _index():
    return Response(PAGE, mimetype="text/html")

@web.get("/api/runs")
def _runs():
    return jsonify(RUNS)

def _worker(jid, topic):
    job = JOBS[jid]
    try:
        res = run_agent(topic, lambda i: job.update(step=i))
        RUNS[:] = [r for r in RUNS if not (r["topic"] == res["topic"] and r["window"]["end"] == res["window"]["end"])]
        RUNS.append(res)
        job.update(state="done", result=res)
    except Exception as e:
        print("رن ناکام:", type(e).__name__, str(e)[:200])
        job.update(state="error", error=f"{type(e).__name__}: {str(e)[:160]}")
    finally:
        _RUN_LOCK.release()

@web.post("/api/start")
def _start():
    topic = re.sub(r"\s+", " ", str((request.get_json(silent=True) or {}).get("topic", ""))).strip()
    if len(topic) < 2:
        return jsonify(error="Type a topic with at least 2 letters."), 400
    if not _RUN_LOCK.acquire(blocking=False):
        return jsonify(error="Another search is still running. Wait for it to finish."), 409
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"state": "running", "step": 0, "t0": time.time()}
    threading.Thread(target=_worker, args=(jid, topic), daemon=True).start()
    return jsonify(id=jid)

@web.get("/api/status")
def _status():
    job = JOBS.get(request.args.get("id", ""))
    if not job:
        return jsonify(state="error", error="Unknown job. The Colab runtime may have restarted."), 404
    out = {"state": job["state"], "step": job["step"], "steps": STEPS,
           "elapsed": int(time.time() - job["t0"])}
    if job["state"] == "done":
        out["result"] = job["result"]
    if job["state"] == "error":
        out["error"] = job["error"]
    return jsonify(out)

# پرانا سرور چل رہا ہو (سیل دوبارہ چلایا) تو پہلے بند کریں
try:
    _SRV.shutdown()
    time.sleep(1)
except Exception:
    pass
_SRV = make_server("0.0.0.0", PORT, web, threaded=True)
threading.Thread(target=_SRV.serve_forever, daemon=True).start()

link = None
try:
    from google.colab.output import eval_js
    link = eval_js(f"google.colab.kernel.proxyPort({PORT})")
except Exception as e:
    print("لنک خود بننے میں مسئلہ:", str(e)[:100])
if link:
    if not link.endswith("/"):
        link += "/"
    display(HTML(f'<div style="font-size:18px;padding:12px">🔗 <a href="{link}" target="_blank">یہاں کلک کر کے Pakistan News Lens کھولیں</a></div>'))
    print("لنک:", link)
else:
    try:
        from google.colab import output
        output.serve_kernel_port_as_window(PORT)
    except Exception:
        print(f"Colab کے باہر چل رہا ہے: براؤزر میں http://localhost:{PORT} کھولیں")
print("یہ سیل چلتا رہنے دیں۔ بند کریں گے تو صفحہ کام کرنا چھوڑ دے گا۔")
