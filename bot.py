#!/usr/bin/env python3
"""Куфар -> Телеграм. Личный бот: фильтры, ключевые слова, AI-проверка фото.

Только стандартная библиотека Python — ставить ничего не нужно.
Критерии: config.json. Уже отправленное: state.json.
AI-проверка (оригинальность/состояние по фото): Google Gemini, ключ в GEMINI_API_KEY.
"""
import base64
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Windows-консоль иначе падает на эмодзи в логах (на GitHub Actions не влияет)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
STATE_PATH = ROOT / "state.json"

API = "https://api.kufar.by/search-api/v2/search/rendered-paginated"
IMG = "https://rms.kufar.by/v1/gallery/"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
SENT_LIMIT = 3000
KEEPALIVE_DAYS = 30  # раз в месяц трогаем state.json, чтобы Actions не отключил workflow
IMG_MAX_BYTES = 4_000_000

DEFAULT_PROMPT = """Ты помогаешь оценить объявление о продаже одежды/обуви по фотографиям.
Смотри на бирки, логотипы, шрифты, строчку, фурнитуру, подошву, общий вид вещи.
Ответь СТРОГО в JSON по схеме:
- "original": "оригинал" | "реплика" | "непонятно" — есть ли признаки подделки.
- "condition": "новое" | "хорошее" | "есть износ" | "сильно б/у" | "непонятно".
- "confidence": число от 0 до 1 — насколько уверен.
- "comment": до 120 символов по-русски, что конкретно увидел на фото.
По фотографиям отличить подделку часто невозможно: если явных признаков нет — "непонятно".
Не выдумывай деталей, которых не видно."""


# ---------------------------------------------------------------- HTTP

def http_json(url, payload=None, headers=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"User-Agent": UA, **(headers or {})}
    if data:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download(url, limit=IMG_MAX_BYTES):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(limit + 1)
    if len(data) > limit:
        raise ValueError("картинка слишком большая")
    return data


# ---------------------------------------------------------------- Куфар

def fetch_ads(cfg):
    q = {"lang": "ru", "cat": cfg["cat"], "size": cfg.get("size", 40)}
    q.update(cfg.get("params") or {})
    js = http_json(
        API + "?" + urllib.parse.urlencode(q),
        headers={"Accept": "application/json", "Referer": "https://www.kufar.by/"},
    )
    return js.get("ads") or []


def ad_params(ad):
    return {p.get("p"): p.get("vl") for p in (ad.get("ad_parameters") or [])}


def price_usd(ad):
    try:
        return round(int(ad.get("price_usd") or 0) / 100, 2)
    except (TypeError, ValueError):
        return 0.0


def text_of(ad):
    return f"{ad.get('subject') or ''} {ad.get('body_short') or ''}".lower()


def matches(ad, cfg):
    p = price_usd(ad)
    if p == 0 and cfg.get("skip_zero_price", True):
        return False
    if p < cfg.get("min_price_usd", 0):
        return False
    if p > cfg.get("max_price_usd", 10**9):
        return False

    text = text_of(ad)
    include = [w.lower() for w in (cfg.get("include_words") or [])]
    exclude = [w.lower() for w in (cfg.get("exclude_words") or [])]
    if include and not any(w in text for w in include):
        return False
    if any(w in text for w in exclude):
        return False

    params = ad_params(ad)
    for key, wanted in (cfg.get("param_filters") or {}).items():
        val = params.get(key)
        if val is None:
            return False
        got = [str(x).lower() for x in val] if isinstance(val, list) else [str(val).lower()]
        if not any(str(w).lower() in got for w in wanted):
            return False
    return True


# ---------------------------------------------------------------- AI-проверка

def image_url(img):
    return IMG + img["path"]


def ai_check(ad, cfg, api_key):
    """Возвращает dict или None. Ошибки не роняют бота."""
    ai = cfg.get("ai") or {}
    model = ai.get("model") or "gemini-2.5-flash"
    images = [i for i in (ad.get("images") or []) if i.get("path")]
    images = images[: int(ai.get("max_images", 2))]
    if not images:
        return None

    parts = [{"text": ai.get("prompt") or DEFAULT_PROMPT}]
    for img in images:
        try:
            raw = download(image_url(img))
        except Exception as e:  # noqa: BLE001
            print(f"  ai: не скачал фото ({e})")
            continue
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(raw).decode("ascii"),
            }
        })
    if len(parts) == 1:
        return None

    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "original": {"type": "STRING"},
                    "condition": {"type": "STRING"},
                    "confidence": {"type": "NUMBER"},
                    "comment": {"type": "STRING"},
                },
                "required": ["original", "condition", "confidence", "comment"],
            },
        },
    }
    try:
        r = http_json(
            GEMINI.format(model=model),
            body,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )
        raw = r["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("не JSON-объект")
        return data
    except Exception as e:  # noqa: BLE001
        print(f"  ai: проверка не удалась ({e})")
        return None


# ---------------------------------------------------------------- Сообщение

def format_ad(ad, ai=None, limit=4000):
    params = ad_params(ad)
    brand = next((str(v) for k, v in params.items() if k.endswith("_brand") and v), "")
    size = next((v for k, v in params.items() if k.endswith("_size") and v), "")
    if isinstance(size, list):
        size = ", ".join(str(s) for s in size)
    condition = params.get("condition") or ""
    place = ", ".join(x for x in (params.get("area"), params.get("region")) if x)

    price = price_usd(ad)
    head = [f"🆕 {ad.get('subject') or 'Без названия'}"]
    head.append(f"💰 {price:,.0f} $" if price else "💰 цена не указана")
    info = " · ".join(str(x) for x in (brand, size, condition) if x)
    if info:
        head.append(f"🏷 {info}")
    if place:
        head.append(f"📍 {place}")
    if ai:
        try:
            conf = int(round(float(ai.get("confidence", 0)) * 100))
        except (TypeError, ValueError):
            conf = 0
        head.append(f"🤖 {ai.get('original', '?')} · {ai.get('condition', '?')} ({conf}%)")
        if ai.get("comment"):
            head.append(f"   {str(ai['comment'])[:160]}")

    link = ad.get("ad_link") or f"https://www.kufar.by/item/{ad.get('ad_id')}"
    tail = ["", link]
    fixed = len("\n".join(head)) + len("\n".join(tail)) + 2
    room = limit - fixed
    body = (ad.get("body_short") or "").strip()
    if body and room > 40:
        if len(body) > room:
            body = body[:room].rstrip() + "…"
        return "\n".join(head) + "\n\n" + body + "\n" + "\n".join(tail)
    return "\n".join(head) + "\n" + "\n".join(tail)


# ---------------------------------------------------------------- Телеграм

def tg_call(token, method, payload):
    r = http_json(f"https://api.telegram.org/bot{token}/{method}", payload)
    if not r.get("ok"):
        raise RuntimeError(r.get("description") or str(r))
    return r


def send_ad(token, chat_id, ad, ai):
    images = [i for i in (ad.get("images") or []) if i.get("path")]
    if images:
        try:
            tg_call(token, "sendPhoto", {
                "chat_id": chat_id,
                "photo": image_url(images[0]),
                "caption": format_ad(ad, ai, limit=1024),
            })
            return
        except Exception as e:  # noqa: BLE001
            print(f"  sendPhoto не прошёл ({e}), отправляю текстом")
    tg_call(token, "sendMessage", {
        "chat_id": chat_id,
        "text": format_ad(ad, ai, limit=4000),
        "disable_web_page_preview": False,
    })


# ---------------------------------------------------------------- Состояние

def load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print("state.json битый, начинаю с нуля")
    return {"sent": [], "last_push": None}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    state = load_state()
    sent = state.get("sent") or []
    sent_set = set(sent)

    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    ai_key = os.environ.get("GEMINI_API_KEY", "").strip()
    dry_run = not token or not chat_id

    ai_cfg = cfg.get("ai") or {}
    ai_on = bool(ai_cfg.get("enabled")) and bool(ai_key)
    if ai_cfg.get("enabled") and not ai_key:
        print("AI включён в конфиге, но нет GEMINI_API_KEY — проверка фото пропускается")

    ads = fetch_ads(cfg)
    print(f"api: {len(ads)} объявлений получено")

    fresh = [a for a in ads if a.get("ad_id") not in sent_set and matches(a, cfg)]
    fresh.sort(key=lambda a: a.get("list_time") or "", reverse=True)
    fresh = fresh[: int(cfg.get("max_messages_per_run", 10))]
    print(f"новых подходящих: {len(fresh)}")

    if dry_run:
        print("DRY RUN (нет TELEGRAM_TOKEN/TELEGRAM_CHAT_ID) — только показываю:")
        for ad in fresh:
            print("-" * 40)
            print(format_ad(ad))
        return

    if not sent and cfg.get("seed_on_first_run", True):
        state["sent"] = [a.get("ad_id") for a in ads if a.get("ad_id")][:SENT_LIMIT]
        state["last_push"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        save_state(state)
        print(f"первый запуск: запомнил {len(state['sent'])} текущих объявлений, "
              "отправка начнётся со следующего раза")
        return

    sent_now = []
    ai_budget = int(ai_cfg.get("max_checks_per_run", 5))
    for ad in fresh:
        verdict = None
        if ai_on and ai_budget > 0:
            ai_budget -= 1
            verdict = ai_check(ad, cfg, ai_key)
            if verdict:
                print(f"  ai {ad['ad_id']}: {verdict.get('original')} / {verdict.get('condition')}")
        try:
            send_ad(token, chat_id, ad, verdict)
            sent_now.append(ad["ad_id"])
            print(f"отправлено {ad['ad_id']}: {ad.get('subject')}")
        except Exception as e:  # noqa: BLE001 — одно сообщение не должно ронять пачку
            print(f"ошибка отправки {ad['ad_id']}: {e}")

    now = datetime.now(timezone.utc)
    last_push = state.get("last_push")
    try:
        stale = not last_push or (now - datetime.fromisoformat(last_push)) > timedelta(days=KEEPALIVE_DAYS)
    except ValueError:
        stale = True

    if sent_now:
        state["sent"] = (sent_now + sent)[:SENT_LIMIT]
    if sent_now or stale:
        state["last_push"] = now.replace(microsecond=0).isoformat().replace("+00:00", "Z")
        save_state(state)
        print(f"state сохранён (всего помню {len(state['sent'])})")
    else:
        print("state без изменений")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}")
        sys.exit(1)
