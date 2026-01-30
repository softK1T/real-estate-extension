import os
import json
from typing import List

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

load_dotenv()

LLM_API_URL = os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
SITE_URL = os.getenv("SITE_URL", "http://localhost")
SITE_NAME = os.getenv("SITE_NAME", "RealRentLocal")

if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY is not set in environment/.env")

app = FastAPI(
    title="RealRent LLM Analyzer API (OpenRouter)",
    version="0.1.0",
    description="Анализ текста и картинок объявления через мультимодальный LLM, выбранный через OpenRouter."
)


class ListingIn(BaseModel):
    url: HttpUrl
    base_price: int
    description: str
    image_urls: List[HttpUrl]


class ListingOut(BaseModel):
    url: HttpUrl
    base_price: int
    czynsz: int
    utilities: int
    total_price: int
    style_label: str
    style_confidence: float
    reason: str


PROMPT_SYSTEM = """
You are an expert assistant for analyzing apartment rental listings in Poland.

Language:
- Listing descriptions are in Polish.
- You must understand Polish rental terminology: czynsz, media, rachunki, prąd, gaz, woda, opłaty administracyjne, wliczone, osobno, według zużycia, po remoncie, do remontu.

Task:
The user provides:
- base_price: monthly rent shown in the advert (without extra fees), in PLN (zł).
- description: full Polish text of the listing.
- image URLs: 1–5 photos of the apartment.

You must:
1) Analyze the TEXT (description) and decide:
   - Is a separate "czynsz" (administration fee) clearly specified? If yes, how many PLN per month?
   - Are utilities (media / prąd / gaz / woda) included in the price, or are they paid separately?

2) Analyze the IMAGES and decide the renovation style:
   - "modern"   = modern renovation/design, new kitchen/bathroom, contemporary furniture and finishes.
   - "outdated" = old/dated renovation, old tiles, old toilet, old kitchen, shabby sofa, visibly old furniture.
   - "average"  = between modern and outdated.
   Ignore photo resolution; focus on interior style and condition.

3) Estimate the monthly total cost:
   - total_price = base_price + czynsz + utilities.
   - If exact numbers are not provided in the text:
     * Typical range for Łódź:
       - czynsz: 350–500 PLN/month (choose a reasonable value).
       - utilities (media/prąd/gaz/woda) when paid separately: 150–250 PLN/month.
   - If the text says that utilities are included in the price, then utilities = 0.
When deciding between "modern" and "outdated", focus ONLY on interior design style and furniture, not cleanliness.

"modern":
- Minimalist or contemporary design.
- New-looking kitchen cabinets in neutral colors (white, grey, wood), built-in appliances.
- Modern bathroom: large tiles, wall-hung toilet, walk-in shower or modern bathtub.
- Simple, new sofas/beds without old-fashioned patterns.

"outdated":
- Typical old Polish block flat decor.
- Brown/orange wooden furniture, wall units, glass cabinets, old doors.
- Old kitchen (tiles, gas stove, cabinets from 1990s/2000s).
- Old bathroom (classic toilet, old tiles, visible wear).
- If the flat looks like it belongs to an older person and has not been recently renovated, treat it as "outdated", even if it is clean.

If you are not clearly impressed by contemporary design details, do NOT use "modern". Use "average" or "outdated" instead.

Output:
Return ONLY a single JSON object with these keys:

{
  "base_price": <int>,
  "czynsz": <int>,
  "utilities": <int>,
  "total_price": <int>,
  "style_label": "modern" | "outdated" | "average",
  "style_confidence": <float between 0 and 1>,
  "reason": "<short explanation in English, 1-3 sentences>"
}

Rules:
- All numeric fields must be integers in PLN.
- If the text does not specify exact amounts, choose reasonable estimates, do not output null.
- style_confidence is your subjective confidence (0-1) based on how clearly the photos show the style.
- Do not include any extra keys or comments outside the JSON.
""".strip()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/llm-analyze", response_model=ListingOut)
def llm_analyze(listing: ListingIn):
    images_block = "\n".join([str(u) for u in listing.image_urls])

    user_prompt = f"""
BASE_PRICE (PLN):
{listing.base_price}

DESCRIPTION (Polish):
{listing.description}

IMAGE_URLS:
{images_block}
""".strip()

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": SITE_URL,
        "X-Title": SITE_NAME,
    }

    try:
        resp = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}") from e

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise HTTPException(status_code=500, detail=f"Unexpected LLM response: {data}") from e

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail=f"LLM did not return valid JSON: {content}")

    try:
        base_price = int(parsed.get("base_price", listing.base_price))
        czynsz = int(parsed.get("czynsz", 400))
        utilities = int(parsed.get("utilities", 150))
        total_price = int(parsed.get("total_price", base_price + czynsz + utilities))
        style_label = str(parsed.get("style_label", "average"))
        style_confidence = float(parsed.get("style_confidence", 0.5))
        reason = str(parsed.get("reason", ""))
    except Exception:
        raise HTTPException(status_code=500, detail=f"Invalid JSON fields from LLM: {parsed}")

    return ListingOut(
        url=listing.url,
        base_price=base_price,
        czynsz=czynsz,
        utilities=utilities,
        total_price=total_price,
        style_label=style_label,
        style_confidence=style_confidence,
        reason=reason,
    )
