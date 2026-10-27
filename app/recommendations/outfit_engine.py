"""
app/recommendations/outfit_engine.py — Smart outfit recommendation engine.

Recommends daily outfits exclusively from the user's own photographed wardrobe,
factoring in:
  1. Current weather (temperature + condition from Open-Meteo)
  2. Wear history (penalizes recently worn items to avoid repeats)
  3. Category requirements (top + bottom + footwear, outerwear if cold/rain)
"""

import logging
import random
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from app.database.repositories import WardrobeRepository, StyleMemoryRepository
from app.weather import WeatherService

logger = logging.getLogger("reflectai.outfit")

# Weather-to-suitability mapping: which weather tags are suitable for conditions
WEATHER_SUITABILITY = {
    "hot":  {"clear", "partly-cloudy"},
    "warm": {"clear", "partly-cloudy", "cloudy", "fog"},
    "cool": {"cloudy", "fog", "drizzle", "showers"},
    "cold": {"snow", "fog", "cloudy"},
    "rain": {"rain", "drizzle", "showers", "thunderstorm"},
    "any":  {"clear", "partly-cloudy", "cloudy", "fog", "drizzle", "rain",
             "showers", "thunderstorm", "snow"},
}

BUSINESS_KEYWORDS = {
    "meeting", "presentation", "client", "review", "interview", "executive",
    "board", "conference", "pitch", "formal", "corporate", "strategy",
    "architecture", "summit", "stakeholder", "sync", "standup", "discussion"
}
EVENING_KEYWORDS = {
    "dinner", "networking", "party", "social", "gala", "cocktail", "reception", "drinks"
}
ATHLETIC_KEYWORDS = {
    "gym", "workout", "run", "running", "yoga", "training", "sports", "match", "exercise", "cardio"
}


# Temperature thresholds for weather category inference
def infer_weather_tag(temp: float) -> str:
    if temp >= 32:
        return "hot"
    elif temp >= 24:
        return "warm"
    elif temp >= 15:
        return "cool"
    else:
        return "cold"


def _freshness_score(item: Dict[str, Any]) -> float:
    """
    Score an item based on how recently it was worn.
    Higher score = more desirable to wear today.
    """
    last_worn = item.get("last_worn")
    if not last_worn:
        return 1.1  # Never worn — slight bonus

    try:
        last_date = datetime.fromisoformat(last_worn).date()
    except (ValueError, TypeError):
        return 1.0

    days_since = (date.today() - last_date).days

    if days_since <= 0:
        return 0.0   # Worn today — excluded
    elif days_since == 1:
        return 0.2   # Yesterday — heavy penalty
    elif days_since == 2:
        return 0.5   # Two days ago — moderate penalty
    elif days_since == 3:
        return 0.8   # Three days ago — light penalty
    else:
        return 1.0   # 4+ days — no penalty


def _weather_match_score(item: Dict[str, Any], weather_icon: str, temp: float) -> float:
    """
    Score an item based on how well it matches the current weather.
    Returns 0.0 if the item is unsuitable, 1.0 if suitable, 1.2 if ideal.
    """
    item_weather = (item.get("weather") or "any").lower()

    # "any" always matches
    if item_weather == "any":
        return 1.0

    # 1. Strict temperature range compatibility (if specified by garment)
    temp_min = item.get("temperature_min")
    temp_max = item.get("temperature_max")
    if temp_min is not None and temp < temp_min:
        return 0.0  # Too cold for this item
    if temp_max is not None and temp > temp_max:
        return 0.0  # Too hot for this item

    # 2. Check if item's weather tag is suitable for current sky conditions
    suitable_conditions = WEATHER_SUITABILITY.get(item_weather, set())
    if weather_icon in suitable_conditions:
        return 1.2  # Ideal match

    # Infer from temperature
    inferred_tag = infer_weather_tag(temp)
    if item_weather == inferred_tag:
        return 1.2

    # Opposite weather — unsuitable
    opposites = {"hot": "cold", "cold": "hot"}
    if opposites.get(item_weather) == inferred_tag:
        return 0.1

    return 0.6  # Marginal match


def _pick_best(items: List[Dict], weather_icon: str, temp: float, is_formal: bool = False) -> Optional[Dict]:
    """Pick the best item from a list based on weather, occasion, and freshness scores."""
    if not items:
        return None

    scored = []
    for item in items:
        freshness = _freshness_score(item)
        if freshness <= 0.0:
            continue  # Skip items worn today
        weather = _weather_match_score(item, weather_icon, temp)
        if weather <= 0.0:
            continue  # Skip unsuitable items

        formality_bonus = 0.0
        if is_formal:
            occ = (item.get("occasion") or "").lower()
            name = (item.get("name") or "").lower()
            if occ in ("formal", "business") or any(w in name for w in ["shirt", "oxford", "button", "trousers", "blazer"]):
                formality_bonus = 0.3

        preference_bonus = float(item.get("style_preference_score", 0.0))
        total = freshness * weather + formality_bonus + preference_bonus + random.uniform(0, 0.15)
        scored.append((total, item))

    if not scored:
        # All items filtered out — fall back to least recently worn
        items_sorted = sorted(items, key=lambda x: x.get("last_worn") or "")
        return items_sorted[0] if items_sorted else None

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def _needs_outerwear(temp: float, weather_icon: str) -> bool:
    """Determine if outerwear should be recommended."""
    return temp < 20 or weather_icon in ("rain", "drizzle", "showers", "thunderstorm", "snow")


def _detect_occasion(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Classifies dominant occasion and formality level from today's schedule."""
    valid_events = [
        e for e in events
        if e.get("title") and "no more upcoming" not in (e.get("title") or "").lower()
    ]
    if not valid_events:
        return {
            "occasion": "Daily Casual",
            "is_formal": False,
            "has_evening": False,
            "has_athletic": False,
            "events_summary": [],
        }

    titles = [(e.get("title") or "").lower() for e in valid_events]
    all_text = " ".join(titles)

    has_business = any(k in all_text for k in BUSINESS_KEYWORDS)
    has_evening = any(k in all_text for k in EVENING_KEYWORDS)
    has_athletic = any(k in all_text for k in ATHLETIC_KEYWORDS)

    events_summary = [f"{e.get('time', 'Today')}: {e.get('title')}" for e in valid_events]

    if has_business and has_evening:
        occasion = "Business Meetings & Evening Dinner"
    elif has_business:
        occasion = "Business & Client Meetings"
    elif has_evening:
        occasion = "Evening Social / Dinner"
    elif has_athletic:
        occasion = "Athletic & Active"
    else:
        occasion = "Scheduled Agenda"

    return {
        "occasion": occasion,
        "is_formal": has_business,
        "has_evening": has_evening,
        "has_athletic": has_athletic,
        "events_summary": events_summary,
    }


def _build_out_of_wardrobe(
    by_category: Dict[str, List[Dict[str, Any]]],
    occasion_info: Dict[str, Any],
    temp: float,
    weather_icon: str,
) -> List[Dict[str, Any]]:
    """
    Identifies essential or elevated pieces that are missing from the user's wardrobe
    to complete an outfit for today's occasion and weather.
    """
    out_of_wardrobe: List[Dict[str, Any]] = []
    is_formal = occasion_info.get("is_formal", False)
    has_evening = occasion_info.get("has_evening", False)

    # 1. Outerwear / Blazer (Layering piece)
    has_blazer = any(
        any(k in (i.get("name") or "").lower() for k in ["blazer", "suit", "coat"])
        for i in by_category.get("outerwear", [])
    )
    if is_formal and not has_blazer:
        out_of_wardrobe.append({
            "name": "Navy Blue or Charcoal Tailored Blazer",
            "category": "outerwear",
            "label": "Outerwear (Layering)",
            "reason": "Elevates your White Shirt into executive smart-casual for client presentations and meetings.",
            "priority": "essential",
        })

    # 2. Footwear
    has_formal_footwear = any(
        any(k in (i.get("name") or "").lower() for k in ["derby", "oxford", "loafer", "dress shoe", "brogue", "monk"])
        for i in by_category.get("footwear", [])
    )
    has_any_footwear = len(by_category.get("footwear", [])) > 0
    if is_formal and not has_formal_footwear:
        out_of_wardrobe.append({
            "name": "Dark Brown or Black Leather Derby Shoes / Penny Loafers",
            "category": "footwear",
            "label": "Footwear",
            "reason": "Sharp leather footwear essential to complete your meeting presence.",
            "priority": "essential",
        })
    elif not has_any_footwear:
        out_of_wardrobe.append({
            "name": "Clean White Minimalist Sneakers or Leather Loafers",
            "category": "footwear",
            "label": "Footwear",
            "reason": "Versatile daily footwear to complete your outfit.",
            "priority": "essential",
        })

    # 3. Bottomwear upgrade (Alternative to denim if needed)
    has_trousers = any(
        any(k in (i.get("name") or "").lower() for k in ["trouser", "chino", "slack"])
        and "jean" not in (i.get("name") or "").lower()
        for i in by_category.get("bottom", [])
    )
    if is_formal and not has_trousers:
        out_of_wardrobe.append({
            "name": "Charcoal Grey Dress Trousers or Tailored Chinos",
            "category": "bottom",
            "label": "Alternative Bottom",
            "reason": "Formal upgrade option if your client presentation requires strict business attire over denim.",
            "priority": "recommended",
        })

    # 4. Accessories
    if is_formal or has_evening:
        out_of_wardrobe.append({
            "name": "Matching Leather Dress Belt & Minimalist Watch",
            "category": "accessory",
            "label": "Accessories",
            "reason": "Polishes your executive presentation and networking dinner presence.",
            "priority": "recommended",
        })

    # 5. Weather-specific necessities
    if weather_icon in ("rain", "drizzle", "showers", "thunderstorm"):
        out_of_wardrobe.append({
            "name": "Compact Umbrella / Water-Resistant Trench",
            "category": "accessory",
            "label": "Weather Protection",
            "reason": "Rain protection between meetings.",
            "priority": "essential",
        })

    return out_of_wardrobe


def _generate_styling_advice(
    in_items: List[Dict[str, Any]],
    out_items: List[Dict[str, Any]],
    occasion_info: Dict[str, Any],
    temp: float,
    condition: str,
) -> str:
    """Synthesizes human-grade styling advice bridging in-wardrobe picks and out-of-wardrobe additions."""
    events_summary = occasion_info.get("events_summary", [])
    is_formal = occasion_info.get("is_formal", False)

    top_name = next((i["name"] for i in in_items if i.get("label") == "Top"), None)
    bot_name = next((i["name"] for i in in_items if i.get("label") == "Bottom"), None)

    schedule_context = ""
    if events_summary:
        schedule_context = f"For your schedule today ({', '.join(events_summary[:3])}) in {temp}°C {condition.lower()}: "
    else:
        schedule_context = f"For today's {temp}°C {condition.lower()} weather: "

    wardrobe_part = ""
    if top_name and bot_name:
        wardrobe_part = f"From your wardrobe, wear your {top_name} (tucked in) paired with your {bot_name}."
    elif top_name:
        wardrobe_part = f"From your wardrobe, wear your {top_name}."
    elif in_items:
        wardrobe_part = f"From your wardrobe, wear {', '.join(i['name'] for i in in_items)}."

    oow_parts = []
    blazer_item = next((i for i in out_items if i.get("category") == "outerwear"), None)
    shoes_item = next((i for i in out_items if i.get("category") == "footwear"), None)
    alt_bot = next((i for i in out_items if i.get("category") == "bottom"), None)
    acc_item = next((i for i in out_items if i.get("category") == "accessory"), None)

    if blazer_item:
        oow_parts.append(f"layer a {blazer_item['name']}")
    if shoes_item:
        oow_parts.append(f"step into {shoes_item['name']}")
    if acc_item and "Belt" in acc_item["name"]:
        oow_parts.append("add a matching leather belt and watch")

    oow_str = ""
    if oow_parts:
        oow_str = f" Out of wardrobe, {', '.join(oow_parts)}."

    alt_str = ""
    if is_formal and alt_bot:
        alt_str = f" For strict executive formal dress code, consider swapping the denim for {alt_bot['name']}."

    conclusion = ""
    if is_formal:
        conclusion = " This creates a sharp smart-casual meeting look that transitions smoothly into your evening dinner."

    advice = f"{schedule_context}{wardrobe_part}{oow_str}{alt_str}{conclusion}".strip()
    return advice


def get_garment_image_filename(name: str = "", category: str = "", color: str = "") -> str:
    n = (name or "").lower()
    c = (category or "").lower()
    if "oxford" in n or "dress shirt" in n or "button" in n:
        return "white_oxford_shirt.svg"
    elif "polo" in n:
        return "navy_blue_polo.svg"
    elif "sweat" in n or "knit" in n or "hoodie" in n:
        return "grey_knit_sweater.svg"
    elif "brown t" in n or "brown tee" in n:
        return "brown_tshirt.svg"
    elif "t-shirt" in n or "tshirt" in n or "tee" in n:
        return "black_crewneck_tshirt.svg"
    elif "jean" in n or "denim" in n:
        return "blue_denim_jeans.svg"
    elif "trouser" in n or "pant" in n or "slack" in n:
        return "charcoal_grey_trousers.svg"
    elif "chino" in n or "khaki" in n:
        return "beige_chinos.svg"
    elif "blazer" in n or "suit" in n:
        return "black_tailored_blazer.svg"
    elif "bomber" in n or "jacket" in n or "coat" in n:
        return "navy_bomber_jacket.svg"
    elif "sneaker" in n or "shoe" in n or "trainer" in n:
        return "white_minimalist_sneakers.svg"
    elif "loafer" in n or "boot" in n or "leather" in n:
        return "dark_brown_leather_loafers.svg"
    
    if c == "top":
        return "white_oxford_shirt.svg"
    elif c == "bottom":
        return "blue_denim_jeans.svg"
    elif c == "outerwear":
        return "navy_bomber_jacket.svg"
    elif c == "footwear":
        return "white_minimalist_sneakers.svg"
    return "garment_placeholder.svg"


class OutfitEngine:
    @classmethod
    def recommend(cls, user_id: str) -> Dict[str, Any]:
        """
        Generate a daily outfit recommendation for the given user factoring in:
        1. Current weather
        2. Today's calendar schedule & occasion requirements
        3. User's registered wardrobe items
        4. Out-of-wardrobe additions/alternatives needed for the occasion
        """
        # 1. Fetch weather
        weather = WeatherService.get_weather()
        temp = weather.get("temperature", 25)
        weather_icon = weather.get("icon", "clear")
        condition = weather.get("condition", "Clear")

        # 2. Fetch user's calendar events & classify occasion
        events = []
        try:
            from app.calendar import CalendarService
            events = CalendarService.get_events_for_user(user_id)
        except Exception as e:
            logger.warning(f"Could not load calendar events for outfit context: {e}")

        occasion_info = _detect_occasion(events)
        is_formal = occasion_info.get("is_formal", False)

        # 3. Fetch user's wardrobe
        all_items = WardrobeRepository.list_for_user(user_id, active_only=True)
        if not all_items and user_id and not user_id.startswith("test_") and not user_id.startswith("engine_"):
            WardrobeRepository.seed_starter_wardrobe(user_id)
            all_items = WardrobeRepository.list_for_user(user_id, active_only=True)

        style_memory = StyleMemoryRepository.get_memory(user_id)
        for item in all_items:
            item["last_worn"] = style_memory["latest_worn"].get(item["id"])
            item["style_preference_score"] = style_memory["scores"].get(item["id"], 0.0)

        if not all_items:
            out_of_wardrobe = _build_out_of_wardrobe({}, occasion_info, temp, weather_icon)
            return {
                "status": "empty_wardrobe",
                "message": f"Add your clothes at /wardrobe to get personalized outfit suggestions!",
                "items": [],
                "out_of_wardrobe": out_of_wardrobe,
                "occasion": occasion_info["occasion"],
                "weather": {"temperature": temp, "condition": condition},
            }

        # 4. Group by category
        by_category = {}
        for item in all_items:
            cat = (item.get("category") or "top").lower()
            by_category.setdefault(cat, []).append(item)

        # 5. Pick best item per category from user's wardrobe
        top = _pick_best(by_category.get("top", []), weather_icon, temp, is_formal=is_formal)
        bottom = _pick_best(by_category.get("bottom", []), weather_icon, temp, is_formal=is_formal)
        footwear = _pick_best(by_category.get("footwear", []), weather_icon, temp, is_formal=is_formal)

        outerwear = None
        if (_needs_outerwear(temp, weather_icon) or is_formal) and by_category.get("outerwear"):
            outerwear = _pick_best(by_category["outerwear"], weather_icon, temp, is_formal=is_formal)

        # 6. Build result items list (From Wardrobe)
        items = []
        for label, pick in [("Top", top), ("Bottom", bottom),
                             ("Footwear", footwear), ("Outerwear", outerwear)]:
            if pick:
                img_fn = pick.get("image_filename") or get_garment_image_filename(pick["name"], pick["category"], pick.get("color"))
                items.append({
                    "id": pick["id"],
                    "label": label,
                    "name": pick["name"],
                    "category": pick["category"],
                    "color": pick.get("color"),
                    "image": img_fn,
                    "image_url": f"/wardrobe-images/{user_id}/{img_fn}",
                    "user_id": user_id,
                })

        # 7. Identify out-of-wardrobe recommendations
        out_of_wardrobe = _build_out_of_wardrobe(by_category, occasion_info, temp, weather_icon)
        for oow in out_of_wardrobe:
            oow_fn = get_garment_image_filename(oow.get("name"), oow.get("category"))
            oow["image"] = oow_fn
            oow["image_url"] = f"/wardrobe-images/catalog/{oow_fn}"

        # 8. Synthesize styling advice
        styling_advice = _generate_styling_advice(items, out_of_wardrobe, occasion_info, temp, condition)

        # 9. Build reasoning
        reasons = []
        reasons.append(f"{temp}° & {condition.lower()}")
        if occasion_info["occasion"] != "Daily Casual":
            reasons.append(occasion_info["occasion"])
        if _needs_outerwear(temp, weather_icon):
            reasons.append("layer up recommended")
        if top and top.get("last_worn"):
            reasons.append("fresh rotation")

        return {
            "status": "ok",
            "items": items,
            "out_of_wardrobe": out_of_wardrobe,
            "occasion": occasion_info["occasion"],
            "styling_advice": styling_advice,
            "events": occasion_info["events_summary"],
            "reason": " · ".join(reasons),
            "weather": {"temperature": temp, "condition": condition},
        }
