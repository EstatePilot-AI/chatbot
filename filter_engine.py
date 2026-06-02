import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)



def _strip_article(s: str) -> str:
    """
    Remove the Arabic definite article 'ال' and common English equivalents
    ('el ', 'al ') for fuzzy location matching.
    """
    s = s.lower().strip()
    for prefix in ("ال", "el ", "al ", "el-", "al-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s.strip()


def _normalize_text(s: str) -> str:
    """Normalize text for safer matching across Arabic/English variants."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = s.replace("ة", "ه").replace("ى", "ي").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("-", " ")
    return " ".join(s.split())


def _tokenize_text(s: str) -> List[str]:
    """Tokenize normalized Arabic/English text into searchable terms."""
    normalized = _normalize_text(s)
    if not normalized:
        return []
    tokens = []
    for token in normalized.split():
        if token and token not in {"ال", "حي", "منطقه", "مدينة", "مدينه", "city", "district"}:
            tokens.append(token)
    return tokens


def _match_text(filter_val: Any, prop_val: Any) -> bool:
    """Loose semantic match after normalization, token cleanup, and containment."""
    f = _normalize_text(_strip_article(filter_val))
    p = _normalize_text(_strip_article(prop_val))
    if not f or not p:
        return False

    if f == p or f in p or p in f:
        return True

    f_tokens = _tokenize_text(f)
    p_tokens = _tokenize_text(p)
    if not f_tokens or not p_tokens:
        return False

    # Require the meaningful tokens from the shorter phrase to appear in the longer one.
    short_tokens = f_tokens if len(f_tokens) <= len(p_tokens) else p_tokens
    long_tokens = p_tokens if short_tokens is f_tokens else f_tokens
    return all(token in long_tokens for token in short_tokens)


def _passes_hard_filters(prop: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    """
    Returns True only if the property satisfies hard constraints that should
    not be violated before soft scoring.
    """
    price     = prop.get("price", 0)   or 0
    area      = prop.get("area", 0)    or 0
    status    = str(prop.get("propertyStatus", "")).lower()
    district  = prop.get("district", "")
    city      = prop.get("city", "")
    governorate = prop.get("governorate", "")
    prop_type = prop.get("propertyType", "")
    finishing = prop.get("finishingType", "")
    
    # QUALITY GATE: Reject invalid data
    if price <= 0 or area <= 0:
        return False
        
    # AVAILABILITY GATE: Reject sold items
    if "sold" in status or "تباع" in status:
        return False

    max_price = filters.get("max_price")
    min_price = filters.get("min_price")
    if max_price is not None and price > max_price:
        return False
    if min_price is not None and price < min_price:
        return False

    max_area = filters.get("max_area")
    min_area = filters.get("min_area")
    if max_area is not None and area > max_area:
        return False
    if min_area is not None and area < min_area:
        return False

    rooms = filters.get("rooms")
    bathrooms = filters.get("bathrooms")
    if rooms is not None and int(prop.get("rooms", 0) or 0) != int(rooms):
        return False
    if bathrooms is not None and int(prop.get("bathrooms", 0) or 0) != int(bathrooms):
        return False

    if filters.get("propertyType"):
        if not _match_text(filters["propertyType"], prop_type):
            return False

    if filters.get("finishingType"):
        if not _match_text(filters["finishingType"], finishing):
            return False

    if filters.get("district"):
        if not _match_text(filters["district"], district):
            return False
    if filters.get("city"):
        if not _match_text(filters["city"], city):
            return False
    if filters.get("governorate"):
        if not _match_text(filters["governorate"], governorate):
            return False

    return True


class FilterEngine:
    """
    Two-phase retrieval filter applied after FAISS semantic search.

    Phase 1 — Hard filter: every active constraint must be satisfied.
    Phase 2 — Fallback: if nothing passes hard filter, return all candidates
               unfiltered so the DecisionEngine can soft-rank them, and flag
               `used_fallback=True` so the caller can inform the user.
    """

    @staticmethod
    def apply_filters(
        properties: List[Dict[str, Any]],
        filters: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Returns (result_list, used_fallback).

        * used_fallback=False  → at least one property passed hard filters.
        * used_fallback=True   → no property passed; all candidates returned
                                 for soft scoring with fallback note to user.
        """
        if not properties:
            return [], False

        # If all filters are None there's nothing to filter — pass everything
        active = {k: v for k, v in filters.items() if v is not None}
        if not active:
            return properties, False

        hard_filtered = []
        for p in properties:
            if _passes_hard_filters(p, filters):
                hard_filtered.append(p)
            else:
                # Debug logging to find out why properties are being rejected
                p_id = p.get("propertyId", "??")
                district = p.get("district", "N/A")
                city = p.get("city", "N/A")
                logger.info(f"FilterEngine: Property {p_id} ({district}/{city}) rejected by hard filters for request {filters}")

        if hard_filtered:
            logger.info(
                f"FilterEngine: {len(hard_filtered)}/{len(properties)} "
                "properties passed hard filters."
            )
            return hard_filtered, False

        # ── Fallback ───────────────────────────────────────────────────────
        logger.warning(
            "FilterEngine: No properties passed hard filters. "
            "Falling back to full candidate list for soft scoring."
        )
        return properties, True
