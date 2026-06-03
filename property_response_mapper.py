from typing import Any, Dict, Iterable, List, Optional


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def map_displayed_properties(
    displayed_property_ids: Optional[Iterable[Any]],
    candidate_properties: List[Dict[str, Any]],
    fallback_properties: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    if displayed_property_ids is None:
        return list(fallback_properties or [])

    properties_by_id = {
        int(prop["propertyId"]): prop
        for prop in candidate_properties
        if _to_int(prop.get("propertyId")) is not None
    }

    displayed_properties: List[Dict[str, Any]] = []
    seen_ids = set()
    for raw_id in displayed_property_ids:
        property_id = _to_int(raw_id)
        if property_id is None or property_id in seen_ids:
            continue
        seen_ids.add(property_id)

        prop = properties_by_id.get(property_id)
        if prop is not None:
            displayed_properties.append(prop)

    return displayed_properties
