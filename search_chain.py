import json
import re
from typing import Any, Dict, List

from langchain_core.output_parsers import StrOutputParser
from prompt_templates import SEARCH_PROMPT, STRUCTURED_SEARCH_PROMPT


def _clean_json_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _normalize_property_ids(raw_ids: Any) -> List[int]:
    if not isinstance(raw_ids, list):
        raise ValueError("displayed_property_ids must be a list")

    normalized: List[int] = []
    for raw_id in raw_ids:
        try:
            normalized.append(int(raw_id))
        except (TypeError, ValueError):
            continue
    return normalized


def parse_structured_search_response(raw_response: str) -> Dict[str, Any]:
    try:
        data = json.loads(_clean_json_text(raw_response))
    except json.JSONDecodeError as exc:
        raise ValueError("Structured search response was not valid JSON") from exc

    reply = data.get("reply_in_egyptian_arabic")
    if not isinstance(reply, str):
        raise ValueError("reply_in_egyptian_arabic must be a string")

    return {
        "reply_in_egyptian_arabic": reply.strip(),
        "displayed_property_ids": _normalize_property_ids(
            data.get("displayed_property_ids", [])
        ),
    }


class SearchChain:
    def __init__(self, llm):
        self.chain = SEARCH_PROMPT | llm | StrOutputParser()
        self.structured_chain = STRUCTURED_SEARCH_PROMPT | llm | StrOutputParser()
        
    def execute(self, query: str, properties: list, history: str) -> str:
        return self.chain.invoke({
            "query": query, 
            "properties": str(properties),
            "history": history
        })

    def execute_structured(
        self,
        query: str,
        properties: list,
        history: str,
    ) -> Dict[str, Any]:
        raw_response = self.structured_chain.invoke({
            "query": query,
            "properties": str(properties),
            "history": history,
        })
        return parse_structured_search_response(raw_response)
