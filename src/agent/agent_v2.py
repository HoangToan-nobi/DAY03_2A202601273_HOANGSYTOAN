import ast
import json
import re
from typing import Any, Dict, Optional

from src.agent.agent import ReActAgent


class ReActAgentV2(ReActAgent):
    """
    Agent V2 with a more forgiving action parser.

    The smallest fix targets the V1 failed trace where the LLM used a Python-style
    dict with single quotes instead of strict JSON arguments.
    """

    @staticmethod
    def parse_action(text: str) -> Optional[tuple[str, Dict[str, Any]]]:
        match = re.search(r"Action:\s*([a-zA-Z_][\w]*)\s*\(", text)
        if match is None:
            return None

        tool_name = match.group(1)
        start_index = text.find("{", match.end())
        if start_index == -1:
            return None

        raw_args = ReActAgentV2._extract_balanced_object(text, start_index)
        if raw_args is None:
            return None

        args = ReActAgentV2._parse_args(raw_args)
        if not isinstance(args, dict):
            return None
        return tool_name, args

    @staticmethod
    def _extract_balanced_object(text: str, start_index: int) -> Optional[str]:
        depth = 0
        in_string = False
        quote_char = ""
        escaped = False

        for index in range(start_index, len(text)):
            char = text[index]

            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if in_string:
                if char == quote_char:
                    in_string = False
                continue
            if char in {"'", '"'}:
                in_string = True
                quote_char = char
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start_index : index + 1]

        return None

    @staticmethod
    def _parse_args(raw_args: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(raw_args)
        except json.JSONDecodeError:
            pass

        try:
            parsed = ast.literal_eval(raw_args)
        except (SyntaxError, ValueError):
            return None

        if isinstance(parsed, dict):
            return parsed
        return None
