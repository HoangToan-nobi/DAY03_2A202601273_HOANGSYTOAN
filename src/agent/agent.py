import os
import re
import json
from typing import List, Dict, Any, Optional
from src.core.llm_provider import LLMProvider
from src.telemetry.logger import logger

class ReActAgent:
    """
    SKELETON: A ReAct-style Agent that follows the Thought-Action-Observation loop.
    Students should implement the core loop logic and tool execution.
    """
    
    def __init__(self, llm: LLMProvider, tools: List[Dict[str, Any]], max_steps: int = 5):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.history = []

    def get_system_prompt(self) -> str:
        """Build the ReAct system prompt from the registered tools."""
        tool_descriptions = "\n".join(
            [
                f"- {tool['name']}: {tool['description']} "
                f"Input JSON example: {json.dumps(tool.get('example', {}))}"
                for tool in self.tools
            ]
        )
        return f"""
You are an e-commerce ReAct agent. You have access to the following tools:
{tool_descriptions}

Rules:
- Use only the listed tool names. Do not invent tools.
- Tool arguments must be raw JSON objects.
- Do not write Observation yourself; the application will add it after tool execution.
- Use Final Answer only when you have enough evidence from Observations.
- If a tool returns an error, reason about the error and recover or provide a safe fallback.

Output format:
Thought: your line of reasoning.
Action: tool_name({{"arg": "value"}})

When done:
Thought: why you have enough evidence.
Final Answer: your final response.
""".strip()

    def run(self, user_input: str) -> str:
        """Run the Thought -> Action -> Observation loop until final or fallback."""
        logger.log_event("AGENT_START", {"input": user_input, "model": self.llm.model_name})

        prompt_parts = [f"Question: {user_input}"]
        previous_action = None

        for step in range(1, self.max_steps + 1):
            current_prompt = "\n\n".join(prompt_parts)
            raw_response = self.llm.generate(
                current_prompt,
                system_prompt=self.get_system_prompt(),
            )
            content = self._extract_content(raw_response)
            logger.log_event("AGENT_STEP", {"step": step, "llm_output": content})

            final_answer = self.parse_final_answer(content)
            if final_answer is not None:
                logger.log_event("AGENT_END", {"steps": step, "status": "final"})
                return final_answer

            action = self.parse_action(content)
            if action is None:
                observation = {
                    "ok": False,
                    "error": "parse_error",
                    "message": "LLM output did not contain a valid Action or Final Answer.",
                }
            else:
                tool_name, args = action
                if previous_action == action:
                    logger.log_event("AGENT_END", {"steps": step, "status": "repeated_action"})
                    return "I could not complete the task safely because the same action repeated."
                previous_action = action
                observation = self._execute_tool(tool_name, args)

            prompt_parts.append(content)
            prompt_parts.append(f"Observation: {json.dumps(observation, ensure_ascii=False)}")
            logger.log_event("TOOL_OBSERVATION", {"step": step, "observation": observation})

        logger.log_event("AGENT_END", {"steps": self.max_steps, "status": "max_steps"})
        return "I could not complete the task safely within the step limit."

    @staticmethod
    def parse_action(text: str) -> Optional[tuple[str, Dict[str, Any]]]:
        """Parse `Action: tool_name({...})` from an LLM response."""
        match = re.search(r"Action:\s*([a-zA-Z_][\w]*)\s*\((\{.*?\})\)", text, re.DOTALL)
        if match is None:
            return None

        tool_name = match.group(1)
        raw_args = match.group(2)
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            return None

        if not isinstance(args, dict):
            return None
        return tool_name, args

    @staticmethod
    def parse_final_answer(text: str) -> Optional[str]:
        """Parse `Final Answer: ...` from an LLM response."""
        match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if match is None:
            return None
        return match.group(1).strip()

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a registered tool by name with JSON arguments."""
        for tool in self.tools:
            if tool['name'] == tool_name:
                try:
                    return tool["func"](**args)
                except TypeError as exc:
                    return {
                        "ok": False,
                        "error": "invalid_arguments",
                        "message": str(exc),
                    }
                except Exception as exc:
                    return {
                        "ok": False,
                        "error": "tool_exception",
                        "message": str(exc),
                    }

        return {
            "ok": False,
            "error": "unknown_tool",
            "message": f"Tool '{tool_name}' was not found.",
            "available_tools": [tool["name"] for tool in self.tools],
        }

    @staticmethod
    def _extract_content(raw_response: Any) -> str:
        if isinstance(raw_response, dict):
            return str(raw_response.get("content", ""))
        return str(raw_response)
