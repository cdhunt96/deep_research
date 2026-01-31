"""
Local agents module for the deep research app.
This module provides the necessary classes and functions for the research agents.
"""

import asyncio
import secrets
import string
import sys
from typing import Any, Dict, List, Optional, Type, Union
from pydantic import BaseModel, Field
import openai
from openai import AsyncOpenAI
import httpx
import json
import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI dashboard expects trace IDs like trace_<32 alphanumeric>
TRACE_ALPHANUM = string.ascii_lowercase + string.digits

# Initialize OpenAI client
client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))


class ModelSettings(BaseModel):
    """Model settings for agents"""
    tool_choice: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None


class WebSearchTool:
    """Web search tool for agents"""
    
    def __init__(self, search_context_size: str = "medium"):
        self.search_context_size = search_context_size
    
    async def search(self, query: str) -> str:
        """Perform a web search and return results"""
        try:
            # Use a simple web search implementation
            # In a real implementation, you might use SerpAPI, Google Search API, etc.
            search_url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1&skip_disambig=1"
            
            async with httpx.AsyncClient() as client:
                response = await client.get(search_url, timeout=10.0)
                data = response.json()
                
                results = []
                for result in data.get('results', [])[:5]:  # Limit to 5 results
                    results.append({
                        'title': result.get('title', ''),
                        'snippet': result.get('text', ''),
                        'url': result.get('url', '')
                    })
                
                # Format results as a summary
                summary = f"Search results for '{query}':\n\n"
                for i, result in enumerate(results, 1):
                    summary += f"{i}. {result['title']}\n"
                    summary += f"   {result['snippet']}\n"
                    summary += f"   URL: {result['url']}\n\n"
                
                return summary
                
        except Exception as e:
            return f"Search failed: {str(e)}"


def function_tool(func):
    """Decorator to convert a function into a tool"""
    func._is_tool = True
    return func


def gen_trace_id() -> str:
    """Generate a unique trace ID (OpenAI dashboard format: trace_<32 alphanumeric>)"""
    suffix = "".join(secrets.choice(TRACE_ALPHANUM) for _ in range(32))
    return f"trace_{suffix}"


def trace(name: str, trace_id: str = None):
    """Context manager for tracing. Flushes stdout so logs show in HF Spaces."""
    class TraceContext:
        def __init__(self, name: str, trace_id: str = None):
            self.name = name
            self.trace_id = trace_id or gen_trace_id()

        def __enter__(self):
            print(f"Starting trace: {self.name} (ID: {self.trace_id})")
            sys.stdout.flush()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            status = " (error)" if exc_type else ""
            print(f"Completed trace: {self.name}{status}")
            sys.stdout.flush()
            return False  # do not suppress exceptions

    return TraceContext(name, trace_id)


class Agent:
    """AI Agent class for the research system"""
    
    def __init__(
        self,
        name: str,
        instructions: str,
        model: str = "gpt-4o-mini",
        tools: List[Any] = None,
        output_type: Type[BaseModel] = None,
        model_settings: ModelSettings = None
    ):
        self.name = name
        self.instructions = instructions
        self.model = model
        self.tools = tools or []
        self.output_type = output_type
        self.model_settings = model_settings or ModelSettings()
    
    async def run(self, input_text: str) -> 'AgentResult':
        """Run the agent with the given input"""
        try:
            # Prepare the system message
            system_message = f"You are {self.name}. {self.instructions}"
            
            # Prepare messages
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": input_text}
            ]
            
            # Prepare tool definitions if tools are available
            tools = []
            if self.tools:
                for tool in self.tools:
                    if hasattr(tool, '_is_tool') and tool._is_tool:
                        # This is a function tool
                        tools.append({
                            "type": "function",
                            "function": {
                                "name": tool.__name__,
                                "description": tool.__doc__ or f"Tool: {tool.__name__}",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "input": {
                                            "type": "string",
                                            "description": "Input for the tool"
                                        }
                                    },
                                    "required": ["input"]
                                }
                            }
                        })
                    elif isinstance(tool, WebSearchTool):
                        # This is a web search tool
                        tools.append({
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "description": "Search the web for information",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "query": {
                                            "type": "string",
                                            "description": "Search query"
                                        }
                                    },
                                    "required": ["query"]
                                }
                            }
                        })
            
            # Call OpenAI API
            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice="required" if tools and self.model_settings.tool_choice == "required" else "auto",
                temperature=self.model_settings.temperature,
                max_tokens=self.model_settings.max_tokens
            )
            
            message = response.choices[0].message
            
            # Handle tool calls
            if message.tool_calls:
                tool_results = []
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    if tool_name == "web_search":
                        # Find the WebSearchTool
                        web_search_tool = None
                        for tool in self.tools:
                            if isinstance(tool, WebSearchTool):
                                web_search_tool = tool
                                break
                        
                        if web_search_tool:
                            result = await web_search_tool.search(tool_args["query"])
                            tool_results.append(result)
                    else:
                        # Handle function tools (sync or async)
                        for tool in self.tools:
                            if hasattr(tool, '_is_tool') and tool.__name__ == tool_name:
                                arg = tool_args.get("input", "")
                                if asyncio.iscoroutinefunction(tool):
                                    result = await tool(arg)
                                else:
                                    result = await asyncio.to_thread(tool, arg)
                                tool_results.append(str(result) if not isinstance(result, str) else result)
                                break
                
                # If we have tool results, we need to make another call to get the final response
                messages.append({
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        } for tc in message.tool_calls
                    ]
                })
                # Append one tool message per tool call (required by API when multiple tool_calls)
                for tc, result in zip(message.tool_calls, tool_results):
                    messages.append({
                        "role": "tool",
                        "content": result,
                        "tool_call_id": tc.id
                    })
                
                # Make another call to get the final response
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.model_settings.temperature,
                    max_tokens=self.model_settings.max_tokens
                )
                
                message = response.choices[0].message
            
            # Parse output if output_type is specified
            final_output = message.content
            if self.output_type:
                try:
                    # Try to parse as JSON first
                    if isinstance(final_output, str):
                        # Extract JSON from the response if it's wrapped in markdown
                        import re
                        json_match = re.search(r'```json\s*(\{.*?\})\s*```', final_output, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1)
                        else:
                            json_str = final_output
                        
                        data = json.loads(json_str)
                        final_output = self.output_type(**data)
                except (json.JSONDecodeError, Exception) as e:
                    # If parsing fails, create a simple object
                    if hasattr(self.output_type, 'model_fields') or hasattr(self.output_type, '__fields__'):
                        # It's a Pydantic model (v2: model_fields, v1: __fields__)
                        final_output = self.output_type(**{})
                    else:
                        final_output = self.output_type()
            
            return AgentResult(
                final_output=final_output,
                model=self.model,
                usage=response.usage
            )
            
        except Exception as e:
            print(f"Error in agent {self.name}: {str(e)}")
            return AgentResult(
                final_output=f"Error: {str(e)}",
                model=self.model,
                usage=None
            )


class AgentResult:
    """Result from an agent run"""
    
    def __init__(self, final_output: Any, model: str, usage: Any = None):
        self.final_output = final_output
        self.model = model
        self.usage = usage
    
    def final_output_as(self, output_type: Type[BaseModel]) -> Any:
        """Convert final output to the specified type"""
        if isinstance(self.final_output, output_type):
            return self.final_output
        
        # Try to create the output type from the final output
        try:
            if isinstance(self.final_output, dict):
                return output_type(**self.final_output)
            elif isinstance(self.final_output, str):
                # Try to parse as JSON
                data = json.loads(self.final_output)
                return output_type(**data)
            else:
                return output_type()
        except Exception:
            return output_type()


class Runner:
    """Runner class for executing agents"""
    
    @staticmethod
    async def run(agent: Agent, input_text: str) -> AgentResult:
        """Run an agent with the given input"""
        return await agent.run(input_text)
