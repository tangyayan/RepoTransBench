# file path: RepoTransAgent/generator.py

import json
from datetime import datetime
import os
import time
import func_timeout
import requests
from itertools import cycle
from func_timeout import func_set_timeout
# from RepoTransAgent.prompts.system_prompts import get_test_translation_prompt_for_target_language
import pandas as pd
import subprocess
import argparse
from pprint import pprint
from pathlib import Path
from RepoTransAgent.actions import CreateFile, ReadFile, ExecuteCommand, SearchContent, Finished

import logging
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Generator:
    DEFAULT_BASE_URL = "https://c.bt6.top"
    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "CreateFile",
                "description": CreateFile.get_action_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {"type": "string", "description": "Path to the file to create."},
                        "content": {"type": "string", "description": "Complete file contents."},
                    },
                    "required": ["filepath", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ReadFile",
                "description": ReadFile.get_action_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filepath": {"type": "string", "description": "Path to the file to read."},
                    },
                    "required": ["filepath"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ExecuteCommand",
                "description": ExecuteCommand.get_action_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command to execute."},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "SearchContent",
                "description": SearchContent.get_action_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string", "description": "Text to search for."},
                    },
                    "required": ["keyword"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Finished",
                "description": Finished.get_action_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "status": {"type": "string", "enum": ["success", "failed"]},
                    },
                    "required": ["status"],
                },
            },
        },
    ]

    def __init__(
        self,
        args,
        logger=None,
        system_prompt='',
        config_file="API_KEY.txt",
        *,
        api_key=None,
        base_url=None,
        model_name=None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.config_file = config_file
        if config_file == "API_KEY.txt":
            self.config_file = getattr(args, 'api_key_file', None) or config_file
        self.args = args
        self.model_name = (
            model_name
            or getattr(args, 'model_name', None)
            or os.getenv('OPENAI_MODEL')
            or os.getenv('MODEL_NAME')
            or "gpt-4.1"
        )
        self._configured_api_key = api_key or getattr(args, 'api_key', None)
        self._configured_base_url = base_url or getattr(args, 'base_url', None)
        self.system_prompt = system_prompt
        self.last_tool_calls = []

        self.load_config()
        self.init_conversation()

    def load_config(self):
        configured_key = self._configured_api_key or os.getenv('OPENAI_API_KEY') or os.getenv('API_KEY')
        if configured_key:
            api_keys = [configured_key.strip()]
        else:
            config_path = self._resolve_config_path(self.config_file)
            if not config_path.exists():
                raise FileNotFoundError(
                    f"API key configuration not found: {config_path}. "
                    "Pass --api_key, set OPENAI_API_KEY, or create the key file."
                )
            api_keys = self._read_api_keys(config_path)

        if not api_keys:
            raise ValueError(
                "No API key configured. Pass --api_key, set OPENAI_API_KEY, "
                f"or add a key to {self.config_file}."
            )

        self.api_keys = cycle(api_keys)
        self.api_key = next(self.api_keys)
        self.base_url = (
            self._configured_base_url
            or os.getenv('OPENAI_BASE_URL')
            or os.getenv('OPENAI_API_BASE')
            or os.getenv('BASE_URL')
            or self.DEFAULT_BASE_URL
        ).rstrip('/')
        self.log_path = "conversation_logs/logs.json"

    @staticmethod
    def _resolve_config_path(config_file):
        """Resolve a key file from an absolute path or the package directory."""
        path = Path(config_file).expanduser()
        if path.is_absolute():
            return path

        package_path = Path(__file__).resolve().parent / path
        if package_path.exists() or not path.exists():
            return package_path
        return path

    @staticmethod
    def _read_api_keys(config_path):
        """Read both ``name key`` and one-key-per-line formats."""
        api_keys = []
        with config_path.open(encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                fields = line.split()
                api_keys.append(fields[1] if len(fields) >= 2 else fields[0])
        return api_keys

    def _chat_completions_url(self):
        """Build an OpenAI-compatible chat completions endpoint."""
        if self.base_url.endswith('/chat/completions'):
            return self.base_url
        if self.base_url.endswith('/v1'):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def init_conversation(self, repo_path=None):
        # Drop the legacy text-action instructions from prompts generated by
        # system_prompt.py; they conflict with native function calling.
        prompt = self.system_prompt
        legacy_format_marker = "## 📋 STRICT RESPONSE FORMAT (REQUIRED):"
        if legacy_format_marker in prompt:
            prompt = prompt.split(legacy_format_marker, 1)[0].rstrip()
        tool_instructions = (
            "Use exactly one of the provided tools for each action. Do not emit action calls "
            "as formatted text. After each tool result, decide the next tool call or mark the "
            "task complete with Finished."
        )
        self.messages = [
            {
                "role": "system",
                "content": f"{prompt}\n\n{tool_instructions}".strip(),
            },
        ]
    
    def clean_conversation(self):
        self.messages = []

    def slide_window_conversation(self):
        if len(self.messages) > 2:
            self.messages = self.messages[:1] + self.messages[-2:]
        # if len(self.messages) > 6:
        #     self.messages = self.messages[:1] + self.messages[-6:]

    def get_response(self, repo_name, history_conversation=None):
        if history_conversation:
            self.messages = history_conversation

        if True:
            data = {
                "model": self.model_name,
                "messages": self.messages,
                "tools": self.TOOLS,
                "tool_choice": "auto",
                # "max_tokens": 5,
                # "reasoning_effort": "low",
            }

            retry_cnt = 0
            self.last_tool_calls = []
            while True:
                try:
                    self.logger.info("Using configured API key")
                    self.logger.info(f"Using base url: {self.base_url}")
                    headers = {
                        'Accept': 'application/json',
                        'Authorization': f'Bearer {self.api_key}',
                        'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
                        'Content-Type': 'application/json'
                    }
                    # print(self._chat_completions_url())
                    # print(len(data['messages']))
                    # pprint(data['messages'])
                    # exit()
                    # print(headers)
                    response = requests.post(self._chat_completions_url(), json=data, headers=headers, timeout=180).json()
                    # response = requests.post(f"{self.base_url}", json=data, headers=headers, timeout=180).json()
                    # print(response)
                    # exit()
                    assistant_message = response['choices'][0]['message']
                    content = assistant_message.get('content') or ''
                    self.last_tool_calls = assistant_message.get('tool_calls') or []
                    # print(self.last_tool_calls)
                    # print(context)
                    self.record_conversation(headers, self.model_name, self.messages, response, repo_name)
                    break
                except requests.exceptions.Timeout as e:
                    print(e)
                    self.api_key = next(self.api_keys)
                    self.record_conversation(headers, self.model_name, self.messages, '[Requests Timeout]', repo_name)
                except requests.exceptions.RequestException as e:
                    print(e)
                    self.api_key = next(self.api_keys)
                    self.record_conversation(headers, self.model_name, self.messages, f'[Requests Exception: {e}]', repo_name)
                except KeyError as e:
                    print(e)
                    self.api_key = next(self.api_keys)
                    self.record_conversation(headers, self.model_name, self.messages, response, repo_name)
                except Exception as e:
                    print(e)
                    self.api_key = next(self.api_keys)
                    self.record_conversation(headers, self.model_name, self.messages, f'[Exception: {e}]', repo_name)

                time.sleep(5)

                retry_cnt += 1
                if retry_cnt >= 2:
                    return -1
            
            self.messages.append(assistant_message)

            return content

    def record_conversation(self, headers, model_name, messages, response, repo_name=None):
        log_path = self.log_path
        os.makedirs('conversation_logs', exist_ok=True)
        if repo_name:
            log_path = f'conversation_logs/{repo_name}.json'

        conversation_data = {
            "headers": self._redact_headers(headers),
            "model_name": model_name,
            "messages": messages,
            "response": response,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(log_path, 'a', encoding='utf-8') as file:
            json.dump(conversation_data, file, ensure_ascii=False, indent=4)
            file.write(',\n')

    @staticmethod
    def _redact_headers(headers):
        """Avoid persisting credentials in conversation logs."""
        redacted = dict(headers)
        if 'Authorization' in redacted:
            redacted['Authorization'] = 'Bearer [REDACTED]'
        return redacted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', '--model', type=str, default=None, help="Base model name")
    parser.add_argument('--base_url', '--base-url', type=str, default=None, help="OpenAI-compatible API base URL")
    parser.add_argument('--api_key', '--api-key', type=str, default=None, help="API key (prefer OPENAI_API_KEY or a key file)")
    parser.add_argument('--api_key_file', '--api-key-file', type=str, default="API_KEY.txt", help="API key file path")
    parser.add_argument('--repo_path', type=str, default="secondary_filter/Python/58daojia-dba_mysqlbinlog_flashback", help="Repository path")
    args = parser.parse_args()

    # system_prompt = get_test_translation_prompt_for_target_language('Python')
    generator = Generator(args, logger, 'How are you?')
    generator.init_conversation(args.repo_path)
    generator.messages.append(
            {
                "role": "user", 
                "content": [
                    {
                        "type": "text",
                        "text": "Please execute the following command: echo 'Hello, World!' and create a file named 'output.txt' with the content 'Hello, World!' in the current directory.",
                    },
                ]
            },
        )   
    response = generator.get_response("test")
    print(response)
