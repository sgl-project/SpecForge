# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/chat_template.py#L13
from typing import List, Optional

from pydantic import BaseModel


class ChatTemplate(BaseModel):
    """
    This is a dataclass for the chat template.

    Args:
        assistant_header(str): The header for the assistant.
        user_header(str): The header for the user.
        system_prompt(str): The system prompt.
        end_of_turn_token(str): The end token of a turn of conversation.
        ignore_token(List[str]): The list of tokens to ignore when parsing the model output, e.g., for thinking token.
    """

    assistant_header: Optional[str] = None
    user_header: Optional[str] = None
    system_prompt: Optional[str] = None
    end_of_turn_token: Optional[str] = None
    parser_type: str = "general"
    assistant_pattern_type: str = "general"
    # None preserves the tokenizer default; booleans explicitly select a mode.
    enable_thinking: Optional[bool] = None
    ignore_token: Optional[List[str]] = None


class TemplateRegistry:
    """
    This is a registry for the chat template. Sgl-spec will register some common chat templates here.
    If you have a custom chat template, you can register it via the example below.

    Example:
    ```python
        from specforge.data.template import TEMPLATE_REGISTRY, ChatTemplate
        TEMPLATE_REGISTRY.register(
            name="custom",
            template=ChatTemplate(
                assistant_header="<|start_header_id|>assistant<|end_header_id|>\n\n",
                user_header="<|start_header_id|>user<|end_header_id|>",
                system_prompt="You are a helpful assistant.",
                end_of_turn_token="<|eot_id|>"
            )
        )
    ```
    """

    def __init__(self):
        self.templates = {}

    def register(self, name: str, template: ChatTemplate, override: bool = False):
        """
        Register a chat template for a model type.

        Args:
            name(str): The name of the chat template.
            template(ChatTemplate): The chat template.
            override(bool): Whether to override the existing template, default to False
        """
        assert (
            override or name not in self.templates
        ), f"Chat template for the model type {name} has already been registered"
        self.templates[name] = template

    def get(self, name: str) -> ChatTemplate:
        """
        Get the chat template for a model type.

        Args:
            name(str): The name of the chat template.

        Returns:
            ChatTemplate: The chat template.
        """
        return self.templates[name]

    def get_all_template_names(self) -> List[str]:
        """
        Get all the template names.

        Returns:
            List[str]: The list of template names.
        """
        return list(self.templates.keys())


# global registry
TEMPLATE_REGISTRY = TemplateRegistry()

# Register the common template here
TEMPLATE_REGISTRY.register(
    name="llama3",
    template=ChatTemplate(
        assistant_header="<|start_header_id|>assistant<|end_header_id|>\n\n",
        user_header="<|start_header_id|>user<|end_header_id|>",
        system_prompt="You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.",
        end_of_turn_token="<|eot_id|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="llama4",
    template=ChatTemplate(
        assistant_header="<|header_start|>assistant<|header_end|>\n\n",
        user_header="<|header_start|>user<|header_end|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|eot|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="lfm",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi3",
    template=ChatTemplate(
        assistant_header="<|assistant|>\n",
        user_header="<|user|>\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi4",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant<|im_sep|>",
        user_header="<|im_start|>user<|im_sep|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi4-mini",
    template=ChatTemplate(
        assistant_header="<|assistant|>",
        user_header="<|user|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="gpt-oss",
    template=ChatTemplate(
        assistant_header=None,  # the headers are not applicable to openai-harmony's channel tags
        user_header=None,
        system_prompt=None,
        end_of_turn_token=None,
        parser_type="openai-harmony",
    ),
)

# DeepSeek-R1-Distill prefills '<｜Assistant｜><think>\n' as its generation
# prompt while stripping reasoning from earlier history turns.
TEMPLATE_REGISTRY.register(
    name="deepseek-r1-distill",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜><think>\n",
        user_header="<｜User｜>",
        end_of_turn_token="<｜end▁of▁sentence｜>",
        system_prompt=None,
        parser_type="thinking",
        assistant_pattern_type="deepseek_r1_distill",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=True,
    ),
)


TEMPLATE_REGISTRY.register(
    name="qwen3-instruct",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="",
        end_of_turn_token="<|im_end|>\n",
        ignore_token=["<think>\n\n</think>\n\n"],
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3-next-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="kimi-k2-thinking",
    template=ChatTemplate(
        assistant_header="<|im_assistant|>assistant<|im_middle|>",
        user_header="<|im_user|>user<|im_middle|>",
        system_prompt=None,
        end_of_turn_token="<|im_end|>",
        parser_type="thinking",
        assistant_pattern_type="kimi_k2_thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="kimi-k2-instruct",
    template=ChatTemplate(
        assistant_header="<|im_assistant|>assistant<|im_middle|>",
        user_header="<|im_user|>user<|im_middle|>",
        system_prompt=None,
        end_of_turn_token="<|im_end|>",
    ),
)

# Kimi K3 uses the checkpoint tokenizer's XTML renderer rather than a Jinja
# template.  The rendered assistant turn opens the thinking segment before the
# stored reasoning content, so supervision starts after this exact scaffold and
# excludes the stop-trimmed end-of-message token.
TEMPLATE_REGISTRY.register(
    name="kimi-k3-thinking",
    template=ChatTemplate(
        assistant_header=(
            '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>'
        ),
        user_header='<|open|>message role="user"<|sep|>',
        system_prompt=None,
        end_of_turn_token="<|end_of_msg|>",
        parser_type="thinking",
        # Keep the XTML renderer default for reasoning stored inline.
        enable_thinking=None,
        ignore_token=["<|end_of_msg|>"],
    ),
)

# MiniMax-M3 renders every assistant turn as `]~b]ai\n`. The header stops
# there: under adaptive thinking the model emits `<mm:think>` itself, so that
# opener stays inside the loss. system_prompt is None because the tokenizer
# template already emits the system preamble.
TEMPLATE_REGISTRY.register(
    name="minimax-m3",
    template=ChatTemplate(
        assistant_header="]~b]ai\n",
        user_header="]~b]user\n",
        system_prompt=None,
        end_of_turn_token="[e~[\n",
        parser_type="thinking",
        enable_thinking=False,
        ignore_token=["[e~["],
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v3",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜>",
        user_header="<｜User｜>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<｜end▁of▁sentence｜>",
        assistant_pattern_type="deepseek_v3",
    ),
)

# DeepSeek-V2-Lite's tokenizer renders plain-text role headers. They must not
# reuse DeepSeek-V3's special-token headers or the assistant loss mask will be
# anchored at text that never appears in the rendered conversation.
TEMPLATE_REGISTRY.register(
    name="deepseek-v2",
    template=ChatTemplate(
        assistant_header="Assistant: ",
        user_header="User: ",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="ling-flash-2.0",
    template=ChatTemplate(
        assistant_header="<role>ASSISTANT</role>",
        user_header="<role>HUMAN</role>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|role_end|>",
    ),
)

# Ling-3.0 (Bailing V3) keeps Ling-2.0's role headers but always emits a think
# block: an assistant turn renders as
#   '<role>ASSISTANT</role>\n<think></think>' + content            (no reasoning)
#   '<role>ASSISTANT</role>\n<think>' + reasoning + '</think>' + content
# The opening tag (and, with thinking off, the empty block) is part of the
# generation prompt, so it is never model output and must stay outside the loss
# mask. Reusing "ling-flash-2.0" here would supervise that boilerplate, so
# Ling-3.0 gets its own entries with the think tags folded into the header.
TEMPLATE_REGISTRY.register(
    name="ling-3.0",
    template=ChatTemplate(
        assistant_header="<role>ASSISTANT</role>\n<think></think>",
        user_header="<role>HUMAN</role>",
        system_prompt=None,
        end_of_turn_token="<|role_end|>",
        parser_type="thinking",
        enable_thinking=False,
    ),
)

# Thinking variant: reasoning is supervised together with the answer, so the
# header stops right after the opening tag and the loss covers the closing
# '</think>' the model itself emits.
TEMPLATE_REGISTRY.register(
    name="ling-3.0-thinking",
    template=ChatTemplate(
        assistant_header="<role>ASSISTANT</role>\n<think>",
        user_header="<role>HUMAN</role>",
        system_prompt=None,
        end_of_turn_token="<|role_end|>",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

# DeepSeek-V3.2 ships no Jinja chat_template and encodes conversations with
# encoding_dsv32.py, emitting '</think>' (chat / history) or '<think>' (active
# thinking) as part of the prompt transition.
TEMPLATE_REGISTRY.register(
    name="deepseek-v32",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜></think>",
        user_header="<｜User｜>",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="deepseek-v32",
        enable_thinking=False,
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v32-thinking",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜><think>",
        user_header="<｜User｜>",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="deepseek-v32",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v4",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜>",
        user_header="<｜User｜>",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="deepseek-v4",
        enable_thinking=False,
    ),
)

# DeepSeek-V4.1 renders with the chat_template.jinja its repository ships.
# The template emits </think> (chat / dropped-thinking turns) or <think>
# (active thinking turns) as part of the prompt transition, never model output.
TEMPLATE_REGISTRY.register(
    name="deepseek-v4.1",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜></think>",
        user_header="<｜User｜>",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="thinking",
        enable_thinking=False,
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v4.1-thinking",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜><think>",
        user_header="<｜User｜>",
        system_prompt=None,
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="glm-5.2",
    template=ChatTemplate(
        assistant_header="<|assistant|><think>",
        user_header="<|user|>",
        system_prompt=None,
        end_of_turn_token="<|user|>",
        parser_type="glm",
        assistant_pattern_type="glm",
        ignore_token=["<|user|>"],
    ),
)

# GLM-5.3 renders the same role/think tokens as GLM-5.2 (verified against
# the zai-org chat_template.jinja: user/assistant headers with a
# think opener and the user tag as the turn separator), so the field
# set matches glm-5.2; a separate entry lets 5.3-specific drift diverge.
TEMPLATE_REGISTRY.register(
    name="glm-5.3",
    template=ChatTemplate(
        assistant_header="<|assistant|><think>",
        user_header="<|user|>",
        system_prompt=None,
        end_of_turn_token="<|user|>",
        parser_type="glm",
        assistant_pattern_type="glm",
        ignore_token=["<|user|>"],
    ),
)

TEMPLATE_REGISTRY.register(
    name="gemma",
    template=ChatTemplate(
        assistant_header="<start_of_turn>model\n",
        user_header="<start_of_turn>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<end_of_turn>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="longcat",
    template=ChatTemplate(
        assistant_header=" ASSISTANT:",
        user_header=" USER:",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="</longcat_s>",
        assistant_pattern_type="longcat",
    ),
)

TEMPLATE_REGISTRY.register(
    name="longcat_xml",
    template=ChatTemplate(
        assistant_header="<longcat_assistant>",
        user_header="<longcat_user>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="</longcat_s>",
    ),
)


# Muse Spark renders through the target tokenizer. reasoning_content becomes
# assistant to=self, closed by <|eom|>; the answer becomes assistant to=user,
# closed by <|eot|>. Tool-call and commentary messages use the same shape with
# a different recipient, so the muse parser masks each rendered span itself.
TEMPLATE_REGISTRY.register(
    name="muse",
    template=ChatTemplate(
        assistant_header=None,
        user_header="<|start|>user<|message|>",
        system_prompt=None,
        end_of_turn_token=None,
        parser_type="muse",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3.5",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>\n",
        user_header="<|im_start|>user\n",
        system_prompt="",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3.5-non-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=False,
        ignore_token=["<think>\n\n</think>\n\n"],
    ),
)

# Qwen4 uses Qwen4Tokenizer's Python Qwen4ChatEncoder rather than a Jinja
# template. Every assistant turn renders as
#   '<|im_start|>assistant\n<think>' + reasoning + '</think>' + content + tool_calls + '<|im_end|>\n'
# with no newline after '<think>'. enable_thinking=None preserves Qwen4's native
# default (reasoning_effort="high") while allowing per-row overrides.
TEMPLATE_REGISTRY.register(
    name="qwen4",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>",
        user_header="<|im_start|>user\n",
        system_prompt=None,
        end_of_turn_token="<|im_end|>",
        parser_type="qwen4",
        enable_thinking=None,
    ),
)

# Non-thinking Qwen4 variant: forces enable_thinking=False (reasoning_effort="off"),
# excluding prefilled empty '</think>' from the loss mask.
TEMPLATE_REGISTRY.register(
    name="qwen4-non-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>",
        user_header="<|im_start|>user\n",
        system_prompt=None,
        end_of_turn_token="<|im_end|>",
        parser_type="qwen4",
        enable_thinking=False,
    ),
)

TEMPLATE_REGISTRY.register(
    name="inkling-thinking",
    template=ChatTemplate(
        assistant_header="<|message_model|>",
        user_header="<|message_user|>",
        system_prompt=None,
        end_of_turn_token="<|message_user|>",
        parser_type="thinking",
        assistant_pattern_type="inkling",
        enable_thinking=True,
        ignore_token=[
            "<|message_user|>",
            "<|message_tool|>",
            "<|message_system|>",
        ],
    ),
)

# IQuest-Q1 generation prefixes also mark where supervision begins. In plain
# mode the empty think block is part of the prompt.
IQUEST_Q1_THINKING_HEADER = "<|iquest_assistant|><think>"
IQUEST_Q1_PLAIN_HEADER = IQUEST_Q1_THINKING_HEADER + "</think>"

TEMPLATE_REGISTRY.register(
    name="iquest-q1",
    template=ChatTemplate(
        assistant_header=IQUEST_Q1_PLAIN_HEADER,
        user_header="<|iquest_user|>",
        system_prompt=None,
        end_of_turn_token="<|iquest_end|>",
        parser_type="thinking",
        assistant_pattern_type="think_prefix",
        enable_thinking=False,
    ),
)

TEMPLATE_REGISTRY.register(
    name="iquest-q1-thinking",
    template=ChatTemplate(
        assistant_header=IQUEST_Q1_THINKING_HEADER,
        user_header="<|iquest_user|>",
        system_prompt=None,
        end_of_turn_token="<|iquest_end|>",
        parser_type="thinking",
        assistant_pattern_type="think_prefix",
        enable_thinking=True,
    ),
)
