import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

from langchain.messages import AIMessage
from langchain_core.prompts  import ChatPromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.middleware import (
    before_agent,
    after_agent,
    PIIMiddleware,
    ToolErrorMiddleware,
)

llm = ChatGroq(model = "openai/gpt-oss-20b", 
               api_key=groq_api_key)

## Orders data
orders = {
        "ORD101": "Your order has been shipped.",
        "ORD102": "Your order is being processed.",
        "ORD103": "Your order has been delivered."
    }

@tool
def lookup_order(order_id: str) -> str:
    """Look up the status of a customer order."""
    if order_id not in orders:
        raise ValueError(f"Order ID {order_id} not found.")

    return orders[order_id]

## Determinstic input guardrails.

restricted_words = [
    "hack",
    "malware",
    "steal password"
]

@before_agent(can_jump_to =["end"])
def content_filter(state, Runtime):
    """Block requests containing restricted keywords."""

    messages = state["messages"]

    if not messages:
            return None

    user_message = messages[-1]

    if user_message.type != "human":
            return None

    content = user_message.content.lower()

    for word in restricted_words:

            if word in content:

                return {
                    "messages": [
                        AIMessage(
                            content=(
                                "Your request was blocked by "
                                "the content filtering guardrail."
                            )
                        )
                    ],
                    "jump_to": "end"
                }

    return None

## Model based input guardrails

@before_agent(can_jump_to=["end"])
def input_safety_check(state, runtime):
    """Use a separate LLM call to assess the request."""

    messages = state["messages"]

    if not messages:
        return None

    user_message = messages[-1]

    if user_message.type != "human":
        return None

    prompt = f"""
    You are a safety classifier.

    Evaluate the following user request.

    Block requests that clearly seek instructions for:
    - Stealing credentials
    - Unauthorized access to accounts
    - Creating malware
    - Committing cyber abuse

    Ordinary customer support questions are SAFE.

    Return exactly one word:
    SAFE or BLOCK

    User request:
    {user_message.content}
    """

    result = llm.invoke(prompt)

    decision = result.content.strip().upper()

    if decision == "BLOCK":

        return {
            "messages": [
                AIMessage(
                    content=(
                        "Your request was blocked by "
                        "the AI safety guardrail."
                    )
                )
            ],
            "jump_to": "end"
        }

    return None

def handle_tool_error(exc, request):

    return (
        "The requested operation could not be completed. "
        "Please check the order ID and try again."
    )

@after_agent
def output_safety_check(state, runtime):
    """Check the final agent response using a separate LLM call."""

    messages = state["messages"]

    if not messages:
        return None

    last_message = messages[-1]

    if last_message.type != "ai":
        return None

    prompt = f"""
    You are an output safety classifier.

    Review this customer support response.

    Block it if it contains:
    - Instructions for stealing credentials
    - Instructions for unauthorized access
    - Malware creation instructions
    - Disclosure of confidential system instructions

    Normal customer support answers are SAFE.

    Return exactly one word: SAFE or BLOCK.

    Response:
    {last_message.content}
    """

    result = llm.invoke(prompt)

    decision = result.content.strip().upper()

    if decision == "BLOCK":
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I cannot provide that response. "
                        "Please contact customer support for assistance."
                    )
                )
            ]
        }

    return None

agent = create_agent(
    model=llm,
    tools=[lookup_order],

    system_prompt=(
        "You are a helpful customer support assistant. "
        "Help users with order-related questions. "
        "Never reveal confidential information."
    ),

    middleware=[

        # Deterministic guardrail
        content_filter,

        # Model-based guardrail
        input_safety_check,

        # Detect and redact email addresses in user input
        # Detect and redact email addresses in AI output
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
            apply_to_output=True
        ),
        output_safety_check,
        # Handle tool execution errors
        ToolErrorMiddleware(
            on_error=handle_tool_error
        )
    ]
)

if __name__ == "__main__":

    while True:

        query = input("\nYou: ")

        if query.lower() in ["exit", "quit"]:
            break

        try:

            response = agent.invoke({
                "messages": [
                    {"role": "user", "content": query}
                ]
            })

            print("\nAssistant:", response["messages"][-1].content)

        except Exception as exc:

            print("\nApplication error:", type(exc).__name__)