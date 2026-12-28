
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

# Initialize Groq LLM
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0
)


# Tool to submit a leave application
@tool
def submit_leave_application(
    employee_name: str,
    start_date: str,
    number_of_days: int
):
    """Submit an employee leave application."""

    print("\nLeave application submitted successfully!")

    return (
        f"Leave application submitted for {employee_name}. "
        f"Start date: {start_date}, "
        f"Duration: {number_of_days} days."
    )


# Create agent with HITL middleware
agent = create_agent(
    model=llm,
    tools=[submit_leave_application],
    system_prompt=(
        "You are an employee support assistant. "
        "When an employee asks to apply for leave, "
        "use the submit_leave_application tool. "
        "Do not claim that leave has been submitted "
        "unless the tool executes successfully."
    ),
    checkpointer=InMemorySaver(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "submit_leave_application": {
                    "allowed_decisions": ["approve", "reject"]
                }
            }
        )
    ]
)


# Conversation configuration
config = {
    "configurable": {
        "thread_id": "employee-101"
    }
}


# Initial employee request
response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Apply for 10 days of leave starting "
                    "5 January 2027 for employee John."
                )
            }
        ]
    },
    config=config
)


# Check whether human approval is required
if response.get("__interrupt__"):

    print("\nLeave application requires human approval.")

    for interrupt in response["__interrupt__"]:
        print(interrupt.value)

    # Get human decision
    while True:
        decision = input(
            "\nApprove or Reject? "
        ).strip().lower()

        if decision in ["approve", "reject"]:
            break

        print("Please enter either approve or reject.")

    # Prepare human decision
    if decision == "approve":

        decisions = [
            {"type": "approve"}
        ]

    else:

        decisions = [
            {
                "type": "reject",
                "message": (
                    "Leave application rejected. "
                    "Do not submit the leave request."
                )
            }
        ]

    # Resume agent execution
    result = agent.invoke(
        Command(
            resume={
                "decisions": decisions
            }
        ),
        config=config
    )

    print("\nFinal response:")
    print(result["messages"][-1].content)

else:
    print("\nAgent response:")
    print(response["messages"][-1].content)
