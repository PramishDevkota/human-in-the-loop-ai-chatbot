
# ============================================================
# LANGGRAPH CHATBOT
# ============================================================
# Demonstrates:
#
# 1. TypedDict
# 2. Annotated
# 3. StateGraph
# 4. Builder
# 5. Workflow
# 6. Nodes
# 7. Edges
# 8. Chat history
# 9. Human-in-the-loop
# 10. Logger
# 11. MemorySaver / Checkpointing
# 12. Thread ID
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================
import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "LangGraph Chatbot"
from typing import TypedDict, Annotated

import logging

from langchain_ollama import ChatOllama

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.graph.message import add_messages

from langgraph.checkpoint.memory import MemorySaver


# ============================================================
# 2. LOGGER
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. LLM
# ============================================================

llm = ChatOllama(
    model="qwen3:0.6b"
)


# ============================================================
# 4. STATE
# ============================================================

class State(TypedDict):

    messages: Annotated[list, add_messages]

    approval: str


# ============================================================
# 5. PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_messages([

    SystemMessage(
        content=(
            "You are a helpful medical education assistant. "
            "Explain medical concepts clearly and simply."
        )
    ),

    MessagesPlaceholder(
        variable_name="messages"
    )
])


# ============================================================
# 6. CHATBOT NODE
# ============================================================

def chatbot(state: State):

    logger.info("NODE: chatbot started")

    print("\n[STATE] Current messages:")

    for message in state["messages"]:

        if isinstance(message, HumanMessage):

            print(
                f"  HUMAN: {message.content}"
            )

        elif isinstance(message, AIMessage):

            print(
                f"  AI: {message.content}"
            )

        elif isinstance(message, SystemMessage):

            print(
                f"  SYSTEM: {message.content}"
            )


    print(
        "\n[PROMPT] Sending chat history to LLM..."
    )


    chain = prompt | llm


    logger.info("LLM: invoking Qwen")


    response = chain.invoke({
        "messages": state["messages"]
    })


    logger.info("LLM: response received")


    print("\n[AI RESPONSE]")
    print(response.content)


    return {
        "messages": [
            AIMessage(
                content=response.content
            )
        ]
    }


# ============================================================
# 7. HUMAN-IN-THE-LOOP NODE
# ============================================================

def human_review(state: State):

    logger.info(
        "NODE: human_review started"
    )


    user_message = state["messages"][-1]


    print("\n" + "=" * 50)
    print(" HUMAN-IN-THE-LOOP")
    print("=" * 50)


    print(
        f"Question: {user_message.content}"
    )


    approval = input(
        "Send this question to AI? (yes/no): "
    )


    if approval.lower() == "yes":

        logger.info(
            "HUMAN-IN-THE-LOOP: APPROVED"
        )

        return {
            "approval": "approved"
        }


    logger.info(
        "HUMAN-IN-THE-LOOP: REJECTED"
    )


    return {
        "approval": "rejected"
    }


# ============================================================
# 8. ROUTING FUNCTION
# ============================================================

def route_after_human(state: State):

    logger.info(
        f"ROUTER: approval = {state['approval']}"
    )


    if state["approval"] == "approved":

        return "approved"


    return "rejected"


# ============================================================
# 9. REJECTED NODE
# ============================================================

def rejected(state: State):

    logger.warning(
        "NODE: request rejected"
    )


    return {
        "messages": [
            AIMessage(
                content="Request cancelled by human."
            )
        ]
    }


# ============================================================
# 10. BUILDER
# ============================================================

logger.info(
    "BUILDER: creating StateGraph"
)


builder = StateGraph(State)


# ============================================================
# 11. ADD NODES
# ============================================================

builder.add_node(
    "human_review",
    human_review
)


builder.add_node(
    "chatbot",
    chatbot
)


builder.add_node(
    "rejected",
    rejected
)


logger.info(
    "BUILDER: nodes added"
)


# ============================================================
# 12. ADD EDGES
# ============================================================

builder.add_edge(
    START,
    "human_review"
)


# ============================================================
# CONDITIONAL EDGE
# ============================================================

builder.add_conditional_edges(

    "human_review",

    route_after_human,

    {
        "approved": "chatbot",
        "rejected": "rejected"
    }
)


# ============================================================
# END EDGES
# ============================================================

builder.add_edge(
    "chatbot",
    END
)


builder.add_edge(
    "rejected",
    END
)


logger.info(
    "BUILDER: edges added"
)


# ============================================================
# 13. CHECKPOINT / MEMORY
# ============================================================

memory = MemorySaver()

# MemorySaver stores graph checkpoints
# in memory while this Python program is running.


# ============================================================
# 14. COMPILE WORKFLOW
# ============================================================

logger.info(
    "WORKFLOW: compiling graph"
)


workflow = builder.compile(
    checkpointer=memory
)


logger.info(
    "WORKFLOW: ready"
)


# ============================================================
# 15. THREAD CONFIGURATION
# ============================================================

config = {
    "configurable": {
        "thread_id": "user-1"
    }
}

# thread_id identifies this conversation.
#
# All workflow executions using "user-1"
# belong to the same conversation.


# ============================================================
# 16. CHAT LOOP
# ============================================================

while True:

    user_input = input("\nYou: ")


    if user_input.lower() == "exit":

        logger.info(
            "APPLICATION: exiting"
        )

        break


    logger.info(
        "APPLICATION: new user message received"
    )


    print("\n[INPUT]")
    print(user_input)


    # ========================================================
    # SHOW PREVIOUS CHECKPOINTED HISTORY
    # ========================================================

    previous_state = workflow.get_state(
        config
    )


    print(
        "\n[CHAT HISTORY BEFORE GRAPH]"
    )


    if not previous_state.values:

        print(
            "  No previous messages."
        )

    else:

        previous_messages = (
            previous_state.values.get(
                "messages",
                []
            )
        )


        if not previous_messages:

            print(
                "  No previous messages."
            )

        else:

            for message in previous_messages:

                if isinstance(
                    message,
                    HumanMessage
                ):

                    print(
                        f"  HUMAN: {message.content}"
                    )


                elif isinstance(
                    message,
                    AIMessage
                ):

                    print(
                        f"  AI: {message.content}"
                    )


    # ========================================================
    # RUN WORKFLOW
    # ========================================================

    logger.info(
        "WORKFLOW: starting"
    )


    result = workflow.invoke(

        {
            "messages": [
                HumanMessage(
                    content=user_input
                )
            ],

            "approval": ""
        },

        config
    )


    logger.info(
        "WORKFLOW: finished"
    )


    # ========================================================
    # GET UPDATED STATE
    # ========================================================

    current_state = workflow.get_state(
        config
    )


    chat_history = current_state.values.get(
        "messages",
        []
    )


    # ========================================================
    # SHOW UPDATED STATE
    # ========================================================

    print(
        "\n[STATE AFTER GRAPH]"
    )


    for message in chat_history:

        if isinstance(
            message,
            HumanMessage
        ):

            print(
                f"  HUMAN: {message.content}"
            )


        elif isinstance(
            message,
            AIMessage
        ):

            print(
                f"  AI: {message.content}"
            )


    # ========================================================
    # SHOW FINAL ANSWER
    # ========================================================

    last_message = chat_history[-1]


    if isinstance(
        last_message,
        AIMessage
    ):

        print("\nQwen:")
        print(
            last_message.content
        )


# ============================================================
# 17. FINAL CHAT HISTORY
# ============================================================

print(
    "\n\n" + "=" * 50
)

print(
    " FINAL CHAT HISTORY "
)

print(
    "=" * 50
)


final_state = workflow.get_state(
    config
)


final_messages = final_state.values.get(
    "messages",
    []
)


for message in final_messages:

    if isinstance(
        message,
        HumanMessage
    ):

        print(
            f"\nQuestion: {message.content}"
        )


    elif isinstance(
        message,
        AIMessage
    ):

        print(
            f"Answer: {message.content}"
        )


print(
    "\n" + "=" * 50
)

print(
    " APPLICATION ENDED "
)

print(
    "=" * 50
)
