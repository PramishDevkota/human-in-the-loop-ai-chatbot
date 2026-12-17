from langchain_ollama import ChatOllama
from langchain_core.messages import(
    SystemMessage,
    HumanMessage,
    AIMessage   
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

llm = ChatOllama(model="qwen3:0.6b ")

chat_history=[]

prompt = ChatPromptTemplate.from_messages([
    SystemMessage(
        content=(
            "You are a helpful medical education assistant. "
            "Explain medical concepts clearly and simply."
        )
    ), 
    MessagesPlaceholder(
        variable_name="chat_history"
    ),
    (
        "human",
        "{user_input}"
    )    
])

chain = prompt | llm

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    response = chain.invoke({
        "chat_history": chat_history,
        "user_input": user_input
    })  

    print("\nMedGemma:", response.content)


    # Save conversation
    chat_history.append(
        HumanMessage(content=user_input)
    )

    chat_history.append(
        AIMessage(content=response.content)
    )

print("\n--- CHAT HISTORY ---")

for message in chat_history:
    if isinstance(message, HumanMessage):
        print(f"Question: {message.content}")

    elif isinstance(message, AIMessage):
        print(f"Answer: {message.content}")

print("--------------------")