from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage , SystemMessage , AIMessage

model = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq"
)

messages = [
    SystemMessage(content= " you are a funny AI assistant  ")
]
print("----------- Welcome | Type 0 to exit -----------")

while True:
    
    prompt = input("You : ")
    messages.append(HumanMessage(content=prompt))

    if prompt == "0":
        print("Exiting the application...")
        break

    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))

    print("Bot :", response.content)