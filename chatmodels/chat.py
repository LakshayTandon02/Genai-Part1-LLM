from dotenv import load_dotenv


load_dotenv()
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq"
    
    
)
response = model.invoke("what is cricket??")
print(response.content)