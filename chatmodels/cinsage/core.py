from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import Optional, List
from langchain_core.output_parsers import PydanticOutputParser

# -------------------- PYDANTIC MODEL --------------------
class MovieInfo(BaseModel):
    movie_name: Optional[str] = None
    genre: Optional[str] = None
    cast: List[str] = []
    director: Optional[str] = None
    release_year: Optional[int] = None
    ott_platform: Optional[str] = None
    language: Optional[str] = None
    rating: Optional[str] = None
    summary: Optional[str] = None

# -------------------- MODEL --------------------
model = init_chat_model(
    "llama-3.1-8b-instant",
    model_provider="groq"
)

# -------------------- PARSER --------------------
parser = PydanticOutputParser(
    pydantic_object=MovieInfo
)

# -------------------- PROMPT TEMPLATE --------------------
prompt_template = ChatPromptTemplate.from_template(
    """
You are an AI assistant specialized in extracting movie-related information.

Extract the following details from the paragraph:

- Movie Name
- Genre
- Cast
- Director
- Release Year
- OTT Platform
- Language
- Rating or Reviews
- Summary

{format_instructions}

Paragraph:
{paragraph}
"""
)

# -------------------- PARAGRAPH --------------------
paragraph = """
The movie Animal, directed by Sandeep Reddy Vanga, was released in 2023.
It stars Ranbir Kapoor, Rashmika Mandanna, Bobby Deol, and Anil Kapoor.
The film is an action drama and received massive attention for its intense storyline.
It is available on Netflix and has received strong audience reactions worldwide.
"""

# -------------------- FORMAT PROMPT --------------------
prompt = prompt_template.invoke({
    "paragraph": paragraph,
    "format_instructions": parser.get_format_instructions()
})

# -------------------- MODEL RESPONSE --------------------
response = model.invoke(prompt)

# -------------------- PARSE OUTPUT --------------------
parsed_output = parser.parse(response.content)

# -------------------- PRINT --------------------
print(parsed_output)

print("\nMovie Name:", parsed_output.movie_name)
print("Director:", parsed_output.director)
print("Cast:", parsed_output.cast)