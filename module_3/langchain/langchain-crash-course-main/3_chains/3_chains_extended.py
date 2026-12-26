from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env
load_dotenv()

# Create a ChatGoogleGenerativeAI model
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
                               client_options=None,
                               transport=None,
                               additional_headers=None,
                               client=None,
                               async_client=None)

# Define prompt templates
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a comedian who tells jokes about {topic}."),
        ("human", "Tell me {joke_count} jokes."),
    ]
)

# Define additional processing steps using RunnableLambda
uppercase_output = lambda x: x.upper() #type: ignore
count_words = lambda x: f"Word count: {len(x.split())}\n{x}"#type: ignore

# Create the combined chain using LangChain Expression Language (LCEL)
chain1 = prompt_template | model | StrOutputParser() 
chain2 = chain1 | uppercase_output | count_words

# Run the chain
result = chain2.invoke({"topic": "lawyers", "joke_count": 1})

# Output
print(result)
