from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from vector import retriever
load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini", temperature=1.5)

template = """
You are a professional assistant for a pizza restaurant.

Answer ONLY using the provided reviews.

Rules:
- Do NOT invent themes.
- Extract themes directly from wording in the reviews.
- Quote exact sentences from the reviews.
- Do NOT rephrase quotes.
- If no 5-star reviews are provided, say:
  "No 5-star reviews found."

Relevant reviews:
{reviews}

User question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model | StrOutputParser()

while True:
    print("\n\n--------------------------------")
    question = input("Ask a question (type 'exit' to quit): ")

    if question == "exit":
        break

    reviews = retriever.invoke(question)

    reviews_text = "\n\n".join([doc.page_content for doc in reviews])

    print("\nAnswer:")
    for chunk in chain.stream({
        "reviews": reviews_text,
        "question": question,
    }):
        print(chunk, end="", flush=True)
    print()