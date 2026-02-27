# app.py – Web UI for the restaurant chatbot

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from vector import retriever

app = Flask(__name__)

# Load LLM and build chain (GPT for chat; embeddings stay Ollama in vector.py)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
template = """
You are an expert in answering questions about a pizza restaurant.

Answer ONLY using the provided reviews.
If the answer is not found in the reviews, say "I don't know."

Here are the relevant reviews:
{reviews}

Here is the question:
{question}

When possible, quote exact phrases from the reviews.
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model | StrOutputParser()


@app.route("/")
def index():
    return render_template("index.html")


def _stream_chat(question):
    docs = retriever.invoke(question)
    reviews_text = "\n\n".join([doc.page_content for doc in docs])
    for chunk in chain.stream({
        "reviews": reviews_text,
        "question": question,
    }):
        yield chunk


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400

    stream = request.args.get("stream", "").lower() == "true"
    if stream:
        return Response(
            stream_with_context(_stream_chat(question)),
            mimetype="text/plain; charset=utf-8",
        )

    try:
        docs = retriever.invoke(question)
        reviews_text = "\n\n".join([doc.page_content for doc in docs])
        result = chain.invoke({
            "reviews": reviews_text,
            "question": question,
        })
        return jsonify({"answer": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
