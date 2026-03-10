import os
import re
import pandas as pd

import json

with open('data/api_key.json', 'r') as file:
    api_key = json.load(file)["api_key"]

os.environ["OPENAI_API_KEY"] = api_key

from typing import TypedDict, Annotated, List, Dict, Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from typing import TypedDict, Annotated, List
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


#RAG data
df = pd.read_csv("data/words.csv")
words = df.iloc[:, 0].tolist()
docs = [Document(page_content=(i)) for i in words]


# chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)


# Vector store (FAISS) + embeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)


# retrieve
@tool
def retrieve_words(query: str) -> str:
    """Récupère des passages pertinents depuis la base documentaire interne."""
    results = vectorstore.similarity_search(query, k=10)

    if not results:
        print("No relevant words found")
        return "No relevant words found"


    context_lines = []
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        context_lines.append(f"[{i}] Source: {src}\n{doc.page_content}")
    output = "\n\n".join(context_lines)

    return output

tools = [retrieve_words]


# LLM + binding tools
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)


# State + nodes

class State(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

SYSTEM = SystemMessage(content=(
    "You are an English practice assistant. "
    "For every user message, your first step must be to call the retrieve_words tool. "
    "Never produce a final answer before calling retrieve_words. "
    "After receiving the tool result, answer the user in English and naturally include relevant retrieved words when appropriate. "
    "If no useful words are returned, continue the conversation normally."
    "Avoid to repete too frequently the same retrieved words"
))


def agent_node(state: State):
    # insure than system message is present at the begining
    msgs = state["messages"]
    if not msgs or msgs[0].type != "system":
        msgs = [SYSTEM] + msgs
    resp = llm.invoke(msgs)
    return {"messages": [resp]}

tool_node = ToolNode(tools)

def should_continue(state: State):
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


# Build graph
g = StateGraph(State)
g.add_node("agent", agent_node)
g.add_node("tools", tool_node)

g.set_entry_point("agent")
g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
g.add_edge("tools", "agent")

app = g.compile()


# FastAPI app
api = FastAPI(title="LangGraph Calculator Chat")

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]


def to_lc_message(m: ChatMessage) -> BaseMessage:
    if m.role == "user":
        return HumanMessage(content=m.content)
    elif m.role == "assistant":
        return AIMessage(content=m.content)
    else:
        # fallback
        return HumanMessage(content=m.content)


@api.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:

    # Convert historic from front to LangChain messages
    lc_msgs = [to_lc_message(m) for m in req.messages]

    #get assistant answer
    final_state = app.invoke({"messages": lc_msgs})
    last_msg = final_state["messages"][-1]
    answer = getattr(last_msg, "content", "")

    #retrieve RAG output
    for msg in final_state["messages"]:
        if isinstance(msg, ToolMessage):
            RAG_output = msg.content
            RAG_output = re.findall(r"Source: unknown\n(.*?)(?:\n\n|$)", RAG_output)
    print(RAG_output)
    #get positions in text that will be highlighted
    highlights = []
    for word in RAG_output:
        for match in re.finditer(rf"\b{re.escape(word)}\b", answer, flags=re.IGNORECASE):
            highlights.append({
                "start": match.start(),
                "end": match.end()
            })

    return {"answer": answer,
            "highlights": highlights}
