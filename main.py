from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph, END
from uipath_langchain.chat import UiPathChat
from pydantic import BaseModel

# Initialize the LLM
llm = UiPathChat(model="gpt-4o-mini-2024-07-18")


class GraphState(BaseModel):
    """State to hold the progress of the conversation."""
    question: str
    initial_answer: str | None = None


class GraphOutput(BaseModel):
    """Final output model containing both answers."""
    initial_answer: str
    final_answer: str


async def initial_thought(state: GraphState) -> dict:
    """Generates the first draft answer."""
    response = await llm.ainvoke([
        SystemMessage("You are a helpful assistant. Provide a direct initial answer to the user's question."),
        HumanMessage(state.question)
    ])
    return {"initial_answer": response.content}


async def final_reflection(state: GraphState) -> GraphOutput:
    """Reflects on the initial answer and provides a refined one."""
    prompt = (
        f"Question: {state.question}\n"
        f"Initial Answer: {state.initial_answer}\n"
        "Think critically about the initial answer. Provide a second, more refined and comprehensive answer. The second answer shoudn't be the same as the initial answer. It shows more details and depth."
    )
    response = await llm.ainvoke([HumanMessage(prompt)])
    
    return GraphOutput(
        initial_answer=state.initial_answer,
        final_answer=response.content
    )


# Build the graph
builder = StateGraph(GraphState, output=GraphOutput)

builder.add_node("initial_thought", initial_thought)
builder.add_node("final_reflection", final_reflection)

builder.add_edge(START, "initial_thought")
builder.add_edge("initial_thought", "final_reflection")
builder.add_edge("final_reflection", END)

graph = builder.compile()
