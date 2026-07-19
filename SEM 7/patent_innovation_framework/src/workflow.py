from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
import json

# Define the State
class GraphState(TypedDict):
    topic: str
    context: List[Dict[str, Any]]
    draft: Dict[str, Any]
    novelty_score: float
    feedback: str
    iterations: int

# Mock LLM calls for the agents (in a real system, these use openai.ChatCompletion)
def retrieve_node(state: GraphState) -> GraphState:
    print(f"\n--- RETRIEVE PRIOR ART for '{state['topic']}' ---")
    # Mock retrieval
    context = [
        {"title": "Existing Battery Tech", "abstract": "Uses lithium ion."},
        {"title": "Solid State Baseline", "abstract": "Uses standard ceramics."}
    ]
    state["context"] = context
    return state

def draft_node(state: GraphState) -> GraphState:
    print(f"\n--- DRAFTING INNOVATION (Iter {state['iterations']}) ---")
    feedback = state.get("feedback", "")
    
    # Mock LLM generation
    draft = {
        "title": f"Novel {state['topic']} Architecture",
        "abstract": "An advanced approach utilizing quantum-resistant ceramics.",
        "claims": ["1. A solid state battery with quantum-resistant ceramics.", "2. The battery of claim 1, self-healing."]
    }
    state["draft"] = draft
    state["iterations"] += 1
    return state

def evaluate_node(state: GraphState) -> GraphState:
    print("\n--- CRITIC EVALUATION ---")
    # Mock evaluate: first iteration fails, second succeeds
    if state["iterations"] < 2:
        print("Critic: Novelty too low. Overlaps with 'Solid State Baseline'.")
        state["novelty_score"] = 0.4
        state["feedback"] = "Make the claims more specific to self-healing mechanisms."
    else:
        print("Critic: Novelty threshold met!")
        state["novelty_score"] = 0.85
        state["feedback"] = "Approved."
    return state

def should_continue(state: GraphState) -> str:
    if state["novelty_score"] >= 0.7 or state["iterations"] >= 3:
        return "end"
    return "draft"

# Build Graph
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("draft", draft_node)
workflow.add_node("evaluate", evaluate_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "draft")
workflow.add_edge("draft", "evaluate")
workflow.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "end": END,
        "draft": "draft"
    }
)

app = workflow.compile()

if __name__ == "__main__":
    initial_state = {
        "topic": "Self-Healing Solid State Batteries",
        "context": [],
        "draft": {},
        "novelty_score": 0.0,
        "feedback": "",
        "iterations": 0
    }
    
    final_state = app.invoke(initial_state)
    print("\n==================================")
    print("FINAL PUBLISHABLE PATENT DRAFT:")
    print(json.dumps(final_state["draft"], indent=2))
    print(f"Final Novelty Score: {final_state['novelty_score']}")
    print("==================================")
