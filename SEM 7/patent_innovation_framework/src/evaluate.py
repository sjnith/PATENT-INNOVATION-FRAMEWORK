import evaluate
import numpy as np
from typing import List

class PatentEvaluator:
    def __init__(self):
        # Load HuggingFace metrics
        self.rouge = evaluate.load('rouge')
        self.bertscore = evaluate.load('bertscore')

    def evaluate_generation(self, predictions: List[str], references: List[str]):
        """Evaluates the linguistic and structural quality of generated patents."""
        print("Calculating ROUGE scores...")
        rouge_results = self.rouge.compute(predictions=predictions, references=references)
        
        print("Calculating BERTScore...")
        bert_results = self.bertscore.compute(predictions=predictions, references=references, lang="en")
        avg_bert = np.mean(bert_results['f1'])

        return {
            "ROUGE-L": rouge_results['rougeL'],
            "BERTScore-F1": avg_bert
        }

    def evaluate_retrieval(self, retrieved_ranks: List[int], total_queries: int):
        """
        Evaluates MRR (Mean Reciprocal Rank).
        retrieved_ranks is a list containing the rank at which the relevant document was found.
        """
        rr = [1.0 / rank if rank > 0 else 0.0 for rank in retrieved_ranks]
        mrr = np.mean(rr)
        return mrr

if __name__ == "__main__":
    evaluator = PatentEvaluator()
    
    # Mock data for demonstration
    preds = ["A solid state battery with self-healing properties via ceramic polymer composites."]
    refs = ["A self healing solid-state battery featuring a polymer-ceramic composite electrolyte capable of autonomously repairing."]
    
    gen_results = evaluator.evaluate_generation(preds, refs)
    print("\nGeneration Metrics:")
    for k, v in gen_results.items():
        print(f"{k}: {v:.4f}")
        
    retrieval_ranks = [1, 3, 2, 0, 1]  # 0 means not found
    mrr = evaluator.evaluate_retrieval(retrieval_ranks, 5)
    print(f"\nRetrieval MRR: {mrr:.4f}")
