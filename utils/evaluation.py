"""
Evaluation utilities for Spider dataset
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.inference_engine import SQLInferenceEngine
from utils.database_utils import create_db_connection, execute_query


def load_spider_test_set(test_set_path: str) -> List[Dict]:
    """Load Spider test set"""
    with open(test_set_path, "r") as f:
        return json.load(f)


def exact_match(predicted: str, gold: str) -> bool:
    """Check if predicted SQL exactly matches gold SQL"""
    # Normalize SQL strings
    pred_norm = normalize_sql(predicted)
    gold_norm = normalize_sql(gold)
    return pred_norm == gold_norm


def normalize_sql(sql: str) -> str:
    """Normalize SQL for comparison"""
    import re
    # Remove extra whitespace
    sql = re.sub(r'\s+', ' ', sql)
    # Convert to uppercase
    sql = sql.upper()
    # Remove trailing semicolons
    sql = sql.rstrip(';')
    return sql.strip()


def execution_accuracy(
    predicted: str,
    gold: str,
    database_path: str,
    database_name: str
) -> bool:
    """
    Check if predicted SQL produces the same results as gold SQL
    
    Args:
        predicted: Predicted SQL query
        gold: Gold SQL query
        database_path: Path to database directory
        database_name: Name of the database
    
    Returns:
        True if results match, False otherwise
    """
    try:
        # Create database connection
        db_path = Path(database_path) / f"{database_name}/{database_name}.sqlite"
        if not db_path.exists():
            return False
        
        engine = create_db_connection(f"sqlite:///{db_path}")
        
        # Execute both queries
        pred_result = execute_query(engine, predicted)
        gold_result = execute_query(engine, gold)
        
        # Compare results
        return pred_result.equals(gold_result)
    except Exception as e:
        print(f"Execution error: {e}")
        return False


def evaluate_model(
    model_path: str,
    test_set_path: str,
    database_dir: str,
    output_file: Optional[str] = None
) -> Dict[str, float]:
    """
    Evaluate model on Spider test set
    
    Args:
        model_path: Path to fine-tuned model
        test_set_path: Path to test set JSON
        database_dir: Directory containing databases
        output_file: Optional path to save results
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Load test set
    test_set = load_spider_test_set(test_set_path)
    
    # Initialize inference engine
    engine = SQLInferenceEngine(model_path=model_path)
    
    exact_matches = 0
    execution_matches = 0
    total = len(test_set)
    
    results = []
    
    for i, example in enumerate(test_set):
        question = example["question"]
        gold_sql = example["query"]
        database_name = example["db_id"]
        
        # Generate SQL
        schema = example.get("schema", "")
        predicted_sql = engine.generate_sql(question, schema=schema)
        
        # Evaluate
        em = exact_match(predicted_sql, gold_sql)
        exec_acc = execution_accuracy(
            predicted_sql,
            gold_sql,
            database_dir,
            database_name
        )
        
        if em:
            exact_matches += 1
        if exec_acc:
            execution_matches += 1
        
        results.append({
            "question": question,
            "predicted_sql": predicted_sql,
            "gold_sql": gold_sql,
            "exact_match": em,
            "execution_match": exec_acc,
            "database": database_name
        })
        
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{total} examples")
    
    # Calculate metrics
    exact_match_accuracy = exact_matches / total
    execution_accuracy_score = execution_matches / total
    
    metrics = {
        "exact_match_accuracy": exact_match_accuracy,
        "execution_accuracy": execution_accuracy_score,
        "total_examples": total
    }
    
    # Save results
    if output_file:
        with open(output_file, "w") as f:
            json.dump({
                "metrics": metrics,
                "results": results
            }, f, indent=2)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate SQL-Llama model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--test_set", type=str, required=True, help="Path to test set JSON")
    parser.add_argument("--database_dir", type=str, required=True, help="Directory containing databases")
    parser.add_argument("--output", type=str, help="Output file for results")
    
    args = parser.parse_args()
    
    metrics = evaluate_model(
        args.model_path,
        args.test_set,
        args.database_dir,
        args.output
    )
    
    print("\nEvaluation Results:")
    print(f"Exact Match Accuracy: {metrics['exact_match_accuracy']:.4f}")
    print(f"Execution Accuracy: {metrics['execution_accuracy']:.4f}")
    print(f"Total Examples: {metrics['total_examples']}")


if __name__ == "__main__":
    main()

